import numpy as np
import pytest
import torch

from running_cost.generation.generate_quad_data import generate_dataset, generate_samples
from running_cost.train_quad_operator_time import sample_times
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.utils.quadratic_model import QuadModel


def test_standardization_is_invariant_to_feature_and_target_units():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(20, 13)).astype(np.float32)
    y = rng.normal(size=(20, 3)).astype(np.float32)
    factors = np.arange(1, 14, dtype=np.float32)
    first = MFGOperator(13, [8], 3, device='cpu')
    second = MFGOperator(13, [8], 3, device='cpu')
    first.set_data(X[:16], y[:16], X[16:], y[16:])
    second.set_data(X[:16] * factors, 10*y[:16], X[16:] * factors, 10*y[16:])
    for a, b in zip(first.train_loader.dataset.tensors, second.train_loader.dataset.tensors):
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)


def test_centering_enforces_common_cost_shift_identity():
    operator = MFGOperator(13, [8], 3, device='cpu', preprocessing='center_costs', horizon=2.)
    X = np.array([[1., 2., 3., 2., 4., 6., 2., 5., 10., 0.25, 0.25, 0.5, 0.5]], dtype=np.float32)
    shifted = X.copy()
    shifted[:, :3] += 4.
    shifted[:, 3:6] += 8.
    np.testing.assert_allclose(operator.predict(shifted) - operator.predict(X), 4 + (2 - 0.5)*8,
                                atol=2e-6)


def test_centered_targets_equal_the_centered_cost_mfg_solution():
    model = QuadModel('centering_check', d=3, Nt=40)
    theta, c, b = np.array([9., 3., 6.]), np.array([2., 5., 8.]), np.array([2., 6., 10.])
    mu_0 = np.array([0.2, 0.3, 0.5])
    mu, u = model.picard_iteration(mu_0, None, theta, c=c, b=b, tol=1e-10)
    centered_mu, v = model.picard_iteration(mu_0, None, theta - theta.mean(),
                                            c=c - c.mean(), b=b, tol=1e-10)
    times = np.linspace(0, model.T, model.Nt + 1)
    np.testing.assert_allclose(centered_mu, mu, atol=1e-9)
    np.testing.assert_allclose(v + theta.mean() + (model.T-times[:, None])*c.mean(), u, atol=1e-9)


@pytest.mark.parametrize('preprocessing', ['none', 'center_costs'])
def test_preprocessing_training_and_checkpoint(tmp_path, preprocessing):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    init_data, flows, _, _ = generate_dataset(samples=12, d=3, Nt=40,
                                              theta_bounds=(0., 10.), c_bounds=(0., 10.),
                                              b_bounds=(2., 10.), progress=False)
    X, y = sample_times(init_data, flows, T=1., times_per_sample=8)
    operator = MFGOperator(13, [16, 16], 3, preprocessing=preprocessing, device='cpu')
    operator.set_data(X[:64], y[:64], X[64:], y[64:], batch_size=32)
    if preprocessing == 'none':
        np.testing.assert_allclose(operator.train_loader.dataset.tensors[0].numpy(), X[:64], atol=1e-6)
        np.testing.assert_allclose(operator.train_loader.dataset.tensors[1].numpy(), y[:64], atol=1e-6)
    else:
        offset = X[:64, :3].mean(axis=1) + (1-X[:64, -1])*X[:64, 3:6].mean(axis=1)
        restored_targets = operator.train_loader.dataset.tensors[1].numpy()*operator.y_scale + operator.y_mean
        np.testing.assert_allclose(restored_targets + offset[:, None], y[:64], atol=2e-6)
    operator.train(epochs=3, progress=False)
    path = operator.save_model(tmp_path / 'model.pt')
    restored = MFGOperator.from_checkpoint(path, device='cpu')
    assert restored.preprocessing == preprocessing
    np.testing.assert_array_equal(operator.predict(X), restored.predict(X))


def test_legacy_checkpoint_defaults_to_standardization(tmp_path):
    operator = MFGOperator(13, [8], 3, device='cpu')
    path = operator.save_model(tmp_path / 'legacy.pt')
    saved = torch.load(path, weights_only=True)
    del saved['preprocessing'], saved['horizon']
    torch.save(saved, path)
    restored = MFGOperator.from_checkpoint(path, device='cpu')
    X = np.append(generate_samples(1, 3, seed=10)[0], 0.5)
    np.testing.assert_array_equal(operator.predict(X), restored.predict(X))
