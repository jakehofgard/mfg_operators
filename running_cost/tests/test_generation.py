import numpy as np
import pytest

from running_cost.generation.generate_quad_data import generate_samples, generate_dataset, generate_flows
from running_cost.utils.data import artifact_path, save_dataset, load_dataset
from running_cost.utils.quadratic_model import QuadModel


def test_samples_are_reproducible_and_cover_all_parameter_blocks():
    data = generate_samples(100, 3, seed=12, oversample_zero=True)
    np.testing.assert_array_equal(data, generate_samples(100, 3, seed=12, oversample_zero=True))
    assert data.shape == (120, 12)
    assert np.all(np.std(data[:100, :9], axis=0) > 0)
    assert np.all((data[:, 6:9] >= 3) & (data[:, 6:9] <= 5))
    np.testing.assert_allclose(data[:, 9:].sum(axis=1), 1.)
    np.testing.assert_array_equal(data[100:, :3], 0.)
    assert np.std(data[100:, 3:6]) > 0


def test_dataset_roundtrip_and_terminal_conditions(tmp_path):
    data = generate_dataset(samples=4, d=3, Nt=40, seed=3, progress=False)
    path = save_dataset(tmp_path / 'data.npz', *data)
    loaded = load_dataset(path)
    for original, restored in zip(data[:3], loaded[:3]):
        np.testing.assert_array_equal(original, restored)
    assert loaded[3] == data[3]
    init_data, flow_data, mu_data, _ = loaded
    assert flow_data.shape == mu_data.shape == (4, 3, 41)
    np.testing.assert_allclose(flow_data[:, :, -1], init_data[:, :3] + mu_data[:, :, -1])
    np.testing.assert_allclose(mu_data.sum(axis=1), 1., atol=1e-12)
    # A row's labels agree with solving its parameters in isolation.
    theta, c, b, mu_0 = np.split(init_data[2], 4)
    model = QuadModel('test', d=3, Nt=40)
    mu, u = model.picard_iteration(mu_0, np.zeros(3), theta, c=c, b=b)
    np.testing.assert_array_equal(flow_data[2], u.T)
    np.testing.assert_array_equal(mu_data[2], mu.T)


def test_invalid_samples_and_failed_solves_are_not_saved(tmp_path):
    with pytest.raises(ValueError, match='strictly positive'):
        generate_samples(2, 3, b_lower_bound=0.)
    data = generate_samples(2, 3, seed=1)
    with pytest.raises(RuntimeError, match='sample 0'):
        generate_flows(data, QuadModel('test', d=3, Nt=40), max_iter=1, progress=False)
    dataset = list(generate_dataset(samples=2, d=3, Nt=40, progress=False))
    dataset[2][0, 0, -1] += 0.1
    with pytest.raises(ValueError, match='probability'):
        save_dataset(tmp_path / 'invalid.npz', *dataset)
    assert not (tmp_path / 'invalid.npz').exists()


def test_output_cannot_escape_running_cost():
    with pytest.raises(ValueError, match='inside running_cost'):
        artifact_path('../outside.npz', write=True)
