import numpy as np
import pytest
import torch

from running_cost.experiments.evaluation import value_metrics
from running_cost.generation.generate_quad_data import generate_dataset, generate_samples
from running_cost.train_quad_operator_time import train_operator
from running_cost.utils.data import save_dataset, subsample_dataset
from running_cost.utils.grids import choose_integration_Nt, integration_model_args
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.validate_quad_operator import predict_flows, validate_operator


def test_dimension_dependent_stability_and_observation_grids():
    assert choose_integration_Nt(3) == 200
    assert choose_integration_Nt(100) == 297
    assert choose_integration_Nt(100, output_Nt=100) == 300
    assert choose_integration_Nt(1000, T=2, output_Nt=200) == 6000
    with pytest.raises(ValueError, match='too small'):
        choose_integration_Nt(100, Nt=200)
    with pytest.raises(ValueError, match='divide'):
        choose_integration_Nt(3, Nt=81, output_Nt=20)
    meta = {'model': {'d': 100, 'T': 1., 'Nt': 10}, 'integration': {'Nt': 300, 'output_Nt': 10}}
    assert integration_model_args(meta)['Nt'] == 300
    assert meta['model']['Nt'] == 10



@pytest.mark.parametrize('d', [2, 7, 100])
def test_batched_predictions_match_direct_predictions_for_general_d(d, monkeypatch):
    torch.set_num_threads(1)
    x = generate_samples(5, d, seed=81)
    X = np.column_stack((x, np.linspace(0, .6, 5)))
    y = np.random.default_rng(32).normal(size=(5, d))
    operator = MFGOperator(4*d+1, [8], d, device='cpu', preprocessing='center_costs', horizon=.6)
    operator.set_data(X, y, X[:2], y[:2], batch_size=2)
    operator.metadata = {'dataset': {
        'schema_version': 1, 'feature_order': ['theta', 'c', 'b', 'mu_0'],
        'model': {'d': d, 'T': .6, 'Nt': 2, 'a_l': 1., 'a_u': 3.},
        'integration': {'Nt': choose_integration_Nt(d, T=.6, output_Nt=2), 'output_Nt': 2}}}
    times = np.array([0., .017, .22, .6])
    expanded = np.column_stack((np.repeat(x, len(times), axis=0), np.tile(times, len(x))))
    expected = operator.predict(expanded, batch_size=1000).reshape(5, 4, d).transpose(0, 2, 1)
    lengths = []
    hook = operator.model.register_forward_pre_hook(lambda _, inputs: lengths.append(len(inputs[0])))
    def forbid_expansion(*args, **kwargs):
        raise AssertionError('Full input expansion must not be used by predict_flows')
    monkeypatch.setattr(np, 'repeat', forbid_expansion)
    actual = predict_flows(operator, x, times, batch_size=3)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert max(lengths) <= 3
    assert predict_flows(operator, x, batch_size=3).shape == (5, d, 3)
    np.testing.assert_allclose(operator.predict(X[0]), operator.predict(X[:1])[0], atol=1e-6)
    assert operator.predict(X[:0]).shape == (0, d)
    hook.remove()



@pytest.mark.parametrize('d', [2, 5, 31])
def test_value_difference_metric_matches_explicit_pairs(d):
    rng = np.random.default_rng(d)
    truth = rng.normal(size=(4, d, 9))
    prediction = truth + rng.normal(scale=.1, size=truth.shape)
    e = prediction-truth
    differences = e[:, None] - e[:, :, None]
    explicit = np.sqrt(np.mean(differences[:, ~np.eye(d, dtype=bool)]**2))
    assert value_metrics(prediction, truth)['value_difference_rmse'] == pytest.approx(explicit, rel=1e-12)



def test_saved_grid_below_cfl_can_train_and_validate(tmp_path):
    # 3 saved intervals are insufficient for d=7, but the actual 24-step solve is stable.
    data = generate_dataset(samples=8, d=7, T=.5, Nt=24, output_Nt=3, seed=18, progress=False)
    path = save_dataset(tmp_path / 'data.npz', *data)
    further = subsample_dataset(*data, output_Nt=1)
    assert further[3]['integration']['Nt'] == 24
    operator, _ = train_operator(path, epochs=2, width=8, depth=1, batch_size=4,
                                  times_per_sample=3, device='cpu', progress=False,
                                  preprocessing='center_costs', eval_batch_size=2)
    result = validate_operator(operator, data[0][:1], progress=False, batch_size=2)
    np.testing.assert_allclose(result['flow_data'], data[1][:1], atol=1e-10)
    np.testing.assert_allclose(result['mu_data'], data[2][:1], atol=1e-10)
    assert result['predictions'].shape == (1, 7, 4)
    assert result['times'][-1] == .5
    assert result['metrics']['predicted_mu_mass_error'] < 1e-12



@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware is not available')
@pytest.mark.parametrize('d', [2, 7])
def test_cuda_training_and_cross_device_checkpoint(tmp_path, d):
    data = generate_dataset(samples=8, d=d, Nt=24, T=.5, seed=31, progress=False)
    path = save_dataset(tmp_path/'data.npz', *data)
    checkpoint = tmp_path/'model.pt'
    trained, _ = train_operator(path, output=checkpoint, epochs=2, width=8, depth=1,
                                 batch_size=4, times_per_sample=3, device='cuda', progress=False,
                                 preprocessing='center_costs', eval_batch_size=2)
    assert next(trained.model.parameters()).is_cuda
    cpu = MFGOperator.from_checkpoint(checkpoint, device='cpu')
    gpu = MFGOperator.from_checkpoint(checkpoint, device='cuda')
    np.testing.assert_allclose(predict_flows(cpu, data[0][:2], batch_size=3),
                               predict_flows(gpu, data[0][:2], batch_size=3), atol=1e-5, rtol=1e-5)

