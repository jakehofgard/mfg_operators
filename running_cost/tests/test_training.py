import numpy as np
import pytest
import torch

from running_cost.generation.generate_quad_data import generate_dataset, generate_samples
from running_cost.train_quad_operator_time import prepare_training_data, sample_times, train_operator
from running_cost.utils.data import save_dataset
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.validate_quad_operator import predict_flows, validate_operator, save_validation



def test_time_sampling_preserves_alignment_and_trajectory_split():
    init_data = generate_samples(10, 3, seed=2)
    # Distinct labels identify both the source trajectory and its time coordinate.
    flows = np.broadcast_to(np.arange(10)[:, None, None] * 100 + np.arange(11), (10, 3, 11))
    X_train, y_train, X_test, y_test, train_ids, test_ids = prepare_training_data(
        init_data, flows, T=2., times_per_sample=4, seed=4)
    assert set(train_ids).isdisjoint(test_ids)
    assert len(train_ids) + len(test_ids) == 10
    for X, y, ids in ((X_train, y_train, train_ids), (X_test, y_test, test_ids)):
        np.testing.assert_array_equal(X[:, :-1], np.repeat(init_data[ids], 4, axis=0))
        expected = np.repeat(ids, 4) * 100 + np.rint(X[:, -1] / 0.2)
        np.testing.assert_array_equal(y, np.repeat(expected[:, None], 3, axis=1))
        for times in X[:, -1].reshape(-1, 4):
            assert 0. in times and 2. in times
    X, y = sample_times(init_data, flows, T=2., times_per_sample=0)
    assert X.shape == (110, 13) and y.shape == (110, 3)


@pytest.mark.parametrize('resnet', [False, True])
def test_training_checkpoint_and_unseen_inference(tmp_path, resnet):
    torch.set_num_threads(1)
    data = generate_dataset(samples=48, d=3, Nt=40, seed=7, progress=False)
    data_path = save_dataset(tmp_path / 'train.npz', *data)
    model_path = tmp_path / 'model.pt'
    operator, metrics = train_operator(data_path, output=model_path, epochs=80,
                                       width=32, depth=2, resnet=resnet, dropout=0.05,
                                       times_per_sample=6, learning_rate=0.003,
                                       batch_size=64, seed=10, device='cpu', progress=False)
    assert operator.history['train_loss'][-1] < 0.4 * operator.history['train_loss'][0]
    assert np.isfinite(list(metrics.values())).all()
    X_train, _, _, _, _, _ = prepare_training_data(data[0], data[1], T=1.,
                                                   times_per_sample=6, seed=10)
    np.testing.assert_allclose(operator.x_mean, X_train.astype(np.float32).mean(axis=0))
    restored = MFGOperator.from_checkpoint(model_path, device='cpu')
    assert restored.metadata == operator.metadata
    unseen = generate_samples(6, 3, seed=900)
    assert not any(np.array_equal(a, b) for a in unseen for b in data[0])
    times = np.array([0., 0.37, 1.])
    predictions = predict_flows(operator, unseen, times=times, batch_size=5)
    np.testing.assert_allclose(predictions, predict_flows(restored, unseen, times=times), atol=1e-6)
    assert predictions.shape == (6, 3, 3)
    result = validate_operator(restored, unseen, progress=False)
    baseline_rmse = np.sqrt(np.mean((result['flow_data'] - operator.y_mean[None, :, None])**2))
    assert result['metrics']['u_rmse'] < baseline_rmse
    assert result['metrics']['predicted_mu_mass_error'] < 1e-12
    assert result['metrics']['predicted_mu_minimum'] >= 0
    assert np.isfinite(list(result['metrics'].values())).all()
    output = save_validation(tmp_path / 'validation.npz', result, {'seed': 900})
    assert output.exists() and output.with_suffix('.json').exists()
    with np.load(output, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['predictions'], result['predictions'])
    with pytest.raises(ValueError, match='times'):
        predict_flows(restored, unseen, times=[1.1])
