import json

import numpy as np
import pytest
import torch

from running_cost.experiments import gpu_run, runtime
from running_cost.utils import data as data_module, memory_guard
from running_cost.utils.mfg_operator import MFGOperator


def arrays():
    rng = np.random.default_rng(43)
    return rng.normal(size=(25, 13)).astype('float32'), rng.normal(size=(25, 3)).astype('float32')


def test_fast_defaults_and_invalid_runtime_limits():
    args = gpu_run.argument_parser().parse_args([])
    for d in (3, 4, 5, 10, 20):
        protocol = gpu_run.experiment_protocol(args, d)
        assert protocol['batch_size'] == (8192 if d == 20 else 2048) and protocol['epochs'] == 600
        assert protocol['fused_optimizer'] and protocol['compile_mode'] == 'reduce-overhead'
        assert protocol['training_matmul_precision'] == 'high'
        assert protocol['loss_reference_batch_size'] == 256
    override = gpu_run.argument_parser().parse_args(['--d', '10', '20', '--batch-size', '4096', '--samples', '123'])
    for d in override.dimensions:
        protocol = gpu_run.experiment_protocol(override, d)
        assert protocol['batch_size'] == 4096 and protocol['training_samples'] == 123
    for options in (['--batch-size', '0'], ['--batch-size', '-1'],
                    ['--max-run-minutes', '61'], ['--max-run-minutes', 'nan'],
                    ['--evaluation-reserve-minutes', '60'], ['--data-name', '../outside']):
        with pytest.raises(SystemExit):
            gpu_run.main(options)


def test_batch_independent_gradient_scale_and_physical_validation():
    torch.set_num_threads(1)
    torch.manual_seed(56)
    operator = MFGOperator(13, [8], 3, device='cpu')
    operator.configure_training(loss_reference_batch_size=256)
    X, y = arrays()
    operator.set_data(X, y, X[:7], y[:7], batch_size=4, resident_data=True, device_shuffle=True)
    inputs, targets = operator.train_loader.dataset.tensors
    # Isolate the gradient-scaling rule from float32 GEMM rounding that can
    # differ between a single row and a larger batch of repeated rows.
    operator.model.double()
    inputs, targets = inputs.double(), targets.double()
    reference = None
    for repeats in (1, 4):
        operator.optimizer.zero_grad()
        raw, scaled = operator._training_loss(inputs[:1].repeat(repeats, 1), targets[:1].repeat(repeats, 1))
        scaled.backward()
        gradients = [p.grad.clone() for p in operator.model.parameters()]
        if reference is None:
            reference = gradients
        else:
            for expected, actual in zip(reference, gradients):
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        assert scaled.item() == pytest.approx(raw.item() * 256 / repeats)
    operator.model.float()
    operator.evaluate_test(verbose=False)
    expected = np.sqrt(np.mean((operator.predict(X[:7]) - y[:7])**2))
    assert operator.validation_rmse == pytest.approx(expected, rel=1e-6)


def test_best_epoch_and_compiled_checkpoint_preserve_plain_weights(tmp_path, monkeypatch):
    X, y = arrays()
    compilation = []
    calls = []

    def compile_function(function, **kwargs):
        compilation.append(kwargs)
        def compiled(*args):
            calls.append(True)
            return function(*args)
        return compiled

    monkeypatch.setattr(torch, 'compile', compile_function)
    operator = MFGOperator(13, [8], 3, device='cpu')
    operator.configure_training(compile_mode='reduce-overhead', loss_reference_batch_size=256)
    operator.set_data(X, y, X[:7], y[:7], batch_size=8, resident_data=True, device_shuffle=True)
    scores = iter([3., 1., 2.])
    states = []

    def validation(verbose=True):
        operator.validation_rmse = next(scores)
        return operator.validation_rmse**2

    monkeypatch.setattr(operator, 'evaluate_test', validation)
    operator.train(3, progress=False, select_best=True, epoch_callback=lambda epoch, current: states.append(
        {key: value.clone() for key, value in current.model.state_dict().items()}))
    assert compilation == [{'mode': 'reduce-overhead', 'dynamic': False}] and calls
    last = tmp_path / 'last.pt'
    operator.save_model(last, include_training_state=True)
    restored = MFGOperator.from_checkpoint(last, device='cpu')
    assert restored.training_state['best_validation']['epoch'] == 2
    operator.select_best_model()
    assert operator.training_state is None
    best = tmp_path / 'best.pt'
    operator.save_model(best)
    loaded = MFGOperator.from_checkpoint(best, device='cpu')
    assert loaded.metadata['checkpoint_selection']['epoch'] == 2
    for key, value in loaded.model.state_dict().items():
        assert '_orig_mod' not in key and torch.equal(value, states[1][key])


def test_fast_resume_preserves_selection_optimizer_and_device_shuffle(tmp_path):
    X, y = arrays()

    def make_operator():
        torch.manual_seed(44)
        operator = MFGOperator(13, [8], 3, device='cpu')
        operator.configure_training(loss_reference_batch_size=256)
        operator.set_data(X, y, X[:7], y[:7], batch_size=8, resident_data=True, device_shuffle=True)
        return operator

    complete = make_operator()
    complete.train(4, progress=False, select_best=True)
    interrupted = make_operator()
    last = tmp_path / 'last.pt'

    def stop(epoch, operator):
        if epoch == 2:
            operator.save_model(last, include_training_state=True)
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        interrupted.train(4, progress=False, select_best=True, epoch_callback=stop)
    restored = MFGOperator.from_checkpoint(last, device='cpu')
    restored.configure_training(loss_reference_batch_size=256)
    restored.set_data(X, y, X[:7], y[:7], batch_size=8, resident_data=True, device_shuffle=True)
    restored.train(4, progress=False, select_best=True, resume=True)
    assert complete.history == restored.history
    complete.select_best_model()
    restored.select_best_model()
    assert complete.metadata['checkpoint_selection'] == restored.metadata['checkpoint_selection']
    for key, value in complete.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[key])


def test_runtime_forecast_and_cumulative_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    now = [0.]
    monkeypatch.setattr(runtime.time, 'perf_counter', lambda: now[0])
    with runtime.RunBudget('fast', minutes=60, reserve_minutes=10) as budget:
        now[0] = 30.
        assert budget.forecast([20., .5, .5, .5, .5], 3000) is None
        assert budget.forecast([20., .5, .5, .5, .5, .5], 3000) == pytest.approx(2355.)
    with pytest.raises(runtime.RuntimeLimitExceeded, match='Stopping early'):
        with runtime.RunBudget('fast', minutes=60, reserve_minutes=10) as budget:
            assert budget.previous == 30.
            budget.forecast([20., 15., 15., 15., 15., 15.], 1500)
    record = json.loads((tmp_path / 'results/fast/runtime.json').read_text())
    assert record['status'] == 'budget_exceeded'
    with pytest.raises(runtime.RuntimeLimitExceeded, match='limit reached'):
        with runtime.RunBudget('deadline', minutes=1, reserve_minutes=0) as budget:
            now[0] += 61.
            budget.check('test')
    record = json.loads((tmp_path / 'results/deadline/runtime.json').read_text())
    assert record['status'] == 'budget_exceeded' and record['elapsed_seconds'] == 61.


def test_forecast_rejection_keeps_latest_complete_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    monkeypatch.setattr(gpu_run, 'memory_capacity_mib', lambda: 8192.)
    monkeypatch.setattr(memory_guard, 'memory_snapshot', lambda: {
        'peak_process_rss_mib': 200., 'system_memory_free_percent': 70.})

    def reject(budget, epoch_times, remaining_epochs, future_seed_warmups=0.):
        if len(epoch_times) == 6:
            raise runtime.RuntimeLimitExceeded('simulated slow GPU')
        return None

    monkeypatch.setattr(runtime.RunBudget, 'forecast', reject)
    with pytest.raises(runtime.RuntimeLimitExceeded, match='simulated slow GPU'):
        gpu_run.main(['--d', '3', '--device', 'cpu', '--workers', '1', '--name', 'slow',
                      '--samples', '4', '--validation-samples', '4', '--test-samples', '4',
                      '--Nt', '40', '--epochs', '10', '--width', '8', '--seeds', '731', '--threads', '1'])
    checkpoint = tmp_path / 'models/slow_d3/n4_w8_seed731_center_costs_last.pt'
    operator = MFGOperator.from_checkpoint(checkpoint, device='cpu')
    assert operator.training_state['epoch'] == 6
    assert operator.training_state['best_validation'] is not None
    assert not (tmp_path / 'results/slow_d3/training_results.json').exists()
    record = json.loads((tmp_path / 'results/slow_d3/runtime.json').read_text())
    assert record['status'] == 'budget_exceeded'


def test_new_training_configuration_reuses_data_and_plots(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    monkeypatch.setattr(gpu_run, 'memory_capacity_mib', lambda: 8192.)
    monkeypatch.setattr(memory_guard, 'memory_snapshot', lambda: {
        'peak_process_rss_mib': 200., 'system_memory_free_percent': 70.})
    options = ['--d', '10', '--device', 'cpu', '--workers', '1', '--samples', '6',
               '--validation-samples', '4', '--test-samples', '4', '--Nt', '80',
               '--times-per-sample', '4', '--chunk-size', '3', '--epochs', '2', '--width', '8',
               '--seeds', '731', '--threads', '1']
    gpu_run.main(options + ['--name', 'source', '--stage', 'generate'])
    files = list((tmp_path / 'data/source_d10').rglob('*.npz'))
    before = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files]

    def unexpected_generation(*args, **kwargs):
        raise AssertionError('Existing data must not be regenerated')

    monkeypatch.setattr(gpu_run, 'prepare_split', unexpected_generation)
    gpu_run.main(options + ['--name', 'fast', '--data-name', 'source', '--batch-size', '8'])
    assert before == [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files]
    assert not (tmp_path / 'data/fast_d10').exists()
    results = tmp_path / 'results/fast_d10'
    assert (results / 'training_validation_loss.pdf').exists()
    panels = json.loads((results / 'quad_mfg_relu_time_d=10_random4_seed20261110_parameters.json').read_text())
    assert panels['dataset'] == 'data/source_d10/test.npz'
    rows = json.loads((results / 'results.json').read_text())
    assert len(rows) == 1 and rows[0]['selected_epoch'] in (1, 2)
    assert (results / 'runtime.json').exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware is not available')
def test_compiled_fused_cuda_fit_and_full_precision_inference(tmp_path):
    X, y = arrays()
    operator = MFGOperator(13, [32, 32], 3, device='cuda')
    operator.configure_training(compile_mode='reduce-overhead', fused_optimizer=True,
                                 precision='high', loss_reference_batch_size=256)
    operator.set_data(X, y, X[:7], y[:7], batch_size=8, resident_data=True, device_shuffle=True)
    assert operator.train_loader.generator.device.type == 'cuda'
    operator.train(2, progress=False, select_best=True)
    assert operator.optimizer.defaults['fused']
    path = tmp_path / 'last.pt'
    operator.save_model(path, include_training_state=True)
    assert MFGOperator.from_checkpoint(path, device='cuda').training_state['best_validation'] is not None
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        fast_global = operator.predict(X)
        assert torch.get_float32_matmul_precision() == 'high'
        torch.set_float32_matmul_precision('highest')
        np.testing.assert_array_equal(fast_global, operator.predict(X))
    finally:
        torch.set_float32_matmul_precision(previous)
