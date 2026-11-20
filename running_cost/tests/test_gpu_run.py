import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from running_cost.experiments import gpu_run
from running_cost.utils import data as data_module
from running_cost.utils import memory_guard
from running_cost.utils.mfg_operator import MFGOperator


@pytest.mark.parametrize('resnet', [False, True])
def test_epoch_resume_reproduces_uninterrupted_training(tmp_path, resnet):
    torch.set_num_threads(1)
    rng = np.random.default_rng(10)
    X, y = rng.normal(size=(24, 13)).astype('float32'), rng.normal(size=(24, 3)).astype('float32')

    def make_operator():
        torch.manual_seed(31)
        architecture = {'width': 8, 'depth': 2, 'dropout': .2} if resnet else [8, 8]
        operator = MFGOperator(13, architecture, 3, resnet=resnet, device='cpu', preprocessing='center_costs')
        operator.set_data(X, y, X[:6], y[:6], batch_size=5, random_state=51)
        return operator

    complete = make_operator()
    complete.train(epochs=4, progress=False)
    interrupted = make_operator()
    checkpoint = tmp_path / 'last.pt'

    def stop_at_epoch_two(epoch, operator):
        if epoch == 2:
            gpu_run.save_checkpoint(operator, checkpoint, training=True)
            raise InterruptedError('simulated interruption')

    with pytest.raises(InterruptedError):
        interrupted.train(epochs=4, progress=False, epoch_callback=stop_at_epoch_two)
    restored = MFGOperator.from_checkpoint(checkpoint, device='cpu')
    restored.set_data(X, y, X[:6], y[:6], batch_size=5, random_state=999)
    restored.train(epochs=4, progress=False, resume=True)
    assert restored.history == complete.history
    for key, value in complete.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[key])
    np.testing.assert_array_equal(restored.predict(X), complete.predict(X))
    with pytest.raises(ValueError, match='Resume state'):
        restored.train(epochs=5, progress=False, resume=True)


def test_container_memory_limits(tmp_path):
    (tmp_path / 'memory.max').write_text('1000')
    (tmp_path / 'memory.current').write_text('950')
    assert memory_guard.linux_memory_headroom(10000, 9000, tmp_path) == 5.
    assert memory_guard.linux_memory_headroom(10000, 20, tmp_path) == 2.
    (tmp_path / 'memory.max').write_text('max')
    assert memory_guard.linux_memory_headroom(10000, 9000, tmp_path) == 90.
    (tmp_path / 'memory').mkdir()
    (tmp_path / 'memory/memory.limit_in_bytes').write_text('2000')
    (tmp_path / 'memory/memory.usage_in_bytes').write_text('1600')
    assert memory_guard.linux_memory_headroom(10000, 9000, tmp_path) == 20.


@pytest.mark.parametrize('v1', [False, True])
def test_container_cache_does_not_cause_false_memory_pressure(tmp_path, v1):
    if v1:
        root = tmp_path / 'memory'
        root.mkdir()
        limit, current, prefix = 'memory.limit_in_bytes', 'memory.usage_in_bytes', 'total_'
        dirty, writeback = 'dirty', 'writeback'
    else:
        root = tmp_path
        limit, current, prefix = 'memory.max', 'memory.current', ''
        dirty, writeback = 'file_dirty', 'file_writeback'
    (root / limit).write_text('1000')
    (root / current).write_text('950')
    (root / 'memory.stat').write_text(f'{prefix}inactive_file 400\n{prefix}{dirty} 100\n{prefix}{writeback} 50\n')
    assert memory_guard.linux_memory_limits(10000, 9000, tmp_path) == (1000, 300)
    # Host pressure still limits headroom, even with reclaimable container cache.
    assert memory_guard.linux_memory_headroom(10000, 20, tmp_path) == 2.
    (root / 'memory.stat').write_text(f'{prefix}inactive_file 400\n{prefix}{dirty} 500\n')
    assert memory_guard.linux_memory_headroom(10000, 9000, tmp_path) == 5.


def test_cpu_allocation_includes_affinity_and_container_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_run.os, 'cpu_count', lambda: 128)
    monkeypatch.setattr(gpu_run.os, 'sched_getaffinity', lambda pid: set(range(12)), raising=False)
    assert gpu_run.cpu_capacity(tmp_path) == 12
    (tmp_path / 'cpu.max').write_text('350000 100000')
    assert gpu_run.cpu_capacity(tmp_path) == 3
    (tmp_path / 'cpu.max').write_text('50000 100000')
    assert gpu_run.cpu_capacity(tmp_path) == 1
    (tmp_path / 'cpu.max').write_text('max 100000')
    (tmp_path / 'cpu,cpuacct').mkdir()
    (tmp_path / 'cpu,cpuacct/cpu.cfs_quota_us').write_text('200000')
    (tmp_path / 'cpu,cpuacct/cpu.cfs_period_us').write_text('100000')
    assert gpu_run.cpu_capacity(tmp_path) == 2


def test_linux_ram_capacity_uses_container_allocation(tmp_path, monkeypatch):
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text(f'MemTotal: {256 * 1024**2} kB\nMemAvailable: {200 * 1024**2} kB\n')
    (tmp_path / 'memory.max').write_text(str(64 * 1024**3))
    (tmp_path / 'memory.current').write_text(str(20 * 1024**3))
    monkeypatch.setattr(memory_guard.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(memory_guard, 'open', lambda path: meminfo.open(), raising=False)
    original_limits = memory_guard.linux_memory_limits
    monkeypatch.setattr(memory_guard, 'linux_memory_limits', lambda total, available: original_limits(total, available, tmp_path))
    assert memory_guard.memory_capacity_mib() == 64 * 1024


@pytest.mark.parametrize('ram_mib,cpus,workers', [(65536, 24, 8), (8192, 2, 2), (4096, 24, 2)])
def test_automatic_resource_limits_fit_the_pod(monkeypatch, ram_mib, cpus, workers):
    monkeypatch.setattr(gpu_run, 'memory_capacity_mib', lambda: ram_mib)
    monkeypatch.setattr(gpu_run, 'cpu_capacity', lambda: cpus)
    args = gpu_run.argument_parser().parse_args([])
    original_protocol = gpu_run.experiment_protocol(args, 20)
    gpu_run.configure_resources(args)
    assert args.max_rss_mib == pytest.approx(.7 * ram_mib)
    assert args.workers == workers
    assert gpu_run.experiment_protocol(args, 20) == original_protocol
    explicit = gpu_run.argument_parser().parse_args(['--workers', '1', '--max-rss-mib', '1536'])
    gpu_run.configure_resources(explicit)
    assert explicit.workers == 1 and explicit.max_rss_mib == 1536


def test_explicit_ram_limit_does_not_require_hardware_access(monkeypatch):
    def unavailable():
        raise PermissionError('RAM capacity query is restricted')
    monkeypatch.setattr(gpu_run, 'memory_capacity_mib', unavailable)
    monkeypatch.setattr(gpu_run, 'cpu_capacity', lambda: 8)
    args = gpu_run.argument_parser().parse_args(['--max-rss-mib', '1536'])
    resources = gpu_run.configure_resources(args)
    assert args.max_rss_mib == 1536 and args.workers == 1
    assert resources['host_memory_capacity_mib'] is None
    with pytest.raises(RuntimeError, match='supply --max-rss-mib'):
        gpu_run.configure_resources(gpu_run.argument_parser().parse_args([]))


@pytest.mark.parametrize('cap,fraction', [(None, .8), (16384, .2), (100000, .8)])
def test_gpu_allocation_cap_keeps_headroom(monkeypatch, cap, fraction):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: SimpleNamespace(total_memory=80 * 1024**3))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda device: 'Test GPU')
    fractions = []
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda value, device: fractions.append(value))
    args = gpu_run.argument_parser().parse_args([])
    args.max_gpu_memory_mib = cap
    environment = gpu_run.initialize_device(args)
    assert fractions == [fraction]
    assert environment['gpu_allocator_limit_mib'] == pytest.approx(80 * 1024 * fraction)


def test_requested_gpu_defaults_and_fail_fast(monkeypatch):
    args = gpu_run.argument_parser().parse_args([])
    expected = {3: (32000, 128), 4: (32000, 128), 5: (32000, 128),
                10: (64000, 512), 20: (100000, 512)}
    for d, (samples, width) in expected.items():
        protocol = gpu_run.experiment_protocol(args, d)
        assert (protocol['training_samples'], protocol['width']) == (samples, width)
        assert protocol['training_seeds'] == [731, 732, 733, 734, 735]
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA is unavailable'):
        gpu_run.initialize_device(args)


@pytest.mark.parametrize('d', [3, 4, 5, 10, 20])
def test_small_complete_gpu_runner_on_cpu(tmp_path, monkeypatch, capsys, d):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    monkeypatch.setattr(gpu_run, 'memory_capacity_mib', lambda: 8192.)
    monkeypatch.setattr(memory_guard, 'memory_snapshot', lambda: {
        'peak_process_rss_mib': 200., 'system_memory_free_percent': 70.})
    plots = []
    monkeypatch.setattr(gpu_run, 'plot_results', lambda name, protocol: plots.append(name))
    saves = []
    original_save = gpu_run.save_checkpoint

    def record_save(operator, path, training=False):
        if training:
            saves.append(len(operator.history['train_loss']))
        original_save(operator, path, training=training)

    monkeypatch.setattr(gpu_run, 'save_checkpoint', record_save)
    arguments = ['--d', str(d), '--name', 'tiny', '--device', 'cpu', '--workers', '1',
                 '--samples', '6', '--validation-samples', '4', '--test-samples', '4',
                 '--Nt', '80', '--times-per-sample', '4', '--chunk-size', '3',
                 '--epochs', '3', '--checkpoint-every', '25', '--seeds', '731', '732', '--threads', '1']
    gpu_run.main(arguments)
    output = capsys.readouterr().out
    assert 'epoch 1/3: batch 1/1' in output
    assert 'epoch 2/3 complete:' in output
    assert saves == [1, 3, 1, 3]  # First/final checkpoints; epoch 2 still reports.
    name = f'tiny_d{d}'
    result_dir = tmp_path / 'results' / name
    assert json.loads((result_dir / 'progress.json').read_text())['status'] == 'seed_complete'
    rows = json.loads((result_dir / 'results.json').read_text())
    assert len(rows) == 2 and all(row['width'] == gpu_run.DEFAULT_WIDTHS[d] for row in rows)
    assert all(row['test']['mass_error'] < 1e-12 for row in rows)
    with np.load(tmp_path / 'data' / name / 'test.npz') as archive:
        truth = archive['flow_data']
    for row in rows:
        with np.load(result_dir / f'{row["name"]}_predictions.npz') as archive:
            predictions = archive['predictions']
        assert predictions.shape == (4, d, 81)
        expected = 100 * np.max(np.abs(predictions-truth) / np.abs(truth))
        assert row['test']['u_max_relative_percent'] == pytest.approx(expected)
    before = [(tmp_path / row['checkpoint']).read_bytes() for row in rows]
    # Recover the small gap between saving the last completed fit and selection.
    (result_dir / 'selection.json').unlink()
    gpu_run.main(arguments + ['--stage', 'train'])
    assert (result_dir / 'selection.json').exists()
    assert before == [(tmp_path / row['checkpoint']).read_bytes() for row in rows]
    assert plots == [name]
    with pytest.raises(ValueError, match='different protocol'):
        gpu_run.main(arguments + ['--epochs', '4'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware is not available')
def test_gpu_runner_cuda_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    monkeypatch.setattr(gpu_run, 'memory_capacity_mib', lambda: 65536.)
    monkeypatch.setattr(memory_guard, 'memory_snapshot', lambda: {
        'peak_process_rss_mib': 200., 'system_memory_free_percent': 70.})
    monkeypatch.setattr(gpu_run, 'plot_results', lambda *args: None)
    original_train = MFGOperator.train
    interrupted = False

    def stop_once(operator, epochs, progress=True, epoch_callback=None, resume=False, **kwargs):
        def callback(epoch, current):
            nonlocal interrupted
            epoch_callback(epoch, current)
            if not interrupted:
                interrupted = True
                raise InterruptedError('simulated GPU interruption')
        return original_train(operator, epochs, progress, callback, resume=resume, **kwargs)

    monkeypatch.setattr(MFGOperator, 'train', stop_once)
    arguments = ['--d', '20', '--name', 'cuda', '--device', 'cuda', '--workers', '1',
                 '--generation-device', 'cuda', '--generation-batch-size', '4',
                 '--samples', '6', '--validation-samples', '4', '--test-samples', '4',
                 '--Nt', '80', '--times-per-sample', '4', '--chunk-size', '3',
                 '--epochs', '2', '--checkpoint-every', '1', '--seeds', '731', '--threads', '1']
    with pytest.raises(InterruptedError):
        gpu_run.main(arguments)
    gpu_run.main(arguments)
    rows = json.loads((tmp_path / 'results/cuda_d20/results.json').read_text())
    operator = MFGOperator.from_checkpoint(tmp_path / rows[0]['checkpoint'], device='cuda')
    assert next(operator.model.parameters()).is_cuda
    assert len(operator.history['train_loss']) == 2
    assert rows[0]['test']['u_rmse'] >= 0
    control_arguments = arguments.copy()
    control_arguments[arguments.index('--name') + 1] = 'cuda_control'
    gpu_run.main(control_arguments)
    control = MFGOperator.from_checkpoint(
        tmp_path / 'models/cuda_control_d20/n6_w512_seed731_center_costs.pt', device='cuda')
    assert operator.history == control.history
    for key, value in operator.model.state_dict().items():
        assert torch.equal(value, control.model.state_dict()[key])
