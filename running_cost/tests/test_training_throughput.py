import numpy as np
import pytest
import torch

from running_cost.experiments import gpu_run
from running_cost.utils.mfg_operator import MFGOperator, TensorBatchLoader


@pytest.mark.parametrize('shuffle', [False, True])
def test_resident_batches_preserve_order_tail_and_rng(shuffle):
    dataset = torch.utils.data.TensorDataset(torch.arange(69).reshape(23, 3), torch.arange(23))

    def batches(loader_type):
        torch.manual_seed(71)
        generator = torch.Generator().manual_seed(42) if shuffle else None
        loader = loader_type(dataset, batch_size=5, shuffle=shuffle, generator=generator)
        epochs = [list(loader) for _ in range(3)]
        return epochs, torch.get_rng_state(), generator.get_state() if shuffle else None

    original, original_rng, original_shuffle = batches(torch.utils.data.DataLoader)
    resident, resident_rng, resident_shuffle = batches(TensorBatchLoader)
    for expected, actual in zip(original, resident):
        assert len(expected) == len(actual) == 5
        assert len(actual[-1][0]) == 3
        for expected_batch, actual_batch in zip(expected, actual):
            assert all(torch.equal(a, b) for a, b in zip(expected_batch, actual_batch))
    assert torch.equal(original_rng, resident_rng)
    if shuffle:
        assert torch.equal(original_shuffle, resident_shuffle)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA hardware is not available'))])
@pytest.mark.parametrize('resnet', [False, True])
def test_resident_training_and_switching_backend_on_resume(tmp_path, device, resnet):
    torch.set_num_threads(1)
    rng = np.random.default_rng(10)
    X = rng.normal(size=(24, 13)).astype('float32')
    y = rng.normal(size=(24, 3)).astype('float32')

    def make_operator(resident):
        torch.manual_seed(31)
        architecture = {'width': 8, 'depth': 2, 'dropout': .2} if resnet else [8, 8]
        operator = MFGOperator(13, architecture, 3, resnet=resnet, device=device,
                               preprocessing='center_costs')
        operator.set_data(X, y, X[:6], y[:6], batch_size=5, random_state=51,
                          resident_data=resident)
        assert operator.train_loader.dataset.tensors[0].device.type == (device if resident else 'cpu')
        return operator

    original = make_operator(False)
    original.train(epochs=4, progress=False)
    resident = make_operator(True)
    updates = []
    resident.train(epochs=4, progress=False, batch_callback=lambda info, current: updates.append(info),
                   log_every_seconds=1e6)
    assert resident.history == original.history
    for key, value in original.model.state_dict().items():
        assert torch.equal(value, resident.model.state_dict()[key])
    assert [(info['epoch'], info['batch']) for info in updates] == [
        (epoch, batch) for epoch in range(1, 5) for batch in (1, 5)]
    assert updates[-1]['rows'] == 24
    assert updates[-1]['train_loss'] == resident.history['train_loss'][-1]

    # Existing checkpoints from the host DataLoader must remain resumable with
    # GPU-resident data, including the model/dropout and sampler RNG states.
    interrupted = make_operator(False)
    checkpoint = tmp_path / 'last.pt'

    def stop(epoch, operator):
        if epoch == 2:
            gpu_run.save_checkpoint(operator, checkpoint, training=True)
            raise InterruptedError('simulated interruption')

    with pytest.raises(InterruptedError):
        interrupted.train(epochs=4, progress=False, epoch_callback=stop)
    restored = MFGOperator.from_checkpoint(checkpoint, device=device)
    restored.set_data(X, y, X[:6], y[:6], batch_size=5, random_state=999, resident_data=True)
    restored.train(epochs=4, progress=False, resume=True)
    assert restored.history == original.history
    for key, value in original.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[key])


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA hardware is not available'))])
def test_nonfinite_training_never_reaches_epoch_checkpoint(device):
    operator = MFGOperator(2, [4], 1, device=device, preprocessing='none')
    X = np.ones((208, 2), dtype='float32')
    y = np.ones((208, 1), dtype='float32')
    operator.set_data(X, y, X[:2], y[:2], batch_size=2, resident_data=True)
    original = operator.criterion
    calls = 0

    def bad_loss(prediction, target):
        nonlocal calls
        calls += 1
        # Fail after the first GPU check, so the periodic check is exercised.
        return original(prediction, target) * (float('nan') if calls == 3 else 1.)

    operator.criterion = bad_loss
    checkpoints = []
    with pytest.raises(RuntimeError, match='Non-finite training loss'):
        operator.train(epochs=1, progress=False, epoch_callback=lambda *args: checkpoints.append(args))
    assert calls <= 100 and not checkpoints and not operator.history['train_loss']


def test_resident_data_selection_respects_gpu_limit(monkeypatch):
    args = gpu_run.argument_parser().parse_args([])
    args.max_gpu_memory_mib = 1000
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (800 * 1024**2, 2000 * 1024**2))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 100 * 1024**2)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 200 * 1024**2)
    small = tuple(np.zeros((100, dim), dtype='float32') for dim in (41, 10, 41, 10))
    assert gpu_run.training_data_device(args, small) == 'cuda'
    args.max_gpu_memory_mib = 100  # No allocator headroom remains.
    assert gpu_run.training_data_device(args, small) == 'cpu'
    args.training_data_device = 'cuda'
    with pytest.raises(MemoryError, match='resident-data memory allowance'):
        gpu_run.training_data_device(args, small)
    args.device = 'cpu'
    with pytest.raises(ValueError, match='CUDA training data'):
        gpu_run.training_data_device(args, small)
    args.training_data_device = 'auto'
    assert gpu_run.training_data_device(args, small) == 'cpu'


def test_progress_interval_validation():
    for interval in ('0', '-1', 'nan'):
        with pytest.raises(SystemExit):
            gpu_run.main(['--log-every-seconds', interval])
