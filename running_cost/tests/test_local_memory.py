import json
from types import SimpleNamespace

import numpy as np
import pytest

from running_cost.experiments.data import prepare_chunked_training_rows
from running_cost.generation.generate_chunked_quad_data import assemble, chunk_path
from running_cost.generation.generate_quad_data import generate_dataset
from running_cost.train_quad_operator_time import sample_times
from running_cost.utils import data as data_module
from running_cost.utils import memory_guard as guard_module
from running_cost.utils.data import load_dataset, load_dataset_inputs, save_dataset


@pytest.mark.parametrize('d', [3, 20])
def test_streamed_archive_and_training_rows_are_identical(tmp_path, monkeypatch, d):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    data = generate_dataset(samples=7, d=d, Nt=80, seed=3100, tol=1e-8,
                            theta_bounds=(0., 10.), c_bounds=(0., 10.),
                            b_bounds=(2., 10.), progress=False)
    args = SimpleNamespace(name='streamed', samples=7, d=d, Nt=80, chunk_size=3)
    for start in range(0, args.samples, args.chunk_size):
        stop = min(start + args.chunk_size, args.samples)
        chunk = tuple(array[start:stop] for array in data[:3]) + (data[3],)
        save_dataset(chunk_path(args, start, stop), *chunk)
    assemble(args, data[0], data[3])
    restored = load_dataset('data/streamed/train_pool.npz')
    for original, stored in zip(data[:3], restored[:3]):
        np.testing.assert_array_equal(original, stored)
    assert restored[3] == data[3]
    inputs, metadata = load_dataset_inputs('data/streamed/train_pool.npz')
    np.testing.assert_array_equal(inputs, data[0])
    assert metadata == data[3]
    for count in (1, 4, 16, 0):
        pool, sampled = prepare_chunked_training_rows('streamed', 7, d, 80,
                                                      chunk_size=3, times_per_sample=count)
        original = sample_times(data[0], data[1], T=1., times_per_sample=count, seed=4100)
        for full, streamed in zip(original, sampled):
            np.testing.assert_array_equal(full, streamed)
        assert pool[1:3] == (None, None)
        _, compact = prepare_chunked_training_rows('streamed', 7, d, 80,
                                                   chunk_size=3, times_per_sample=count,
                                                   dtype=np.float32)
        for full, streamed in zip(original, compact):
            np.testing.assert_array_equal(full.astype(np.float32), streamed)
    # A substituted chunk must fail before any training uses it.
    bad = tuple(array[:3].copy() for array in data[:3]) + (data[3],)
    bad[0][0, d] += 1
    save_dataset(chunk_path(args, 0, 3), *bad)
    with pytest.raises(ValueError, match='chunk does not match'):
        prepare_chunked_training_rows('streamed', 7, d, 80, chunk_size=3)


def test_memory_guard_pauses_resumes_and_aborts(tmp_path, monkeypatch):
    snapshots = iter([{'peak_process_rss_mib': 100., 'system_memory_free_percent': free}
                      for free in (19., 22., 26.)])
    monkeypatch.setattr(guard_module, 'memory_snapshot', lambda: next(snapshots))
    waits = []
    monkeypatch.setattr(guard_module.time, 'sleep', lambda seconds: waits.append(seconds))
    log = tmp_path / 'memory.jsonl'
    guard = guard_module.MemoryGuard(log, interval=0)
    guard.check('test')
    assert waits == [5, 5]
    assert [json.loads(line)['event'] for line in log.read_text().splitlines()] == ['pause', 'pause', 'ok']
    monkeypatch.setattr(guard_module, 'memory_snapshot', lambda: {
        'peak_process_rss_mib': 1600., 'system_memory_free_percent': 50.})
    with pytest.raises(MemoryError, match='memory limit reached'):
        guard.check('too large')
    assert json.loads(log.read_text().splitlines()[-1])['event'] == 'abort'


def test_input_only_loader_never_requests_trajectories(tmp_path, monkeypatch):
    data = generate_dataset(samples=1, d=3, Nt=10, seed=1, progress=False)
    class Archive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __getitem__(self, key):
            assert key in ('init_data', 'metadata')
            return data[0] if key == 'init_data' else np.array(json.dumps(data[3]))

    monkeypatch.setattr(data_module.np, 'load', lambda *args, **kwargs: Archive())
    inputs, metadata = load_dataset_inputs(tmp_path / 'unused.npz')
    np.testing.assert_array_equal(inputs, data[0])
    assert metadata == data[3]
