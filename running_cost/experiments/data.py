"""Dataset preparation and atomic JSON output shared by the RunPod runner."""
import json

import numpy as np

from running_cost.generation.generate_quad_data import generate_samples
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs
from running_cost.utils.grids import integration_model_args


def write_json(path, data):
    path = artifact_path(path, write=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def dataset_name(name):
    """Training configurations can share an existing, immutable dataset pool."""
    protocol = artifact_path(f'results/{name}/protocol.json')
    return json.loads(protocol.read_text()).get('data_name', name) if protocol.exists() else name


def prepare_chunked_training_rows(name, samples, d, Nt, chunk_size=128,
                                  times_per_sample=16, seed=4100, memory_guard=None,
                                  dtype=np.float64):
    """Sample times from one chunk at a time, preserving the full-pool RNG order."""
    from running_cost.train_quad_operator_time import sample_times
    inputs, metadata = load_dataset_inputs(f'data/{name}/train_pool.npz')
    expected = generate_samples(samples, d, 0., 10., 0., 10., 2., 10., seed=3100)
    if (not np.array_equal(inputs, expected)
            or integration_model_args(metadata) != {'d': d, 'Nt': Nt, 'T': 1., 'a_l': 1., 'a_u': 3.}
            or metadata['model']['Nt'] != Nt
            or metadata['solver'] != {'tol': 1e-8, 'max_iter': 1000, 'relaxation': .5}):
        raise ValueError('Training pool does not match the requested protocol')
    del expected
    count = Nt + 1 if times_per_sample == 0 else min(times_per_sample, Nt + 1)
    X = np.empty((samples * count, 4*d + 1), dtype=dtype)
    y = np.empty((samples * count, d), dtype=dtype)
    rng = np.random.default_rng(seed)
    for start in range(0, samples, chunk_size):
        if memory_guard is not None:
            memory_guard.check(f'sample training times {start}/{samples}')
        stop = min(start + chunk_size, samples)
        data = load_dataset(f'data/{name}/chunks/train_pool_{start:05d}_{stop:05d}.npz')
        if data[3] != metadata or not np.array_equal(data[0], inputs[start:stop]):
            raise ValueError('Training chunk does not match the pool')
        X[start*count:stop*count], y[start*count:stop*count] = sample_times(
            data[0], data[1], T=metadata['model']['T'], times_per_sample=times_per_sample, seed=rng)
        del data
    return (inputs, None, None, metadata), (X, y)

