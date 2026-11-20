import json

import numpy as np
import pytest
import torch

from running_cost.experiments import gpu_run
from running_cost.generation.generate_gpu_quad_data import generate_flows_batched
from running_cost.generation.generate_quad_data import generate_dataset, generate_flows, generate_samples
from running_cost.utils import data as data_module
from running_cost.utils.data import load_dataset
from running_cost.utils.memory_guard import MemoryGuard
from running_cost.utils.quadratic_model import QuadModel


def reference_cases(d):
    inputs = generate_samples(5, d, 0., 10., 0., 10., .2, 10., seed=701+d)
    # Different difficulty/convergence counts, including a symmetric exact case.
    inputs[0, :d] = .4
    inputs[0, d:2*d] = .7
    inputs[0, 3*d:] = 1/d
    inputs[1, 3*d:] = 0.
    inputs[1, 3*d] = 1.
    return inputs


@pytest.mark.parametrize('d', [3, 4, 5, 10, 20])
def test_batched_solver_matches_numpy_and_individual_stopping(d):
    torch.set_num_threads(1)
    inputs = reference_cases(d)
    model = QuadModel('reference', d=d, Nt=80, T=.6)
    values, populations, info = generate_flows_batched(
        inputs, model, device='cpu', batch_size=3, tol=1e-8, output_Nt=20,
        return_diagnostics=True)
    assert values.dtype == populations.dtype == np.float64
    assert values.shape == populations.shape == (5, d, 21)
    expected_counts = []
    for index, sample in enumerate(inputs):
        theta, c, b, mu_0 = np.split(sample, 4)
        mu, u = model.picard_iteration(mu_0, np.zeros(d), theta, c=c, b=b, tol=1e-8)
        expected_counts.append(model.last_iterations)
        np.testing.assert_allclose(values[index], u[::4].T, rtol=0, atol=2e-10)
        np.testing.assert_allclose(populations[index], mu[::4].T, rtol=0, atol=2e-12)
    assert info['iterations'] == expected_counts
    assert len(set(expected_counts)) > 1
    assert max(info['residuals']) <= 1e-8
    np.testing.assert_allclose(populations.sum(axis=1), 1., rtol=0, atol=1e-12)
    np.testing.assert_allclose(values[:, :, -1], inputs[:, :d] + populations[:, :, -1], rtol=0, atol=1e-12)
    assert populations.min() >= 0
    alone = generate_flows_batched(inputs, model, device='cpu', batch_size=1,
                                   tol=1e-8, output_Nt=20)
    np.testing.assert_allclose(values, alone[0], rtol=0, atol=2e-10)
    np.testing.assert_allclose(populations, alone[1], rtol=0, atol=2e-12)


def test_batched_solver_rejects_invalid_inputs_and_nonconvergence(monkeypatch):
    model = QuadModel('reference', d=3, Nt=20)
    inputs = reference_cases(3)
    for kwargs, message in (({'batch_size': 0}, 'batch_size'), ({'output_Nt': 3}, 'divide'),
                            ({'tol': 0}, 'tol'), ({'relaxation': 0}, 'relaxation')):
        with pytest.raises(ValueError, match=message):
            generate_flows_batched(inputs, model, device='cpu', **kwargs)
    with pytest.raises(RuntimeError, match='failed after 1 iterations'):
        generate_flows_batched(inputs, model, device='cpu', max_iter=1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA is unavailable'):
        generate_flows_batched(inputs, model, device='cuda')


def test_gpu_chunk_path_reuses_cpu_chunks_and_preserves_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, 'ROOT', tmp_path)
    monkeypatch.setattr(MemoryGuard, 'check', lambda *args, **kwargs: None)
    args = gpu_run.argument_parser().parse_args(['--d', '10', '--Nt', '80', '--samples', '7', '--chunk-size', '2'])
    protocol = gpu_run.experiment_protocol(args, 10)
    args.generation_device = 'cuda'
    args.generation_batch_size = 5
    assert gpu_run.experiment_protocol(args, 10) == protocol
    inputs = generate_samples(7, 10, 0., 10., 0., 10., 2., 10., seed=3100)
    metadata = generate_dataset(samples=1, d=10, Nt=80, seed=3100, tol=1e-8,
                                 theta_bounds=(0.,10.), c_bounds=(0.,10.), b_bounds=(2.,10.), progress=False)[3]
    name = 'resume_d10'
    cached = []
    for first in (0, 4):
        path = tmp_path / f'data/{name}/chunks/train_pool_{first:05d}_{first+2:05d}.npz'
        gpu_run.generate_chunk(path, inputs[first:first+2], metadata)
        cached.append((path, path.read_bytes()))
    original = gpu_run.generate_chunk_batch
    batch_lengths = []
    def on_cpu(jobs, *args, **kwargs):
        batch_lengths.append(sum(len(job[1]) for job in jobs))
        return original(jobs, *args, **kwargs, device='cpu')
    monkeypatch.setattr(gpu_run, 'generate_chunk_batch', on_cpu)
    guard = MemoryGuard(tmp_path / 'memory.jsonl')
    gpu_run.prepare_split(name, protocol, 'train_pool', 7, 1, guard,
                          generation_device='cuda', generation_batch_size=5)
    actual = load_dataset(f'data/{name}/train_pool.npz')
    truth = generate_flows(inputs, QuadModel('reference', 10, Nt=80), tol=1e-8, progress=False)
    np.testing.assert_array_equal(actual[0], inputs)
    np.testing.assert_allclose(actual[1], truth[0], rtol=0, atol=2e-10)
    np.testing.assert_allclose(actual[2], truth[1], rtol=0, atol=2e-12)
    assert batch_lengths == [3]
    assert all(path.read_bytes() == contents for path, contents in cached)
    provenance = json.loads((tmp_path / f'data/{name}/chunks/train_pool_00002_00004.generation.json').read_text())
    assert provenance['dtype'] == 'float64'
    assert provenance['batch_cpu_comparison']['value_max_error'] < 2e-10
    gpu_run.prepare_split(name, protocol, 'train_pool', 7, 1, guard,
                          generation_device='cuda', generation_batch_size=5)
    assert batch_lengths == [3]  # Complete archives/chunks are reused.


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware is not available')
@pytest.mark.parametrize('d', [3, 4, 5, 10, 20])
def test_cuda_batched_solver_matches_numpy(d):
    inputs = reference_cases(d)
    model = QuadModel('reference', d=d, Nt=80)
    actual = generate_flows_batched(inputs, model, device='cuda', batch_size=3, tol=1e-8)
    expected = generate_flows(inputs, model, tol=1e-8, progress=False)
    np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=2e-9)
    np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=2e-11)
