"""Generate, train, evaluate, and plot the five variable-cost GPU experiments.

Run from the repository root: python -B -m running_cost.experiments.gpu_run --d 3
All artifacts stay inside running_cost. Repeating the same command resumes it.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gc
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import time
from types import SimpleNamespace

# Spawned CPU solver processes must not each start a large BLAS thread pool.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parents[1] / '.cache'))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(Path(__file__).resolve().parents[1] / '.cache/torchinductor'))
os.environ.setdefault('TRITON_CACHE_DIR', str(Path(__file__).resolve().parents[1] / '.cache/triton'))
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')

import numpy as np

from running_cost.experiments.data import prepare_chunked_training_rows, write_json
from running_cost.experiments.runtime import RunBudget, RuntimeLimitExceeded
from running_cost.generation.generate_chunked_quad_data import assemble, check_chunk, chunk_path
from running_cost.generation.generate_quad_data import generate_dataset, generate_flows, generate_samples
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs, save_dataset
from running_cost.utils.grids import choose_integration_Nt, integration_model_args
from running_cost.utils.memory_guard import MemoryGuard, memory_capacity_mib
from running_cost.utils.quadratic_model import QuadModel


DEFAULT_SAMPLES = {3: 32000, 4: 32000, 5: 32000, 10: 64000, 20: 80000}
DEFAULT_WIDTHS = {3: 128, 4: 128, 5: 128, 10: 512, 20: 512}
DEFAULT_BATCH_SIZES = {3: 2048, 4: 2048, 5: 2048, 10: 2048, 20: 8192}


def cpu_capacity(cgroup_root='/sys/fs/cgroup'):
    """Usable logical CPUs, including affinity and common container quotas."""
    count = os.cpu_count() or 1
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    root = Path(cgroup_root)
    try:
        quota, period = (root / 'cpu.max').read_text().split()
        if quota != 'max' and int(quota) > 0 and int(period) > 0:
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    for directory in ('cpu', 'cpu,cpuacct'):
        try:
            quota = int((root / directory / 'cpu.cfs_quota_us').read_text())
            period = int((root / directory / 'cpu.cfs_period_us').read_text())
            if quota > 0 and period > 0:
                count = min(count, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, count)


def configure_resources(args):
    capacity, cpus = None, cpu_capacity()
    if args.max_rss_mib is None:
        try:
            capacity = memory_capacity_mib()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise RuntimeError('Cannot detect RAM allocation; supply --max-rss-mib for this machine.') from error
        args.max_rss_mib = .7 * capacity
    if args.workers is None:
        # A one-GiB-per-worker planning allowance also keeps small CPU Pods usable.
        args.workers = min(8, cpus, max(1, int(args.max_rss_mib // 1024)))
    resources = {'host_memory_capacity_mib': capacity, 'cpu_capacity': cpus,
                 'workers': args.workers, 'max_rss_mib': args.max_rss_mib,
                 'min_free_percent': args.min_free_percent,
                 'resume_free_percent': args.resume_free_percent}
    print('Runtime resources: ' + json.dumps(resources), flush=True)
    return resources


def experiment_protocol(args, d):
    return {
        'version': 2, 'd': d, 'training_samples': args.samples or DEFAULT_SAMPLES[d],
        'data_name': f'{args.data_name or args.name}_d{d}',
        'validation_samples': args.validation_samples, 'test_samples': args.test_samples,
        'width': args.width or DEFAULT_WIDTHS[d], 'depth': args.depth,
        'epochs': args.epochs,
        'batch_size': args.batch_size if args.batch_size is not None else DEFAULT_BATCH_SIZES[d],
        'learning_rate': args.learning_rate, 'times_per_sample': args.times_per_sample,
        'integration_Nt': choose_integration_Nt(d, Nt=args.Nt), 'output_Nt': args.Nt,
        'T': 1., 'theta_bounds': [0., 10.], 'c_bounds': [0., 10.], 'b_bounds': [2., 10.],
        'solver': {'tol': 1e-8, 'max_iter': 1000, 'relaxation': .5},
        'data_seeds': {'train_pool': 3100, 'validation': 3101, 'test': 3102},
        'time_sampling_seeds': {'train': 4100, 'validation': 4101},
        'training_seeds': args.seeds, 'chunk_size': args.chunk_size,
        'preprocessing': 'center_costs', 'optimizer': 'AdamW', 'weight_decay': .01,
        'loss': 'SmoothL1(beta=1); sum * 256 / batch_rows for gradients; mean per scalar for reports',
        'loss_reference_batch_size': 256,
        'scheduler': 'CosineAnnealingLR(T_max=epochs, eta_min=0)',
        'device': args.device, 'precision': 'float32 weights; float64 reference solver; full float32 evaluation',
        'training_matmul_precision': args.matmul_precision if args.device == 'cuda' else 'highest',
        'compile_mode': args.compile_mode if args.device == 'cuda' else 'none',
        'fused_optimizer': args.fused_optimizer and args.device == 'cuda',
        'shuffle': 'CUDA permutation when rows are resident; otherwise CPU DataLoader',
        'deterministic_algorithms': True,
        'network_selection': 'Per-seed best physical RMSE on fixed sampled validation times; '
                             'lowest full-grid validation RMSE identifies one representative',
        'test_usage': 'Final evaluation only; no test-based model or epoch selection',
    }


def initialize_device(args):
    import torch
    needs_cuda = args.device == 'cuda' or (args.stage in ('all', 'generate') and args.generation_device == 'cuda')
    if needs_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Install CUDA-enabled PyTorch on the GPU Pod. '
                           'Use --stage generate --generation-device cpu for CPU generation, '
                           'or --device cpu --generation-device cpu for a small smoke test.')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    environment = {'python': platform.python_version(), 'numpy': np.__version__,
                   'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
                   'platform': platform.platform(), 'device': args.device,
                   'generation_device': args.generation_device,
                   'generation_batch_size': args.generation_batch_size,
                   'training_data_device': args.training_data_device,
                   'compile_mode': args.compile_mode if args.device == 'cuda' else 'none',
                   'training_matmul_precision': args.matmul_precision if args.device == 'cuda' else 'highest',
                   'fused_optimizer': args.fused_optimizer and args.device == 'cuda'}
    if needs_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = .8 if args.max_gpu_memory_mib is None else min(.8, args.max_gpu_memory_mib * 1024**2 / total)
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        args.max_gpu_memory_mib = fraction * total / 1024**2
        environment.update(gpu=torch.cuda.get_device_name(0), gpu_total_mib=total / 1024**2,
                           gpu_allocator_limit_mib=fraction * total / 1024**2)
    print(json.dumps(environment, indent=2), flush=True)
    return environment


def save_chunk(path, inputs, values, populations, metadata, provenance):
    target = artifact_path(path, write=True)
    temporary = target.with_name(target.stem + '.pending.npz')
    save_dataset(temporary, inputs, values, populations, metadata)
    temporary.replace(target)
    # Keep runtime provenance separate from the scientific dataset schema, so
    # CPU and GPU chunks with the same solver settings can resume one another.
    write_json(target.with_suffix('.generation.json'), provenance)


def generate_chunk(path, inputs, metadata):
    """A worker owns one bounded chunk and writes it atomically."""
    model = QuadModel('gpu_data', **integration_model_args(metadata))
    values, populations = generate_flows(inputs, model, **metadata['solver'], progress=False)
    save_chunk(path, inputs, values, populations, metadata,
               {'backend': 'numpy_cpu', 'dtype': 'float64', 'numpy': np.__version__, 'samples': len(inputs)})
    return len(inputs)


def generate_chunk_batch(jobs, guard, batch_size=2048, verify_cpu=True,
                         max_gpu_memory_mib=None, device='cuda'):
    """Solve several disk chunks together, then save each with its original name."""
    import torch
    from running_cost.generation.generate_gpu_quad_data import generate_flows_batched
    inputs = np.concatenate([job[1] for job in jobs])
    metadata = jobs[0][2]
    if any(job[2] != metadata for job in jobs):
        raise ValueError('Batched generation requires common solver metadata')
    model = QuadModel('gpu_data', **integration_model_args(metadata))
    started = time.perf_counter()
    values, populations, info = generate_flows_batched(
        inputs, model, **metadata['solver'], device=device, batch_size=batch_size,
        output_Nt=metadata['model']['Nt'], memory_guard=guard,
        max_gpu_memory_mib=max_gpu_memory_mib, return_diagnostics=True)
    solve_seconds = time.perf_counter() - started
    comparison = None
    if verify_cpu:
        indices = np.linspace(0, len(inputs)-1, min(3, len(inputs)), dtype=int)
        reference_values, reference_mus = generate_flows(
            inputs[indices], model, **metadata['solver'], progress=False, output_Nt=metadata['model']['Nt'])
        value_error = float(np.max(np.abs(values[indices] - reference_values)))
        population_error = float(np.max(np.abs(populations[indices] - reference_mus)))
        tolerance = max(1e-10, 5 * metadata['solver']['tol'])
        if max(value_error, population_error) > tolerance:
            raise RuntimeError(f'Batched/NumPy reference disagreement: values={value_error:.3e}, '
                               f'populations={population_error:.3e}, tolerance={tolerance:.3e}')
        comparison = {'batch_indices': indices.tolist(), 'value_max_error': value_error,
                      'population_max_error': population_error, 'tolerance': tolerance}
        print(f'Batched/CPU reference check: value error {value_error:.3e}, '
              f'population error {population_error:.3e}', flush=True)
    started = time.perf_counter()
    first = 0
    for path, parameters, _ in jobs:
        stop = first + len(parameters)
        guard.check(f'save GPU chunk {Path(path).name}')
        save_chunk(path, parameters, values[first:stop], populations[first:stop], metadata,
                   {'backend': f'torch_{device}_batched', 'dtype': 'float64', 'torch': str(torch.__version__),
                    'samples': len(parameters), 'batch_size': batch_size,
                    'iterations': info['iterations'][first:stop], 'residuals': info['residuals'][first:stop],
                    'batch_cpu_comparison': comparison})
        first = stop
    return len(inputs), solve_seconds, time.perf_counter() - started


def prepare_split(name, protocol, split, samples, workers, guard, generation_device='cpu',
                   generation_batch_size=2048, max_gpu_memory_mib=None):
    seed = protocol['data_seeds'][split]
    d, Nt = protocol['d'], protocol['integration_Nt']
    inputs = generate_samples(samples, d, 0., 10., 0., 10., 2., 10., seed=seed)
    metadata = generate_dataset(samples=1, d=d, Nt=Nt, seed=seed, tol=1e-8,
                                theta_bounds=(0., 10.), c_bounds=(0., 10.),
                                b_bounds=(2., 10.), progress=False)[3]
    config = SimpleNamespace(name=name, samples=samples, d=d, Nt=Nt,
                             chunk_size=protocol['chunk_size'])
    target = artifact_path(f'data/{name}/{split}.npz')
    ranges = [(first, min(first + config.chunk_size, samples))
              for first in range(0, samples, config.chunk_size)]
    if target.exists():
        stored, stored_metadata = load_dataset_inputs(target)
        if not np.array_equal(stored, inputs) or stored_metadata != metadata:
            raise ValueError(f'Cached {split} differs from the protocol')
        if all(artifact_path(chunk_path(config, first, stop, split)).exists() for first, stop in ranges):
            print(f'{name}: reuse complete {split} ({samples} trajectories)', flush=True)
            return

    completed = 0
    started = time.perf_counter()

    def missing():
        nonlocal completed
        for first, stop in ranges:
            guard.check(f'generate {split} {completed}/{samples}')
            path = artifact_path(chunk_path(config, first, stop, split), write=True)
            if path.exists():
                cached = load_dataset(path)
                check_chunk(cached, inputs[first:stop], metadata)
                completed += stop - first
                del cached
            else:
                yield str(path), inputs[first:stop].copy(), metadata

    jobs = iter(missing())
    if generation_device == 'cuda':
        # A single CUDA process owns a larger batch; disk chunks and row ordering
        # stay unchanged, including when some chunks were completed on CPU.
        chunks_per_batch = max(1, generation_batch_size // protocol['chunk_size'])
        first_batch = True
        while True:
            batch = list(islice(jobs, chunks_per_batch))
            if not batch:
                break
            generated, solve_seconds, save_seconds = generate_chunk_batch(
                batch, guard, generation_batch_size, verify_cpu=first_batch,
                max_gpu_memory_mib=max_gpu_memory_mib)
            first_batch = False
            completed += generated
            print(f'{name}: {split} {completed}/{samples}; CUDA batch {generated}, '
                  f'solve {solve_seconds:.1f}s ({generated / max(solve_seconds, 1e-9):.1f} samples/s), '
                  f'save {save_seconds:.1f}s; total {time.perf_counter()-started:.1f}s', flush=True)
            del batch
    elif workers == 1:
        for job in jobs:
            completed += generate_chunk(*job)
            print(f'{name}: {split} {completed}/{samples}; {time.perf_counter()-started:.1f}s', flush=True)
    else:
        # Only one queued/running chunk per worker; large result arrays stay in workers.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            pending = set()
            for _ in range(workers):
                job = next(jobs, None)
                if job is not None:
                    pending.add(pool.submit(generate_chunk, *job))
            while pending:
                done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                guard.check(f'generate {split} {completed}/{samples}')
                for future in done:
                    completed += future.result()
                    print(f'{name}: {split} {completed}/{samples}; {time.perf_counter()-started:.1f}s', flush=True)
                    job = next(jobs, None)
                    if job is not None:
                        pending.add(pool.submit(generate_chunk, *job))
    assemble(config, inputs, metadata, memory_guard=guard, split=split)


def check_splits(name, protocol):
    seen = set()
    for split, count in (('train_pool', protocol['training_samples']),
                         ('validation', protocol['validation_samples']), ('test', protocol['test_samples'])):
        inputs, metadata = load_dataset_inputs(f'data/{name}/{split}.npz')
        expected = generate_samples(count, protocol['d'], 0., 10., 0., 10., 2., 10.,
                                     seed=protocol['data_seeds'][split])
        if (not np.array_equal(inputs, expected) or metadata['solver'] != protocol['solver']
                or integration_model_args(metadata) != {'d': protocol['d'], 'Nt': protocol['integration_Nt'],
                                                        'T': 1., 'a_l': 1., 'a_u': 3.}
                or metadata['model']['Nt'] != protocol['output_Nt']):
            raise ValueError(f'{split} data do not match the experiment protocol')
        del expected
        for row in inputs:
            key = row.tobytes()
            if key in seen:
                raise ValueError(f'Duplicate trajectory parameters in {split} or across dataset splits')
            seen.add(key)


def value_metrics(predictions, truth):
    from running_cost.experiments.evaluation import value_metrics as original_metrics
    metrics = original_metrics(predictions, truth)
    if np.any(np.abs(truth) == 0):
        raise ValueError('Pointwise relative error is undefined for a zero reference value')
    metrics['u_max_relative_percent'] = float(100 * np.max(np.abs(predictions-truth) / np.abs(truth)))
    return metrics


def save_checkpoint(operator, path, training=False):
    target = artifact_path(path, write=True)
    temporary = target.with_name(target.stem + '.pending.pt')
    operator.save_model(temporary, include_training_state=training)
    temporary.replace(target)


def save_selection(name, rows):
    best = min(rows, key=lambda row: row['validation']['u_rmse'])
    write_json(f'results/{name}/selection.json', {'best_primary_run': best['name'], 'checkpoint': best['checkpoint'],
                                               'reason': 'Lowest full-grid validation RMSE; test set not used.'})


def training_data_device(args, prepared):
    """Use resident CUDA rows only with ample room for the network and optimizer."""
    import torch
    if args.training_data_device == 'cpu' or args.device != 'cuda':
        if args.training_data_device == 'cuda':
            raise ValueError('CUDA training data requires --device cuda')
        return 'cpu'
    free, _ = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated()
    cached = max(0, torch.cuda.memory_reserved() - allocated)
    capacity = args.max_gpu_memory_mib * 1024**2
    headroom = max(0, min(free + cached, capacity - allocated))
    # Include the once-per-epoch int64 permutation; reserve at least 75% of
    # available space for model/optimizer/activations and other GPU workloads.
    needed = sum(array.nbytes for array in prepared) + len(prepared[0]) * 8
    if needed <= .25 * headroom:
        return 'cuda'
    if args.training_data_device == 'cuda':
        raise MemoryError('Sampled rows exceed the resident-data memory allowance. '
                          'Use --training-data-device cpu, or increase --max-gpu-memory-mib.')
    print('Sampled rows exceed the resident-data memory allowance; using CPU batches.', flush=True)
    return 'cpu'


def train_networks(name, protocol, args, guard, budget=None):
    import torch
    from running_cost.train_quad_operator_time import sample_times
    from running_cost.utils.mfg_operator import MFGOperator
    from running_cost.validate_quad_operator import predict_flows

    results = f'results/{name}'
    rows_path = artifact_path(f'{results}/training_results.json')
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []
    if (len({row['seed'] for row in rows}) != len(rows)
            or not {row['seed'] for row in rows}.issubset(protocol['training_seeds'])):
        raise ValueError('Completed training records contain unexpected or duplicate seeds')
    if {row['seed'] for row in rows} == set(protocol['training_seeds']):
        if not all(artifact_path(row['checkpoint']).exists() for row in rows):
            raise ValueError('A completed model checkpoint is missing')
        save_selection(name, rows)
        print(f'{name}: all training seeds already complete', flush=True)
        return
    d, samples = protocol['d'], protocol['training_samples']
    data_name = protocol['data_name']
    count = min(protocol['times_per_sample'], protocol['output_Nt'] + 1)
    count = protocol['output_Nt'] + 1 if count == 0 else count
    # Include temporary centering/normalization copies, tensors, and runtime overhead.
    estimated_mib = 5 * samples * count * (5*d + 1) * 4 / 1024**2 + 768
    if estimated_mib > .8 * args.max_rss_mib:
        raise MemoryError(f'Estimated training preparation needs about {estimated_mib:.0f} MiB. '
                          'Increase --max-rss-mib on a sufficiently large Pod, or reduce --samples.')
    guard.check('prepare sampled training rows', force=True)
    pool, sampled = prepare_chunked_training_rows(
        data_name, samples, d, protocol['integration_Nt'], chunk_size=protocol['chunk_size'],
        times_per_sample=protocol['times_per_sample'], memory_guard=guard, dtype=np.float32)
    validation = load_dataset(f'data/{data_name}/validation.npz')
    sampled_validation = sample_times(validation[0], validation[1], T=1.,
                                      times_per_sample=protocol['times_per_sample'], seed=4101)
    prepared = sampled + tuple(array.astype(np.float32) for array in sampled_validation)
    del sampled, sampled_validation
    for seed in protocol['training_seeds']:
        if any(row['seed'] == seed for row in rows):
            continue
        label = f'n{samples}_w{protocol["width"]}_seed{seed}_center_costs'
        checkpoint = f'models/{name}/{label}.pt'
        resume_path = f'models/{name}/{label}_last.pt'
        resume = artifact_path(resume_path).exists()
        torch.manual_seed(seed)
        if resume:
            operator = MFGOperator.from_checkpoint(resume_path, device=args.device)
            if operator.metadata.get('gpu_protocol') != protocol or operator.metadata['training']['seed'] != seed:
                raise ValueError('Training checkpoint does not match the requested protocol and seed')
        else:
            operator = MFGOperator(4*d+1, protocol['depth'] * [protocol['width']], d,
                                   learning_rate=protocol['learning_rate'], device=args.device,
                                   preprocessing='center_costs', horizon=1.)
            operator.metadata = {'dataset': pool[3], 'gpu_protocol': protocol,
                                 'training': {'seed': seed, 'samples': samples,
                                              'epochs': protocol['epochs'],
                                              'times_per_sample': protocol['times_per_sample'],
                                              'validation_dataset': f'data/{data_name}/validation.npz'}}
        original_normalization = {key: getattr(operator, key).copy()
                                  for key in ('x_mean', 'x_scale', 'y_mean', 'y_scale')} if resume else None
        data_device = training_data_device(args, prepared)
        data_mib = sum(array.nbytes for array in prepared) / 1024**2
        print(f'{name}, seed {seed}: preparing {len(prepared[0]):,} training rows; '
              f'training/validation tensors on {data_device} ({data_mib:.1f} MiB)', flush=True)
        operator.set_data(*prepared, batch_size=protocol['batch_size'], random_state=seed,
                          resident_data=data_device == 'cuda', device_shuffle=data_device == 'cuda')
        operator.configure_training(compile_mode=protocol['compile_mode'],
                                     fused_optimizer=protocol['fused_optimizer'],
                                     precision=protocol['training_matmul_precision'],
                                     loss_reference_batch_size=protocol['loss_reference_batch_size'])
        operator.metadata['training_runtime'] = {'data_device': data_device, 'sampled_data_mib': data_mib}
        if resume:
            for key, previous in original_normalization.items():
                if not np.array_equal(previous, getattr(operator, key)):
                    raise ValueError('Training data normalization differs from the saved checkpoint')
        guard.check(f'train {label}', force=True)
        previous_seconds = operator.metadata.get('training_seconds', 0.)
        started = time.perf_counter()
        last_epoch = started
        epoch_times = []
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        def record_batch(info, current):
            if budget is not None:
                budget.check('training')
            guard.check(f'train seed {seed} epoch {info["epoch"]} batch {info["batch"]}')
            info = dict(info, status='training', seed=seed, device=args.device, data_device=data_device)
            if args.device == 'cuda':
                info['gpu_allocated_mib'] = torch.cuda.memory_allocated() / 1024**2
            write_json(f'{results}/progress.json', info)
            print(f'{name}, seed {seed}, epoch {info["epoch"]}/{protocol["epochs"]}: '
                  f'batch {info["batch"]}/{info["batches"]}, '
                  f'train={info["train_loss"]:.6g}, {info["epoch_seconds"]:.1f}s elapsed', flush=True)

        def record_epoch(epoch, current):
            nonlocal last_epoch
            guard.check(f'train seed {seed} epoch {epoch}')
            now = time.perf_counter()
            epoch_times.append(now - last_epoch)
            current.metadata['training_seconds'] = previous_seconds + now - started
            # Save the first epoch too, so a new run need not wait 25 epochs for
            # its first recovery point. Reporting is independent of checkpointing.
            if epoch == 1 or epoch % args.checkpoint_every == 0 or epoch == protocol['epochs']:
                save_checkpoint(current, resume_path, training=True)
            write_json(f'{results}/{label}_history.json', current.history)
            write_json(f'{results}/progress.json', {
                'status': 'epoch_complete', 'seed': seed, 'epoch': epoch, 'epochs': protocol['epochs'],
                'device': args.device, 'data_device': data_device, 'epoch_seconds': now - last_epoch,
                'train_loss': current.history['train_loss'][-1],
                'validation_loss': current.history['test_loss'][-1]})
            print(f'{name}, seed {seed}, epoch {epoch}/{protocol["epochs"]} complete: '
                  f'train={current.history["train_loss"][-1]:.6g}, '
                  f'validation={current.history["test_loss"][-1]:.6g}, '
                  f'validation RMSE={current.validation_rmse:.6g}, {now - last_epoch:.2f}s', flush=True)
            if budget is not None:
                future_seeds = len(protocol['training_seeds']) - len(rows) - 1
                remaining_epochs = protocol['epochs'] - epoch + future_seeds * protocol['epochs']
                extra_warmup = max(0., epoch_times[0] - np.median(epoch_times[1:] or epoch_times)) * future_seeds
                try:
                    projected = budget.forecast(epoch_times, remaining_epochs, extra_warmup)
                except RuntimeLimitExceeded:
                    save_checkpoint(current, resume_path, training=True)
                    raise
                if projected is not None and (len(epoch_times) == 6 or epoch % 25 == 0):
                    print(f'{name}: projected total {projected/60:.1f}/{budget.limit/60:g} minutes '
                          '(includes evaluation reserve and 15% margin)', flush=True)
            last_epoch = time.perf_counter()

        print(f'{name}: {"resuming" if resume else "training"} seed {seed}, '
              f'completed epochs={len(operator.history["train_loss"])}, '
              f'{len(operator.train_loader):,} batches/epoch', flush=True)
        print(f'Execution: compile={protocol["compile_mode"]}, fused AdamW={protocol["fused_optimizer"]}, '
              f'training matmul={protocol["training_matmul_precision"]}. '
              'The first epoch includes compilation/warm-up; validation is full float32.', flush=True)
        operator.train(protocol['epochs'], progress=False, epoch_callback=record_epoch, resume=resume,
                       batch_callback=record_batch, log_every_seconds=args.log_every_seconds, select_best=True)
        operator.select_best_model()
        predictions = predict_flows(operator, validation[0], batch_size=args.eval_batch_size)
        metrics = value_metrics(predictions, validation[1])
        operator.metadata['validation_metrics'] = metrics
        save_checkpoint(operator, checkpoint)
        row = {'name': label, 'd': d, 'seed': seed, 'training_samples': samples,
               'width': protocol['width'], 'depth': protocol['depth'], 'device': args.device,
               'preprocessing': 'center_costs', 'checkpoint': checkpoint,
               'parameters': sum(parameter.numel() for parameter in operator.model.parameters()),
               'training_seconds': operator.metadata['training_seconds'], 'validation': metrics,
               'selected_epoch': operator.metadata['checkpoint_selection']['epoch'],
               'selected_sampled_validation_rmse': operator.metadata['checkpoint_selection']['rmse'],
               'final_train_loss': operator.history['train_loss'][-1],
               'final_validation_loss': operator.history['test_loss'][-1],
               'gpu_peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2 if args.device == 'cuda' else 0.}
        rows.append(row)
        write_json(f'{results}/training_results.json', rows)
        write_json(f'{results}/progress.json', {'status': 'seed_complete', 'seed': seed,
                                               'epoch': protocol['epochs'], 'validation': metrics})
        print(f'{name}, seed {seed}: validation RMSE={metrics["u_rmse"]:.6g}, '
              f'maximum pointwise relative error={metrics["u_max_relative_percent"]:.3f}%', flush=True)
        del operator, predictions
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    save_selection(name, rows)


def evaluate_networks(name, protocol, args, guard):
    from running_cost.experiments.evaluation import evaluate_study
    rows = json.loads(artifact_path(f'results/{name}/training_results.json').read_text())
    if {row['seed'] for row in rows} != set(protocol['training_seeds']) or len(rows) != len(protocol['training_seeds']):
        raise ValueError('Complete every training seed before testing')
    evaluate_study(name, device=args.device, threads=args.threads,
                   eval_batch_size=args.eval_batch_size, memory_guard=guard)
    rows = json.loads(artifact_path(f'results/{name}/results.json').read_text())
    _, truth, _, _ = load_dataset(f'data/{protocol["data_name"]}/test.npz')
    for row in rows:
        with np.load(artifact_path(f'results/{name}/{row["name"]}_predictions.npz'), allow_pickle=False) as data:
            row['test'].update(value_metrics(data['predictions'], truth))
    write_json(f'results/{name}/results.json', rows)
    summary = {'protocol': protocol, 'aggregation': 'mean +/- population std of individual-network metrics',
               'pointwise_relative_error': '100 * max(abs(prediction-reference)/abs(reference)), over every test trajectory, state, and saved time',
               'validation': {}, 'test': {}}
    for split in ('validation', 'test'):
        for key in rows[0][split]:
            values = np.array([row[split][key] for row in rows])
            summary[split][key] = {'mean': float(values.mean()), 'std': float(values.std()),
                                   'min': float(values.min()), 'max': float(values.max())}
    write_json(f'results/{name}/summary.json', summary)
    import csv
    columns = ['seed', 'd', 'width', 'training_samples', 'u_rmse', 'u_max_error',
               'u_max_relative_percent', 'u_relative_l2', 'terminal_rmse', 'mu_rmse']
    with artifact_path(f'results/{name}/results.csv', write=True).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key in row else row['test'][key] for key in columns})
    print(f'{name}: test summary ' + json.dumps(summary['test']['u_rmse']), flush=True)


def plot_results(name, protocol):
    from running_cost.experiments.plotting import plot_dimension, plot_random_samples, save_figure
    import matplotlib.pyplot as plt
    plot_dimension(name)
    plot_random_samples(name, samples=min(4, protocol['test_samples']))
    rows = json.loads(artifact_path(f'results/{name}/training_results.json').read_text())
    histories = [json.loads(artifact_path(f'results/{name}/{row["name"]}_history.json').read_text())
                 for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, label in zip(axes, ('train_loss', 'test_loss'), ('Training', 'Validation')):
        values = np.array([history[key] for history in histories])
        mean, std = values.mean(axis=0), values.std(axis=0)
        epochs = np.arange(1, len(mean) + 1)
        ax.plot(epochs, mean)
        ax.fill_between(epochs, mean-std, mean+std, where=mean-std > 0, alpha=.3)
        ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean normalized Smooth $L^1$ loss')
        ax.set_title(label)
    save_figure(fig, f'results/{name}', 'training_validation_loss')


def _run_dimension(args, d, environment=None):
    name = f'{args.name}_d{d}'
    protocol = experiment_protocol(args, d)
    path = artifact_path(f'results/{name}/protocol.json')
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError(f'{name} already has a different protocol; choose a new --name')
    write_json(f'results/{name}/protocol.json', protocol)
    if environment is not None:
        write_json(f'results/{name}/environment.json', dict(environment, workers=args.workers,
                   threads=args.threads, max_rss_mib=args.max_rss_mib,
                   max_gpu_memory_mib=args.max_gpu_memory_mib,
                   generation_device=args.generation_device, generation_batch_size=args.generation_batch_size,
                   training_data_device=args.training_data_device, log_every_seconds=args.log_every_seconds))
    guard = MemoryGuard(f'results/{name}/memory_{args.stage}.jsonl', max_rss_mib=args.max_rss_mib,
                        min_free_percent=args.min_free_percent, resume_free_percent=args.resume_free_percent)
    if args.stage in ('all', 'generate') and args.data_name is None:
        guard.check('generation startup', force=True)
        for split, samples in (('train_pool', protocol['training_samples']),
                               ('validation', protocol['validation_samples']), ('test', protocol['test_samples'])):
            prepare_split(name, protocol, split, samples, args.workers, guard,
                           args.generation_device, args.generation_batch_size, args.max_gpu_memory_mib)
        if args.generation_device == 'cuda':
            import torch
            torch.cuda.empty_cache()
    if args.stage == 'generate':
        check_splits(protocol['data_name'], protocol)
        guard.check('complete', force=True)
    else:
        print(f'{name}: {args.max_run_minutes:g}-minute limit for all seeds, evaluation and plotting; '
              f'using data/{protocol["data_name"]}', flush=True)
        with RunBudget(name, args.max_run_minutes, args.evaluation_reserve_minutes) as budget:
            guard.check('startup', force=True)
            if args.stage in ('all', 'train', 'evaluate'):
                check_splits(protocol['data_name'], protocol)
            if args.stage in ('all', 'train'):
                train_networks(name, protocol, args, guard, budget)
            if args.stage in ('all', 'evaluate'):
                evaluate_networks(name, protocol, args, guard)
            if args.stage in ('all', 'plot'):
                plot_results(name, protocol)
            guard.check('complete', force=True)
            budget.check('completion')
    print(f'Completed {args.stage}: {artifact_path(f"results/{name}")}', flush=True)


def run_dimension(args, d, environment=None):
    import fcntl
    path = artifact_path(f'results/{args.name}_d{d}/.run.lock', write=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another process is already using {args.name}_d{d}') from error
        _run_dimension(args, d, environment)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--d', '--dimensions', type=int, nargs='+', choices=list(DEFAULT_SAMPLES),
                        default=list(DEFAULT_SAMPLES), dest='dimensions')
    parser.add_argument('--name', default='gpu_h100_fast', help='Run prefix; change it when changing the scientific protocol')
    parser.add_argument('--data-name', default=None,
                        help='Existing dataset prefix, e.g. gpu_h100; reuse all splits/chunks without generation')
    parser.add_argument('--samples', type=int, default=None, help='Override the dimension-specific training count')
    parser.add_argument('--validation-samples', type=int, default=1024)
    parser.add_argument('--test-samples', type=int, default=1024)
    parser.add_argument('--width', type=int, default=None, help='Override the requested dimension-specific width')
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override training batch size; defaults to 8192 for d=20 and 2048 otherwise')
    parser.add_argument('--learning-rate', type=float, default=.002)
    parser.add_argument('--times-per-sample', type=int, default=16, help='0 means all saved times')
    parser.add_argument('--Nt', type=int, default=200, help='Integration and saved-grid time intervals')
    parser.add_argument('--seeds', type=int, nargs='+', default=[731, 732, 733, 734, 735])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--compile-mode', choices=['none', 'reduce-overhead', 'max-autotune'], default='reduce-overhead')
    parser.add_argument('--fused-optimizer', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--matmul-precision', choices=['highest', 'high'], default='high',
                        help='Training matmuls: high enables TF32; validation/inference always use highest')
    parser.add_argument('--training-data-device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='Keep sampled rows on CUDA when they fit comfortably; cpu uses host DataLoader batches')
    parser.add_argument('--generation-device', choices=['cpu', 'cuda'], default='cpu',
                        help='Reference-solver backend; cuda batches trajectories in float64')
    parser.add_argument('--generation-batch-size', type=int, default=2048,
                        help='Maximum trajectories per batched GPU solve; independent of disk chunk size')
    parser.add_argument('--workers', type=int, default=None,
                        help='CPU generation processes; default up to 8, limited by detected CPU/RAM allocation')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--eval-batch-size', type=int, default=8192)
    parser.add_argument('--checkpoint-every', type=int, default=25)
    parser.add_argument('--log-every-seconds', type=float, default=10.,
                        help='Minibatch progress interval; every epoch is also reported')
    parser.add_argument('--max-run-minutes', type=float, default=60.,
                        help='Cumulative per-dimension budget across resumes, including all seeds/evaluation; maximum 60')
    parser.add_argument('--evaluation-reserve-minutes', type=float, default=10.,
                        help='Reserve this much of the forecast budget for evaluation and plotting')
    parser.add_argument('--max-rss-mib', type=float, default=None,
                        help='Peak parent-process RAM guard; default 70%% of host/container RAM')
    parser.add_argument('--max-gpu-memory-mib', type=float, default=None,
                        help='PyTorch GPU allocator cap; default 80%% of GPU memory')
    parser.add_argument('--min-free-percent', type=float, default=10., help='Pause below this host/container headroom')
    parser.add_argument('--resume-free-percent', type=float, default=15., help='Resume after headroom recovers')
    parser.add_argument('--stage', choices=['all', 'generate', 'train', 'evaluate', 'plot'], default='all')
    return parser


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    counts = [args.validation_samples, args.test_samples, args.depth, args.epochs,
              args.Nt, args.threads, args.chunk_size, args.eval_batch_size, args.checkpoint_every,
              args.generation_batch_size]
    counts += [value for value in (args.samples, args.width, args.workers, args.batch_size) if value is not None]
    memory_limits = [value for value in (args.max_rss_mib, args.max_gpu_memory_mib) if value is not None]
    if (min(counts) < 1 or args.times_per_sample < 0 or args.learning_rate <= 0 or args.log_every_seconds <= 0
            or not np.isfinite([args.learning_rate, args.min_free_percent, args.resume_free_percent,
                               args.log_every_seconds, args.max_run_minutes, args.evaluation_reserve_minutes] + memory_limits).all()
            or not 0 < args.max_run_minutes <= 60
            or not 0 <= args.evaluation_reserve_minutes < args.max_run_minutes
            or any(value <= 0 for value in memory_limits)
            or not 0 < args.min_free_percent < args.resume_free_percent < 100
            or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0
            or len(set(args.dimensions)) != len(args.dimensions)
            or not args.name or Path(args.name).name != args.name or args.name in ('.', '..')):
        parser.error('Require valid positive counts, distinct seeds/dimensions, and a single-directory run name')
    if args.data_name is not None and (not args.data_name or Path(args.data_name).name != args.data_name
                                       or args.data_name in ('.', '..')):
        parser.error('--data-name must be a single-directory dataset prefix')
    if args.training_data_device == 'cuda' and args.device != 'cuda':
        parser.error('--training-data-device cuda requires --device cuda')
    resources = configure_resources(args)
    # Fail before expensive CPU generation if an all-in-one GPU run lacks CUDA.
    needs_device = args.stage in ('all', 'train', 'evaluate') or (args.stage == 'generate' and args.generation_device == 'cuda')
    environment = initialize_device(args) if needs_device else {}
    environment.update(resources)
    for d in args.dimensions:
        run_dimension(args, d, environment)
        gc.collect()


if __name__ == '__main__':
    main()
