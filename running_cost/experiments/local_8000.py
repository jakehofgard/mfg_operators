"""Sequential, resumable local experiments using the existing running-cost pipeline."""
import argparse
from importlib.metadata import version
import json
import os
import platform
import resource
import time

import numpy as np

from running_cost.generation.generate_quad_data import generate_dataset, generate_flows, generate_samples
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs, save_dataset
from running_cost.utils.grids import integration_model_args
from running_cost.utils.quadratic_model import QuadModel


def write_json(path, data):
    path = artifact_path(path, write=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def prepare_data(name, d, split, samples, seed, Nt, chunk_size=128, memory_guard=None):
    """Save completed chunks so an interrupted local run does not lose its solves."""
    target = f'data/{name}/{split}.npz'
    inputs = generate_samples(samples, d, 0., 10., 0., 10., 2., 10., seed=seed)
    expected_model = {'d': d, 'Nt': Nt, 'T': 1., 'a_l': 1., 'a_u': 3.}

    def check(data, expected_inputs):
        if (not np.array_equal(data[0], expected_inputs)
                or integration_model_args(data[3]) != expected_model
                or data[3]['solver'] != {'tol': 1e-8, 'max_iter': 1000, 'relaxation': .5}):
            raise ValueError(f'Cached data do not match the requested protocol: {target}')

    if artifact_path(target).exists():
        cached_inputs, cached_metadata = load_dataset_inputs(target)
        data = (cached_inputs, None, None, cached_metadata)
        check(data, inputs)
        print(f'd={d}: reuse {split}, {samples} trajectories', flush=True)
        return

    chunks = []
    completed = 0
    # Reuse the identical prefix of the previous d=3 experiment, after checking it.
    previous = artifact_path(f'data/d3_wide/{split}.npz')
    if d == 3 and Nt == 200 and previous.exists():
        data = load_dataset(previous)
        if len(data[0]) <= samples:
            check(data, inputs[:len(data[0])])
            chunks.append(data)
            completed = len(data[0])
            print(f'd={d}: reuse {completed} previous {split} trajectories', flush=True)

    model = QuadModel(name, **expected_model)
    started = time.perf_counter()
    generated = 0
    while completed < samples:
        if memory_guard is not None:
            memory_guard.check(f'generate {split} {completed}/{samples}', force=True)
        stop = min(completed + chunk_size, samples)
        path = f'data/{name}/chunks/{split}_{completed:05d}_{stop:05d}.npz'
        if artifact_path(path).exists():
            data = load_dataset(path)
            check(data, inputs[completed:stop])
        else:
            if not chunks:
                # Obtain the schema from the standard generator, then solve this chunk.
                first = generate_dataset(samples=1, d=d, Nt=Nt, seed=seed,
                                         theta_bounds=(0., 10.), c_bounds=(0., 10.),
                                         b_bounds=(2., 10.), tol=1e-8, progress=False)
                metadata = first[3]
                values, populations = generate_flows(inputs[completed:stop], model,
                                                      tol=1e-8, progress=False)
            else:
                metadata = chunks[0][3]
                values, populations = generate_flows(inputs[completed:stop], model,
                                                      tol=1e-8, progress=False)
            data = (inputs[completed:stop], values, populations, metadata)
            save_dataset(path, *data)
            generated += stop - completed
        chunks.append(data)
        completed = stop
        elapsed = time.perf_counter() - started
        print(f'd={d}: {split} {completed}/{samples}; {generated} new solves in {elapsed:.1f}s', flush=True)

    data = tuple(np.concatenate([chunk[i] for chunk in chunks]) for i in range(3)) + (chunks[0][3],)
    check(data, inputs)
    save_dataset(target, *data)
    print(f'd={d}: saved {target}', flush=True)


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


def run_dimension(args, d):
    name = f'{args.name}_d{d}'
    results = f'results/{name}'
    memory_guard = None
    if args.memory_guard:
        from running_cost.utils.memory_guard import MemoryGuard
        memory_guard = MemoryGuard(f'{results}/memory_{args.stage}.jsonl')
        memory_guard.check('startup', force=True)
    # Generation-only processes need NumPy, not a second resident PyTorch runtime.
    if args.stage != 'generate':
        from running_cost.experiments import d3_pilot as study
        study.configure_experiment(name, sample_counts=(args.samples,), widths=(128,), depth=3,
                                   device='cpu', threads=args.threads, preprocessing='center_costs')
    protocol = {
        'd': d, 'training_samples': args.samples, 'validation_samples': args.holdout,
        'test_samples': args.holdout, 'integration_Nt': args.Nt, 'output_Nt': args.Nt,
        'theta_bounds': [0., 10.], 'c_bounds': [0., 10.], 'b_bounds': [2., 10.],
        'data_seeds': {'train_pool': 3100, 'validation': 3101, 'test': 3102},
        'training_seeds': args.seeds, 'width': 128, 'depth': 3, 'epochs': args.epochs,
        'batch_size': 256, 'times_per_sample': 16, 'learning_rate': .002,
        'preprocessing': 'center_costs', 'optimizer': 'AdamW', 'weight_decay': .01,
        'loss': 'SmoothL1', 'scheduler': 'CosineAnnealingLR', 'device': 'cpu', 'threads': args.threads,
        'python': platform.python_version(), 'torch': version('torch'),
        'numpy': np.__version__, 'platform': platform.platform(),
        'plot_sample': 'test trajectory 0, fixed before training; no selection by error',
        'selection': 'lowest full-grid validation RMSE; individual test errors also reported',
        'value_prediction': 'raw neural network output with inverse preprocessing; no solver correction',
    }
    path = artifact_path(f'{results}/protocol.json')
    if path.exists():
        previous = json.loads(path.read_text())
        # Permit a thread-count change before any models have been fitted.
        if not artifact_path(f'{results}/training_results.json').exists():
            previous['threads'] = args.threads
        if previous != protocol:
            raise ValueError('Existing protocol differs; use a different --name')
    write_json(f'{results}/protocol.json', protocol)

    if args.stage in ('all', 'generate'):
        if args.training_chunks and not artifact_path(f'data/{name}/train_pool.npz').exists():
            raise ValueError('With --training-chunks, first generate and assemble the pool using generate_chunked_quad_data')
        for split, count, seed in [('train_pool', args.samples, 3100),
                                   ('validation', args.holdout, 3101), ('test', args.holdout, 3102)]:
            prepare_data(name, d, split, count, seed, args.Nt, memory_guard=memory_guard)
    if args.stage in ('all', 'train'):
        from running_cost.train_quad_operator_time import sample_times
        if args.training_chunks:
            pool, sampled_train = prepare_chunked_training_rows(
                name, args.samples, d, args.Nt, memory_guard=memory_guard)
        else:
            pool = load_dataset(f'data/{name}/train_pool.npz')
            sampled_train = sample_times(pool[0][:args.samples], pool[1][:args.samples],
                                          T=pool[3]['model']['T'], times_per_sample=16, seed=4100)
        validation = load_dataset(f'data/{name}/validation.npz')
        if set(map(tuple, pool[0])) & set(map(tuple, validation[0])):
            raise ValueError('Training/validation overlap')
        # All optimization seeds use exactly the same sampled training times.
        # Keep those rows, releasing the much larger full training trajectories.
        prepared_data = (sampled_train + sample_times(validation[0], validation[1],
                                        T=validation[3]['model']['T'], times_per_sample=16, seed=4101))
        del sampled_train
        pool = (pool[0], None, None, pool[3])
        print(f'd={d}: sampled training rows prepared; full training trajectories released', flush=True)
        path = artifact_path(f'{results}/training_results.json')
        rows = json.loads(path.read_text()) if path.exists() else []
        for seed in args.seeds:
            if any(row['seed'] == seed for row in rows):
                continue
            def report_epoch(epoch, operator):
                if memory_guard is not None:
                    memory_guard.check(f'train seed {seed} epoch {epoch}', force=epoch == 0)
                if epoch and (epoch % 25 == 0 or epoch == args.epochs):
                    print(f'Seed {seed}: epoch {epoch}/{args.epochs}; '
                          f'train loss {operator.history["train_loss"][-1]:.6g}; '
                          f'validation loss {operator.history["test_loss"][-1]:.6g}', flush=True)

            row = study.train_candidate(pool, validation, args.samples, 128, seed,
                                         args.epochs, preprocessing='center_costs',
                                         prepared_data=prepared_data, epoch_callback=report_epoch)
            row['peak_process_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if platform.system() == 'Darwin' else 1024)
            rows.append(row)
            write_json(f'{results}/training_results.json', rows)
        best = min(rows, key=lambda row: row['validation']['u_rmse'])
        write_json(f'{results}/selection.json', {'best_primary_run': best['name'],
                                                'checkpoint': best['checkpoint'],
                                                'reason': 'Lowest validation RMSE; test set not used.'})
        del pool, validation, prepared_data
    if args.stage in ('all', 'evaluate'):
        study.evaluate_study(memory_guard=memory_guard)
    if args.stage in ('all', 'plot'):
        from running_cost.experiments.plot_local_8000 import plot_dimension
        plot_dimension(name)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if platform.system() == 'Darwin' else 1024)
    print(f'd={d}: stage {args.stage} complete; peak process RSS {peak:.1f} MiB', flush=True)
    if memory_guard is not None:
        memory_guard.check('complete', force=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='local_8000')
    parser.add_argument('--dimensions', type=int, nargs='+', default=[3, 4, 5])
    parser.add_argument('--samples', type=int, default=8000)
    parser.add_argument('--holdout', type=int, default=256)
    parser.add_argument('--Nt', type=int, default=200)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--seeds', type=int, nargs='+', default=[731, 732, 733, 734, 735])
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--normal-priority', action='store_true',
                        help='Keep normal process priority where lowering it is not permitted')
    parser.add_argument('--training-chunks', action='store_true', help='Prepare training rows from saved 128-trajectory chunks')
    parser.add_argument('--memory-guard', action='store_true', help='Pause under memory pressure; stop above 1.5 GiB process RSS')
    parser.add_argument('--stage', choices=['all', 'generate', 'train', 'evaluate', 'plot'], default='all')
    args = parser.parse_args()
    if min(args.samples, args.holdout, args.epochs, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Require positive counts and distinct training seeds')
    if args.stage != 'generate':
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
    if not args.normal_priority:
        os.nice(10)
    for d in args.dimensions:
        run_dimension(args, d)


if __name__ == '__main__':
    main()
