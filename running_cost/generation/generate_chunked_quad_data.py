"""Generate a training pool in independent chunks, then assemble with bounded RAM.

Separate processes may generate disjoint shards. This module never imports
PyTorch or runs training; it uses the existing quadratic generator and solver.
"""
import argparse
import json
import platform
import resource
import time
import zipfile
from pathlib import Path

import numpy as np

from running_cost.generation.generate_quad_data import generate_dataset, generate_flows, generate_samples
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs, save_dataset
from running_cost.utils.grids import choose_integration_Nt
from running_cost.utils.quadratic_model import QuadModel


def write_json(path, data):
    path = artifact_path(path, write=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def check_chunk(data, expected_inputs, metadata):
    if data[3] != metadata or not np.array_equal(data[0], expected_inputs):
        raise ValueError('Cached chunk does not match the requested parameters or solver settings')


def chunk_path(args, start, stop, split='train_pool'):
    return f'data/{args.name}/chunks/{split}_{start:05d}_{stop:05d}.npz'


def generate_shard(args, inputs, metadata, memory_guard=None):
    model = QuadModel(args.name, **metadata['model'])
    assigned = [(start, min(start + args.chunk_size, args.samples))
                for i, start in enumerate(range(0, args.samples, args.chunk_size))
                if i % args.shards == args.shard_index]
    completed = generated = 0
    start_time = time.perf_counter()
    for start, stop in assigned:
        if memory_guard is not None:
            memory_guard.check(f'generate {start}:{stop}', force=True)
        path = artifact_path(chunk_path(args, start, stop), write=True)
        if path.exists():
            data = load_dataset(path)
            check_chunk(data, inputs[start:stop], metadata)
        else:
            values, populations = generate_flows(inputs[start:stop], model,
                                                  **metadata['solver'], progress=False)
            temporary = path.with_name(path.stem + '.pending.npz')
            save_dataset(temporary, inputs[start:stop], values, populations, metadata)
            temporary.replace(path)
            generated += stop - start
        completed += stop - start
        elapsed = time.perf_counter() - start_time
        print(f'Shard {args.shard_index + 1}/{args.shards}: {completed}/'
              f'{sum(stop - start for start, stop in assigned)} complete; '
              f'{generated} new solves in {elapsed:.1f}s', flush=True)
    return {'shard_index': args.shard_index, 'shards': args.shards,
            'samples_completed': completed, 'new_solves': generated,
            'elapsed_seconds': time.perf_counter() - start_time}


def assemble(args, inputs, metadata, memory_guard=None, split='train_pool'):
    if split not in ('train_pool', 'validation', 'test'):
        raise ValueError('Unknown dataset split')
    target = artifact_path(f'data/{args.name}/{split}.npz', write=True)
    if target.exists():
        stored_inputs, stored_metadata = load_dataset_inputs(target)
        if stored_metadata != metadata or not np.array_equal(stored_inputs, inputs):
            raise ValueError(f'Existing {split} data do not match the requested parameters')
        print(f'Reused complete {split}: {target}', flush=True)
        return {'samples': args.samples, 'dataset': str(target), 'reused': True}
    shapes = (inputs.shape, (args.samples, args.d, args.Nt + 1),
              (args.samples, args.d, args.Nt + 1))
    temporary = target.with_name(f'{split}.pending.npz')
    # Write ordinary NPZ/NPY members sequentially. Unlike touching full memmaps,
    # this keeps both resident memory and scratch disk proportional to one chunk.
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                         allowZip64=True) as archive:
        for index, field in enumerate(('init_data', 'flow_data', 'mu_data')):
            with archive.open(field + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array_header_1_0(stream, {
                    'descr': np.dtype(np.float64).str, 'fortran_order': False,
                    'shape': shapes[index]})
                for start in range(0, args.samples, args.chunk_size):
                    if memory_guard is not None:
                        memory_guard.check(f'assemble {field} {start}/{args.samples}')
                    stop = min(start + args.chunk_size, args.samples)
                    data = load_dataset(chunk_path(args, start, stop, split))
                    # load_dataset validates each complete trajectory, including
                    # finiteness, population mass, and the terminal condition.
                    check_chunk(data, inputs[start:stop], metadata)
                    stream.write(np.asarray(data[index], dtype=np.float64).tobytes(order='C'))
                    del data
            print(f'Assembled {field}', flush=True)
        with archive.open('metadata.npy', 'w') as stream:
            np.lib.format.write_array(stream, np.array(json.dumps(metadata)), allow_pickle=False)
    temporary.replace(target)
    print(f'Saved {args.samples} {split} trajectories to {target}', flush=True)
    return {'samples': args.samples, 'dataset': str(target), 'reused': False,
            'input_shape': list(shapes[0]), 'value_shape': list(shapes[1]),
            'population_shape': list(shapes[2]), 'size_bytes': target.stat().st_size,
            'dataset_validation': 'passed', 'training_performed': False,
            'metadata': metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--d', type=int, required=True)
    parser.add_argument('--Nt', type=int, default=200)
    parser.add_argument('--seed', type=int, default=3100)
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--stage', choices=['generate', 'assemble'], required=True)
    parser.add_argument('--memory-guard', action='store_true', help='Pause under memory pressure; stop above 1.5 GiB process RSS')
    args = parser.parse_args()
    if (min(args.samples, args.chunk_size, args.shards) < 1
            or not 0 <= args.shard_index < args.shards
            or not args.name or Path(args.name).name != args.name or args.name in ('.', '..')):
        parser.error('Require positive counts, a valid shard index, and a single directory name')
    args.Nt = choose_integration_Nt(args.d, 1., Nt=args.Nt)
    memory_guard = None
    if args.memory_guard:
        from running_cost.utils.memory_guard import MemoryGuard
        memory_guard = MemoryGuard(f'results/{args.name}/memory_{args.stage}_{args.shard_index}.jsonl')
        memory_guard.check('startup', force=True)
    inputs = generate_samples(args.samples, args.d, 0., 10., 0., 10., 2., 10., seed=args.seed)
    # Reuse the standard schema and solver configuration without duplicating it.
    metadata = generate_dataset(samples=1, d=args.d, Nt=args.Nt, seed=args.seed,
                                theta_bounds=(0., 10.), c_bounds=(0., 10.),
                                b_bounds=(2., 10.), tol=1e-8, progress=False)[3]
    start_time = time.perf_counter()
    if args.stage == 'generate':
        result = generate_shard(args, inputs, metadata, memory_guard)
        report = f'generation_shard_{args.shard_index}.json'
    else:
        result = assemble(args, inputs, metadata, memory_guard)
        report = 'generation_summary.json'
    result.update({'stage': args.stage, 'd': args.d, 'seed': args.seed,
                   'elapsed_seconds': time.perf_counter() - start_time,
                   'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                   (1024**2 if platform.system() == 'Darwin' else 1024)})
    write_json(f'results/{args.name}/{report}', result)
    if memory_guard is not None:
        memory_guard.check('complete', force=True)
    print(f'{args.stage} complete; peak RSS {result["peak_rss_mib"]:.1f} MiB', flush=True)


if __name__ == '__main__':
    main()
