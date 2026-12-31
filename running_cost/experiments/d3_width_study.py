"""Figure-6 width comparison using the current variable-cost d=3 protocol."""
import argparse
import csv
import json
import platform
import resource

import numpy as np
import torch

from running_cost.experiments import d3_pilot as study
from running_cost.experiments.local_8000 import write_json
from running_cost.train_quad_operator_time import sample_times
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs
from running_cost.utils.memory_guard import MemoryGuard
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.validate_quad_operator import predict_flows


def row_losses(operator, X, y, batch_size=4096):
    """Mean SmoothL1 per scalar output, in optimization and physical units.

    Evaluation uses no DataLoader iterator or RNG, preserving training shuffles.
    The physical predictions use exactly the public predict() inverse transform.
    """
    if (X.ndim != 2 or X.shape[1] != operator.input_dim or len(X) == 0
            or y.shape != (len(X), operator.output_dim) or batch_size < 1):
        raise ValueError('Invalid loss-evaluation arrays or batch size')
    if not isinstance(operator.criterion, torch.nn.SmoothL1Loss) or operator.criterion.beta != 1.:
        raise ValueError('Width-study losses require SmoothL1 with beta=1')
    was_training = operator.model.training
    operator.model.eval()
    normalized_loss = physical_loss = 0.
    try:
        with torch.no_grad():
            for first in range(0, len(X), batch_size):
                stop = min(first + batch_size, len(X))
                features, offset = operator._cost_coordinates(np.asarray(X[first:stop], dtype=np.float32))
                features = torch.tensor((features-operator.x_mean)/operator.x_scale).to(operator.device)
                targets = (np.asarray(y[first:stop], dtype=np.float32)-offset-operator.y_mean)/operator.y_scale
                targets = torch.tensor(targets).to(operator.device)
                outputs = operator.model(features)
                normalized_loss += torch.nn.functional.smooth_l1_loss(outputs, targets, reduction='sum').item()
                predictions = outputs.cpu().numpy()*operator.y_scale + operator.y_mean + offset
                errors = np.abs(predictions-y[first:stop])
                physical_loss += np.where(errors < 1., .5*errors**2, errors-.5).sum()
    finally:
        operator.model.train(was_training)
    count = y.size
    result = {'normalized': float(normalized_loss/count), 'physical': float(physical_loss/count)}
    if not np.isfinite(list(result.values())).all():
        raise RuntimeError('Non-finite width-study loss')
    return result


def run_name(samples, width, seed):
    return f'n{samples}_w{width}_seed{seed}_center_costs'


def train_widths(name, protocol, guard):
    source = protocol['source_experiment']
    settings = protocol['settings']
    guard.check('load data', force=True)
    pool = load_dataset(f'data/{source}/train_pool.npz')
    validation = load_dataset(f'data/{source}/validation.npz')
    test = load_dataset(f'data/{source}/test.npz')
    all_inputs = np.concatenate([data[0] for data in (pool, validation, test)])
    if len(np.unique(all_inputs, axis=0)) != len(all_inputs):
        raise ValueError('Training, validation, and test sets must be disjoint')
    del all_inputs
    for data, expected in ((pool, 8000), (validation, 256), (test, 256)):
        if len(data[0]) != expected or data[3]['model']['d'] != 3:
            raise ValueError('Expected the current 8000/256/256 d=3 datasets')
    X_train, y_train = sample_times(pool[0], pool[1], 1., 16, seed=4100)
    X_val, y_val = sample_times(validation[0], validation[1], 1., 16, seed=4101)
    X_test, y_test = sample_times(test[0], test[1], 1., 16, seed=4102)
    pool = (pool[0], None, None, pool[3])
    del test
    prepared = (X_train, y_train, X_val, y_val)
    study.configure_experiment(name, data_dir=f'data/{source}', sample_counts=(8000,),
                               widths=protocol['widths'], depth=3, device='cpu',
                               threads=settings['threads'], preprocessing='center_costs')
    path = artifact_path(f'results/{name}/training_results.json')
    rows = json.loads(path.read_text()) if path.exists() else []
    for width in protocol['widths']:
        for seed in protocol['training_seeds']:
            if any(row['width'] == width and row['seed'] == seed for row in rows):
                continue
            label = run_name(8000, width, seed)
            snapshots = []

            def record_epoch(epoch, operator):
                guard.check(f'width {width} seed {seed} epoch {epoch}', force=epoch == 0)
                if epoch % protocol['test_every'] == 0 or epoch == settings['epochs']:
                    snapshots.append({'epoch': epoch,
                                      'train': row_losses(operator, X_train, y_train),
                                      'test': row_losses(operator, X_test, y_test)})
                    operator.metadata['width_study'] = {
                        'protocol': protocol, 'snapshots': snapshots,
                        'test_dataset': f'data/{source}/test.npz'}
                    write_json(f'results/{name}/{label}_history.json', {
                        'width': width, 'seed': seed, 'snapshots': snapshots,
                        'train_loss': operator.history['train_loss'],
                        'validation_loss': operator.history['test_loss']})
                    print(f'W={width}, seed={seed}, epoch {epoch}/{settings["epochs"]}: '
                          f'checkpoint train={snapshots[-1]["train"]["normalized"]:.6g}, '
                          f'test={snapshots[-1]["test"]["normalized"]:.6g}', flush=True)

            row = study.train_candidate(pool, validation, 8000, width, seed, settings['epochs'],
                                         preprocessing='center_costs', prepared_data=prepared,
                                         epoch_callback=record_epoch)
            row['peak_process_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1024**2 if platform.system() == 'Darwin' else 1024)
            rows.append(row)
            write_json(f'results/{name}/training_results.json', rows)
            guard.check(f'completed {label}', force=True)


def evaluate_widths(name, protocol, guard):
    source = protocol['source_experiment']
    rows = json.loads(artifact_path(f'results/{name}/training_results.json').read_text())
    expected = {(width, seed) for width in protocol['widths'] for seed in protocol['training_seeds']}
    if {(row['width'], row['seed']) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError('Finish all fifteen fits before comparing widths')
    test = load_dataset(f'data/{source}/test.npz')
    for row in rows:
        guard.check(f'full-grid test W={row["width"]} seed={row["seed"]}', force=True)
        operator = MFGOperator.from_checkpoint(row['checkpoint'], device='cpu')
        predictions = predict_flows(operator, test[0], batch_size=4096)
        row['test'] = study.value_metrics(predictions, test[1])
        np.savez_compressed(artifact_path(f'results/{name}/{row["name"]}_predictions.npz', write=True),
                            predictions=predictions)
        print(f'W={row["width"]}, seed={row["seed"]}: full-grid test relative L2 '
              f'{100*row["test"]["u_relative_l2"]:.5f}%', flush=True)
    write_json(f'results/{name}/results.json', rows)
    columns = ['width', 'seed', 'parameters', 'training_seconds', 'u_rmse', 'u_relative_l2', 'u_max_error']
    with artifact_path(f'results/{name}/results.csv', write=True).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key in row else row['test'][key] for key in columns})


def aggregate_width(histories, epochs, test_every):
    expected = list(range(0, epochs+1, test_every))
    if expected[-1] != epochs:
        expected.append(epochs)
    for history in histories:
        if (len(history['train_loss']) != epochs
                or [record['epoch'] for record in history['snapshots']] != expected):
            raise ValueError('Incomplete or misaligned loss histories')
    arrays = {'online_train_normalized': np.array([history['train_loss'] for history in histories])}
    for split in ('train', 'test'):
        for units in ('normalized', 'physical'):
            arrays[f'{split}_{units}'] = np.array([
                [record[split][units] for record in history['snapshots']] for history in histories])
    if any(not np.isfinite(array).all() or (array < 0).any() for array in arrays.values()):
        raise ValueError('Loss histories must be finite and nonnegative')
    return {key: {'mean': array.mean(axis=0).tolist(), 'std': array.std(axis=0).tolist()}
            for key, array in arrays.items()}


def plot_widths(name, protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = f'results/{name}'
    rows = json.loads(artifact_path(f'{results}/results.json').read_text())
    epochs = protocol['settings']['epochs']
    summaries = {}
    history_rows, snapshot_rows = [], []
    for width in protocol['widths']:
        histories = [json.loads(artifact_path(
            f'{results}/{run_name(8000, width, seed)}_history.json').read_text())
            for seed in protocol['training_seeds']]
        summaries[str(width)] = aggregate_width(histories, epochs, protocol['test_every'])
        for history in histories:
            for epoch, (train, val) in enumerate(zip(history['train_loss'], history['validation_loss']), 1):
                history_rows.append({'width': width, 'seed': history['seed'], 'epoch': epoch,
                                     'online_train_normalized': train, 'validation_normalized': val})
            for record in history['snapshots']:
                snapshot_rows.append(dict(width=width, seed=history['seed'], epoch=record['epoch'],
                    **{f'{split}_{unit}': record[split][unit]
                       for split in ('train', 'test') for unit in ('normalized', 'physical')}))
        selected = [row for row in rows if row['width'] == width]
        summaries[str(width)]['full_grid_test'] = {}
        for key in ('u_rmse', 'u_relative_l2', 'u_max_error'):
            values = np.array([row['test'][key] for row in selected])
            summaries[str(width)]['full_grid_test'][key] = {'mean': float(values.mean()), 'std': float(values.std())}
    write_json(f'{results}/summary.json', {'protocol': protocol, 'widths': summaries})
    for filename, records in (('epoch_losses.csv', history_rows), ('checkpoint_losses.csv', snapshot_rows)):
        with artifact_path(f'{results}/{filename}', write=True).open('w') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    snapshots = [row['epoch'] for row in histories[0]['snapshots']]
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    def panel(ax, split, physical=False):
        key = f'{split}_physical' if physical else ('online_train_normalized' if split == 'train' else 'test_normalized')
        x = snapshots if physical or split == 'test' else np.arange(1, epochs+1)
        for width, color in zip(protocol['widths'], colors):
            values = summaries[str(width)][key]
            mean, std = np.array(values['mean']), np.array(values['std'])
            label = f'{"Train" if split == "train" else "Test"} Loss, W = {width}'
            ax.plot(x, mean, color=color, label=label)
            # A logarithmic axis cannot show nonpositive lower limits. Leave
            # those band segments unfilled; never change the recorded statistics.
            ax.fill_between(x, mean-std, mean+std, where=mean-std > 0,
                            color=color, alpha=.3, label=label)
        title = 'Training' if split == 'train' else 'Test'
        ax.set_title(f'{title} Loss vs. Epoch for Different Widths')
        ax.set_xlabel('Epoch')
        units = 'physical values' if physical else 'normalized targets'
        ax.set_ylabel(f'{title} Loss (Mean Smooth $L^1$; {units})')
        ax.set_yscale('log')
        ax.legend()

    def save(fig, stem):
        fig.tight_layout()
        for extension in ('pdf', 'png'):
            fig.savefig(artifact_path(f'{results}/{stem}.{extension}', write=True), dpi=200, bbox_inches='tight')
        plt.close(fig)

    for physical in (False, True):
        suffix = '_physical' if physical else ''
        for split in ('train', 'test'):
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            panel(ax, split, physical)
            save(fig, f'quad_operator_time_{split}_loss{suffix}')
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
        for ax, split in zip(axes, ('train', 'test')):
            panel(ax, split, physical)
        save(fig, f'quad_operator_time_width_comparison{suffix}')
    print(f'Saved normalized and physical-unit loss figures to {artifact_path(results)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='d3_width_8000')
    parser.add_argument('--source', default='local_8000_d3')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--stage', choices=['all', 'train', 'evaluate', 'plot'], default='all')
    args = parser.parse_args()
    if any(not value or '/' in value or value in ('.', '..') for value in (args.name, args.source)) or args.threads < 1:
        parser.error('Require single-directory names and a positive thread count')
    if args.name == args.source:
        parser.error('Width-study output must be separate from the source experiment')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    guard = MemoryGuard(f'results/{args.name}/memory_{args.stage}.jsonl')
    guard.check('startup', force=True)
    _, metadata = load_dataset_inputs(f'data/{args.source}/train_pool.npz')
    protocol = {
        'source_experiment': args.source, 'dataset': metadata, 'd': 3,
        'training_samples': 8000, 'validation_samples': 256, 'test_samples': 256,
        'widths': [32, 64, 128], 'training_seeds': [731, 732, 733, 734, 735],
        'settings': {'depth': 3, 'epochs': 300, 'batch_size': 256, 'learning_rate': .002,
                     'times_per_sample': 16, 'preprocessing': 'center_costs',
                     'threads': args.threads, 'device': 'cpu'},
        'time_sampling_seeds': {'train': 4100, 'validation': 4101, 'test': 4102},
        'test_every': 25, 'include_untrained_test_baseline': True,
        'optimizer': {'name': 'AdamW', 'weight_decay': .01, 'betas': [.9, .999], 'eps': 1e-8},
        'scheduler': {'name': 'CosineAnnealingLR', 'T_max': 300, 'eta_min': 0.},
        'loss': {'name': 'SmoothL1', 'beta': 1., 'reduction': 'sum for gradients; divide by rows*d for all reported losses'},
        'primary_training_curve': 'Online minibatch losses accumulated during each epoch, in normalized target units',
        'primary_test_curve': 'Mean loss on fixed 16-time rows of the independent 256-case test set, every 25 epochs',
        'validation_curve': 'Separate 256-case validation set, monitored each epoch by the unchanged trainer',
        'physical_curves': 'End-of-epoch evaluation of both train and test rows after inverse preprocessing, every 25 epochs',
        'bands': 'Mean +/- one population standard deviation across five optimization seeds; fixed data and times',
        'log_band': 'Nonpositive lower-band segments omitted; raw means and standard deviations saved unchanged',
        'selection': 'All widths and budgets fixed in advance; no early stopping or test-based tuning',
        'final_metrics': 'Raw predictions on all 201 time points of all 256 test trajectories',
        'memory_guard': {'max_rss_mib': 1536, 'pause_below_free_percent': 20, 'resume_at_free_percent': 25},
    }
    path = artifact_path(f'results/{args.name}/protocol.json')
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Existing protocol differs; use another experiment name')
    write_json(f'results/{args.name}/protocol.json', protocol)
    if args.stage in ('all', 'train'):
        train_widths(args.name, protocol, guard)
    if args.stage in ('all', 'evaluate'):
        evaluate_widths(args.name, protocol, guard)
    if args.stage in ('all', 'plot'):
        plot_widths(args.name, protocol)
    guard.check('complete', force=True)


if __name__ == '__main__':
    main()
