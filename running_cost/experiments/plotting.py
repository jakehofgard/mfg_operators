"""Paper plotting blocks, adapted only to load the running-cost experiment arrays.

Sources: tests/test_quad_operator_time.py (value bands),
tests/test_quad_operator_errors.py (absolute errors), and
tests/test_quad_operator_mus.py (population overlays).
The original QuadModel supplies the colors, linestyles, and linewidths.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils.quadratic_model import QuadModel as PaperQuadModel
from running_cost.experiments.data import dataset_name
from running_cost.utils.data import artifact_path, load_dataset


def save_figure(fig, results, filename):
    plt.tight_layout()
    for extension in ('pdf', 'png'):
        fig.savefig(artifact_path(f'{results}/{filename}.{extension}', write=True), dpi=200)
    plt.close(fig)


def plot_value_sample(ax, times, truth, preds, quad_model):
    """Original value curves and five-trial bands, shared by both figure layouts."""
    for iS in range(0, np.min([quad_model.d, 10]), 1):
        ax.plot(
            times,
            truth[iS, :],
            label=rf"$u({iS})$",
            color=quad_model.colors[iS],
            linestyle=quad_model.linestyles[iS],
            linewidth=quad_model.linewidths[iS]
        )
        ax.fill_between(
            times,
            np.mean(preds[:, iS, :], axis=0) - np.std(preds[:, iS, :], axis=0),
            np.mean(preds[:, iS, :], axis=0) + np.std(preds[:, iS, :], axis=0),
            label=rf"$\hat{{u}}({iS})$",
            color=quad_model.colors[iS],
            alpha=0.5
        )
    ax.set_xlabel('Time ($t$)')
    ax.set_ylabel(r'$u$')
    if quad_model.d < 5:
        ax.legend(loc='lower left')


def plot_dimension(name):
    results = f'results/{name}'
    rows = json.loads(artifact_path(f'{results}/results.json').read_text())
    init_data, values, populations, metadata = load_dataset(f'data/{dataset_name(name)}/test.npz')
    d = metadata['model']['d']
    quad_model = PaperQuadModel(name, d=d, T=metadata['model']['T'], Nt=metadata['model']['Nt'])
    times = np.linspace(0, quad_model.T, quad_model.Nt + 1)
    # The example is fixed before training and shared across all three figures.
    rand_flows, rand_mus = values[:1], populations[:1]
    predictions, predicted_mus = [], []
    for row in rows:
        with np.load(artifact_path(f'{results}/{row["name"]}_predictions.npz')) as data:
            predictions.append(data['predictions'][0])
            predicted_mus.append(data['predicted_mus'][0])
    preds = np.stack(predictions)
    plt.rcParams.update({'font.size': 16})
    rand_samples = 1
    i = 0

    # Original value plot: reference curves and mean +/- one standard deviation
    # across independent fits. Limits follow the new costs instead of clipping at 1.
    fig, ax = plt.subplots(1, rand_samples, figsize=(6, 6))
    plot_value_sample(ax, times, rand_flows[i], preds, quad_model)
    save_figure(fig, results, f'quad_mfg_relu_time_d={d}_avg_single')

    # Verbatim error-curve/band plotting block from test_quad_operator_errors.py.
    fig, ax = plt.subplots(1, rand_samples, figsize=(6, 6))
    axes = [ax]
    for iS in range(0, np.min([quad_model.d, 10]), 1):
        axes[i].semilogy(
            times,
            np.mean(np.abs(preds[:, iS, :] - rand_flows[:, iS, :]), axis=0),
            label=rf"$|u({iS}) - \hat{{u}}({iS})|$",
            color=quad_model.colors[iS],
            linewidth=4,
            alpha=0.8
        )
        axes[i].fill_between(
            times,
            np.maximum(1e-5, np.mean(np.abs(preds[:, iS, :] - rand_flows[:, iS, :]), axis=0) - np.std(np.abs(preds[:, iS, :] - rand_flows[:, iS, :]), axis=0)),
            np.mean(np.abs(preds[:, iS, :] - rand_flows[:, iS, :]), axis=0) + np.std(np.abs(preds[:, iS, :] - rand_flows[:, iS, :]), axis=0),
            color=quad_model.colors[iS],
            alpha=0.1
        )
    axes[i].set_xlabel('Time ($t$)')
    axes[i].set_ylabel(r'$|u - \hat{u}|$')
    if d < 5:
        axes[i].legend()
    save_figure(fig, results, f'quad_mfg_relu_time_d={d}_avg_errors')

    # Original population plotting block. Evaluate KFP once using all time points
    # and the first seed's raw predictions (the source script also uses trial 0).
    pred_mu = predicted_mus[0]
    fig, ax = plt.subplots(1, rand_samples, figsize=(6, 6))
    axes = [ax]
    for iS in range(0, np.min([quad_model.d, 10]), 1):
        axes[i].plot(
            times,
            rand_mus[i, iS, :],
            label=rf"$\mu({iS})$",
            color=quad_model.colors[iS],
            linestyle=quad_model.linestyles[iS],
            linewidth=2
        )
        axes[i].plot(
            times,
            pred_mu[iS, :],
            label=rf"$\hat{{\mu}}({iS})$",
            color=quad_model.colors[iS],
            linestyle=quad_model.linestyles[iS],
            linewidth=6,
            alpha=0.5
        )
    axes[i].set_xlabel('Time ($t$)')
    axes[i].set_ylabel(r'$\mu$')
    if d < 5:
        axes[i].legend()
    save_figure(fig, results, f'quad_mfg_relu_time_d={d}_avg_mus')

    theta, c, b, mu_0 = np.split(init_data[0], 4)
    parameters = {'test_index': 0, 'theta': theta.tolist(), 'c': c.tolist(),
                  'b': b.tolist(), 'mu_0': mu_0.tolist(),
                  'training_seeds': [row['seed'] for row in rows],
                  'population_training_seed': rows[0]['seed'],
                  'value_band': 'mean +/- population standard deviation across training seeds',
                  'error_band': 'mean +/- population standard deviation of absolute errors; lower bound clipped at 1e-5',
                  'axis_limits': 'autoscaled to the new costs, with no rescaling of physical values'}
    artifact_path(f'{results}/plot_parameters.json', write=True).write_text(json.dumps(parameters, indent=2) + '\n')
    summarize_dimensions(name.rsplit('_d', 1)[0])
    print(f'Saved paper plots to {artifact_path(results)}', flush=True)


def plot_random_samples(name, samples=4, seed=20261110):
    """Appendix G layout, sampling the held-out test set without replacement."""
    results = f'results/{name}'
    init_data, values, _, metadata = load_dataset(f'data/{dataset_name(name)}/test.npz')
    d = metadata['model']['d']
    if not 1 <= samples <= len(init_data):
        raise ValueError('Sample count must be between 1 and the test-set size')
    # Select before reading any model predictions; d supplies independent draws.
    rng = np.random.default_rng(np.random.SeedSequence([seed, d]))
    indices = rng.choice(len(init_data), size=samples, replace=False)
    rows = json.loads(artifact_path(f'{results}/results.json').read_text())
    predictions = []
    for row in rows:
        with np.load(artifact_path(f'{results}/{row["name"]}_predictions.npz')) as data:
            predictions.append(data['predictions'][indices])
    predictions = np.stack(predictions)
    quad_model = PaperQuadModel(name, d=d, T=metadata['model']['T'], Nt=metadata['model']['Nt'])
    times = np.linspace(0, quad_model.T, quad_model.Nt + 1)
    plt.rcParams.update({'font.size': 16})
    # The original multi-example script uses a 20 x 5 inch horizontal layout.
    fig, axes = plt.subplots(1, samples, figsize=(20, 5), squeeze=False)
    for i, index in enumerate(indices):
        plot_value_sample(axes[0, i], times, values[index], predictions[:, i], quad_model)
    filename = f'quad_mfg_relu_time_d={d}_random{samples}_seed{seed}'
    save_figure(fig, results, filename)

    panels = []
    for i, index in enumerate(indices):
        theta, c, b, mu_0 = np.split(init_data[index], 4)
        panels.append({'panel': i + 1, 'test_index': int(index), 'theta': theta.tolist(),
                       'c': c.tolist(), 'b': b.tolist(), 'mu_0': mu_0.tolist()})
    parameters = {'dataset': f'data/{dataset_name(name)}/test.npz', 'split': 'held-out test',
                  'selection': 'uniform without replacement, independent of prediction errors',
                  'random_seed': seed, 'seed_sequence': [seed, d],
                  'panel_order': 'left to right', 'panels': panels,
                  'training_seeds': [row['seed'] for row in rows],
                  'value_band': 'mean +/- one population standard deviation across training seeds',
                  'integration_Nt': metadata.get('integration', {}).get('Nt', metadata['model']['Nt']),
                  'output_Nt': metadata['model']['Nt'],
                  'axis_limits': 'autoscaled in physical value-function units'}
    artifact_path(f'{results}/{filename}_parameters.json', write=True).write_text(json.dumps(parameters, indent=2) + '\n')
    print(f'd={d}: test indices {indices.tolist()}; saved {filename}.pdf and .png', flush=True)


def summarize_dimensions(experiment):
    """Summarize individual-network errors, without averaging their predictions."""
    summaries = []
    for directory in sorted(artifact_path('results').glob(f'{experiment}_d*')):
        path = directory / 'results.json'
        if not path.exists() or not (directory / 'plot_parameters.json').exists():
            continue
        rows = json.loads(path.read_text())
        selection = json.loads((directory / 'selection.json').read_text())
        summary = {'d': rows[0]['d'], 'training_samples': rows[0]['training_samples'],
                   'seeds': [row['seed'] for row in rows],
                   'parameters': rows[0]['parameters'],
                   'validation_selected_model': selection['best_primary_run']}
        for key in ('u_rmse', 'u_relative_l2', 'u_max_error', 'u_p95_absolute_error',
                    'trajectory_relative_l2_p95', 'value_difference_rmse',
                    'terminal_rmse', 'mu_rmse', 'mu_max_error'):
            values = np.array([row['test'][key] for row in rows])
            summary[key] = {'mean': float(values.mean()), 'std': float(values.std()),
                            'min': float(values.min()), 'max': float(values.max())}
        summaries.append(summary)
    target = artifact_path(f'results/{experiment}_summary.json', write=True)
    temporary = target.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(summaries, indent=2) + '\n')
    temporary.replace(target)
    columns = ['d', 'training_samples', 'parameters', 'u_rmse_mean', 'u_rmse_std',
               'u_relative_l2_mean', 'u_relative_l2_std', 'u_max_error_max',
               'mu_rmse_mean', 'mu_rmse_std', 'mu_max_error_max']
    target = artifact_path(f'results/{experiment}_summary.csv', write=True)
    temporary = target.with_suffix(f'.{os.getpid()}.tmp')
    with temporary.open('w') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in summaries:
            writer.writerow({key: row[key] if key in row else row[key.rsplit('_', 1)[0]][key.rsplit('_', 1)[1]]
                             for key in columns})
    temporary.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--random-samples', type=int, default=None,
                        help='Plot random held-out cases in the Appendix G layout')
    parser.add_argument('--seed', type=int, default=20261110)
    args = parser.parse_args()
    if args.random_samples is None:
        plot_dimension(args.name)
    else:
        plot_random_samples(args.name, samples=args.random_samples, seed=args.seed)
