import argparse
import json
import os

import numpy as np

from running_cost.generation.generate_quad_data import generate_samples, generate_flows
from running_cost.utils.data import ROOT, FEATURE_ORDER, SCHEMA_VERSION, artifact_path, validate_init_data
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.utils.quadratic_model import QuadModel
from running_cost.utils.grids import integration_model_args, positive_integer


def model_from_operator(mfg_operator, Nt=None):
    metadata = mfg_operator.metadata['dataset']
    if metadata.get('schema_version') != SCHEMA_VERSION or metadata.get('feature_order') != FEATURE_ORDER:
        raise ValueError('Checkpoint has an incompatible cost parameterization')
    model = QuadModel('validation', **integration_model_args(metadata, Nt=Nt))
    if mfg_operator.input_dim != 4 * model.d + 1 or mfg_operator.output_dim != model.d:
        raise ValueError('Checkpoint dimensions do not match the cost parameterization')
    return model


def predict_flows(mfg_operator, init_data, times=None, batch_size=4096):
    """Predict u for rows [theta, c, b, mu_0], at any times in the trained horizon."""
    model = model_from_operator(mfg_operator)
    init_data = validate_init_data(init_data, model.d)
    saved_Nt = mfg_operator.metadata['dataset']['model']['Nt']
    times = np.linspace(0, model.T, saved_Nt + 1) if times is None else np.asarray(times)
    if (times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all()
            or np.any(times < 0) or np.any(times > model.T)):
        raise ValueError('times must be a nonempty vector in [0, T]')
    batch_size = positive_integer(batch_size, 'batch_size')
    rows = len(init_data) * len(times)
    predictions = np.empty((rows, model.d), dtype=np.float32)
    for first in range(0, rows, batch_size):
        stop = min(first + batch_size, rows)
        indices = np.arange(first, stop)
        X = np.column_stack((init_data[indices // len(times)], times[indices % len(times)]))
        predictions[first:stop] = mfg_operator.predict(X, batch_size=batch_size)
    if not np.isfinite(predictions).all():
        raise RuntimeError('Network returned non-finite predictions')
    return predictions.reshape(len(init_data), len(times), model.d).transpose(0, 2, 1)


def predict_populations(mfg_operator, init_data, model=None, output_Nt=None,
                        batch_size=4096, predictions=None):
    """Forward KFP only; never correct or replace network value predictions."""
    model = model_from_operator(mfg_operator) if model is None else model
    init_data = validate_init_data(init_data, model.d)
    output_Nt = (mfg_operator.metadata['dataset']['model']['Nt'] if output_Nt is None
                 else positive_integer(output_Nt, 'output_Nt'))
    if model.Nt % output_Nt:
        raise ValueError('output_Nt must divide the integration Nt')
    if predictions is not None and predictions.shape != (len(init_data), model.d, model.Nt + 1):
        raise ValueError('Supplied predictions must cover the integration grid')
    result = np.empty((len(init_data), model.d, output_Nt + 1))
    times = np.linspace(0, model.T, model.Nt + 1)
    for i, sample in enumerate(init_data):
        _, _, b, mu_0 = np.split(sample, 4)
        values = (predict_flows(mfg_operator, sample[None], times, batch_size)[0]
                  if predictions is None else predictions[i])
        mu = model.solve_KFP(np.tile(mu_0, (model.Nt + 1, 1)), values.T, b=b)
        result[i] = mu[::model.Nt // output_Nt].T
    return result


def validate_operator(mfg_operator, init_data, progress=True, batch_size=4096, Nt=None):
    model = model_from_operator(mfg_operator, Nt=Nt)
    init_data = validate_init_data(init_data, model.d)
    output_Nt = mfg_operator.metadata['dataset']['model']['Nt']
    solver = mfg_operator.metadata['dataset']['solver']
    flow_data, mu_data = generate_flows(init_data, model, **solver, progress=progress, output_Nt=output_Nt)
    predictions = predict_flows(mfg_operator, init_data, batch_size=batch_size)
    predicted_mus = predict_populations(mfg_operator, init_data, model, output_Nt, batch_size,
                                        predictions if model.Nt == output_Nt else None)
    errors, mu_errors = predictions - flow_data, predicted_mus - mu_data
    metrics = {
        'samples': len(init_data),
        'u_mae': float(np.mean(np.abs(errors))),
        'u_rmse': float(np.sqrt(np.mean(errors**2))),
        'u_max_error': float(np.max(np.abs(errors))),
        'mu_mae': float(np.mean(np.abs(mu_errors))),
        'mu_rmse': float(np.sqrt(np.mean(mu_errors**2))),
        'mu_max_error': float(np.max(np.abs(mu_errors))),
        'predicted_mu_mass_error': float(np.max(np.abs(predicted_mus.sum(axis=1) - 1))),
        'predicted_mu_minimum': float(np.min(predicted_mus)),
        'terminal_residual': float(np.max(np.abs(
            predictions[:, :, -1] - init_data[:, :model.d] - predicted_mus[:, :, -1]))),
    }
    return {
        'init_data': init_data, 'flow_data': flow_data, 'mu_data': mu_data,
        'predictions': predictions, 'predicted_mus': predicted_mus,
        'times': np.linspace(0, model.T, output_Nt + 1),
        'u_mae_by_time': np.mean(np.abs(errors), axis=(0, 1)),
        'u_mae_by_state': np.mean(np.abs(errors), axis=(0, 2)),
        'metrics': metrics,
    }


def save_validation(path, result, metadata):
    path = artifact_path(path, write=True)
    if path.suffix != '.npz':
        raise ValueError('Validation output path must end in .npz')
    arrays = {key: value for key, value in result.items() if key != 'metrics'}
    np.savez_compressed(path, **arrays, metadata=json.dumps(metadata), metrics=json.dumps(result['metrics']))
    with path.with_suffix('.json').open('w') as file:
        json.dump({'metrics': result['metrics'], 'metadata': metadata}, file, indent=2)
        file.write('\n')
    return path


def plot_validation(result, path, max_samples=3, max_states=8):
    # Matplotlib's cache, like all experiment output, stays inside running_cost.
    os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache' / 'matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    count = min(max_samples, len(result['init_data']))
    fig, axes = plt.subplots(2, count, figsize=(6 * count, 8), squeeze=False)
    for i in range(count):
        for row, truth, prediction, label in ((0, 'flow_data', 'predictions', 'u'),
                                                (1, 'mu_data', 'predicted_mus', 'mu')):
            for x in range(min(max_states, result[truth].shape[1])):
                line, = axes[row, i].plot(result['times'], result[truth][i, x], label=f'{label}({x})')
                axes[row, i].plot(result['times'], result[prediction][i, x],
                                  color=line.get_color(), linestyle='--', label=f'predicted {label}({x})')
            axes[row, i].set_xlabel('Time (t)')
            axes[row, i].set_ylabel(label)
            axes[row, i].set_title(f'Unseen sample {i + 1} (showing up to {max_states} states)')
            if result[truth].shape[1] <= 5:
                axes[row, i].legend(fontsize='small')
    fig.tight_layout()
    fig.savefig(artifact_path(path, write=True), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Validate on newly sampled costs and initial distributions.')
    parser.add_argument('--model', default='models/quad_operator_time.pt')
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--output', default='results/validation.npz')
    parser.add_argument('--plot', default=None, help='Optional plot path relative to running_cost')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--eval-batch-size', type=int, default=4096)
    parser.add_argument('--Nt', type=int, default=None,
                        help='Reference/KFP solver grid; default: recorded integration grid')
    parser.add_argument('--max-plot-states', type=int, default=8)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    mfg_operator = MFGOperator.from_checkpoint(args.model, device=args.device)
    metadata = mfg_operator.metadata['dataset']
    sampling = metadata['sampling']
    if args.seed == sampling['seed']:
        raise ValueError('Use a new validation seed, different from the dataset generation seed')
    init_data = generate_samples(args.samples, metadata['model']['d'],
                                 *sampling['theta_bounds'], *sampling['c_bounds'],
                                 *sampling['b_bounds'], seed=args.seed)
    result = validate_operator(mfg_operator, init_data, progress=not args.quiet,
                               batch_size=args.eval_batch_size, Nt=args.Nt)
    path = save_validation(args.output, result,
                           {'dataset': metadata, 'validation_seed': args.seed, 'checkpoint': args.model,
                            'evaluation_integration_Nt': model_from_operator(mfg_operator, args.Nt).Nt})
    if args.plot is not None:
        plot_validation(result, args.plot, max_states=positive_integer(args.max_plot_states, 'max_plot_states'))
    print(json.dumps(result['metrics'], indent=2))
    print(f'Saved predictions, reference solutions and metrics to {path}')


if __name__ == '__main__':
    main()
