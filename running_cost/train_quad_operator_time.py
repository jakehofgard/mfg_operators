import argparse

import numpy as np
import torch

from running_cost.utils.data import load_dataset
from running_cost.utils.mfg_operator import MFGOperator


def sample_times(init_data, flow_data, T, times_per_sample=8, seed=42):
    """Augment each parameter row with times, preserving both endpoints when possible."""
    if not isinstance(times_per_sample, (int, np.integer)) or times_per_sample < 0:
        raise ValueError('times_per_sample must be a nonnegative integer (0 means all times)')
    Nt = flow_data.shape[-1] - 1
    count = Nt + 1 if times_per_sample == 0 else min(times_per_sample, Nt + 1)
    rng = np.random.default_rng(seed)
    X = np.zeros((len(init_data) * count, init_data.shape[1] + 1))
    y = np.zeros((len(init_data) * count, flow_data.shape[1]))
    for i in range(len(init_data)):
        if count == Nt + 1:
            indices = np.arange(Nt + 1)
        elif count >= 2:
            indices = np.concatenate(([0, Nt], rng.choice(np.arange(1, Nt), count - 2, replace=False)))
        else:
            indices = rng.choice(Nt + 1, count, replace=False)
        rows = slice(i * count, (i + 1) * count)
        X[rows, :-1] = init_data[i]
        X[rows, -1] = indices * T / Nt
        y[rows] = flow_data[i][:, indices].T
    return X, y


def prepare_training_data(init_data, flow_data, T, test_size=0.2, times_per_sample=8, seed=42):
    if len(init_data) < 2 or not 0 < test_size < 1:
        raise ValueError('Need at least two trajectories and test_size in (0, 1)')
    # Split whole trajectories BEFORE expanding their time coordinates.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(init_data))
    n_test = min(len(init_data) - 1, max(1, int(np.ceil(test_size * len(init_data)))))
    test_indices, train_indices = indices[:n_test], indices[n_test:]
    X_train, y_train = sample_times(init_data[train_indices], flow_data[train_indices], T,
                                   times_per_sample=times_per_sample, seed=seed)
    X_test, y_test = sample_times(init_data[test_indices], flow_data[test_indices], T,
                                 times_per_sample=times_per_sample, seed=seed + 1)
    return X_train, y_train, X_test, y_test, train_indices, test_indices


def train_operator(data_path, output=None, epochs=500, width=64, depth=4,
                   resnet=False, dropout=0.05, learning_rate=8e-4,
                   batch_size=64, times_per_sample=8, test_size=0.2,
                   seed=42, device='auto', progress=True, preprocessing='standard', eval_batch_size=4096):
    if width < 1 or depth < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError('width, depth, batch_size and learning_rate must be positive')
    torch.manual_seed(seed)
    init_data, flow_data, _, metadata = load_dataset(data_path)
    X_train, y_train, X_test, y_test, train_indices, test_indices = prepare_training_data(
        init_data, flow_data, metadata['model']['T'], test_size=test_size,
        times_per_sample=times_per_sample, seed=seed)
    architecture = {'width': width, 'depth': depth, 'dropout': dropout} if resnet else depth * [width]
    mfg_operator = MFGOperator(input_dim=X_train.shape[1], architecture=architecture,
                               output_dim=y_train.shape[1], resnet=resnet,
                               learning_rate=learning_rate, device=device,
                               preprocessing=preprocessing, horizon=metadata['model']['T'])
    mfg_operator.set_data(X_train, y_train, X_test, y_test, batch_size=batch_size, random_state=seed)
    mfg_operator.metadata = {
        'dataset': metadata,
        'training': {'seed': seed, 'times_per_sample': times_per_sample,
                     'train_indices': train_indices.tolist(), 'test_indices': test_indices.tolist(),
                     'epochs': epochs, 'batch_size': batch_size, 'test_size': test_size,
                     'preprocessing': preprocessing},
    }
    if progress:
        print(f'Train input/output: {X_train.shape}, {y_train.shape}; device: {mfg_operator.device}')
        print(f'Held-out trajectories: {len(test_indices)}')
    mfg_operator.train(epochs=epochs, progress=progress)
    errors = mfg_operator.predict(X_test, batch_size=eval_batch_size) - y_test
    metrics = {'mae': float(np.mean(np.abs(errors))),
               'rmse': float(np.sqrt(np.mean(errors**2))), 'max_error': float(np.max(np.abs(errors)))}
    mfg_operator.metadata['validation_metrics'] = metrics
    if output is not None:
        mfg_operator.save_model(output)
    return mfg_operator, metrics


def main():
    parser = argparse.ArgumentParser(description='Train the map (theta, c, b, mu_0, t) -> u(t).')
    parser.add_argument('--data', default='data/quad_data_d=3.npz')
    parser.add_argument('--output', default='models/quad_operator_time.pt')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--resnet', action='store_true')
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--learning-rate', type=float, default=8e-4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int, default=4096)
    parser.add_argument('--times-per-sample', type=int, default=8, help='0 selects every grid time')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--preprocessing', choices=['standard', 'none', 'center_costs'], default='standard')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    _, metrics = train_operator(args.data, output=args.output, epochs=args.epochs,
                                width=args.width, depth=args.depth, resnet=args.resnet,
                                dropout=args.dropout, learning_rate=args.learning_rate,
                                batch_size=args.batch_size, times_per_sample=args.times_per_sample,
                                test_size=args.test_size, seed=args.seed, device=args.device,
                                progress=not args.quiet, preprocessing=args.preprocessing,
                                eval_batch_size=args.eval_batch_size)
    print(f'Saved model to {args.output}')
    print(f'Held-out error in original units: {metrics}')


if __name__ == '__main__':
    main()
