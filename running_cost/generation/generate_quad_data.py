import argparse

import numpy as np
from tqdm import tqdm

from running_cost.utils.data import FEATURE_ORDER, SCHEMA_VERSION, save_dataset, validate_init_data
from running_cost.utils.quadratic_model import QuadModel
from running_cost.utils.grids import choose_integration_Nt, positive_integer


def unif_simplex_measure(d, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    pre_normalized = rng.exponential(1, size=d)
    return pre_normalized / sum(pre_normalized)


def generate_samples(samples, d, lower_bound=0.0, upper_bound=1.0,
                     c_lower_bound=0.0, c_upper_bound=1.0,
                     b_lower_bound=3.0, b_upper_bound=5.0,
                     oversample_zero=False, oversample_ratio=0.2, seed=None):
    """Rows are [theta (d), c (d), b (d), mu_0 (d)]. Zero oversampling affects theta only."""
    if not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError('samples must be a positive integer')
    if not isinstance(d, (int, np.integer)) or d < 2:
        raise ValueError('d must be an integer >= 2')
    for name, lower, upper in (('theta', lower_bound, upper_bound),
                               ('c', c_lower_bound, c_upper_bound),
                               ('b', b_lower_bound, b_upper_bound)):
        if not np.isfinite([lower, upper]).all() or lower > upper:
            raise ValueError(f'Invalid bounds for {name}')
    if b_lower_bound <= 0:
        raise ValueError('b_lower_bound must be strictly positive')
    if not np.isfinite(oversample_ratio) or not 0 <= oversample_ratio <= 1:
        raise ValueError('oversample_ratio must lie in [0, 1]')
    rng = np.random.default_rng(seed)
    extra = int(samples * oversample_ratio) if oversample_zero else 0
    data = np.zeros((samples + extra, 4 * d))
    for i in range(len(data)):
        data[i, :d] = rng.uniform(lower_bound, upper_bound, d) if i < samples else 0.
        data[i, d:2*d] = rng.uniform(c_lower_bound, c_upper_bound, d)
        data[i, 2*d:3*d] = rng.uniform(b_lower_bound, b_upper_bound, d)
        data[i, 3*d:] = unif_simplex_measure(d, rng=rng)
    return data


def generate_flows(init_data, model, tol=1e-6, max_iter=1000, relaxation=0.5, progress=True,
                   output_Nt=None):
    init_data = validate_init_data(init_data, model.d)
    output_Nt = model.Nt if output_Nt is None else positive_integer(output_Nt, 'output_Nt')
    if model.Nt % output_Nt:
        raise ValueError('output_Nt must divide the integration Nt')
    stride = model.Nt // output_Nt
    flow_data = np.zeros((len(init_data), model.d, output_Nt + 1))
    mu_data = np.zeros_like(flow_data)
    for i, sample in enumerate(tqdm(init_data, disable=not progress)):
        theta, c, b, mu_0 = np.split(sample, 4)
        try:
            mu, u = model.picard_iteration(mu_0, np.zeros(model.d), theta=theta,
                                          c=c, b=b, tol=tol, max_iter=max_iter,
                                          relaxation=relaxation)
        except RuntimeError as error:
            raise RuntimeError(f'Could not generate sample {i}: {error}') from error
        flow_data[i] = u[::stride].T
        mu_data[i] = mu[::stride].T
    return flow_data, mu_data


def generate_dataset(samples=4000, d=3, Nt=None, T=1.0, seed=42,
                     theta_bounds=(0.0, 1.0), c_bounds=(0.0, 1.0), b_bounds=(3.0, 5.0),
                     tol=1e-6, max_iter=1000, relaxation=0.5,
                     oversample_zero=False, oversample_ratio=0.2, progress=True, output_Nt=None):
    Nt = choose_integration_Nt(d, T, Nt=Nt, output_Nt=output_Nt)
    model = QuadModel(name=f'gen_data_d={d}', d=d, Nt=Nt, T=T)
    output_Nt = Nt if output_Nt is None else int(output_Nt)
    init_data = generate_samples(samples, d, *theta_bounds, *c_bounds, *b_bounds,
                                 oversample_zero=oversample_zero,
                                 oversample_ratio=oversample_ratio, seed=seed)
    flow_data, mu_data = generate_flows(init_data, model, tol=tol, max_iter=max_iter,
                                        relaxation=relaxation, progress=progress, output_Nt=output_Nt)
    metadata = {
        'schema_version': SCHEMA_VERSION,
        'feature_order': FEATURE_ORDER,
        'model': {'d': d, 'Nt': output_Nt, 'T': T, 'a_l': model.a_l, 'a_u': model.a_u},
        'integration': {'Nt': Nt, 'output_Nt': output_Nt,
                        'sampling': 'Exact restriction to shared grid points'},
        'sampling': {'theta_bounds': list(theta_bounds), 'c_bounds': list(c_bounds),
                     'b_bounds': list(b_bounds), 'seed': seed,
                     'oversample_zero': oversample_zero, 'oversample_ratio': oversample_ratio},
        'solver': {'tol': tol, 'max_iter': max_iter, 'relaxation': relaxation},
    }
    return init_data, flow_data, mu_data, metadata


def main():
    parser = argparse.ArgumentParser(description='Generate quadratic MFGs with variable theta, c and b.')
    parser.add_argument('--samples', type=int, default=4000)
    parser.add_argument('--d', type=int, default=3)
    parser.add_argument('--Nt', type=int, default=None,
                        help='Solver steps; default is at least 200 and satisfies the d-dependent stability bound')
    parser.add_argument('--output-Nt', type=int, default=None,
                        help='Saved time intervals; must divide Nt (default: save every solver step)')
    parser.add_argument('--T', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--theta-bounds', type=float, nargs=2, default=(0., 1.))
    parser.add_argument('--c-bounds', type=float, nargs=2, default=(0., 1.))
    parser.add_argument('--b-bounds', type=float, nargs=2, default=(3., 5.))
    parser.add_argument('--tol', type=float, default=1e-6)
    parser.add_argument('--max-iter', type=int, default=1000)
    parser.add_argument('--relaxation', type=float, default=0.5)
    parser.add_argument('--oversample-zero', action='store_true')
    parser.add_argument('--oversample-ratio', type=float, default=0.2)
    parser.add_argument('--output', default=None, help='Path relative to running_cost')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    data = generate_dataset(samples=args.samples, d=args.d, Nt=args.Nt, T=args.T,
                            seed=args.seed, theta_bounds=args.theta_bounds,
                            c_bounds=args.c_bounds, b_bounds=args.b_bounds, tol=args.tol,
                            max_iter=args.max_iter, relaxation=args.relaxation,
                            oversample_zero=args.oversample_zero,
                            oversample_ratio=args.oversample_ratio, progress=not args.quiet,
                            output_Nt=args.output_Nt)
    path = save_dataset(args.output or f'data/quad_data_d={args.d}.npz', *data)
    print(f'Saved {len(data[0])} samples to {path}')
    print(f'Input shape: {data[0].shape}, value/population shape: {data[1].shape}')


if __name__ == '__main__':
    main()
