"""Sample-size/capacity study for any supported d; select on validation before testing."""
import argparse
import csv
import json
import platform
import time

import numpy as np
import torch

from running_cost.train_quad_operator_time import sample_times
from running_cost.generation.generate_quad_data import generate_flows
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs
from running_cost.utils.grids import integration_model_args, positive_integer
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.utils.quadratic_model import QuadModel
from running_cost.validate_quad_operator import predict_flows, predict_populations, save_validation


RESULTS = 'results/d3_pilot'
DATA_DIR = 'data/d3_pilot'
MODEL_DIR = 'models/d3_pilot'
SAMPLE_COUNTS = (256, 1024, 2048)
WIDTHS = (64, 128)
DEPTH = 3
TRAINING_SEED = 731
REPEAT_SEED = 732
SETTINGS = {}


def configure_experiment(name, data_dir=None, results_dir=None, models_dir=None, **settings):
    global RESULTS, DATA_DIR, MODEL_DIR, SAMPLE_COUNTS, WIDTHS, DEPTH, SETTINGS
    if not name or '/' in name or name in ('.', '..'):
        raise ValueError('Experiment name must be a single directory name')
    RESULTS, DATA_DIR, MODEL_DIR = (results_dir or f'results/{name}', data_dir or f'data/{name}',
                                   models_dir or f'models/{name}')
    SETTINGS = {'device': 'cpu', 'batch_size': 256, 'times_per_sample': 16,
                'learning_rate': 0.002, 'eval_batch_size': 4096, 'threads': 1,
                'fine_Nt': None, 'refinement_samples': 16, 'preprocessing': 'standard'}
    SAMPLE_COUNTS = tuple(settings.pop('sample_counts', (256, 1024, 2048)))
    WIDTHS = tuple(settings.pop('widths', (64, 128)))
    DEPTH = settings.pop('depth', 3)
    SETTINGS.update(settings)
    for key in ('batch_size', 'eval_batch_size', 'threads', 'refinement_samples'):
        positive_integer(SETTINGS[key], key)
    for value in (*SAMPLE_COUNTS, *WIDTHS, DEPTH):
        positive_integer(value, 'sample count/width/depth')
    if SETTINGS['learning_rate'] <= 0 or SETTINGS['times_per_sample'] < 0:
        raise ValueError('Require positive learning rate and nonnegative times_per_sample')


configure_experiment('d3_pilot')


def restore_training_settings(protocol):
    global DEPTH
    DEPTH = protocol['depth']
    for key in ('batch_size', 'times_per_sample', 'learning_rate', 'preprocessing'):
        if key in protocol:
            SETTINGS[key] = protocol[key]


def write_json(name, data):
    path = artifact_path(f'{RESULTS}/{name}', write=True)
    with path.open('w') as file:
        json.dump(data, file, indent=2)
        file.write('\n')


def value_metrics(predictions, truth):
    errors = predictions - truth
    d = truth.shape[1]
    # Sum_{x != y}(e_y-e_x)^2 = 2*d*sum_x(e_x-mean(e))^2.
    # This avoids a samples x d x d x times allocation.
    centered = errors - errors.mean(axis=1, keepdims=True)
    difference_rmse = np.sqrt(2 * d / (d - 1) * np.mean(centered**2)) if d > 1 else 0.
    relative = np.linalg.norm(errors.reshape(len(errors), -1), axis=1) / np.maximum(
        np.linalg.norm(truth.reshape(len(truth), -1), axis=1), 1e-15)
    return {
        'u_mae': float(np.mean(np.abs(errors))),
        'u_rmse': float(np.sqrt(np.mean(errors**2))),
        'u_relative_l2': float(np.linalg.norm(errors.ravel()) / np.linalg.norm(truth.ravel())),
        'u_p95_absolute_error': float(np.quantile(np.abs(errors), 0.95)),
        'u_max_error': float(np.max(np.abs(errors))),
        'value_difference_rmse': float(difference_rmse),
        'trajectory_relative_l2_median': float(np.median(relative)),
        'trajectory_relative_l2_p95': float(np.quantile(relative, 0.95)),
        'trajectory_relative_l2_max': float(np.max(relative)),
        'terminal_rmse': float(np.sqrt(np.mean(errors[:, :, -1]**2))),
        't0_rmse': float(np.sqrt(np.mean(errors[:, :, 0]**2))),
    }


def train_candidate(pool, validation, samples, width, seed, epochs, preprocessing='standard',
                    prepared_data=None, epoch_callback=None):
    init_data, flow_data, _, metadata = pool
    d, T = metadata['model']['d'], metadata['model']['T']
    if samples > len(init_data) or validation[3]['model']['d'] != d or validation[3]['model']['T'] != T:
        raise ValueError('Training count or validation dimensions/horizon do not match')
    if prepared_data is None:
        X_train, y_train = sample_times(init_data[:samples], flow_data[:samples],
                                        T=T, times_per_sample=SETTINGS['times_per_sample'], seed=4100)
        X_val, y_val = sample_times(validation[0], validation[1], T=T,
                                   times_per_sample=SETTINGS['times_per_sample'], seed=4101)
    else:
        X_train, y_train, X_val, y_val = prepared_data
        saved_times = metadata['model']['Nt'] + 1
        count = min(SETTINGS['times_per_sample'], saved_times) or saved_times
        if len(X_train) != samples * count or len(X_val) != len(validation[0]) * count:
            raise ValueError('Prepared training rows do not match the requested trajectory/time counts')
    torch.manual_seed(seed)
    operator = MFGOperator(input_dim=4*d+1, architecture=DEPTH * [width], output_dim=d,
                           learning_rate=SETTINGS['learning_rate'], device=SETTINGS['device'], preprocessing=preprocessing,
                           horizon=metadata['model']['T'])
    operator.set_data(X_train, y_train, X_val, y_val, batch_size=SETTINGS['batch_size'], random_state=seed)
    operator.metadata = {
        'dataset': metadata,
        'training': {'seed': seed, 'epochs': epochs, 'batch_size': SETTINGS['batch_size'],
                     'times_per_sample': SETTINGS['times_per_sample'], 'device': str(operator.device),
                     'time_sampling_seed': 4100, 'samples': samples,
                     'validation_dataset': f'{DATA_DIR}/validation.npz',
                     'preprocessing': preprocessing,
                     'train_indices': list(range(samples))},
    }
    name = f'n{samples}_w{width}_seed{seed}'
    if preprocessing != 'standard':
        name += f'_{preprocessing}'
    print(f'Training {name}: {len(X_train)} time-labelled rows, {epochs} epochs', flush=True)
    if epoch_callback is not None:
        epoch_callback(0, operator)
    start = time.perf_counter()
    operator.train(epochs=epochs, progress=False, epoch_callback=epoch_callback)
    training_seconds = time.perf_counter() - start
    predictions = predict_flows(operator, validation[0], np.linspace(0, T, validation[1].shape[-1]),
                                batch_size=SETTINGS['eval_batch_size'])
    metrics = value_metrics(predictions, validation[1])
    operator.metadata['validation_metrics'] = metrics
    checkpoint = f'{MODEL_DIR}/{name}.pt'
    operator.save_model(checkpoint)
    result = {
        'name': name, 'training_samples': samples, 'width': width, 'depth': DEPTH,
        'preprocessing': preprocessing, 'd': d, 'device': str(operator.device),
        'seed': seed, 'parameters': sum(p.numel() for p in operator.model.parameters()),
        'training_seconds': training_seconds, 'checkpoint': checkpoint, 'validation': metrics,
        'training_rmse': float(np.sqrt(np.mean((operator.predict(X_train, SETTINGS['eval_batch_size']) - y_train)**2))),
        'initial_train_loss': operator.history['train_loss'][0],
        'final_train_loss': operator.history['train_loss'][-1],
        'final_validation_loss': operator.history['test_loss'][-1],
    }
    print(json.dumps(result), flush=True)
    return result


def train_study(epochs=300):
    torch.set_num_threads(SETTINGS['threads'])
    pool = load_dataset(f'{DATA_DIR}/train_pool.npz')
    validation = load_dataset(f'{DATA_DIR}/validation.npz')
    if len(pool[0]) < max(SAMPLE_COUNTS):
        raise ValueError('Training pool is smaller than the largest requested sample count')
    # Exact overlap would invalidate the holdout, even if introduced accidentally.
    if set(map(tuple, pool[0])) & set(map(tuple, validation[0])):
        raise ValueError('Training and validation samples overlap')
    protocol = {
        'd': pool[3]['model']['d'], 'Nt': pool[3]['model']['Nt'], 'T': pool[3]['model']['T'],
        'integration_Nt': integration_model_args(pool[3])['Nt'], 'sample_counts': list(SAMPLE_COUNTS),
        'widths': list(WIDTHS), 'depth': DEPTH, 'epochs': epochs,
        'batch_size': SETTINGS['batch_size'], 'times_per_sample': SETTINGS['times_per_sample'],
        'learning_rate': SETTINGS['learning_rate'], 'preprocessing': SETTINGS['preprocessing'],
        'weight_decay': 0.01, 'optimizer': 'AdamW', 'loss': 'SmoothL1',
        'scheduler': 'CosineAnnealingLR', 'device': SETTINGS['device'], 'threads': SETTINGS['threads'],
        'training_seed': TRAINING_SEED, 'repeat_seed': REPEAT_SEED,
        'validation_samples': len(validation[0]), 'data_dir': str(DATA_DIR), 'models_dir': str(MODEL_DIR),
        'dataset': pool[3], 'python': platform.python_version(),
        'platform': platform.platform(), 'torch': str(torch.__version__),
        'numpy': np.__version__, 'selection': 'lowest full-grid validation RMSE among primary runs',
    }
    write_json('protocol.json', protocol)
    results = []
    for samples in SAMPLE_COUNTS:
        for width in WIDTHS:
            results.append(train_candidate(pool, validation, samples, width, TRAINING_SEED, epochs,
                                            preprocessing=SETTINGS['preprocessing']))
            write_json('training_results.json', results)
    best = min(results, key=lambda row: row['validation']['u_rmse'])
    write_json('selection.json', {'best_primary_run': best['name'], 'checkpoint': best['checkpoint'],
                                  'reason': 'Lowest validation RMSE; test set not evaluated yet.'})
    # A second optimization seed checks whether the selected configuration is repeatable.
    results.append(train_candidate(pool, validation, best['training_samples'], best['width'],
                                   REPEAT_SEED, epochs, preprocessing=SETTINGS['preprocessing']))
    write_json('training_results.json', results)


def evaluate_study(memory_guard=None):
    torch.set_num_threads(SETTINGS['threads'])
    with artifact_path(f'{RESULTS}/training_results.json').open() as file:
        rows = json.load(file)
    extra_path = artifact_path(f'{RESULTS}/normalization_training_results.json')
    if extra_path.exists():
        with extra_path.open() as file:
            rows += json.load(file)
    with artifact_path(f'{RESULTS}/selection.json').open() as file:
        selection = json.load(file)
    init_data, flow_data, mu_data, metadata = load_dataset(f'{DATA_DIR}/test.npz')
    for name in ('train_pool', 'validation'):
        other, _ = load_dataset_inputs(f'{DATA_DIR}/{name}.npz')
        if set(map(tuple, other)) & set(map(tuple, init_data)):
            raise ValueError(f'Test set overlaps {name}')
    model = QuadModel('pilot_test', **integration_model_args(metadata))
    output_Nt = metadata['model']['Nt']
    times = np.linspace(0, model.T, output_Nt + 1)
    for row in rows:
        if memory_guard is not None:
            memory_guard.check(f'evaluate seed {row["seed"]}', force=True)
        row.setdefault('preprocessing', 'standard')
        operator = MFGOperator.from_checkpoint(row['checkpoint'], device=SETTINGS['device'])
        start = time.perf_counter()
        predictions = predict_flows(operator, init_data, times, SETTINGS['eval_batch_size'])
        row['prediction_seconds'] = time.perf_counter() - start
        predicted_mus = predict_populations(operator, init_data, model, output_Nt, SETTINGS['eval_batch_size'],
                                             predictions if model.Nt == output_Nt else None)
        mu_errors = predicted_mus - mu_data
        metrics = value_metrics(predictions, flow_data)
        metrics.update({
            'mu_mae': float(np.mean(np.abs(mu_errors))),
            'mu_rmse': float(np.sqrt(np.mean(mu_errors**2))),
            'mu_max_error': float(np.max(np.abs(mu_errors))),
            'mass_error': float(np.max(np.abs(predicted_mus.sum(axis=1) - 1))),
            'minimum_population': float(np.min(predicted_mus)),
            'terminal_residual': float(np.max(np.abs(
                predictions[:, :, -1] - init_data[:, :model.d] - predicted_mus[:, :, -1]))),
        })
        row['test'] = metrics
        np.savez_compressed(artifact_path(f'{RESULTS}/{row["name"]}_predictions.npz', write=True),
                            predictions=predictions, predicted_mus=predicted_mus)
        recommended = selection.get('recommended_run', selection['best_primary_run'])
        if row['name'] in (selection['best_primary_run'], recommended):
            result = {'init_data': init_data, 'flow_data': flow_data, 'mu_data': mu_data,
                      'predictions': predictions, 'predicted_mus': predicted_mus, 'times': times,
                      'u_mae_by_time': np.mean(np.abs(predictions - flow_data), axis=(0, 1)),
                      'u_mae_by_state': np.mean(np.abs(predictions - flow_data), axis=(0, 2)),
                      'metrics': metrics}
            if row['name'] == selection['best_primary_run']:
                save_validation(f'{RESULTS}/best_validation.npz', result,
                                 {'dataset': metadata, 'selection': selection})
            if row['name'] == recommended:
                save_validation(f'{RESULTS}/recommended_validation.npz', result,
                                 {'dataset': metadata, 'selection': selection})
        print(f'Test {row["name"]}: ' + json.dumps(metrics), flush=True)
    write_json('results.json', rows)
    columns = ['name', 'preprocessing', 'training_samples', 'width', 'depth', 'parameters', 'training_seconds',
               'u_rmse', 'u_relative_l2', 'u_mae', 'u_max_error', 'trajectory_relative_l2_p95',
               'terminal_rmse', 'value_difference_rmse', 'mu_rmse', 'mu_max_error']
    with artifact_path(f'{RESULTS}/results.csv', write=True).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key in row else row['test'][key] for key in columns})


def confirm_smallest_successful():
    """Repeat the cheapest configuration below the provisional 1% validation target."""
    torch.set_num_threads(SETTINGS['threads'])
    with artifact_path(f'{RESULTS}/training_results.json').open() as file:
        rows = json.load(file)
    with artifact_path(f'{RESULTS}/protocol.json').open() as file:
        protocol = json.load(file)
    restore_training_settings(protocol)
    candidates = [row for row in rows if row['seed'] == TRAINING_SEED
                  and row['validation']['u_relative_l2'] < 0.01]
    if not candidates:
        protocol['small_configuration_confirmation'] = {'target_validation_relative_l2': 0.01,
                                                        'result': 'No primary model met the target'}
        write_json('protocol.json', protocol)
        print('No primary configuration met the 1% validation target', flush=True)
        return
    chosen = min(candidates, key=lambda row: (row['training_samples'], row['parameters']))
    repeat_name = f'n{chosen["training_samples"]}_w{chosen["width"]}_seed{REPEAT_SEED}'
    preprocessing = chosen.get('preprocessing', 'standard')
    if preprocessing != 'standard':
        repeat_name += f'_{preprocessing}'
    if not any(row['name'] == repeat_name for row in rows):
        pool = load_dataset(f'{DATA_DIR}/train_pool.npz')
        validation = load_dataset(f'{DATA_DIR}/validation.npz')
        rows.append(train_candidate(pool, validation, chosen['training_samples'], chosen['width'],
                                    REPEAT_SEED, protocol['epochs'], preprocessing=preprocessing))
        write_json('training_results.json', rows)
    protocol['small_configuration_confirmation'] = {
        'target_validation_relative_l2': 0.01, 'primary_run': chosen['name'],
        'repeat_run': repeat_name, 'selection_uses_test_results': False}
    write_json('protocol.json', protocol)


def normalization_study():
    """Compare preprocessing at fixed sample count, architecture, and training budget."""
    torch.set_num_threads(SETTINGS['threads'])
    pool = load_dataset(f'{DATA_DIR}/train_pool.npz')
    validation = load_dataset(f'{DATA_DIR}/validation.npz')
    with artifact_path(f'{RESULTS}/training_results.json').open() as file:
        baseline = json.load(file)
    with artifact_path(f'{RESULTS}/protocol.json').open() as file:
        protocol = json.load(file)
    restore_training_settings(protocol)
    samples, width = max(protocol['sample_counts']), max(protocol['widths'])
    extra = []
    for mode, seed in (('none', TRAINING_SEED), ('center_costs', TRAINING_SEED),
                       ('center_costs', REPEAT_SEED), ('standard', REPEAT_SEED)):
        if any(row['training_samples'] == samples and row['width'] == width
               and row['seed'] == seed and row.get('preprocessing', 'standard') == mode
               for row in baseline):
            continue
        extra.append(train_candidate(pool, validation, samples, width, seed, protocol['epochs'],
                                      preprocessing=mode))
        write_json('normalization_training_results.json', extra)
    primary = [row for row in baseline + extra if row['seed'] == TRAINING_SEED]
    recommended = min(primary, key=lambda row: row['validation']['u_rmse'])
    with artifact_path(f'{RESULTS}/selection.json').open() as file:
        selection = json.load(file)
    selection.update({'recommended_run': recommended['name'],
                       'recommended_checkpoint': recommended['checkpoint'],
                       'preprocessing_selection': 'Lowest validation RMSE across primary-seed grid and ablations; no test results used'})
    write_json('selection.json', selection)
    protocol['normalization_study'] = {'training_samples': samples, 'width': width,
                                       'modes': ['none', 'standard', 'center_costs'],
                                       'seeds': {'none': [TRAINING_SEED],
                                                  'standard': [TRAINING_SEED, REPEAT_SEED],
                                                  'center_costs': [TRAINING_SEED, REPEAT_SEED]}}
    write_json('protocol.json', protocol)


def check_refinement():
    init_data, flow_data, mu_data, metadata = load_dataset(f'{DATA_DIR}/validation.npz')
    samples = min(SETTINGS['refinement_samples'], len(init_data))
    args = integration_model_args(metadata)
    base_Nt, output_Nt = args['Nt'], metadata['model']['Nt']
    values, populations = {base_Nt: flow_data[:samples]}, {base_Nt: mu_data[:samples]}
    grids = (base_Nt, 2*base_Nt, 4*base_Nt)
    for Nt in grids[1:]:
        model = QuadModel('refinement', **dict(args, Nt=Nt))
        solver = dict(metadata['solver'], tol=min(1e-9, metadata['solver']['tol']))
        u, mu = generate_flows(init_data[:samples], model, **solver, progress=False, output_Nt=output_Nt)
        values[Nt], populations[Nt] = u, mu
    result = {'samples': samples, 'validation_seed': metadata['sampling']['seed'], 'comparisons': []}
    for coarse, fine in ((grids[0], grids[1]), (grids[1], grids[2]), (grids[0], grids[2])):
        u_error = values[coarse] - values[fine]
        mu_error = populations[coarse] - populations[fine]
        result['comparisons'].append({
            'coarse_Nt': coarse, 'fine_Nt': fine,
            'u_rmse': float(np.sqrt(np.mean(u_error**2))),
            'u_max_error': float(np.max(np.abs(u_error))),
            'mu_rmse': float(np.sqrt(np.mean(mu_error**2))),
            'mu_max_error': float(np.max(np.abs(mu_error))),
        })
    write_json('refinement.json', result)
    print(json.dumps(result, indent=2), flush=True)


def evaluate_fine_grid():
    """Check the selected model on a finer, independently solved test subset."""
    torch.set_num_threads(SETTINGS['threads'])
    with artifact_path(f'{RESULTS}/selection.json').open() as file:
        selection = json.load(file)
    init_data, _, _, metadata = load_dataset(f'{DATA_DIR}/test.npz')
    init_data = init_data[:SETTINGS['refinement_samples']]
    operator = MFGOperator.from_checkpoint(selection.get('recommended_checkpoint', selection['checkpoint']),
                                          device=SETTINGS['device'])
    Nt = SETTINGS['fine_Nt'] or 4*integration_model_args(metadata)['Nt']
    model = QuadModel('fine_test', **integration_model_args(metadata, Nt=Nt))
    times = np.linspace(0, model.T, model.Nt + 1)
    solver = dict(metadata['solver'], tol=min(1e-9, metadata['solver']['tol']))
    flow_data, mu_data = generate_flows(init_data, model, **solver, progress=False)
    predictions = predict_flows(operator, init_data, times=times, batch_size=SETTINGS['eval_batch_size'])
    predicted_mus = predict_populations(operator, init_data, model, model.Nt, SETTINGS['eval_batch_size'], predictions)
    errors = predicted_mus - mu_data
    metrics = value_metrics(predictions, flow_data)
    metrics.update({'mu_rmse': float(np.sqrt(np.mean(errors**2))),
                    'mu_max_error': float(np.max(np.abs(errors))),
                    'mass_error': float(np.max(np.abs(predicted_mus.sum(axis=1) - 1))),
                    'minimum_population': float(np.min(predicted_mus))})
    save_validation(f'{RESULTS}/fine_grid_validation.npz',
                     {'init_data': init_data, 'flow_data': flow_data, 'mu_data': mu_data,
                      'predictions': predictions, 'predicted_mus': predicted_mus, 'times': times,
                      'metrics': metrics},
                     {'selection': selection, 'samples': len(init_data), 'Nt': model.Nt, 'tol': solver['tol'],
                      'test_seed': metadata['sampling']['seed']})
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['train', 'test', 'refinement', 'fine-test', 'confirm-small', 'normalization'], required=True)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--experiment', default='d3_pilot', help='Name of this run; use distinct names for different d/configurations')
    parser.add_argument('--data-dir', default=None, help='Directory containing train_pool.npz, validation.npz, test.npz')
    parser.add_argument('--results-dir', default=None)
    parser.add_argument('--models-dir', default=None)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps', 'auto'], default='cpu')
    parser.add_argument('--sample-counts', type=int, nargs='+', default=(256, 1024, 2048))
    parser.add_argument('--widths', type=int, nargs='+', default=(64, 128))
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=4096)
    parser.add_argument('--times-per-sample', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=0.002)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--fine-Nt', type=int, default=None)
    parser.add_argument('--refinement-samples', type=int, default=16)
    parser.add_argument('--preprocessing', choices=['standard', 'none', 'center_costs'], default='standard')
    args = parser.parse_args()
    settings = vars(args).copy()
    for key in ('stage', 'epochs', 'experiment'):
        settings.pop(key)
    if args.stage != 'train':
        protocol_path = artifact_path(f'{args.results_dir or "results/"+args.experiment}/protocol.json')
        if protocol_path.exists():
            protocol = json.loads(protocol_path.read_text())
            for key in ('data_dir', 'models_dir'):
                if settings[key] is None:
                    settings[key] = protocol.get(key)
    configure_experiment(args.experiment, **settings)
    if args.stage == 'train':
        train_study(epochs=args.epochs)
    elif args.stage == 'test':
        evaluate_study()
    elif args.stage == 'fine-test':
        evaluate_fine_grid()
    elif args.stage == 'confirm-small':
        confirm_smallest_successful()
    elif args.stage == 'normalization':
        normalization_study()
    else:
        check_refinement()


if __name__ == '__main__':
    main()
