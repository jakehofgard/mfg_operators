"""Whole-test-set value and population evaluation for the RunPod experiments."""
import csv
import json
import time

import numpy as np
import torch

from running_cost.experiments.data import dataset_name, write_json
from running_cost.utils.data import artifact_path, load_dataset, load_dataset_inputs
from running_cost.utils.grids import integration_model_args
from running_cost.utils.mfg_operator import MFGOperator
from running_cost.utils.quadratic_model import QuadModel
from running_cost.validate_quad_operator import predict_flows, predict_populations, save_validation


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


def evaluate_study(name, device='cuda', threads=2, eval_batch_size=4096, memory_guard=None):
    results, data_dir = f'results/{name}', f'data/{dataset_name(name)}'
    torch.set_num_threads(threads)
    with artifact_path(f'{results}/training_results.json').open() as file:
        rows = json.load(file)
    with artifact_path(f'{results}/selection.json').open() as file:
        selection = json.load(file)
    init_data, flow_data, mu_data, metadata = load_dataset(f'{data_dir}/test.npz')
    for split in ('train_pool', 'validation'):
        other, _ = load_dataset_inputs(f'{data_dir}/{split}.npz')
        if set(map(tuple, other)) & set(map(tuple, init_data)):
            raise ValueError(f'Test set overlaps {split}')
    model = QuadModel('gpu_test', **integration_model_args(metadata))
    output_Nt = metadata['model']['Nt']
    times = np.linspace(0, model.T, output_Nt + 1)
    for row in rows:
        if memory_guard is not None:
            memory_guard.check(f'evaluate seed {row["seed"]}', force=True)
        row.setdefault('preprocessing', 'standard')
        operator = MFGOperator.from_checkpoint(row['checkpoint'], device=device)
        start = time.perf_counter()
        predictions = predict_flows(operator, init_data, times, eval_batch_size)
        row['prediction_seconds'] = time.perf_counter() - start
        predicted_mus = predict_populations(operator, init_data, model, output_Nt, eval_batch_size,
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
        np.savez_compressed(artifact_path(f'{results}/{row["name"]}_predictions.npz', write=True),
                            predictions=predictions, predicted_mus=predicted_mus)
        recommended = selection.get('recommended_run', selection['best_primary_run'])
        if row['name'] in (selection['best_primary_run'], recommended):
            result = {'init_data': init_data, 'flow_data': flow_data, 'mu_data': mu_data,
                      'predictions': predictions, 'predicted_mus': predicted_mus, 'times': times,
                      'u_mae_by_time': np.mean(np.abs(predictions - flow_data), axis=(0, 1)),
                      'u_mae_by_state': np.mean(np.abs(predictions - flow_data), axis=(0, 2)),
                      'metrics': metrics}
            if row['name'] == selection['best_primary_run']:
                save_validation(f'{results}/best_validation.npz', result,
                                 {'dataset': metadata, 'selection': selection})
            if row['name'] == recommended:
                save_validation(f'{results}/recommended_validation.npz', result,
                                 {'dataset': metadata, 'selection': selection})
        print(f'Test {row["name"]}: ' + json.dumps(metrics), flush=True)
    write_json(f'{results}/results.json', rows)
    columns = ['name', 'preprocessing', 'training_samples', 'width', 'depth', 'parameters', 'training_seconds',
               'u_rmse', 'u_relative_l2', 'u_mae', 'u_max_error', 'trajectory_relative_l2_p95',
               'terminal_rmse', 'value_difference_rmse', 'mu_rmse', 'mu_max_error']
    with artifact_path(f'{results}/results.csv', write=True).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key in row else row['test'][key] for key in columns})

