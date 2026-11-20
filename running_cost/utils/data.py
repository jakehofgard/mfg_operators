import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from running_cost.utils.grids import integration_model_args, positive_integer


ROOT = Path(__file__).resolve().parents[1]
FEATURE_ORDER = ['theta', 'c', 'b', 'mu_0']
SCHEMA_VERSION = 1


def artifact_path(path, write=False):
    """Relative artifact paths are relative to running_cost, not the working directory."""
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if write:
        if not path.is_relative_to(ROOT):
            raise ValueError('Output paths must be inside running_cost')
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def validate_init_data(init_data, d):
    init_data = np.asarray(init_data, dtype=float)
    if init_data.ndim != 2 or init_data.shape[1] != 4 * d or len(init_data) == 0:
        raise ValueError(f'init_data must have shape (samples, {4*d}) with samples > 0')
    if not np.isfinite(init_data).all():
        raise ValueError('init_data must be finite')
    if np.any(init_data[:, 2*d:3*d] <= 0):
        raise ValueError('Every b_y must be strictly positive')
    mu_0 = init_data[:, 3*d:]
    if np.any(mu_0 < 0) or not np.allclose(mu_0.sum(axis=1), 1., atol=1e-10, rtol=0):
        raise ValueError('Every mu_0 must be a probability vector')
    return init_data


def validate_dataset(init_data, flow_data, mu_data, metadata):
    if metadata.get('schema_version') != SCHEMA_VERSION or metadata.get('feature_order') != FEATURE_ORDER:
        raise ValueError('Unsupported dataset schema or feature order')
    d, Nt = metadata['model']['d'], metadata['model']['Nt']
    integration_model_args(metadata)
    init_data = validate_init_data(init_data, d)
    shape = (len(init_data), d, Nt + 1)
    for name, array in (('flow_data', flow_data), ('mu_data', mu_data)):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f'{name} must be finite and have shape {shape}')
    if np.min(mu_data) < -1e-10 or not np.allclose(mu_data.sum(axis=1), 1., atol=1e-9, rtol=0):
        raise ValueError('Population trajectories must remain probability vectors')
    if not np.allclose(mu_data[:, :, 0], init_data[:, 3*d:], atol=1e-10, rtol=0):
        raise ValueError('Population trajectories do not match mu_0')
    if not np.allclose(flow_data[:, :, -1], init_data[:, :d] + mu_data[:, :, -1], atol=1e-8, rtol=0):
        raise ValueError('Value trajectories do not satisfy the terminal condition')


def subsample_dataset(init_data, values, populations, metadata, output_Nt):
    """Restrict to shared times, retaining the actual solver grid in metadata."""
    output_Nt = positive_integer(output_Nt, 'output_Nt')
    saved_Nt = metadata['model']['Nt']
    if saved_Nt % output_Nt:
        raise ValueError('Output grid must divide the saved grid')
    integration_Nt = integration_model_args(metadata)['Nt']
    metadata = deepcopy(metadata)
    metadata['integration'] = {'Nt': integration_Nt, 'output_Nt': output_Nt,
                               'sampling': 'Exact restriction to shared grid points'}
    metadata['model']['Nt'] = output_Nt
    stride = saved_Nt // output_Nt
    return init_data, values[:, :, ::stride], populations[:, :, ::stride], metadata


def save_dataset(path, init_data, flow_data, mu_data, metadata):
    validate_dataset(init_data, flow_data, mu_data, metadata)
    path = artifact_path(path, write=True)
    if path.suffix != '.npz':
        raise ValueError('Dataset path must end in .npz')
    np.savez_compressed(path, init_data=init_data, flow_data=flow_data,
                        mu_data=mu_data, metadata=json.dumps(metadata))
    return path


def load_dataset(path):
    with np.load(artifact_path(path), allow_pickle=False) as data:
        required = {'init_data', 'flow_data', 'mu_data', 'metadata'}
        if not required.issubset(data.files):
            raise ValueError('Expected a running_cost dataset with named arrays and metadata')
        init_data, flow_data, mu_data = data['init_data'], data['flow_data'], data['mu_data']
        metadata = json.loads(str(data['metadata'].item()))
    validate_dataset(init_data, flow_data, mu_data, metadata)
    return init_data, flow_data, mu_data, metadata


def load_dataset_inputs(path):
    """Read only parameters and metadata, e.g. for split-overlap checks."""
    with np.load(artifact_path(path), allow_pickle=False) as data:
        init_data = data['init_data']
        metadata = json.loads(str(data['metadata'].item()))
    if metadata.get('schema_version') != SCHEMA_VERSION or metadata.get('feature_order') != FEATURE_ORDER:
        raise ValueError('Unsupported dataset schema or feature order')
    integration_model_args(metadata)
    return validate_init_data(init_data, metadata['model']['d']), metadata
