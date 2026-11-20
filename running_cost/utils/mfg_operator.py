import time
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import trange

from running_cost.utils.data import artifact_path


@contextmanager
def matmul_precision(device, precision):
    previous = torch.get_float32_matmul_precision()
    if device.type == 'cuda':
        torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        if device.type == 'cuda':
            torch.set_float32_matmul_precision(previous)


class TensorBatchLoader:
    """Batch resident tensors without Python collation or per-batch transfers.

    Legacy mode retains the CPU DataLoader order and RNG state. Fast mode uses
    a separate, checkpointed generator to shuffle on the resident device.
    """
    def __init__(self, dataset, batch_size, shuffle=False, generator=None, device_shuffle=False):
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        self.device_shuffle = device_shuffle

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # DataLoader draws a base seed even with num_workers=0 and shuffle=False.
        if not self.device_shuffle:
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        indices = None
        if self.shuffle:
            if self.device_shuffle:
                indices = torch.randperm(len(self.dataset), generator=self.generator,
                                         device=self.dataset.tensors[0].device)
            else:
                sampler = torch.utils.data.RandomSampler(self.dataset, generator=self.generator)
                indices = torch.tensor(list(sampler), dtype=torch.int64).to(self.dataset.tensors[0].device)
        for first in range(0, len(self.dataset), self.batch_size):
            stop = min(first + self.batch_size, len(self.dataset))
            if indices is None:
                yield tuple(tensor[first:stop] for tensor in self.dataset.tensors)
            else:
                yield tuple(tensor.index_select(0, indices[first:stop]) for tensor in self.dataset.tensors)


class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden=64, activation=nn.ReLU, norm=True, dropout=0.0):
        super().__init__()
        h = hidden or dim
        layers = [nn.Linear(dim, h)]
        if norm:
            layers.append(nn.LayerNorm(h))
        layers.append(activation())
        layers.append(nn.Linear(h, dim))
        self.net = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return x + self.dropout(self.net(x))


class ResNetMLP(nn.Module):
    def __init__(self, input_dim, output_dim, width=128, depth=4,
                 activation=nn.ReLU, dropout=0.0):
        super().__init__()
        self.in_layer = nn.Linear(input_dim, width)
        self.blocks = nn.Sequential(*[
            ResidualBlock(width, activation=activation, norm=True, dropout=dropout)
            for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(width)
        self.out_layer = nn.Linear(width, output_dim)

    def forward(self, x):
        x = F.relu(self.in_layer(x))
        return self.out_layer(self.out_norm(self.blocks(x)))


class MFGOperator:
    def __init__(self, input_dim, architecture, output_dim, resnet=False,
                 loss_function=None, optimizer=optim.AdamW,
                 scheduler=CosineAnnealingLR, learning_rate=8e-4, device='auto',
                 preprocessing='standard', horizon=1.0):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.architecture = architecture
        self.resnet = resnet
        self.learning_rate = learning_rate
        if preprocessing not in ('standard', 'none', 'center_costs', 'center_terminal'):
            raise ValueError('Unknown preprocessing mode')
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError('horizon must be positive and finite')
        if preprocessing == 'center_costs' and input_dim != 4 * output_dim + 1:
            raise ValueError('center_costs expects [theta, c, b, mu_0, t] inputs')
        if preprocessing == 'center_terminal' and input_dim != 2 * output_dim + 1:
            raise ValueError('center_terminal expects [theta, mu_0, t] inputs')
        self.preprocessing = preprocessing
        self.horizon = float(horizon)
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else (
                'mps' if torch.backends.mps.is_available() else 'cpu')
        self.device = torch.device(device)
        self.criterion = nn.SmoothL1Loss(reduction='sum') if loss_function is None else loss_function
        if resnet:
            self.model = ResNetMLP(input_dim, output_dim, **architecture).to(self.device)
        else:
            self.model = self._build_model().to(self.device)
        self.optimizer = optimizer(self.model.parameters(), lr=learning_rate)
        self.scheduler = scheduler
        self.x_mean = np.zeros(input_dim, dtype=np.float32)
        self.x_scale = np.ones(input_dim, dtype=np.float32)
        self.y_mean = np.zeros(output_dim, dtype=np.float32)
        self.y_scale = np.ones(output_dim, dtype=np.float32)
        self.history = {'train_loss': [], 'test_loss': []}
        self.metadata = {}
        self.training_state = None
        self.training_config = {'compile_mode': 'none', 'fused_optimizer': False,
                                'matmul_precision': 'highest', 'loss_reference_batch_size': None}
        self._compiled_loss = None
        self.best_validation = None

    def configure_training(self, compile_mode='none', fused_optimizer=False,
                           precision='highest', loss_reference_batch_size=None):
        """Configure a fresh/restored fit; inference always uses the original module."""
        if compile_mode not in ('none', 'reduce-overhead', 'max-autotune') or precision not in ('highest', 'high'):
            raise ValueError('Unknown compilation or matmul precision mode')
        if loss_reference_batch_size is not None and loss_reference_batch_size <= 0:
            raise ValueError('loss_reference_batch_size must be positive')
        if self.optimizer.state:
            raise ValueError('Configure acceleration before starting/resuming training')
        if fused_optimizer:
            if self.device.type != 'cuda' or type(self.optimizer) is not optim.AdamW:
                raise ValueError('Fused training requires CUDA and AdamW')
            self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                         weight_decay=self.optimizer.defaults['weight_decay'], fused=True)
        self.training_config = {'compile_mode': compile_mode, 'fused_optimizer': fused_optimizer,
                                'matmul_precision': precision,
                                'loss_reference_batch_size': loss_reference_batch_size}
        self._compiled_loss = None if compile_mode == 'none' else torch.compile(
            self._training_loss, mode=compile_mode, dynamic=False)

    def _training_loss(self, X, y):
        loss = self.criterion(self.model(X), y)
        reference = self.training_config['loss_reference_batch_size']
        # Retain the old gradient scale at batch size 256, independently of the
        # new batch size (and of a short final batch). Reports still use raw loss.
        gradient_loss = loss if reference is None else loss * (reference / len(X))
        return loss, gradient_loss

    def select_best_model(self):
        if self.best_validation is None:
            raise ValueError('No validation checkpoint is available')
        self.model.load_state_dict(self.best_validation['model_state_dict'])
        self.metadata['checkpoint_selection'] = {key: self.best_validation[key] for key in ('epoch', 'rmse')}
        # The optimizer in the final-epoch state no longer matches these weights.
        self.training_state = None

    def _build_model(self):
        layers = []
        input_dim = self.input_dim
        for hidden_units in self.architecture:
            linear = nn.Linear(input_dim, hidden_units)
            nn.init.xavier_uniform_(linear.weight)
            layers.extend([linear, nn.ReLU()])
            input_dim = hidden_units
        final_linear = nn.Linear(input_dim, self.output_dim)
        nn.init.xavier_uniform_(final_linear.weight)
        layers.append(final_linear)
        return nn.Sequential(*layers)

    def _cost_coordinates(self, X):
        """Remove common cost offsets exactly; they do not affect optimal rates."""
        if self.preprocessing not in ('center_costs', 'center_terminal'):
            return X, np.zeros(X.shape[:-1] + (1,), dtype=np.float32)
        d = self.output_dim
        theta_mean = X[..., :d].mean(axis=-1, keepdims=True)
        centered = X.copy()
        centered[..., :d] -= theta_mean
        # A restricted-input model must not recover omitted costs via its offset.
        if self.preprocessing == 'center_terminal':
            return centered, theta_mean
        c_mean = X[..., d:2*d].mean(axis=-1, keepdims=True)
        offset = theta_mean + (self.horizon - X[..., -1:]) * c_mean
        centered[..., d:2*d] -= c_mean
        return centered, offset

    def set_data(self, X_train, y_train, X_test, y_test, batch_size=64, random_state=42,
                 resident_data=False, device_shuffle=False):
        if device_shuffle and not resident_data:
            raise ValueError('Device shuffling requires resident tensors')
        arrays = [np.asarray(array, dtype=np.float32) for array in (X_train, y_train, X_test, y_test)]
        X_train, y_train, X_test, y_test = arrays
        for X, y in ((X_train, y_train), (X_test, y_test)):
            if (X.ndim != 2 or X.shape[1] != self.input_dim or len(X) == 0
                    or y.shape != (len(X), self.output_dim)
                    or not np.isfinite(X).all() or not np.isfinite(y).all()):
                raise ValueError('Training and validation arrays have invalid shapes or values')
        X_train, train_offset = self._cost_coordinates(X_train)
        X_test, test_offset = self._cost_coordinates(X_test)
        y_train, y_test = y_train - train_offset, y_test - test_offset
        if self.preprocessing == 'none':
            self.x_mean, self.x_scale = np.zeros(self.input_dim, dtype=np.float32), np.ones(self.input_dim, dtype=np.float32)
            self.y_mean, self.y_scale = np.zeros(self.output_dim, dtype=np.float32), np.ones(self.output_dim, dtype=np.float32)
        else:
            self.x_mean, self.x_scale = X_train.mean(axis=0), X_train.std(axis=0)
            self.y_mean, self.y_scale = y_train.mean(axis=0), y_train.std(axis=0)
            self.x_scale[self.x_scale < 1e-6] = 1.
            self.y_scale[self.y_scale < 1e-6] = 1.

        def dataset(X, y):
            return torch.utils.data.TensorDataset(
                torch.tensor((X - self.x_mean) / self.x_scale,
                             device=self.device if resident_data else 'cpu'),
                torch.tensor((y - self.y_mean) / self.y_scale,
                             device=self.device if resident_data else 'cpu'))

        generator = torch.Generator(device=self.device if device_shuffle else 'cpu').manual_seed(random_state)
        loader = TensorBatchLoader if resident_data else torch.utils.data.DataLoader
        options = {'device_shuffle': device_shuffle} if resident_data else {'pin_memory': self.device.type == 'cuda'}
        self.train_loader = loader(
            dataset(X_train, y_train), batch_size=batch_size, shuffle=True, generator=generator,
            **options)
        self.test_loader = loader(
            dataset(X_test, y_test), batch_size=batch_size, shuffle=False,
            **options)

    def train(self, epochs, progress=True, epoch_callback=None, resume=False,
              batch_callback=None, log_every_seconds=10., select_best=False):
        with matmul_precision(self.device, self.training_config['matmul_precision']):
            return self._train(epochs, progress, epoch_callback, resume,
                               batch_callback, log_every_seconds, select_best)

    def _train(self, epochs, progress, epoch_callback, resume,
               batch_callback, log_every_seconds, select_best):
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError('epochs must be a positive integer')
        if not np.isfinite(log_every_seconds) or log_every_seconds <= 0:
            raise ValueError('log_every_seconds must be positive and finite')
        scheduler = self.scheduler(self.optimizer, T_max=epochs) if self.scheduler else None
        first_epoch = 0
        if resume:
            state = self.training_state
            if (state is None or state['epochs'] != epochs
                    or state['device_type'] != self.device.type
                    or state['training_rows'] != len(self.train_loader.dataset)
                    or state['batch_size'] != self.train_loader.batch_size
                    or state.get('training_config', self.training_config) != self.training_config
                    or state.get('device_shuffle', False) != getattr(self.train_loader, 'device_shuffle', False)
                    or state.get('select_best', False) != select_best
                    or state['epoch'] != len(self.history['train_loss'])
                    or state['epoch'] != len(self.history['test_loss'])):
                raise ValueError('Resume state does not match the training protocol')
            self.optimizer.load_state_dict(state['optimizer'])
            if scheduler is not None:
                scheduler.load_state_dict(state['scheduler'])
            self.train_loader.generator.set_state(state['shuffle_rng'])
            torch.set_rng_state(state['cpu_rng'])
            if self.device.type == 'cuda':
                if len(state['cuda_rng']) != torch.cuda.device_count():
                    raise ValueError('Resume requires the same number of visible CUDA devices')
                torch.cuda.set_rng_state_all(state['cuda_rng'])
            first_epoch = state['epoch']
            self.best_validation = state.get('best_validation')
        t = trange(first_epoch, epochs, disable=not progress)
        mark_step = getattr(getattr(torch, 'compiler', None), 'cudagraph_mark_step_begin', None)
        for epoch in t:
            self.model.train()
            cuda = self.device.type == 'cuda'
            # Match Python's double-precision accumulation without synchronizing
            # CUDA for every loss.item() or isfinite(loss) conditional.
            total_loss = torch.zeros((), dtype=torch.float64, device=self.device) if cuda else 0.
            epoch_started = last_report = time.perf_counter()
            rows = 0
            for batch, (batch_X, batch_y) in enumerate(self.train_loader, start=1):
                batch_X = batch_X.to(self.device, non_blocking=self.device.type == 'cuda')
                batch_y = batch_y.to(self.device, non_blocking=self.device.type == 'cuda')
                self.optimizer.zero_grad()
                if self._compiled_loss is not None and mark_step is not None:
                    mark_step()
                loss, gradient_loss = (self._compiled_loss or self._training_loss)(batch_X, batch_y)
                if not cuda and not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}')
                gradient_loss.backward()
                self.optimizer.step()
                rows += len(batch_X)
                report = batch_callback is not None and (
                    batch == 1 or batch == len(self.train_loader)
                    or time.perf_counter() - last_report >= log_every_seconds)
                if cuda:
                    total_loss.add_(loss.detach())
                    # Bounded checks still reject non-finite runs before any
                    # epoch checkpoint. Progress reports synchronize here too.
                    if report or batch == 1 or batch % 100 == 0 or batch == len(self.train_loader):
                        loss_value = total_loss.item()
                        if not np.isfinite(loss_value):
                            raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}, batch {batch}')
                else:
                    total_loss += loss.item()
                    loss_value = total_loss
                if report:
                    batch_callback({'epoch': epoch + 1, 'epochs': epochs,
                                    'batch': batch, 'batches': len(self.train_loader),
                                    'rows': rows, 'training_rows': len(self.train_loader.dataset),
                                    'train_loss': loss_value / (rows * self.output_dim),
                                    'epoch_seconds': time.perf_counter() - epoch_started}, self)
                    last_report = time.perf_counter()
            if scheduler is not None:
                scheduler.step()
            train_loss = loss_value / (len(self.train_loader.dataset) * self.output_dim)
            test_loss = self.evaluate_test(verbose=False)
            self.history['train_loss'].append(train_loss)
            self.history['test_loss'].append(test_loss)
            if select_best:
                self.history.setdefault('validation_rmse', []).append(self.validation_rmse)
                if self.best_validation is None or self.validation_rmse < self.best_validation['rmse']:
                    self.best_validation = {
                        'epoch': epoch + 1, 'rmse': self.validation_rmse,
                        'model_state_dict': {key: value.detach().cpu().clone()
                                             for key, value in self.model.state_dict().items()}}
            self.training_state = {
                'epoch': epoch + 1, 'epochs': epochs, 'device_type': self.device.type,
                'training_rows': len(self.train_loader.dataset),
                'batch_size': self.train_loader.batch_size,
                'training_config': self.training_config.copy(), 'select_best': select_best,
                'device_shuffle': getattr(self.train_loader, 'device_shuffle', False),
                'best_validation': self.best_validation,
                'optimizer': self.optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                'shuffle_rng': self.train_loader.generator.get_state(),
                'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [],
            }
            if epoch_callback is not None:
                epoch_callback(epoch + 1, self)
            t.set_description(f'Epoch {epoch + 1}/{epochs}, Train: {train_loss:.5f}, Test: {test_loss:.5f}')
        return self.history

    def evaluate_test(self, verbose=True):
        self.model.eval()
        cuda = self.device.type == 'cuda'
        total_loss = torch.zeros((), dtype=torch.float64, device=self.device) if cuda else 0.
        accumulation_dtype = torch.float32 if self.device.type == 'mps' else torch.float64
        squared_error = torch.zeros((), dtype=accumulation_dtype, device=self.device)
        y_scale = torch.as_tensor(self.y_scale, device=self.device)
        with torch.no_grad(), matmul_precision(self.device, 'highest'):
            for batch_X, batch_y in self.test_loader:
                batch_X = batch_X.to(self.device, non_blocking=self.device.type == 'cuda')
                batch_y = batch_y.to(self.device, non_blocking=self.device.type == 'cuda')
                predictions = self.model(batch_X)
                loss = self.criterion(predictions, batch_y)
                squared_error.add_(((predictions - batch_y) * y_scale).square().sum(dtype=accumulation_dtype))
                if cuda:
                    total_loss.add_(loss)
                else:
                    total_loss += loss.item()
        if cuda:
            total_loss = total_loss.item()
        avg_loss = total_loss / (len(self.test_loader.dataset) * self.output_dim)
        self.validation_rmse = float(np.sqrt(squared_error.item() / (len(self.test_loader.dataset) * self.output_dim)))
        if not np.isfinite([avg_loss, self.validation_rmse]).all():
            raise RuntimeError('Non-finite validation loss')
        if verbose:
            units = 'physical targets' if self.preprocessing == 'none' else 'normalized targets'
            print(f'Test loss ({units}): {avg_loss:.6f}')
        return avg_loss

    def predict(self, X, batch_size=4096):
        X = np.asarray(X)
        if X.ndim not in (1, 2) or X.shape[-1] != self.input_dim or not np.isfinite(X).all():
            raise ValueError(f'Prediction input must be finite with last dimension {self.input_dim}')
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        single = X.ndim == 1
        X = X[None, :] if single else X
        result = np.empty((len(X), self.output_dim), dtype=np.float32)
        self.model.eval()
        with torch.no_grad(), matmul_precision(self.device, 'highest'):
            for first in range(0, len(X), batch_size):
                stop = min(first + batch_size, len(X))
                batch, offset = self._cost_coordinates(np.asarray(X[first:stop], dtype=np.float32))
                X_tensor = torch.tensor((batch - self.x_mean) / self.x_scale).to(self.device)
                predictions = self.model(X_tensor).cpu().numpy()
                result[first:stop] = predictions * self.y_scale + self.y_mean + offset
        return result[0] if single else result

    def save_model(self, path, include_training_state=False):
        path = artifact_path(path, write=True)
        checkpoint = {
            'checkpoint_version': 1,
            'input_dim': self.input_dim, 'output_dim': self.output_dim,
            'architecture': self.architecture, 'resnet': self.resnet,
            'preprocessing': self.preprocessing, 'horizon': self.horizon,
            'learning_rate': self.learning_rate, 'model_state_dict': self.model.state_dict(),
            'normalization': {name: torch.tensor(getattr(self, name))
                              for name in ('x_mean', 'x_scale', 'y_mean', 'y_scale')},
            'metadata': self.metadata, 'history': self.history,
        }
        if include_training_state:
            if self.training_state is None:
                raise ValueError('No completed epoch is available to checkpoint')
            checkpoint['training_state'] = self.training_state
        torch.save(checkpoint, path)
        return path

    @classmethod
    def from_checkpoint(cls, path, device='auto'):
        checkpoint = torch.load(artifact_path(path), map_location='cpu', weights_only=True)
        if checkpoint.get('checkpoint_version') != 1:
            raise ValueError('Unsupported checkpoint format')
        operator = cls(input_dim=checkpoint['input_dim'], output_dim=checkpoint['output_dim'],
                       architecture=checkpoint['architecture'], resnet=checkpoint['resnet'],
                       learning_rate=checkpoint['learning_rate'], device=device,
                       preprocessing=checkpoint.get('preprocessing', 'standard'),
                       horizon=checkpoint.get('horizon', 1.0))
        operator.model.load_state_dict(checkpoint['model_state_dict'])
        for name, value in checkpoint['normalization'].items():
            setattr(operator, name, value.numpy())
        operator.metadata = checkpoint['metadata']
        operator.history = checkpoint['history']
        operator.training_state = checkpoint.get('training_state')
        operator.model.eval()
        return operator
