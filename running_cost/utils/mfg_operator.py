import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import trange

from running_cost.utils.data import artifact_path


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

    def set_data(self, X_train, y_train, X_test, y_test, batch_size=64, random_state=42):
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
                torch.tensor((X - self.x_mean) / self.x_scale),
                torch.tensor((y - self.y_mean) / self.y_scale))

        generator = torch.Generator().manual_seed(random_state)
        self.train_loader = torch.utils.data.DataLoader(
            dataset(X_train, y_train), batch_size=batch_size, shuffle=True, generator=generator,
            pin_memory=self.device.type == 'cuda')
        self.test_loader = torch.utils.data.DataLoader(
            dataset(X_test, y_test), batch_size=batch_size, shuffle=False,
            pin_memory=self.device.type == 'cuda')

    def train(self, epochs, progress=True, epoch_callback=None, resume=False):
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError('epochs must be a positive integer')
        scheduler = self.scheduler(self.optimizer, T_max=epochs) if self.scheduler else None
        first_epoch = 0
        if resume:
            state = self.training_state
            if (state is None or state['epochs'] != epochs
                    or state['device_type'] != self.device.type
                    or state['training_rows'] != len(self.train_loader.dataset)
                    or state['batch_size'] != self.train_loader.batch_size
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
        t = trange(first_epoch, epochs, disable=not progress)
        for epoch in t:
            self.model.train()
            total_loss = 0.0
            for batch_X, batch_y in self.train_loader:
                batch_X = batch_X.to(self.device, non_blocking=self.device.type == 'cuda')
                batch_y = batch_y.to(self.device, non_blocking=self.device.type == 'cuda')
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(batch_X), batch_y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}')
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            if scheduler is not None:
                scheduler.step()
            train_loss = total_loss / (len(self.train_loader.dataset) * self.output_dim)
            test_loss = self.evaluate_test(verbose=False)
            self.history['train_loss'].append(train_loss)
            self.history['test_loss'].append(test_loss)
            self.training_state = {
                'epoch': epoch + 1, 'epochs': epochs, 'device_type': self.device.type,
                'training_rows': len(self.train_loader.dataset),
                'batch_size': self.train_loader.batch_size,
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
        total_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in self.test_loader:
                batch_X = batch_X.to(self.device, non_blocking=self.device.type == 'cuda')
                batch_y = batch_y.to(self.device, non_blocking=self.device.type == 'cuda')
                total_loss += self.criterion(self.model(batch_X), batch_y).item()
        avg_loss = total_loss / (len(self.test_loader.dataset) * self.output_dim)
        if not np.isfinite(avg_loss):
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
        with torch.no_grad():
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
