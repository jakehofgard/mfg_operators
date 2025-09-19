import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import trange
from sklearn.model_selection import train_test_split

class MFGOperator:
    def __init__(
            self, 
            input_dim, 
            architecture, 
            output_dim,
            loss_function=nn.MSELoss(reduction='sum'),
            activation = nn.ReLU(),
            optimizer = optim.Adam,
            scheduler = CosineAnnealingLR,
            learning_rate=1e-4
        ):
        self.input_dim = input_dim
        self.architecture = architecture
        self.output_dim = output_dim
        self.learning_rate = learning_rate
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.criterion = loss_function
        self.activation = activation
        self.model = self._build_model().to(self.device)
        self.optimizer = optimizer(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = scheduler

    def _build_model(self):
        layers = []
        input_dim = self.input_dim
        for hidden_units in self.architecture:
            linear = nn.Linear(input_dim, hidden_units)
            nn.init.xavier_uniform_(linear.weight)
            layers.append(linear)
            layers.append(self.activation)
            input_dim = hidden_units
        final_linear = nn.Linear(input_dim, self.output_dim)
        nn.init.xavier_uniform_(final_linear.weight)
        layers.append(final_linear)
        return nn.Sequential(*layers)

    def split_data(self, X, y, test_size=0.2, batch_size=32, random_state=42):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        
        X_train = torch.tensor(X_train, dtype=torch.float32)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)
        y_test = torch.tensor(y_test, dtype=torch.float32)
        
        self.train_loader = torch.utils.data.DataLoader(
            dataset=torch.utils.data.TensorDataset(X_train, y_train),
            batch_size=batch_size,
            shuffle=True
        )
        self.test_loader = torch.utils.data.DataLoader(
            dataset=torch.utils.data.TensorDataset(X_test, y_test),
            batch_size=batch_size,
            shuffle=False
        )

    def train(self, epochs):
        if self.scheduler is not None:
            self.scheduler = self.scheduler(self.optimizer, T_max=epochs)
        self.model.train()
        t = trange(epochs, leave=True)
        for epoch in t:
            epoch_loss = 0.0
            for batch_X, batch_y in self.train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                
            if self.scheduler is not None:
                self.scheduler.step()  # Update the learning rate using the scheduler
            t.set_description(f'Epoch {epoch + 1} / {epochs}, Train Loss: {epoch_loss / len(self.train_loader):.4f}', refresh=True)

    def evaluate_test(self):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in self.test_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()

        avg_loss = total_loss / len(self.test_loader)
        print(f'Test Loss: {avg_loss:.4f}')
        return avg_loss
    
    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
            predictions = self.model(X_tensor)
            return predictions.cpu().numpy()
        
    def save_model(self, path):
        torch.save(self.model.state_dict(), path)
        print(f'Model saved to {path}')

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f'Model loaded from {path}')
    