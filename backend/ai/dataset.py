import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class TrafficDataset(Dataset):
    def __init__(self, data_path="data/simulated/traffic_density.csv", seq_length=12):
        """
        Args:
            data_path: Path to the CSV file with traffic density data.
            seq_length: Number of past time steps to use for prediction (e.g., 12 steps = 1 hour if 5 min intervals).
        """
        self.df = pd.read_csv(data_path, index_col="node_id")
        self.data = self.df.values # Shape: (num_nodes, num_steps)
        self.num_nodes, self.num_steps = self.data.shape
        self.seq_length = seq_length
        
        # Create sequences
        self.X, self.y = self._create_sequences()

    def _create_sequences(self):
        X, y = [], []
        # We treat each node's time series independently for training a global model,
        # or we train a single model that predicts all nodes simultaneously.
        # For a standard LSTM predicting all nodes at once:
        # Input shape: (num_nodes) per timestep -> sequence of (seq_length, num_nodes)
        
        # To make the model scale better and learn general traffic patterns,
        # we can train it to predict the next step for ALL nodes given the past seq_length steps of ALL nodes.
        # This requires transpose: data shape becomes (num_steps, num_nodes)
        ts_data = self.data.T 
        
        for i in range(self.num_steps - self.seq_length):
            X.append(ts_data[i : i + self.seq_length, :])
            y.append(ts_data[i + self.seq_length, :])
            
        return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_dataloader(data_path="data/simulated/traffic_density.csv", batch_size=32, seq_length=12):
    dataset = TrafficDataset(data_path, seq_length)
    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, dataset.num_nodes

if __name__ == "__main__":
    train_loader, val_loader, num_nodes = get_dataloader()
    for X, y in train_loader:
        print(f"X shape: {X.shape}") # (batch_size, seq_length, num_nodes)
        print(f"y shape: {y.shape}") # (batch_size, num_nodes)
        break
