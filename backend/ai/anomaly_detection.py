import torch
import numpy as np
import pandas as pd
import os

def detect_anomalies(data_path="data/simulated/traffic_density.csv", model_path="models/lstm_model.pth", threshold=0.3):
    """
    Uses the trained LSTM to predict the last time step.
    Compares the prediction to the actual density.
    If the difference (residual) is greater than the threshold, flags it as an anomaly.
    """
    import sys
    sys.path.append(os.path.dirname(__file__))
    from dataset import TrafficDataset
    from lstm_model import TrafficLSTM
    
    try:
        dataset = TrafficDataset(data_path, seq_length=12)
    except Exception as e:
        print(f"Error loading data: {e}")
        return {}
        
    num_nodes = dataset.num_nodes
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrafficLSTM(input_size=num_nodes).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"Model not found at {model_path}. Please train the model first.")
        return {}
        
    model.eval()
    
    # We want to detect anomalies for the very last available time step
    # The last sequence in the dataset:
    X_last = dataset.X[-1].unsqueeze(0).to(device) # Shape: (1, seq_length, num_nodes)
    y_actual = dataset.y[-1].numpy() # Shape: (num_nodes,)
    
    with torch.no_grad():
        y_pred = model(X_last).cpu().numpy().squeeze() # Shape: (num_nodes,)
        
    # Calculate residuals (actual - predicted)
    residuals = y_actual - y_pred
    
    # Identify anomalies
    anomalies = {}
    node_ids = dataset.df.index.tolist()
    
    for i, node_id in enumerate(node_ids):
        # We flag an anomaly if the ACTUAL traffic is significantly HIGHER than PREDICTED.
        # This implies unexpected congestion (e.g., an accident).
        if residuals[i] > threshold:
            anomalies[str(node_id)] = {
                "actual": float(y_actual[i]),
                "predicted": float(y_pred[i]),
                "residual": float(residuals[i])
            }
            
    print(f"Detected {len(anomalies)} anomalies (sudden congestion spikes).")
    return anomalies

if __name__ == "__main__":
    anoms = detect_anomalies()
    for k, v in list(anoms.items())[:5]:
        print(f"Node {k}: {v}")
