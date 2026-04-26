import torch
import torch.nn as nn
import torch.optim as optim
import os

def train_model(data_path="data/simulated/traffic_density.csv", num_epochs=50, learning_rate=0.001):
    import sys
    sys.path.append(os.path.dirname(__file__))
    from dataset import get_dataloader
    from lstm_model import TrafficLSTM
    
    print("Loading data...")
    try:
        train_loader, val_loader, num_nodes = get_dataloader(data_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = TrafficLSTM(input_size=num_nodes).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"Starting training for {num_epochs} epochs...")
    
    best_val_loss = float('inf')
    os.makedirs("models", exist_ok=True)
    model_path = "models/lstm_model.pth"
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)
            
    print(f"Training completed. Best model saved to {model_path} with val loss {best_val_loss:.4f}")

if __name__ == "__main__":
    train_model()
