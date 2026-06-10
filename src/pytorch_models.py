# src/pytorch_models.py
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

class TaxiDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class FareRegressor(nn.Module):
    def __init__(self, input_dim):
        super(FareRegressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

def train_pytorch_model():
    print("\n🔥 [STAGE 3] Loading preprocessed matrices and training PyTorch Regression Engine...")
    
    try:
        X_train = np.load("data/processed/X_train.npy")
        y_train_reg = np.load("data/processed/y_train_reg.npy")
    except FileNotFoundError:
        print("❌ ERROR: Preprocessed files not found. Please run src/preprocess.py first!")
        return
    
    dataset = TaxiDataset(X_train, y_train_reg)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    
    model = FareRegressor(X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    model.train()
    print("🧠 Network training loops starting...")
    for epoch in range(3):
        epoch_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(bx)
        print(f"   📊 Epoch {epoch+1}/3 | Training Mean Squared Error Loss: {epoch_loss / len(dataset):.4f}")
        
    torch.save(model.state_dict(), "data/processed/pytorch_fare_model.pth")
    print("💾 PyTorch model trained and saved successfully to data/processed/pytorch_fare_model.pth\n")

if __name__ == '__main__':
    train_pytorch_model()