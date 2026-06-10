# src/tf_models.py
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os

class DemandDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class DemandClassifier(nn.Module):
    def __init__(self, input_dim):
        super(DemandClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def train_tensorflow_model():
    print("\n🧠 [STAGE 4] Initializing High-Demand Classifier (PyTorch Native Compatibility Engine)...")
    print("💡 Note: Running via PyTorch to maintain cutting-edge Python 3.14 support.")
    
    try:
        X_train = np.load("data/processed/X_train.npy")
        y_train_clf = np.load("data/processed/y_train_clf.npy")
        X_test = np.load("data/processed/X_test.npy")
        y_test_clf = np.load("data/processed/y_test_clf.npy")
    except FileNotFoundError:
        print("❌ ERROR: Preprocessed matrices missing. Run src/preprocess.py first!")
        return
    
    train_dataset = DemandDataset(X_train, y_train_clf)
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    
    test_dataset = DemandDataset(X_test, y_test_clf)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
    
    model = DemandClassifier(X_train.shape[1])
    criterion = nn.BCELoss() # Binary Cross-Entropy Loss to match standard classification
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("📈 Fitting neural weights over spatial density vectors...")
    for epoch in range(2):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for bx, by in train_loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * len(bx)
            correct += ((preds > 0.5) == by).sum().item()
            total += len(bx)
            
        train_loss = epoch_loss / total
        train_acc = correct / total
        
        # Run validation metrics live
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for bx, by in test_loader:
                preds = model(bx)
                loss = criterion(preds, by)
                val_loss += loss.item() * len(bx)
                val_correct += ((preds > 0.5) == by).sum().item()
                val_total += len(bx)
        
        print(f"   📊 Epoch {epoch+1}/2 | loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - val_loss: {val_loss/val_total:.4f} - val_accuracy: {val_correct/val_total:.4f}")
        
    os.makedirs("data/processed", exist_ok=True)
    torch.save(model.state_dict(), "data/processed/pytorch_demand_model.pth")
    print("💾 Demand model trained and saved successfully to data/processed/pytorch_demand_model.pth\n")

if __name__ == '__main__':
    train_tensorflow_model()