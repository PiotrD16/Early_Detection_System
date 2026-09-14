import torch
import torch.optim as optim
import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from config import PATHDIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, DEVICE, SCALER_PATH, MODEL_PATH
from preprocessing import load_dataset_from_files
from model import Conv1DAutoencoder

def main():
    all_files = sorted([f for f in PATHDIR.iterdir() if f.is_file()])
    
    train_files = all_files[:100]
    val_files = all_files[100:150]

    print("Przetwarzanie zbioru treningowego...")
    X_train_raw = load_dataset_from_files(train_files)
    print("Przetwarzanie zbioru walidacyjnego...")
    X_val_raw = load_dataset_from_files(val_files)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    joblib.dump(scaler, SCALER_PATH)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False)

    model = Conv1DAutoencoder().to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nRozpoczynam trening 1D CNN...")
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            inputs = batch[0].to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch[0].to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, inputs)
                val_loss += loss.item()
                
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoka {epoch+1}/{EPOCHS} | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f}")
            
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.jit.save(torch.jit.trace(model.cpu(), torch.rand(1, 1024)), MODEL_PATH)
            model.to(DEVICE)

    print(f"Trening zakończony! Najlepszy Val Loss: {best_val_loss:.6f}")

if __name__ == "__main__":
    main()