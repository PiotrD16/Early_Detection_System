import torch
import torch.optim as optim
import joblib
import sys
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# Podpinamy model z folderu NASA
src_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src_dir))
from model_nasa_bearing.model import Conv1DAutoencoder

from paderborn_config import PADERBORN_ROOT, BATCH_SIZE, EPOCHS, LEARNING_RATE, DEVICE, SCALER_PATH, MODEL_PATH
from preprocessing_paderborn import load_paderborn_folder

import numpy as np

def main():
    print("Ładowanie zdrowych danych z Paderborn (K001 i K002)...")
    
    # Ładujemy zdrowe foldery (np. K001 i K002 mają różne prędkości obrotowe)
    healthy_data_1 = load_paderborn_folder(PADERBORN_ROOT / "K001", max_files=20)
    healthy_data_2 = load_paderborn_folder(PADERBORN_ROOT / "K002", max_files=20)
    
    all_healthy_data = np.vstack([healthy_data_1, healthy_data_2])
    
    if len(all_healthy_data) == 0:
        print("BŁĘDNE DANE: Nie znaleziono plików w folderach K001/K002!")
        return

    print(f"Wszystkie pobrane okna (Zdrowe): {all_healthy_data.shape}")

    # Podział na train/val
    split_idx = int(len(all_healthy_data) * 0.8)
    train_raw = all_healthy_data[:split_idx]
    val_raw = all_healthy_data[split_idx:]

    # Skalowanie
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)

    joblib.dump(scaler, SCALER_PATH)

    # DataLoader
    train_loader = DataLoader(TensorDataset(torch.tensor(train_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(val_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = Conv1DAutoencoder().to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nRozpoczynam trening Autoencodera na Paderborn...")
    best_val_loss = float('inf')
    best_state = None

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
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoka {epoch+1}/{EPOCHS} | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f}")
            
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

    # Zapis modelu JIT
    best_model = Conv1DAutoencoder()
    best_model.load_state_dict({name: value.cpu() for name, value in best_state.items()})
    best_model.eval()

    model_dir = MODEL_PATH.parent.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    traced_model = torch.jit.trace(best_model, torch.rand(1, 1024))
    with open(model_dir / MODEL_PATH.name, "wb") as model_file:
        torch.jit.save(traced_model, model_file)

    print(f"\nTrening Autoencodera Paderborn zakończony! Najlepszy Val Loss: {best_val_loss:.6f}")
    print(f"Model zapisany w: {MODEL_PATH}")

if __name__ == "__main__":
    main()