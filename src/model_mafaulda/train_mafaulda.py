import torch
import torch.optim as optim
import joblib
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src_dir))

from model_nasa_bearing.model import Conv1DAutoencoder

from mafaulda_config import NORMAL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, DEVICE, SCALER_PATH, MODEL_PATH
from preprocess_mafaulda import load_mafaulda_folder

def main():
    print("Ładowanie zdrowych danych (Normal) z MaFaulDa...")
    
    all_normal_data = load_mafaulda_folder(NORMAL_DIR, max_files=45)
    
    if len(all_normal_data) == 0:
        print("BŁĘDNE DANE: Nie znaleziono plików w folderze normal!")
        return

    print(f"Wszystkie pobrane okna (Normal): {all_normal_data.shape}")
    print(f"MIN: {all_normal_data.min()}, MAX: {all_normal_data.max()}, MEAN: {all_normal_data.mean()}")

    # Divide for training and validation
    split_idx = int(len(all_normal_data) * 0.8)
    
    train_raw = all_normal_data[:split_idx]
    val_raw = all_normal_data[split_idx:]
    
    print(f"Zbiór treningowy (okien): {train_raw.shape[0]}")
    print(f"Zbiór walidacyjny (okien): {val_raw.shape[0]}")

    # Scaling only during training
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)

    # Zapisujemy skaler
    joblib.dump(scaler, SCALER_PATH)

    # DataLoader dla PyTorcha
    train_loader = DataLoader(TensorDataset(torch.tensor(train_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(val_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = Conv1DAutoencoder().to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nRozpoczynam trening 1D CNN na MaFaulDa...")
    best_val_loss = float('inf')
    best_state = None

    for epoch in range(EPOCHS):
        # Training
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
            
        # Validation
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
            
        # Saving best model
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

    best_model = Conv1DAutoencoder()
    best_model.load_state_dict({
        name: value.cpu()
        for name, value in best_state.items()
    })
    best_model.eval()

    model_dir = MODEL_PATH.parent.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    traced_model = torch.jit.trace(best_model, torch.rand(1, 1024))
    with open(model_dir / MODEL_PATH.name, "wb") as model_file:
        torch.jit.save(traced_model, model_file)

    print(f"\nTrening zakończony! Najlepszy Val Loss: {best_val_loss:.6f}")
    print(f"Model zapisany w: {MODEL_PATH}")

if __name__ == "__main__":
    main()