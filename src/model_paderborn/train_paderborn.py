import torch
import torch.optim as optim
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from paderborn_config import PADERBORN_ROOT, BATCH_SIZE, EPOCHS, LEARNING_RATE, DEVICE, SCALER_PATH, MODEL_PATH
from preprocessing_paderborn import load_paderborn_folder

from model_paderborn import PaderbornFeatureAE

def main():
    print("Ładowanie precyzyjnie wyselekcjonowanych danych z Paderborn (K001 - profil cech statystycznych)...")
    
    # Ładujemy wektory cech z folderu K001 (macierz będzie miała kształt: [liczba_okien, 8])
    healthy_data = load_paderborn_folder(PADERBORN_ROOT / "K001", max_files=40)
    
    if len(healthy_data) == 0:
        print("BŁĘDNE DANE: Nie znaleziono plików w folderze K001!")
        return

    print(f"Pobrano okna (Zdrowe - Wektor cech): {healthy_data.shape}")

    # Podział na train/val (80/20)
    split_idx = int(len(healthy_data) * 0.8)
    train_raw = healthy_data[:split_idx]
    val_raw = healthy_data[split_idx:]

    # Standaryzacja rozkładu cech (niezwykle ważna przy PCA / MLP Autoencoderach)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)

    # Zapisujemy skaler do wykorzystania w evaluate.py
    joblib.dump(scaler, SCALER_PATH)

    # DataLoader (dane mają teraz kształt bąbla: [Batch, 8])
    train_loader = DataLoader(TensorDataset(torch.tensor(train_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(val_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False)

    # Inicjalizacja modelu MLP Autoencodera i przeniesienie na akcelerator (np. DirectML / CUDA)
    model = PaderbornFeatureAE().to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nRozpoczynam trening Autoencodera cech statystycznych na Paderborn...")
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

    # Odtwarzanie wag najlepszej iteracji
    best_model = PaderbornFeatureAE()
    best_model.load_state_dict({name: value.cpu() for name, value in best_state.items()})
    best_model.eval()

    # Zapis modelu za pomocą JIT (TorchScript)
    model_dir = MODEL_PATH.parent.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # KLUCZOWA ZMIANA: Śledzimy tensor o wymiarze, bo model przyjmuje teraz 8 cech wejściowych
    traced_model = torch.jit.trace(best_model, torch.rand(1, 8))
    with open(model_dir / MODEL_PATH.name, "wb") as model_file:
        torch.jit.save(traced_model, model_file)

    print(f"\nTrening Paderborn zakończony! Najlepszy Val Loss: {best_val_loss:.6f}")
    print(f"Model JIT zapisany w: {MODEL_PATH}")

if __name__ == "__main__":
    main()
