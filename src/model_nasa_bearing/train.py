import torch
import torch.optim as optim
import joblib
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from config import PATHDIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, DEVICE, SCALER_PATH, MODEL_PATH
from preprocessing import load_dataset_from_files
from model import Conv1DAutoencoder

def main():
    # 1. Ładowanie danych
    all_files = sorted([f for f in PATHDIR.iterdir() if f.is_file()])
    
    train_files = all_files[:100]
    val_files = all_files[100:150]

    print("Przetwarzanie zbioru treningowego...")
    X_train_raw = load_dataset_from_files(train_files)
    print("Przetwarzanie zbioru walidacyjnego...")
    X_val_raw = load_dataset_from_files(val_files)

    # 2. Skalowanie
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)

    joblib.dump(scaler, SCALER_PATH)

    # 3. DataLoader
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False)

    # 4. Model, Kryterium, Optymalizator
    model = Conv1DAutoencoder().to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nRozpoczynam trening 1D CNN...")
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        # --- TRENING ---
        model.train() # Włączenie trybu treningu (kluczowe dla gradientów!)
        train_loss = 0.0
        
        for batch in train_loader:
            inputs = batch[0].to(DEVICE)
            
            # Zerujemy gradienty z poprzedniego kroku
            optimizer.zero_grad()
            
            # Forward pass (tutaj buduje się graf obliczeniowy)
            outputs = model(inputs)
            
            # Obliczenie błędu
            loss = criterion(outputs, inputs)
            
            # Backward pass (tutaj mogłoby wywalić błąd, jeśli model byłby w trybie eval)
            loss.backward()
            
            # Aktualizacja wag sieci
            optimizer.step()
            
            train_loss += loss.item()
            
        # --- WALIDACIJA ---
        model.eval() # Wyłączenie gradientów na czas walidacji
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
            
        # Zapisujemy najlepszy model na dysk
        if avg_val < best_val_loss:
            best_val_loss = avg_val

            save_path = MODEL_PATH.resolve()
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Zapisujemy architekturę i wagi w formacie JIT (gotowym do C++)
            model.eval()
            traced_model = torch.jit.trace(model.cpu(), torch.rand(1, 1024))
            with save_path.open("wb") as model_file:
                torch.jit.save(traced_model, model_file)
            model.to(DEVICE)

    print(f"\nTrening zakończony! Najlepszy Val Loss: {best_val_loss:.6f}")
    print(f"Model zapisany w: {MODEL_PATH}")

if __name__ == "__main__":
    main()