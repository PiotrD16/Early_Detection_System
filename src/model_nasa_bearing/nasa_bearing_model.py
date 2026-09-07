import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
from scipy.fft import fft, fftfreq

import torch
from torch.utils.data import DataLoader, TensorDataset
import torch_directml

from autoencoder import AnomalyAutoencoder

fs = 20000
N = 2048

# sciezka do folderu
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR.parent
pathdir = SRC_DIR.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"

# return the window (now only Bearing X)
def get_window(dir) -> pd.DataFrame:
    df = pd.read_csv(dir, sep="\t", header=None)

    # pobieram dane z lozyska X (pierwsza kolumna):
    bearing = df[0].values
    window = bearing[:20480].reshape(-1, N)

    return window

# here I apply FFT for every window
def apply_fft(windows):
    results_fft = []

    for window in windows:
        y = fft(window - np.mean(window))       # tu jest wlasciwy wynik FFT, odejmuje srednia z okna
        x = fftfreq(N, 1/fs)[:N//2]             # etykiety dla wykresu
        amps = (2.0 / N) * np.abs(y[0:N//2])    # licze amplitudy
        results_fft.append(amps)
    return x, results_fft


def process_files(pathdir):
    results = []
    for i, file in enumerate(sorted(pathdir.iterdir())):
        if i == 151:
            break

        if file.is_file():
            windows = get_window(file)
            _, fft_spectra = apply_fft(windows)
            results.extend(fft_spectra)

    return results


if __name__ == "__main__":

    # Model training part
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(process_files(pathdir))

    X_tensor = torch.tensor(scaled_data, dtype=torch.float32)

    batch_size = 32
    train_loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=True)
    device = torch_directml.device()

    model = AnomalyAutoencoder().to(device) # importing neural network model
    criterion = torch.nn.MSELoss()          # selecting loss function
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # selecting optimizer

    epochs = 50
    model.train()

    # training loop
    for epoch in range(epochs):
        running_loss = 0.0

        for batch in train_loader:
            inputs = batch[0].to(device)    # take the 1st batch and move it to GPU
            optimizer.zero_grad()           # zero the parameter gradients

            outputs = model(inputs)         # forward pass -> get the output from the model
            loss = criterion(outputs, inputs)  # calculate the loss 
            loss.backward()                 # backward pass -> calculate gradients
            optimizer.step()                # update the weights

            running_loss += loss.item()     # accumulate the loss

        if (epoch + 1) % 10 ==0:
            print(f"Epoch [{epoch+1}/{epochs}], Current Loss: {running_loss/len(train_loader):.6f}")

    # Model evaluation part
    model.eval()  # set the model to evaluation mode
    with torch.no_grad():  # disable gradient calculation for evaluation
        sample = X_tensor[0].to(device)  # take the first sample and move it to GPU
        reconstructed = model(sample)
        error = criterion(reconstructed, sample)
        print(f"Reconstruction Error for healthy bearing: {error.item():.6f}")

    # Export to C++
    model.cpu()  # move the model back to CPU before saving
    model.eval()

    example_input = torch.randn(1, 1024)  # example input tensor with the same shape as the model's input
    traced_script_module = torch.jit.trace(model, example_input)

    traced_script_module.save("model_autoencoder.pt")
    print("Model saved as model_autoencoder.pt - you can now use it in C++")

    joblib.dump(scaler, "scaler.gz")
    print("Scaler saved as scaler.gz")