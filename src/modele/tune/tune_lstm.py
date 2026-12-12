import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from modele.LSTM_Autoencoder import LSTM_Autoencoder

optuna.logging.set_verbosity(optuna.logging.WARNING)


def create_sequences_X(X: np.ndarray, seq_len: int = 10) -> np.ndarray:
    seqs = [X[i : i + seq_len] for i in range(len(X) - seq_len + 1)]
    return np.array(seqs, dtype=np.float32)


def create_sequences_y(y: np.ndarray, seq_len: int = 10) -> np.ndarray:
    labels = [y[i + seq_len - 1] for i in range(len(y) - seq_len + 1)]
    return np.array(labels)


def objective(
    trial: optuna.trial.Trial,
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
):
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [16, 32, 64])
    latent_dim = trial.suggest_categorical("latent_dim", [4, 8, 16])
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

    if latent_dim >= hidden_dim:
        return 0.0

    if X_train.ndim == 2:
        seq_len = trial.suggest_categorical("seq_len", [5, 10])
        X_tr_seq = create_sequences_X(X_train, seq_len=seq_len)
        X_v_seq = create_sequences_X(X_val, seq_len=seq_len)
        y_v_seq = create_sequences_y(y_val, seq_len=seq_len)
    elif X_train.ndim == 3:
        if X_val.ndim != 3 or X_train.shape[2] != X_val.shape[2]:
            raise ValueError("X_train i X_val muszą mieć kształt [N, Seq_Len, Features].")
        X_tr_seq = np.asarray(X_train, dtype=np.float32)
        X_v_seq = np.asarray(X_val, dtype=np.float32)
        y_v_seq = y_val
    elif X_train.ndim == 4:
        n_samples, channels, height, width = X_train.shape
        X_tr_seq = X_train.transpose(0, 3, 1, 2).reshape(
            n_samples, width, channels * height
        )
        val_samples, val_channels, val_height, val_width = X_val.shape
        X_v_seq = X_val.transpose(0, 3, 1, 2).reshape(
            val_samples, val_width, val_channels * val_height
        )
        y_v_seq = y_val
    else:
        raise ValueError(f"Oczekiwano X_train o wymiarze 2, 3 lub 4, otrzymano {X_train.ndim}")

    input_dim = int(X_tr_seq.shape[2])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSTM_Autoencoder(
        input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        foreach=False,
    )
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_seq, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    # 3. Trening
    epochs = 35
    model.train()
    for epoch in range(epochs):
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_x)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        X_val_t = torch.tensor(X_v_seq, dtype=torch.float32).to(device)
        sample_errors = model.compute_loss(X_val_t).cpu().numpy()
        auc = roc_auc_score(y_v_seq, sample_errors)

    return auc


def tune_lstm(X_train: np.ndarray,X_val: np.ndarray,y_val: np.ndarray,n_trials: int = 15):
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.study.create_study(sampler=sampler, direction="maximize")
    study.optimize(lambda trial: objective(trial, X_train, X_val, y_val), n_trials=n_trials)

    print("Najlepsze parametry LSTM (DirectML):", study.best_params)
    print("Najlepszy ROC-AUC na walidacji:", study.best_value)

    return study.best_params, study.best_value