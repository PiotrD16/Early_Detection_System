import optuna
import numpy as np
import torch.nn as nn
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import TensorDataset, DataLoader

from modele.mlp_perceptron import MLP_Architecture

optuna.logging.set_verbosity(optuna.logging.ERROR)

def objective(trial: optuna.trial.Trial, X_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    hidden = trial.suggest_categorical("hidden", [8, 16, 24, 32])
    latent = trial.suggest_int("latent", 2, 4)
    batch_size = trial.suggest_int("batch_size", 2, 32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_features_in = X_train.shape[1]

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)

    model = MLP_Architecture(n_features_in, latent, hidden).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(lr=learning_rate, params=model.parameters(), weight_decay=weight_decay)

    train_dataset = TensorDataset(X_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model.train()
    epochs = 50

    for epoch in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            x = model(batch[0]).to(device)
            loss = criterion(x, batch[0])
            loss.backward()
            optimizer.step()

    model.eval()

    with torch.no_grad():
        values = model(X_val)
        error = torch.mean((values - X_val) ** 2, dim=1).cpu().numpy()

        auc_score = roc_auc_score(y_val, error)

    return auc_score

def tune_mlp_autoencoder(X_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, trials: int = 15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.study.create_study(sampler=sampler, direction="maximize")
    study.optimize(lambda trial: objective(trial, X_train, X_val, y_val), n_trials=trials)

    print("Number of finished trials: ", len(study.trials))
    print("Best params: \n", study.best_params)
    print("Best score: ", study.best_value)

    return study.best_params, study.best_value