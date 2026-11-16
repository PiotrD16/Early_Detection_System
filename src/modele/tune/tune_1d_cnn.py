import torch
import optuna
import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import TensorDataset, DataLoader
from modele.CNN_1D import CNN_1D


def objective(trial: optuna.trial.Trial, X_train: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor):
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 0.1, log=True)
    hidden = trial.suggest_categorical("hidden", [4, 8, 16, 32, 64])
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 0.1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 16, 32, 64])
    kernel_size = trial.suggest_categorical("kernel_size", [3, 5, 7, 9])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1).to(device)

    model = CNN_1D(hidden=hidden, kernel_size=kernel_size).to(device)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    epochs = 50

    train_dataset = TensorDataset(X_train)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )

    smallest_loss = np.inf
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            preds = model(batch[0]).to(device)
            loss = loss_fn(preds, batch[0])
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                if loss.item() < smallest_loss:
                    smallest_loss = loss.item()

    model.eval()
    with torch.no_grad():
        X_val = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1).to(device)
        preds = model(X_val).to(device)

        loss = torch.mean((X_val - preds) ** 2, dim=2).cpu().numpy()
        auc = roc_auc_score(y_val, loss)
    return auc

def tune_cnn_autoencoder(X_train: torch.Tensor, X_val: torch.Tensor, y_val:torch.Tensor, n_trials: int = 15):
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.study.create_study(sampler=sampler, direction="maximize")
    study.optimize(lambda trial: objective(trial, X_train, X_val, y_val), n_trials=n_trials)

    print("Number of finished trials: ", len(study.trials))
    print("Best params: \n", study.best_params)
    print("Best score: ", study.best_value)

    return study.best_params, study.best_value