import optuna
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import TensorDataset, DataLoader
import torch_directml
from modele.CNN_2D import CNN_2D

def objective(trial: optuna.trial.Trial, X_train: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor):
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 0.1, log=True)
    hidden = trial.suggest_categorical("hidden", [4, 8, 16, 32, 64])
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 0.1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 16, 32, 64])
    kernel_size = trial.suggest_categorical("kernel_size", [3, 5, 7, 9])

    device = torch_directml.device()

    model = CNN_2D(in_channels=1, out_channels=hidden, kernel_size=kernel_size).to(device)
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay, foreach=False)

    X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    train_set = TensorDataset(X_train)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)

    epochs = 75

    model.train()

    for epoch in range(0, epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            batch = batch[0].to(device)
            predictions = model(batch).to(device)
            loss = loss_fn(predictions, batch)
            loss.backward()
            optimizer.step()

    model.eval()

    with torch.no_grad():
        X_val = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1).to(device)
        preds = model(X_val).to(device)

        loss = torch.mean((X_val - preds) ** 2, dim=(1,2,3)).cpu().numpy()
        auc = roc_auc_score(y_val, loss)
    return auc

def tune_cnn_2d_autoencoder(X_train: torch.Tensor, X_val: torch.Tensor, y_val:torch.Tensor, n_trials: int = 15):
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.study.create_study(sampler=sampler, direction="maximize")
    study.optimize(lambda trial: objective(trial, X_train, X_val, y_val), n_trials=n_trials)

    print("Number of finished trials: ", len(study.trials))
    print("Best params: \n", study.best_params)
    print("Best score: ", study.best_value)

    return study.best_params, study.best_value