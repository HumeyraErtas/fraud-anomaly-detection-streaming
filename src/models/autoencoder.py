from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover
    torch = None
    nn = None


class MLPAutoEncoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


@dataclass
class AutoEncoderBundle:
    state_dict: Dict
    input_dim: int
    threshold: float


def fit_autoencoder(
    X_train: np.ndarray,
    *,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 1e-3,
    threshold_percentile: float = 99.0,
    seed: int = 42,
) -> AutoEncoderBundle:
    if torch is None:
        raise RuntimeError("torch is not installed. Install torch to use autoencoder.")

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = torch.tensor(X_train, dtype=torch.float32)
    ds = TensorDataset(X)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = MLPAutoEncoder(input_dim=X_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()

    # threshold: train reconstruction error percentile
    errs = score_autoencoder(model, X_train)
    thr = float(np.percentile(errs, threshold_percentile))

    return AutoEncoderBundle(state_dict=model.state_dict(), input_dim=X_train.shape[1], threshold=thr)


def load_autoencoder(bundle: AutoEncoderBundle):
    if torch is None:
        raise RuntimeError("torch is not installed. Install torch to use autoencoder.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLPAutoEncoder(input_dim=bundle.input_dim).to(device)
    model.load_state_dict(bundle.state_dict)
    model.eval()
    return model


def score_autoencoder(model, X: np.ndarray) -> np.ndarray:
    if torch is None:
        raise RuntimeError("torch is not installed. Install torch to use autoencoder.")
    device = next(model.parameters()).device
    with torch.no_grad():
        xb = torch.tensor(X, dtype=torch.float32).to(device)
        recon = model(xb)
        err = ((recon - xb) ** 2).mean(dim=1)
        return err.detach().cpu().numpy().astype(float)


def predict_alerts(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (scores >= threshold).astype(int)
