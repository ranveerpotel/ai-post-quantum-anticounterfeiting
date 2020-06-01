"""
Module 2 — Stage 2a: Behavioural Anomaly Detection — LSTM (paper Section IV.B).

Architecture: 3-layer stacked LSTM (hidden 256, 128, 64) + 2-layer MLP.
Training: Adam + cosine-annealing LR schedule, early stopping on val AUC-ROC.
CVAE augments the minority (counterfeit) class to address 2400:1 imbalance.

Input features per scan event (7-dim):
  [scan_freq_delta, lat, lon, scan_to_scan_dt_log, device_fp_hash,
   seq_gap_flag, region_code]
"""

from __future__ import annotations
import hashlib
import math
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score

from src.common.config import settings
from src.common.models import ScanEvent


FEATURE_DIM = settings.lstm_feature_dim   # 7
SEQ_LEN = settings.lstm_sequence_len       # 20
HIDDEN_SIZES = settings.lstm_hidden_sizes  # [256, 128, 64]


class BehavioralLSTM(nn.Module):
    """
    3-layer stacked LSTM followed by a 2-layer MLP classifier.
    Output: scalar in [0, 1] where 1 = anomalous (potential counterfeit).
    """

    def __init__(self, input_size: int = FEATURE_DIM) -> None:
        super().__init__()
        h1, h2, h3 = HIDDEN_SIZES
        self.lstm1 = nn.LSTM(input_size, h1, batch_first=True)
        self.lstm2 = nn.LSTM(h1, h2, batch_first=True)
        self.lstm3 = nn.LSTM(h2, h3, batch_first=True)
        self.dropout = nn.Dropout(p=0.3)
        self.mlp = nn.Sequential(
            nn.Linear(h3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        out, _ = self.lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)
        out = self.dropout(out)
        out, _ = self.lstm3(out)
        # Use final timestep hidden state
        last = out[:, -1, :]
        return self.mlp(last).squeeze(-1)


class CVAE(nn.Module):
    """
    Conditional Variational Autoencoder for synthetic counterfeit sequence
    generation (addresses 2400:1 class imbalance — paper Section IV.B).
    """

    def __init__(self, input_dim: int = FEATURE_DIM * SEQ_LEN, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.mu_layer = nn.Linear(128, latent_dim)
        self.logvar_layer = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + 1, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, input_dim), nn.Tanh(),
        )
        self.input_dim = input_dim
        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        xc = torch.cat([x, c], dim=-1)
        h = self.encoder(xc)
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, c], dim=-1))

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z = self.reparameterise(mu, logvar)
        return self.decode(z, c), mu, logvar

    def generate(self, condition: float, n: int = 1) -> torch.Tensor:
        c = torch.full((n, 1), condition)
        z = torch.randn(n, self.latent_dim)
        with torch.no_grad():
            samples = self.decode(z, c)
        return samples.view(n, SEQ_LEN, FEATURE_DIM)


class BehavioralLSTMTrainer:

    def __init__(self, model: BehavioralLSTM, cvae: CVAE) -> None:
        self.model = model
        self.cvae = cvae
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=50)
        self.criterion = nn.BCELoss()

    def train_epoch(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        batch_size: int = 64,
    ) -> float:
        self.model.train()
        perm = torch.randperm(len(X))
        X, y = X[perm], y[perm]
        total_loss = 0.0
        for i in range(0, len(X), batch_size):
            xb = X[i : i + batch_size]
            yb = y[i : i + batch_size]
            self.optimizer.zero_grad()
            pred = self.model(xb)
            loss = self.criterion(pred, yb)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * len(xb)
        self.scheduler.step()
        return total_loss / len(X)

    @torch.no_grad()
    def evaluate(self, X: torch.Tensor, y: torch.Tensor) -> float:
        self.model.eval()
        preds = self.model(X).numpy()
        labels = y.numpy()
        return float(roc_auc_score(labels, preds))

    def fit(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        max_epochs: int = 100,
        patience: int = 10,
    ) -> None:
        best_auc = 0.0
        best_state = None
        no_improve = 0
        for epoch in range(max_epochs):
            loss = self.train_epoch(X_train, y_train)
            auc = self.evaluate(X_val, y_val)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break
        if best_state:
            self.model.load_state_dict(best_state)

    def augment_with_cvae(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        target_ratio: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_pos = int(y.sum().item())
        n_neg = len(y) - n_pos
        n_needed = max(0, int(n_neg * target_ratio) - n_pos)
        if n_needed == 0:
            return X, y
        synthetic = self.cvae.generate(condition=1.0, n=n_needed)
        X_aug = torch.cat([X, synthetic], dim=0)
        y_aug = torch.cat([y, torch.ones(n_needed)], dim=0)
        return X_aug, y_aug


class BehavioralAnomalyDetector:
    """
    Inference wrapper for the trained LSTM model.
    Converts a ScanHistory into a risk score in [0, 1].
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model = BehavioralLSTM()
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def score(self, events: list[ScanEvent]) -> float:
        """Return anomaly probability for the given scan sequence."""
        x = _events_to_tensor(events)  # (1, seq_len, features)
        return float(self.model(x).item())

    def save(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)


def _events_to_tensor(events: list[ScanEvent]) -> torch.Tensor:
    """
    Encodes a list of ScanEvents into a (1, SEQ_LEN, FEATURE_DIM) tensor.
    Pads/truncates to SEQ_LEN. Features (normalised):
      [scan_freq_delta, lat/90, lon/180, log1p(dt_secs)/20,
       device_fp_norm, seq_gap_flag, region_bucket/10]
    """
    seq = []
    prev_time: Optional[datetime] = None
    for evt in events[-SEQ_LEN:]:
        dt = (
            math.log1p((evt.timestamp - prev_time).total_seconds()) / 20.0
            if prev_time
            else 0.0
        )
        fp_norm = (int(hashlib.sha256(evt.device_fingerprint.encode()).hexdigest(), 16) % 10000) / 10000.0
        region_bucket = abs(hash(evt.scanner_id)) % 10 / 10.0
        seq.append([
            1.0 / (len(seq) + 1),          # scan_freq_delta
            evt.latitude / 90.0,
            evt.longitude / 180.0,
            dt,
            fp_norm,
            float(evt.scan_sequence_num == 0),
            region_bucket,
        ])
        prev_time = evt.timestamp

    while len(seq) < SEQ_LEN:
        seq.insert(0, [0.0] * FEATURE_DIM)

    return torch.tensor([seq], dtype=torch.float32)
