"""
autoencoder.py

Implements PyTorch Deep Autoencoder for tabular anomaly detection.
Trained on clean training records using Mean Squared Error (MSE) reconstruction loss.
Calibrates anomaly detection threshold using clean validation records.
"""

import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class TabularAutoencoderNet(nn.Module):
    """
    Symmetric multi-layer deep Autoencoder for tabular feature reconstruction.
    Compresses high-dimensional feature representations into a compressed latent bottleneck.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int] = [64, 32], latent_dim: int = 16):
        super().__init__()

        # Encoder layers
        encoder_layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            encoder_layers.append(nn.Linear(in_d, h_d))
            encoder_layers.append(nn.BatchNorm1d(h_d))
            encoder_layers.append(nn.ReLU())
            in_d = h_d
        encoder_layers.append(nn.Linear(in_d, latent_dim))
        encoder_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder layers
        decoder_layers = []
        in_d = latent_dim
        for h_d in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(in_d, h_d))
            decoder_layers.append(nn.BatchNorm1d(h_d))
            decoder_layers.append(nn.ReLU())
            in_d = h_d
        decoder_layers.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction


class AutoencoderDetector:
    """
    PyTorch Autoencoder anomaly detector with mini-batch training, validation loss monitoring,
    reconstruction error anomaly scoring, and validation threshold calibration.
    """

    def __init__(
        self,
        hidden_dims: list[int] = [64, 32],
        latent_dim: int = 16,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 35,
        random_seed: int = 42,
        device: str | None = None,
    ):
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_seed = random_seed

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: TabularAutoencoderNet | None = None
        self.threshold: float = 0.0
        self.train_time_sec: float = 0.0
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.is_fitted: bool = False

    def _set_seed(self):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)

    def fit(self, X_train: np.ndarray, X_val: np.ndarray | None = None) -> "AutoencoderDetector":
        """
        Train the Autoencoder on clean training records using mini-batch gradient descent.
        Optionally track validation loss on clean validation records.
        """
        self._set_seed()
        input_dim = X_train.shape[1]
        self.model = TabularAutoencoderNet(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
        ).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)

        train_tensor = torch.tensor(X_train, dtype=torch.float32)
        train_loader = DataLoader(
            TensorDataset(train_tensor),
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )

        if X_val is not None:
            val_tensor = torch.tensor(X_val, dtype=torch.float32).to(self.device)

        start_time = time.perf_counter()
        self.train_losses = []
        self.val_losses = []

        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            total_samples = 0

            for (batch_x,) in train_loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                reconstructed = self.model(batch_x)
                loss = criterion(reconstructed, batch_x)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * len(batch_x)
                total_samples += len(batch_x)

            epoch_train_loss = running_loss / total_samples
            self.train_losses.append(epoch_train_loss)

            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_recon = self.model(val_tensor)
                    val_loss = criterion(val_recon, val_tensor).item()
                    self.val_losses.append(val_loss)

        self.train_time_sec = time.perf_counter() - start_time
        self.is_fitted = True
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate sample-wise Mean Squared Error reconstruction error.
        Higher reconstruction error = higher anomaly score.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Autoencoder must be fitted before scoring samples.")

        self.model.eval()
        x_tensor = torch.tensor(X, dtype=torch.float32)
        loader = DataLoader(TensorDataset(x_tensor), batch_size=self.batch_size * 2, shuffle=False)

        errors = []
        with torch.no_grad():
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                recon = self.model(batch_x)
                # Sample-wise MSE: mean over feature dimension
                mse_per_sample = torch.mean((batch_x - recon) ** 2, dim=1)
                errors.extend(mse_per_sample.cpu().numpy())

        return np.array(errors, dtype=np.float32)

    def calibrate_threshold(self, X_val: np.ndarray, percentile: float = 95.0) -> float:
        """
        Calibrate anomaly decision threshold on clean validation records.
        """
        val_errors = self.score_samples(X_val)
        self.threshold = float(np.percentile(val_errors, percentile))
        return self.threshold

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Predict binary anomaly flags (1=anomaly, 0=normal) and return anomaly scores
        and inference latency.
        """
        start = time.perf_counter()
        scores = self.score_samples(X)
        preds = (scores > self.threshold).astype(int)
        inference_time_sec = time.perf_counter() - start
        return preds, scores, inference_time_sec

    def save(self, filepath: str | Path):
        """Save model state dict and parameters."""
        checkpoint = {
            "state_dict": self.model.state_dict() if self.model else None,
            "threshold": self.threshold,
            "hidden_dims": self.hidden_dims,
            "latent_dim": self.latent_dim,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "train_time_sec": self.train_time_sec,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }
        torch.save(checkpoint, filepath)
