from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import Dataset


class HybridMalwareDataset(Dataset):

    def __init__(
        self,
        data_dir,
        scaler_path,
        indices
    ):
        data_dir = Path(data_dir)

        self.X = np.load(
            data_dir / "X_train.npy",
            mmap_mode="r"
        )

        self.y = np.load(
            data_dir / "y_train.npy"
        )

        self.indices = np.asarray(indices)

        self.scaler = joblib.load(scaler_path)

        if self.X.shape[1] != 2381:
            raise ValueError("Expected 2381 features.")

        if self.scaler.n_features_in_ != 2381:
            raise ValueError("Scaler dimension mismatch.")

        if len(self.X) != len(self.y):
            raise ValueError("Feature and label counts differ.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        actual_index = self.indices[index]

        raw = np.array(
            self.X[actual_index],
            dtype=np.float32,
            copy=True
        )

        if not np.isfinite(raw).all():
            raise ValueError("Non-finite raw feature detected.")

        # Presence target comes from raw EMBER features.
        presence = (np.abs(raw) >= 1e-8).astype(np.float32)

        # Value target is standardized using the existing scaler.
        scaled = self.scaler.transform(
            raw.reshape(1, -1)
        )[0].astype(np.float32)

        label = int(self.y[actual_index])

        return (
            torch.from_numpy(scaled),
            torch.from_numpy(presence),
            torch.tensor(label, dtype=torch.long)
        )
