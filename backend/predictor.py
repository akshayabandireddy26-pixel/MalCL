import json
from pathlib import Path

import joblib
import numpy as np
import torch

from backend.model import MalwareCNN


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "checkpoints"
DATA_DIR = ROOT / "data" / "metadata"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


class MalwarePredictor:
    def __init__(self):
        self.family_model = self._load_model(
            "cnn_best.pth", 57
        )
        self.binary_model = self._load_model(
            "binary_cnn_best.pth", 2
        )

        self.family_scaler = joblib.load(
            MODEL_DIR / "scaler.pkl"
        )
        self.binary_scaler = joblib.load(
            MODEL_DIR / "binary_scaler.pkl"
        )

        with open(DATA_DIR / "family_mapping.json") as f:
            mapping = json.load(f)

        self.id_to_family = {
            int(class_id): family
            for family, class_id in mapping.items()
        }

    def _load_model(self, filename, classes):
        model = MalwareCNN(num_classes=classes)

        checkpoint = torch.load(
            MODEL_DIR / filename,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(checkpoint)
        model.to(DEVICE)
        model.eval()

        return model

    def _prepare(self, features, scaler):
        array = np.asarray(features, dtype=np.float32)

        if array.ndim == 1:
            array = array.reshape(1, -1)

        if array.ndim != 2 or array.shape[1] != 2381:
            raise ValueError(
                "Expected feature input with 2381 columns."
            )

        if not np.isfinite(array).all():
            raise ValueError("Features contain invalid values.")

        scaled = scaler.transform(array).astype(np.float32)

        return torch.from_numpy(scaled).unsqueeze(1).to(DEVICE)

    def predict_family(self, features):
        inputs = self._prepare(features, self.family_scaler)

        with torch.inference_mode():
            probabilities = torch.softmax(
                self.family_model(inputs), dim=1
            )

        results = []

        for row in probabilities.cpu().numpy():
            class_id = int(np.argmax(row))

            results.append({
                "class_id": class_id,
                "family": self.id_to_family[class_id],
                "confidence": round(float(row[class_id]), 4)
            })

        return results

    def predict_binary(self, features):
        inputs = self._prepare(features, self.binary_scaler)

        with torch.inference_mode():
            probabilities = torch.softmax(
                self.binary_model(inputs), dim=1
            )

        results = []

        for row in probabilities.cpu().numpy():
            class_id = int(np.argmax(row))

            results.append({
                "class_id": class_id,
                "confidence": round(float(row[class_id]), 4),
                "class_probabilities": [
                    round(float(value), 4) for value in row
                ]
            })

        return results


_predictor = None


def get_predictor():
    global _predictor

    if _predictor is None:
        _predictor = MalwarePredictor()

    return _predictor
