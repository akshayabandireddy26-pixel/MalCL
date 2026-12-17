import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from backend.gan_v3.generator import HybridMalwareGenerator
from backend.gan_v3.data import HybridMalwareDataset
from backend.gan_v31.family_profile import FamilyFeatureProfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
SCALER_PATH = ROOT / "models" / "checkpoints" / "scaler.pkl"
PROFILE_PATH = ROOT / "results" / "gan_v31" / "family_feature_profile.json"
CHECKPOINT_DIR = ROOT / "models" / "checkpoints" / "gan_v31"
RESULTS_DIR = ROOT / "results" / "gan_v31"

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

torch.manual_seed(2026)
np.random.seed(2026)

y = np.load(DATA / "y_train.npy")
indices = np.arange(len(y))
_, val_indices = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=y
)

dataset = HybridMalwareDataset(
    DATA, SCALER_PATH, val_indices
)
loader = DataLoader(
    dataset, batch_size=128, shuffle=False, num_workers=0
)

scaler = joblib.load(SCALER_PATH)
profile = FamilyFeatureProfile(PROFILE_PATH, scaler, device)

results = {}

for epoch in (2, 7, 10):
    path = CHECKPOINT_DIR / f"gan_v31_epoch_{epoch}.pth"
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    generator = HybridMalwareGenerator(128, 57, 2381).to(device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()

    tp = np.zeros(57, dtype=np.int64)
    fp = np.zeros(57, dtype=np.int64)
    fn = np.zeros(57, dtype=np.int64)

    real_sum = np.zeros((57, 2381), dtype=np.float64)
    fake_sum = np.zeros((57, 2381), dtype=np.float64)
    real_sq = np.zeros((57, 2381), dtype=np.float64)
    fake_sq = np.zeros((57, 2381), dtype=np.float64)
    counts = np.zeros(57, dtype=np.int64)

    total_presence_loss = 0.0
    total_variable_features = 0
    total_samples = 0

    torch.manual_seed(2026)

    with torch.no_grad():
        for real, real_presence, labels in loader:
            real = real.to(device)
            real_presence = real_presence.to(device)
            labels = labels.to(device)

            noise = torch.randn(real.size(0), 128, device=device)
            logits, values = generator(noise, labels)
            fake = profile.compose(logits, values, labels, True)

            loss = profile.presence_loss(logits, real_presence, labels)
            batch_variable = profile.variable[labels]

            total_presence_loss += loss.item() * batch_variable.sum().item()
            total_variable_features += batch_variable.sum().item()
            total_samples += real.size(0)

            predicted = (torch.sigmoid(logits) >= 0.5) & batch_variable
            target = (real_presence >= 0.5) & batch_variable

            for c in torch.unique(labels).tolist():
                mask = labels == c
                tp[c] += (predicted[mask] & target[mask]).sum().item()
                fp[c] += (
                    predicted[mask] & ~target[mask] & batch_variable[mask]
                ).sum().item()
                fn[c] += (
                    ~predicted[mask] & target[mask]
                ).sum().item()

                r = real[mask].float().cpu().numpy().astype(np.float64)
                f = fake[mask].float().cpu().numpy().astype(np.float64)

                real_sum[c] += r.sum(axis=0)
                fake_sum[c] += f.sum(axis=0)
                real_sq[c] += (r ** 2).sum(axis=0)
                fake_sq[c] += (f ** 2).sum(axis=0)
                counts[c] += int(mask.sum().item())

    family_results = []
    family_f1 = []

    for c in range(57):
        precision = tp[c] / max(tp[c] + fp[c], 1)
        recall = tp[c] / max(tp[c] + fn[c], 1)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        n = counts[c]
        rm = real_sum[c] / n
        fm = fake_sum[c] / n

        rv = np.maximum(real_sq[c] / n - rm ** 2, 0)
        fv = np.maximum(fake_sq[c] / n - fm ** 2, 0)

        mean_mae = float(np.mean(np.abs(rm - fm)))
        std_mae = float(np.mean(np.abs(np.sqrt(rv) - np.sqrt(fv))))

        family_f1.append(f1)
        family_results.append({
            "class_id": c,
            "samples": int(n),
            "presence_precision": float(precision),
            "presence_recall": float(recall),
            "presence_f1": float(f1),
            "feature_mean_mae": mean_mae,
            "feature_std_mae": std_mae
        })

    macro_f1 = float(np.mean(family_f1))

    results[str(epoch)] = {
        "checkpoint": str(path),
        "validation_samples": int(total_samples),
        "presence_loss": total_presence_loss / max(total_variable_features, 1),
        "macro_family_f1": macro_f1,
        "family_results": family_results
    }

    print(f"\nEPOCH {epoch}")
    print("Validation samples:", total_samples)
    print("Macro family F1:", round(macro_f1, 6))
    print("Presence loss:", round(results[str(epoch)]["presence_loss"], 6))
    print("Families evaluated:", len(family_results))

output = RESULTS_DIR / "gan_v31_full_validation.json"
output.write_text(json.dumps(results, indent=2))

print("\nFull validation saved:", output)
print("\nEvaluation completed.")
