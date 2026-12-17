import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

from backend.gan_v3.generator import HybridMalwareGenerator
from backend.gan_v31.family_profile import FamilyFeatureProfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
SCALER_PATH = ROOT / "models" / "checkpoints" / "scaler.pkl"
V3_PROFILE_PATH = ROOT / "results" / "gan_v3" / "feature_presence_profile.json"
V31_PROFILE_PATH = ROOT / "results" / "gan_v31" / "family_feature_profile.json"

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

X = np.load(DATA / "X_train.npy", mmap_mode="r")
y = np.load(DATA / "y_train.npy")

_, val_indices = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = joblib.load(SCALER_PATH)
v31_profile = FamilyFeatureProfile(V31_PROFILE_PATH, scaler, device)

with open(V3_PROFILE_PATH) as f:
    v3_profile = json.load(f)

counts = np.asarray(v3_profile["positive_counts"])
n = v3_profile["training_samples"]

v3_variable = torch.tensor(
    (counts > 0) & (counts < n), device=device
)
v3_fixed = torch.tensor(
    (counts == n).astype(np.float32), device=device
)

zero_scaled = torch.tensor(
    scaler.transform(
        np.zeros((1, 2381), dtype=np.float32)
    ).astype(np.float32),
    device=device
)

models = [
    (
        "V3_epoch10",
        ROOT / "models/checkpoints/gan_v3/gan_v3_fast_epoch_10.pth",
        "v3"
    ),
    (
        "V31_epoch7",
        ROOT / "models/checkpoints/gan_v31/gan_v31_epoch_7.pth",
        "v31"
    ),
    (
        "V31_epoch10",
        ROOT / "models/checkpoints/gan_v31/gan_v31_epoch_10.pth",
        "v31"
    )
]

results = {}

for name, checkpoint_path, version in models:
    print(f"\nEvaluating {name}...")

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )

    generator = HybridMalwareGenerator(128, 57, 2381).to(device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()

    family_results = []
    all_ks = []
    nonfinite = 0

    for c in range(57):
        real_indices = val_indices[y[val_indices] == c]
        real = np.asarray(X[real_indices], dtype=np.float32)

        torch.manual_seed(5000 + c)
        labels = torch.full((200,), c, device=device, dtype=torch.long)
        noise = torch.randn(200, 128, device=device)

        with torch.no_grad():
            logits, values = generator(noise, labels)

            if version == "v31":
                generated_scaled = v31_profile.compose(
                    logits, values, labels, True
                )
            else:
                probabilities = torch.sigmoid(logits)
                mask = (probabilities >= 0.5).float()
                mask = (
                    mask * v3_variable.float().unsqueeze(0)
                    + v3_fixed.unsqueeze(0)
                )
                generated_scaled = (
                    mask * values + (1.0 - mask) * zero_scaled
                )

        generated_raw = scaler.inverse_transform(
            generated_scaled.cpu().numpy()
        )

        nonfinite += int((~np.isfinite(generated_raw)).sum())

        if not np.isfinite(generated_raw).all():
            raise ValueError(f"Non-finite output in {name}, class {c}")

        ks = ks_2samp(
            real, generated_raw, axis=0, method="asymp"
        ).statistic

        all_ks.extend(ks.tolist())

        family_results.append({
            "class_id": c,
            "mean_ks": float(np.mean(ks)),
            "median_ks": float(np.median(ks)),
            "ks_above_0_5": int((ks > 0.5).sum())
        })

    results[name] = {
        "checkpoint": str(checkpoint_path),
        "families": 57,
        "generated_per_family": 200,
        "mean_ks": float(np.mean(all_ks)),
        "median_ks": float(np.median(all_ks)),
        "features_ks_above_0_5": int(np.sum(np.asarray(all_ks) > 0.5)),
        "nonfinite_values": nonfinite,
        "family_results": family_results
    }

    print("Mean KS:", round(results[name]["mean_ks"], 6))
    print("Median KS:", round(results[name]["median_ks"], 6))
    print("Features with KS > 0.5:", results[name]["features_ks_above_0_5"])
    print("Non-finite values:", nonfinite)

output = ROOT / "results" / "gan_v31" / "v3_v31_comparison.json"
output.write_text(json.dumps(results, indent=2))

print("\n===== FINAL COMPARISON =====")
for name, result in results.items():
    print(
        name,
        "| Mean KS:", round(result["mean_ks"], 6),
        "| Median KS:", round(result["median_ks"], 6)
    )

print("\nSaved:", output)
