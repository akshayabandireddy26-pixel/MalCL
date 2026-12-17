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
PROFILE_PATH = ROOT / "results" / "gan_v31" / "family_feature_profile.json"
CHECKPOINT_DIR = ROOT / "models" / "checkpoints" / "gan_v31"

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
profile = FamilyFeatureProfile(PROFILE_PATH, scaler, device)

results = {}

for epoch in (7, 10):
    checkpoint = torch.load(
        CHECKPOINT_DIR / f"gan_v31_epoch_{epoch}.pth",
        map_location=device,
        weights_only=False
    )

    generator = HybridMalwareGenerator(128, 57, 2381).to(device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()

    family_results = []
    all_ks = []
    nonfinite = 0
    outside_range = 0
    total_values = 0

    for c in range(57):
        real_indices = val_indices[y[val_indices] == c]
        real = np.asarray(X[real_indices], dtype=np.float32)

        torch.manual_seed(5000 + c)
        labels = torch.full((200,), c, device=device, dtype=torch.long)
        noise = torch.randn(200, 128, device=device)

        with torch.no_grad():
            logits, values = generator(noise, labels)
            generated_scaled = profile.compose(
                logits, values, labels, straight_through=True
            ).cpu().numpy()

        generated_raw = scaler.inverse_transform(generated_scaled)

        nonfinite += int((~np.isfinite(generated_raw)).sum())
        total_values += generated_raw.size

        feature_ks = ks_2samp(
            real, generated_raw, axis=0, method="asymp"
        ).statistic

        all_ks.extend(feature_ks.tolist())

        real_min = real.min(axis=0)
        real_max = real.max(axis=0)

        outside = (
            (generated_raw < real_min)
            | (generated_raw > real_max)
        )

        outside_range += int(outside.sum())

        family_results.append({
            "class_id": c,
            "real_samples": len(real),
            "generated_samples": len(generated_raw),
            "mean_ks": float(np.mean(feature_ks)),
            "median_ks": float(np.median(feature_ks)),
            "features_ks_above_0_5": int((feature_ks > 0.5).sum()),
            "outside_real_minmax_fraction": float(outside.mean())
        })

    results[str(epoch)] = {
        "generated_samples_per_family": 200,
        "total_generated_samples": 57 * 200,
        "mean_ks": float(np.mean(all_ks)),
        "median_ks": float(np.median(all_ks)),
        "nonfinite_values": nonfinite,
        "outside_real_minmax_fraction": outside_range / total_values,
        "family_results": family_results
    }

    print(f"\n===== EPOCH {epoch} =====")
    print("Mean KS:", round(results[str(epoch)]["mean_ks"], 6))
    print("Median KS:", round(results[str(epoch)]["median_ks"], 6))
    print("Non-finite values:", nonfinite)
    print(
        "Outside real min/max fraction:",
        round(results[str(epoch)]["outside_real_minmax_fraction"], 6)
    )

output = ROOT / "results" / "gan_v31" / "gan_v31_distribution_validation.json"
output.write_text(json.dumps(results, indent=2))

print("\nDistribution results saved:", output)
