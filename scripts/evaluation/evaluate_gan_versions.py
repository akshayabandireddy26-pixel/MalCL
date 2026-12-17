import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from backend.gan.generator import MalwareGenerator
from backend.gan_v3.generator import HybridMalwareGenerator

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LATENT = 128
CLASSES = 57
FEATURES = 2381
N_PER_CLASS = 100
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

OUT = ROOT / "results/gan_v3"
OUT.mkdir(parents=True, exist_ok=True)

def load_v2():
    ckpt = torch.load(
        ROOT / "models/checkpoints/gan_v2/gan_v2_final.pth",
        map_location="cpu", weights_only=True
    )
    model = MalwareGenerator(LATENT, CLASSES, FEATURES)
    model.load_state_dict(ckpt["generator"], strict=True)
    model.to(DEVICE).eval()
    return model, ckpt

def load_v3():
    ckpt = torch.load(
        ROOT / "models/checkpoints/gan_v3/gan_v3_fast_final.pth",
        map_location="cpu", weights_only=False
    )
    model = HybridMalwareGenerator(LATENT, CLASSES, FEATURES)
    model.load_state_dict(ckpt["generator_state_dict"], strict=True)
    model.to(DEVICE).eval()
    return model, ckpt

def generate_v2(model, labels):
    z = torch.randn(len(labels), LATENT, device=DEVICE)
    with torch.inference_mode():
        return model(z, labels).cpu().numpy()

def generate_v3(model, labels, zero_scaled, variable_mask, fixed_presence):
    z = torch.randn(len(labels), LATENT, device=DEVICE)
    variable_t = torch.as_tensor(variable_mask, dtype=torch.bool, device=DEVICE)
    fixed_t = torch.as_tensor(fixed_presence, dtype=torch.bool, device=DEVICE)
    zero_t = torch.as_tensor(zero_scaled, dtype=torch.float32, device=DEVICE).reshape(1, -1)

    with torch.inference_mode():
        logits, values = model(z, labels)
        predicted = torch.sigmoid(logits) >= 0.5
        mask = torch.where(
            variable_t.unsqueeze(0),
            predicted,
            fixed_t.unsqueeze(0).expand_as(predicted)
        )
        generated = torch.where(mask, values, zero_t.expand_as(values))

    return generated.cpu().numpy(), mask.cpu().numpy()

def stats(real, fake):
    return {
        "real_mean": float(real.mean()),
        "generated_mean": float(fake.mean()),
        "mean_absolute_mean_difference": float(
            np.abs(real.mean(axis=0) - fake.mean(axis=0)).mean()
        ),
        "real_std": float(real.std()),
        "generated_std": float(fake.std()),
        "mean_absolute_std_difference": float(
            np.abs(real.std(axis=0) - fake.std(axis=0)).mean()
        ),
        "real_scaled_near_zero_fraction": float((np.abs(real) < 1e-8).mean()),
        "generated_scaled_near_zero_fraction": float((np.abs(fake) < 1e-8).mean()),
        "generated_finite": bool(np.isfinite(fake).all()),
    }

def main():
    print("Device:", DEVICE)
    print("Loading held-out test set...")
    X = np.load(ROOT / "data/processed/X_test.npy")
    y = np.load(ROOT / "data/processed/y_test.npy")
    scaler = joblib.load(ROOT / "models/checkpoints/scaler.pkl")

    if X.shape != (8443, FEATURES) or len(y) != len(X):
        raise ValueError("Unexpected test dataset dimensions.")
    if not np.isfinite(X).all():
        raise ValueError("Test data contains non-finite values.")

    X_scaled = scaler.transform(X).astype(np.float32)

    print("Loading GAN v2 and GAN v3...")
    v2, c2 = load_v2()
    v3, c3 = load_v3()

    profile_path = OUT / "feature_presence_profile.json"
    profile = json.loads(profile_path.read_text())

    positive_counts = np.asarray(profile["positive_counts"], dtype=np.int64)
    training_count = int(profile["training_samples"])

    if positive_counts.shape != (FEATURES,):
        raise ValueError(f"Unexpected positive_counts shape: {positive_counts.shape}")

    variable = (positive_counts > 0) & (positive_counts < training_count)
    fixed = (positive_counts == training_count)

    zero_scaled = scaler.transform(
        np.zeros((1, FEATURES), dtype=np.float32)
    )[0].astype(np.float32)

    print("Variable presence features:", int(variable.sum()))
    print("Fixed absent features:", int((positive_counts == 0).sum()))
    print("Fixed present features:", int(fixed.sum()))

    print("Generating samples...")
    rows = []
    summaries = {}

    for class_id in range(CLASSES):
        count = min(N_PER_CLASS, int((y == class_id).sum()))
        if count == 0:
            continue

        labels = torch.full(
            (count,), class_id, dtype=torch.long, device=DEVICE
        )
        real = X_scaled[y == class_id][:count]

        fake2 = generate_v2(v2, labels)
        fake3, mask3 = generate_v3(
            v3, labels, zero_scaled, variable, fixed
        )

        for name, fake in (("GAN_v2", fake2), ("GAN_v3", fake3)):
            item = stats(real, fake)
            item.update({
                "model": name,
                "class_id": class_id,
                "test_samples": count
            })
            rows.append(item)

        summaries[str(class_id)] = {
            "test_samples": count,
            "gan_v2": stats(real, fake2),
            "gan_v3": stats(real, fake3),
            "gan_v3_presence_rate": float(mask3.mean())
        }

        print(f"Family {class_id + 1}/{CLASSES} evaluated")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gan_v2_v3_family_evaluation.csv", index=False)

    # Aggregate generated-sample statistics; not a classifier score.
    aggregate = {}
    for name in ("GAN_v2", "GAN_v3"):
        subset = df[df.model == name]
        aggregate[name] = {
            "evaluated_families": int(len(subset)),
            "mean_feature_mean_difference": float(
                subset.mean_absolute_mean_difference.mean()
            ),
            "mean_feature_std_difference": float(
                subset.mean_absolute_std_difference.mean()
            ),
            "mean_generated_scaled_near_zero_fraction": float(
                subset.generated_scaled_near_zero_fraction.mean()
            ),
            "all_generated_finite": bool(
                subset.generated_finite.all()
            )
        }

    report = {
        "evaluation": "GAN v2 vs GAN v3 generated-feature distribution",
        "device": str(DEVICE),
        "test_dataset_shape": list(X.shape),
        "test_family_count": int(len(np.unique(y))),
        "samples_per_family_max": N_PER_CLASS,
        "gan_v2_checkpoint_epoch": int(c2["epoch"]),
        "gan_v3_checkpoint_epoch": int(c3["epoch"]),
        "aggregate": aggregate,
        "family_results": summaries,
        "limitations": [
            "Distribution metrics are not malware classification accuracy.",
            "GAN v2 and GAN v3 use different generation architectures.",
            "Generated samples are compared with held-out real samples.",
            "A downstream classifier evaluation is still required."
        ]
    }

    (OUT / "gan_v2_v3_evaluation.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== EVALUATION COMPLETE ===")
    print(json.dumps(aggregate, indent=2))
    print("CSV:", OUT / "gan_v2_v3_family_evaluation.csv")
    print("JSON:", OUT / "gan_v2_v3_evaluation.json")

if __name__ == "__main__":
    main()
