import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)

from backend.gan_v3.generator import HybridMalwareGenerator

SEED = 42
LATENT = 128
FEATURES = 2381
CLASSES = 57
RATIOS = [0.10, 0.25, 0.50, 1.00]
BATCH_SIZE = 256
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

DATA = Path("data/processed")
CKPT = Path("models/checkpoints")
OUT = Path("results/gan_v3")
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", DEVICE)
print("Loading data...")

X_raw = np.load(DATA / "X_train.npy").astype(np.float32)
y = np.load(DATA / "y_train.npy").astype(np.int64)
scaler = joblib.load(CKPT / "scaler.pkl")
X = scaler.transform(X_raw).astype(np.float32)
del X_raw
gc.collect()

train_idx, val_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

X_fit, y_fit = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

print("Training split:", X_fit.shape)
print("Validation split:", X_val.shape)

def make_classifier():
    return ExtraTreesClassifier(
        n_estimators=100,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )

def score_model(name, train_x, train_y):
    print("\nTraining:", name)
    clf = make_classifier()
    clf.fit(train_x, train_y)
    pred = clf.predict(X_val)

    report = classification_report(
        y_val, pred, output_dict=True, zero_division=0
    )

    result = {
        "experiment": name,
        "accuracy": float(accuracy_score(y_val, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_val, pred)
        ),
        "macro_f1": float(
            f1_score(y_val, pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_val, pred, average="weighted", zero_division=0)
        ),
    }

    per_family = []
    for cid in sorted(np.unique(y_val)):
        r = report.get(str(int(cid)), {})
        per_family.append({
            "family_id": int(cid),
            "f1": float(r.get("f1-score", 0)),
            "support": int(r.get("support", 0)),
        })

    print(json.dumps(result, indent=2))
    del clf, pred
    gc.collect()
    return result, per_family

# Baseline: real training data only
baseline, family_scores = score_model(
    "Real_only_validation", X_fit, y_fit
)

# Select weak families using validation results only
family_df = pd.DataFrame(family_scores)
selected = family_df[
    (family_df["f1"] < 0.50) &
    (family_df["support"] >= 10)
]["family_id"].astype(int).tolist()

print("\nSelected weak families:", selected)
print("Number selected:", len(selected))

if not selected:
    raise RuntimeError(
        "No families met the selection criteria. Review validation results."
    )

# Load GAN v3
model = HybridMalwareGenerator(
    LATENT, CLASSES, FEATURES
).to(DEVICE)

checkpoint = torch.load(
    CKPT / "gan_v3/gan_v3_fast_final.pth",
    map_location=DEVICE,
    weights_only=True,
)
model.load_state_dict(checkpoint["generator_state_dict"])
model.eval()
del checkpoint
gc.collect()

profile = json.loads(
    (OUT / "feature_presence_profile.json").read_text()
)
positive_counts = np.asarray(
    profile["positive_counts"], dtype=np.int64
)
training_count = int(profile["training_samples"])

variable = (positive_counts > 0) & (
    positive_counts < training_count
)
fixed = positive_counts == training_count

zero_scaled = scaler.transform(
    np.zeros((1, FEATURES), dtype=np.float32)
)[0].astype(np.float32)

variable_t = torch.as_tensor(
    variable, dtype=torch.bool, device=DEVICE
).unsqueeze(0)
fixed_t = torch.as_tensor(
    fixed, dtype=torch.bool, device=DEVICE
).unsqueeze(0)
zero_t = torch.as_tensor(
    zero_scaled, dtype=torch.float32, device=DEVICE
).reshape(1, -1)

# Generate a maximum 100% augmentation pool per selected family.
synthetic = {}
print("\nGenerating targeted GAN v3 samples...")

for cid in selected:
    class_count = int((y_fit == cid).sum())
    n_total = max(1, class_count)

    chunks = []
    for start in range(0, n_total, BATCH_SIZE):
        n = min(BATCH_SIZE, n_total - start)
        z = torch.randn(n, LATENT, device=DEVICE)
        labels = torch.full(
            (n,), cid, dtype=torch.long, device=DEVICE
        )

        with torch.inference_mode():
            logits, values = model(z, labels)
            predicted = torch.sigmoid(logits) >= 0.5
            mask = torch.where(
                variable_t, predicted, fixed_t.expand_as(predicted)
            )
            fake = torch.where(
                mask, values, zero_t.expand_as(values)
            )

        chunks.append(fake.cpu().numpy().astype(np.float32))

    synthetic[cid] = np.concatenate(chunks)
    print(f"Family {cid}: generated {len(synthetic[cid])} samples")

del model
gc.collect()

# Sweep augmentation ratios using the same generated pool.
results = [baseline]
family_output = [
    {"experiment": "Real_only_validation", **row}
    for row in family_scores
]

for ratio in RATIOS:
    aug_x, aug_y = [], []

    for cid in selected:
        pool = synthetic[cid]
        n = min(len(pool), max(1, int((y_fit == cid).sum() * ratio)))
        aug_x.append(pool[:n])
        aug_y.append(np.full(n, cid, dtype=np.int64))

    X_aug = np.concatenate(aug_x)
    y_aug = np.concatenate(aug_y)

    X_combined = np.concatenate([X_fit, X_aug])
    y_combined = np.concatenate([y_fit, y_aug])

    name = f"Selective_GAN_v3_{int(ratio * 100)}pct"
    result, fam = score_model(name, X_combined, y_combined)

    results.append(result)
    family_output.extend(
        [{"experiment": name, **row} for row in fam]
    )

    del X_aug, y_aug, X_combined, y_combined
    gc.collect()

summary = pd.DataFrame(results)
summary.to_csv(
    OUT / "selective_gan_v3_validation_comparison.csv",
    index=False,
)
pd.DataFrame(family_output).to_csv(
    OUT / "selective_gan_v3_validation_per_family.csv",
    index=False,
)

payload = {
    "validation_only": True,
    "split": "80/20 stratified, random_state=42",
    "selection_rule": "Baseline validation F1 < 0.50 and support >= 10",
    "selected_families": selected,
    "augmentation_ratios": RATIOS,
    "results": results,
}
(OUT / "selective_gan_v3_validation.json").write_text(
    json.dumps(payload, indent=2)
)

print("\n=== SELECTIVE GAN V3 VALIDATION RESULTS ===")
print(summary.to_string(index=False))
print("\nSelected families:", selected)
print("\nSaved results in:", OUT)
print("VALIDATION EXPERIMENT COMPLETE")
