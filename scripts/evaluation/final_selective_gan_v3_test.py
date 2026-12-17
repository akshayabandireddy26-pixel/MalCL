import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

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
SELECTED = [10, 18, 56]
RATIO = 0.25
BATCH = 256

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

DATA = Path("data/processed")
CKPT = Path("models/checkpoints")
OUT = Path("results/gan_v3")
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", DEVICE)
print("Loading training and test data...")

X_train_raw = np.load(DATA / "X_train.npy").astype(np.float32)
y_train = np.load(DATA / "y_train.npy").astype(np.int64)
X_test_raw = np.load(DATA / "X_test.npy").astype(np.float32)
y_test = np.load(DATA / "y_test.npy").astype(np.int64)

scaler = joblib.load(CKPT / "scaler.pkl")
X_train = scaler.transform(X_train_raw).astype(np.float32)
X_test = scaler.transform(X_test_raw).astype(np.float32)

del X_train_raw, X_test_raw
gc.collect()

print("Training:", X_train.shape)
print("Test:", X_test.shape)
print("Selected families:", SELECTED)

def train_and_evaluate(name, X, y):
    print("\nTraining:", name)

    model = ExtraTreesClassifier(
        n_estimators=100,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X, y)
    pred = model.predict(X_test)

    report = classification_report(
        y_test, pred, output_dict=True, zero_division=0
    )

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, pred)
        ),
        "macro_f1": float(
            f1_score(y_test, pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_test, pred, average="weighted", zero_division=0)
        ),
    }

    family_rows = []
    for cid in sorted(np.unique(y_test)):
        r = report.get(str(int(cid)), {})
        family_rows.append({
            "family_id": int(cid),
            "precision": r.get("precision", 0),
            "recall": r.get("recall", 0),
            "f1": r.get("f1-score", 0),
            "support": r.get("support", 0),
        })

    print(json.dumps(metrics, indent=2))
    del model, pred
    gc.collect()
    return metrics, family_rows

# Model A: real training data only
baseline, baseline_families = train_and_evaluate(
    "Real_only", X_train, y_train
)

# Load GAN v3
print("\nLoading GAN v3 checkpoint...")
generator = HybridMalwareGenerator(
    LATENT, CLASSES, FEATURES
).to(DEVICE)

checkpoint = torch.load(
    CKPT / "gan_v3/gan_v3_fast_final.pth",
    map_location=DEVICE,
    weights_only=True,
)
generator.load_state_dict(checkpoint["generator_state_dict"])
generator.eval()
del checkpoint
gc.collect()

# Presence composition profile
profile = json.loads(
    (OUT / "feature_presence_profile.json").read_text()
)
counts = np.asarray(profile["positive_counts"], dtype=np.int64)
training_count = int(profile["training_samples"])

variable = (counts > 0) & (counts < training_count)
fixed = counts == training_count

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

synthetic_x, synthetic_y = [], []

print("\nGenerating 25% synthetic samples for selected families...")

for cid in SELECTED:
    real_count = int((y_train == cid).sum())
    n_generate = max(1, int(real_count * RATIO))
    chunks = []

    for start in range(0, n_generate, BATCH):
        n = min(BATCH, n_generate - start)
        z = torch.randn(n, LATENT, device=DEVICE)
        labels = torch.full(
            (n,), cid, dtype=torch.long, device=DEVICE
        )

        with torch.inference_mode():
            logits, values = generator(z, labels)
            predicted = torch.sigmoid(logits) >= 0.5
            mask = torch.where(
                variable_t, predicted, fixed_t.expand_as(predicted)
            )
            fake = torch.where(
                mask, values, zero_t.expand_as(values)
            )

        chunks.append(fake.cpu().numpy().astype(np.float32))

    family_fake = np.concatenate(chunks)
    synthetic_x.append(family_fake)
    synthetic_y.append(
        np.full(n_generate, cid, dtype=np.int64)
    )
    print(f"Family {cid}: {n_generate} generated")

del generator
gc.collect()

X_fake = np.concatenate(synthetic_x)
y_fake = np.concatenate(synthetic_y)

X_augmented = np.concatenate([X_train, X_fake])
y_augmented = np.concatenate([y_train, y_fake])

# Model B: real + selective GAN v3
selective, selective_families = train_and_evaluate(
    "Real_plus_selective_GAN_v3_25pct",
    X_augmented,
    y_augmented,
)

results = pd.DataFrame([baseline, selective])
results.to_csv(
    OUT / "final_selective_gan_v3_test_comparison.csv",
    index=False,
)

families = []
families.extend(
    [{"model": "Real_only", **r} for r in baseline_families]
)
families.extend(
    [{"model": "Real_plus_selective_GAN_v3_25pct", **r}
     for r in selective_families]
)
pd.DataFrame(families).to_csv(
    OUT / "final_selective_gan_v3_test_per_family.csv",
    index=False,
)

payload = {
    "test_set": "Original held-out real test dataset",
    "selected_families": SELECTED,
    "augmentation_ratio": RATIO,
    "synthetic_samples": int(len(X_fake)),
    "results": [baseline, selective],
}
(OUT / "final_selective_gan_v3_test.json").write_text(
    json.dumps(payload, indent=2)
)

print("\n=== FINAL SELECTIVE GAN V3 TEST COMPARISON ===")
print(results.to_string(index=False))

print("\nSaved:")
print(OUT / "final_selective_gan_v3_test_comparison.csv")
print(OUT / "final_selective_gan_v3_test_per_family.csv")
print(OUT / "final_selective_gan_v3_test.json")
print("\nFINAL TEST COMPARISON COMPLETE")
