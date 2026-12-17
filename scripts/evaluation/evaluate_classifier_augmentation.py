import json
import gc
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

from backend.gan.generator import MalwareGenerator
from backend.gan_v3.generator import HybridMalwareGenerator

ROOT = Path(".")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

DATA = ROOT / "data/processed"
CKPT = ROOT / "models/checkpoints"
OUT = ROOT / "results/gan_v3"
OUT.mkdir(parents=True, exist_ok=True)

LATENT = 128
FEATURES = 2381
CLASSES = 57
AUGMENT_RATIO = 0.50
BATCH_SIZE = 256
SEED = 42

print("Device:", DEVICE)
print("Loading real training and held-out test data...")

X_train_raw = np.load(DATA / "X_train.npy").astype(np.float32)
y_train = np.load(DATA / "y_train.npy").astype(np.int64)
X_test_raw = np.load(DATA / "X_test.npy").astype(np.float32)
y_test = np.load(DATA / "y_test.npy").astype(np.int64)

scaler = joblib.load(CKPT / "scaler.pkl")
X_train = scaler.transform(X_train_raw).astype(np.float32)
X_test = scaler.transform(X_test_raw).astype(np.float32)

del X_train_raw, X_test_raw
gc.collect()

if X_train.shape[1] != FEATURES or X_test.shape[1] != FEATURES:
    raise ValueError("Unexpected feature dimension.")
if len(np.unique(y_train)) != CLASSES:
    raise ValueError("Unexpected number of training classes.")

print("Train:", X_train.shape, "Test:", X_test.shape)
print("Families:", len(np.unique(y_train)))

def load_v2():
    model = MalwareGenerator(LATENT, CLASSES, FEATURES).to(DEVICE)
    checkpoint = torch.load(
        CKPT / "gan_v2/gan_v2_final.pth",
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["generator"])
    model.eval()
    return model

def load_v3():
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
    return model

def generate(model, version):
    rng = np.random.default_rng(SEED)
    generated_x, generated_y = [], []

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

    print(f"Generating {version} synthetic samples...")

    for class_id in range(CLASSES):
        real_count = int((y_train == class_id).sum())
        n_generate = max(1, int(real_count * AUGMENT_RATIO))

        pieces = []
        for start in range(0, n_generate, BATCH_SIZE):
            n = min(BATCH_SIZE, n_generate - start)
            z = torch.randn(n, LATENT, device=DEVICE)
            labels = torch.full(
                (n,), class_id, dtype=torch.long, device=DEVICE
            )

            with torch.inference_mode():
                if version == "GAN_v2":
                    fake = model(z, labels)
                else:
                    logits, values = model(z, labels)
                    predicted = torch.sigmoid(logits) >= 0.5
                    mask = torch.where(
                        torch.as_tensor(
                            variable, dtype=torch.bool, device=DEVICE
                        ).unsqueeze(0),
                        predicted,
                        torch.as_tensor(
                            fixed, dtype=torch.bool, device=DEVICE
                        ).unsqueeze(0).expand_as(predicted),
                    )
                    zero_t = torch.as_tensor(
                        zero_scaled, dtype=torch.float32, device=DEVICE
                    ).reshape(1, -1)
                    fake = torch.where(
                        mask, values, zero_t.expand_as(values)
                    )

            pieces.append(fake.cpu().numpy().astype(np.float32))

        generated_x.append(np.concatenate(pieces, axis=0))
        generated_y.append(
            np.full(n_generate, class_id, dtype=np.int64)
        )

        if (class_id + 1) % 10 == 0:
            print(f"  Generated families: {class_id + 1}/{CLASSES}")

    return np.concatenate(generated_x), np.concatenate(generated_y)

def evaluate(name, X, y):
    print(f"\nTraining classifier: {name}")
    clf = ExtraTreesClassifier(
        n_estimators=100,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(X, y)

    predictions = clf.predict(X_test)
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    result = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_test, predictions, average="weighted", zero_division=0)
        ),
    }

    per_class = []
    for class_id in sorted(np.unique(y_test)):
        key = str(int(class_id))
        per_class.append({
            "family_id": int(class_id),
            "precision": report.get(key, {}).get("precision", 0),
            "recall": report.get(key, {}).get("recall", 0),
            "f1": report.get(key, {}).get("f1-score", 0),
            "support": report.get(key, {}).get("support", 0),
        })

    print(json.dumps(result, indent=2))
    del clf, predictions
    gc.collect()
    return result, per_class

results = []
family_results = []

# 1. Real data only
baseline, baseline_family = evaluate(
    "Real_only", X_train, y_train
)
results.append(baseline)
family_results.extend(
    [{"model": "Real_only", **row} for row in baseline_family]
)

# 2. Real data + GAN v2 synthetic data
v2 = load_v2()
v2_x, v2_y = generate(v2, "GAN_v2")
del v2
gc.collect()

X_v2 = np.concatenate([X_train, v2_x])
y_v2 = np.concatenate([y_train, v2_y])
del v2_x, v2_y
gc.collect()

v2_result, v2_family = evaluate("Real_plus_GAN_v2", X_v2, y_v2)
results.append(v2_result)
family_results.extend(
    [{"model": "Real_plus_GAN_v2", **row} for row in v2_family]
)
del X_v2, y_v2
gc.collect()

# 3. Real data + GAN v3 synthetic data
v3 = load_v3()
v3_x, v3_y = generate(v3, "GAN_v3")
del v3
gc.collect()

X_v3 = np.concatenate([X_train, v3_x])
y_v3 = np.concatenate([y_train, v3_y])
del v3_x, v3_y
gc.collect()

v3_result, v3_family = evaluate("Real_plus_GAN_v3", X_v3, y_v3)
results.append(v3_result)
family_results.extend(
    [{"model": "Real_plus_GAN_v3", **row} for row in v3_family]
)

summary = pd.DataFrame(results)
summary.to_csv(OUT / "classifier_augmentation_comparison.csv", index=False)

pd.DataFrame(family_results).to_csv(
    OUT / "classifier_per_family_comparison.csv", index=False
)

payload = {
    "augmentation_ratio": AUGMENT_RATIO,
    "classifier": "ExtraTreesClassifier",
    "test_set": "Original held-out real test set",
    "results": results,
}
(OUT / "classifier_augmentation_comparison.json").write_text(
    json.dumps(payload, indent=2)
)

print("\n=== CLASSIFIER AUGMENTATION COMPARISON ===")
print(summary.to_string(index=False))
print("\nSaved:")
print(OUT / "classifier_augmentation_comparison.csv")
print(OUT / "classifier_per_family_comparison.csv")
print(OUT / "classifier_augmentation_comparison.json")
print("\nEVALUATION COMPLETE")
