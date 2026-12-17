import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "gan_v31"
OUT.mkdir(parents=True, exist_ok=True)

X = np.load(DATA / "X_train.npy", mmap_mode="r")
y = np.load(DATA / "y_train.npy")

indices = np.arange(len(y))
train_idx, val_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

profile = {
    "feature_count": int(X.shape[1]),
    "training_samples": int(len(train_idx)),
    "validation_samples": int(len(val_idx)),
    "seed": 42,
    "presence_threshold": 1e-8,
    "classes": {}
}

for class_id in np.unique(y):
    class_indices = train_idx[y[train_idx] == class_id]
    counts = np.zeros(X.shape[1], dtype=np.int64)
    minima = np.full(X.shape[1], np.inf, dtype=np.float64)
    maxima = np.full(X.shape[1], -np.inf, dtype=np.float64)

    for start in range(0, len(class_indices), 512):
        batch_idx = class_indices[start:start + 512]
        batch = np.asarray(X[batch_idx], dtype=np.float64)

        if not np.isfinite(batch).all():
            raise ValueError(f"Non-finite values in class {class_id}")

        counts += (np.abs(batch) >= 1e-8).sum(axis=0)
        minima = np.minimum(minima, batch.min(axis=0))
        maxima = np.maximum(maxima, batch.max(axis=0))

    n = len(class_indices)
    always_absent = counts == 0
    always_present = counts == n
    variable = (counts > 0) & (counts < n)

    # Exact raw-value constancy, independent of presence.
    constant_value = np.isclose(
        minima, maxima, rtol=0.0, atol=1e-10
    )

    profile["classes"][str(int(class_id))] = {
        "training_samples": int(n),
        "positive_counts": counts.tolist(),
        "always_absent_indices": np.flatnonzero(always_absent).tolist(),
        "always_present_indices": np.flatnonzero(always_present).tolist(),
        "variable_presence_indices": np.flatnonzero(variable).tolist(),
        "constant_value_indices": np.flatnonzero(constant_value).tolist(),
        "constant_raw_values": minima[constant_value].tolist(),
        "variable_value_indices": np.flatnonzero(~constant_value).tolist()
    }

    print(
        f"Class {class_id}: n={n}, "
        f"absent={always_absent.sum()}, "
        f"present={always_present.sum()}, "
        f"variable_presence={variable.sum()}, "
        f"constant_values={constant_value.sum()}"
    )

path = OUT / "family_feature_profile.json"
path.write_text(json.dumps(profile))

print("\nProfile saved:", path)
print("Classes:", len(profile["classes"]))
print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Original GAN V3 files were not modified.")
