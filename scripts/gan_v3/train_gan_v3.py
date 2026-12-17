import json
import random
import joblib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from backend.gan_v3.generator import HybridMalwareGenerator
from backend.gan_v3.discriminator import HybridMalwareDiscriminator
from backend.gan_v3.data import HybridMalwareDataset
from scripts.gan_v3.training_loop import train_gan_v3


# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
SCALER_PATH = ROOT / "models" / "checkpoints" / "scaler.pkl"

MODEL_DIR = ROOT / "models" / "checkpoints" / "gan_v3"
RESULTS_DIR = ROOT / "results" / "gan_v3"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_DIM = 2381
NUM_CLASSES = 57
LATENT_DIM = 128

BATCH_SIZE = 128
EPOCHS = 20

LEARNING_RATE = 0.0001
N_CRITIC = 3

LAMBDA_GP = 10.0
LAMBDA_FM = 1.0
LAMBDA_PRESENCE = 1.0

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Load the trained scaler
scaler = joblib.load(SCALER_PATH)

# StandardScaler representation of raw zero features
# Match HybridMalwareDataset preprocessing exactly
zero_raw = np.zeros((1, INPUT_DIM), dtype=np.float32)
zero_scaled_np = scaler.transform(zero_raw).astype(np.float32)

ZERO_SCALED = torch.tensor(
    zero_scaled_np,
    dtype=torch.float32,
    device=device
)

print("Zero-scaled representation:", ZERO_SCALED.shape)
print("Zero-scaled values finite:", bool(torch.isfinite(ZERO_SCALED).all()))


# Load feature-presence statistics from the exact stratified training split
PROFILE_PATH = RESULTS_DIR / "feature_presence_profile.json"
with PROFILE_PATH.open("r") as f:
    presence_profile = json.load(f)

positive_counts = np.asarray(
    presence_profile["positive_counts"], dtype=np.float64
)
training_count = presence_profile["training_samples"]
negative_counts = training_count - positive_counts

PRESENCE_VARIABLE_MASK = torch.tensor(
    (positive_counts > 0) & (positive_counts < training_count),
    dtype=torch.bool,
    device=device
)

PRESENCE_FIXED_VALUES = torch.tensor(
    (positive_counts == training_count).astype(np.float32),
    dtype=torch.float32,
    device=device
)

positive_weights = np.ones(INPUT_DIM, dtype=np.float32)
variable = (positive_counts > 0) & (positive_counts < training_count)
positive_weights[variable] = np.minimum(
    np.sqrt(negative_counts[variable] / positive_counts[variable]),
    10.0
)

PRESENCE_POS_WEIGHT = torch.tensor(
    positive_weights,
    dtype=torch.float32,
    device=device
)

print("Variable presence features:", int(PRESENCE_VARIABLE_MASK.sum().item()))
print("Fixed presence features:", int((~PRESENCE_VARIABLE_MASK).sum().item()))
print("Maximum positive weight:", float(PRESENCE_POS_WEIGHT.max().item()))

print("GAN Version: 3")
print("Device:", device)
print("Feature dimensions:", INPUT_DIM)
print("Family classes:", NUM_CLASSES)


# =====================================
# LOAD DATA AND SPLIT
# =====================================

X = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
y = np.load(DATA_DIR / "y_train.npy")

if X.shape[1] != INPUT_DIM:
    raise ValueError("Feature dimension mismatch.")

if len(np.unique(y)) != NUM_CLASSES:
    raise ValueError("Expected 57 classes.")

indices = np.arange(len(y))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)

print("Training samples:", len(train_indices))
print("Validation samples:", len(val_indices))


# =====================================
# DATASETS
# =====================================

train_dataset = HybridMalwareDataset(
    DATA_DIR,
    SCALER_PATH,
    train_indices
)

val_dataset = HybridMalwareDataset(
    DATA_DIR,
    SCALER_PATH,
    val_indices
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =====================================
# MODELS
# =====================================

generator = HybridMalwareGenerator(
    LATENT_DIM,
    NUM_CLASSES,
    INPUT_DIM
).to(device)

discriminator = HybridMalwareDiscriminator(
    INPUT_DIM,
    NUM_CLASSES
).to(device)


# =====================================
# OPTIMIZERS
# =====================================

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.0, 0.9)
)

optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.0, 0.9)
)


print("GAN v3 models initialized successfully.")
print("STEP 42 CONFIGURATION COMPLETE")
# =====================================
# LOSS FUNCTIONS
# =====================================

def gradient_penalty(
    discriminator,
    real_samples,
    fake_samples,
    labels
):
    batch_size = real_samples.size(0)

    alpha = torch.rand(
        batch_size, 1,
        device=device
    )

    interpolated = (
        alpha * real_samples
        + (1 - alpha) * fake_samples
    )

    interpolated.requires_grad_(True)

    scores = discriminator(
        interpolated,
        labels
    )

    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.reshape(batch_size, -1)

    gradient_norm = gradients.norm(2, dim=1)

    return ((gradient_norm - 1) ** 2).mean()


def feature_matching_loss(
    real_features,
    fake_features,
    labels
):
    # Match discriminator feature means separately for each family.
    class_losses = []

    for class_id in torch.unique(labels):
        class_mask = labels == class_id

        real_class_features = real_features[class_mask]
        fake_class_features = fake_features[class_mask]

        real_mean = real_class_features.mean(dim=0).detach()
        fake_mean = fake_class_features.mean(dim=0)

        class_losses.append(
            nn.functional.mse_loss(fake_mean, real_mean)
        )

    if not class_losses:
        return fake_features.sum() * 0.0

    return torch.stack(class_losses).mean()


def presence_loss(
    presence_logits,
    real_presence
):
    # Learn only features that vary in the training split.
    variable_logits = presence_logits[:, PRESENCE_VARIABLE_MASK]
    variable_targets = real_presence[:, PRESENCE_VARIABLE_MASK]
    variable_weights = PRESENCE_POS_WEIGHT[PRESENCE_VARIABLE_MASK]

    if variable_logits.numel() == 0:
        return presence_logits.sum() * 0.0

    return nn.functional.binary_cross_entropy_with_logits(
        variable_logits,
        variable_targets,
        pos_weight=variable_weights
    )


def generate_composed_features(
    noise,
    labels,
    straight_through=True
):
    presence_logits, value_predictions = generator(
        noise, labels
    )

    probabilities = torch.sigmoid(presence_logits)

    if straight_through:
        hard_mask = (
            probabilities >= 0.5
        ).to(probabilities.dtype)

        mask = hard_mask - probabilities.detach() + probabilities
    else:
        mask = probabilities

    # Enforce known presence states for constant features.
    fixed_mask = PRESENCE_FIXED_VALUES.unsqueeze(0)
    variable_mask = PRESENCE_VARIABLE_MASK.unsqueeze(0)

    mask = (
        mask * variable_mask.to(mask.dtype)
        + fixed_mask * (~variable_mask).to(mask.dtype)
    )

    # Present features use generated standardized values.
    # Absent features use the scaler representation of raw zero.
    generated_features = (
        mask * value_predictions
        + (1.0 - mask) * ZERO_SCALED
    )

    return (
        generated_features,
        presence_logits,
        value_predictions
    )


print("GAN v3 loss functions initialized.")



# =====================================
# TRAINING ENTRY POINT
# =====================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    if sum([args.smoke, args.pilot, args.full]) != 1:
        raise SystemExit("Choose exactly one: --smoke, --pilot, --full")

    if args.smoke:
        run_epochs, train_batches, val_batches = 1, 2, 1
        critic_updates, prefix = 1, "gan_v3_smoke"
    elif args.pilot:
        run_epochs, train_batches, val_batches = 1, 20, 5
        critic_updates, prefix = 3, "gan_v3_pilot"
    else:
        run_epochs, train_batches, val_batches = 10, None, 20
        critic_updates, prefix = 1, "gan_v3_fast"

    print(f"Starting {prefix}")
    print("Epochs:", run_epochs)
    print("Training batches:", "ALL" if train_batches is None else train_batches)
    print("Validation batches:", val_batches)
    print("Critic updates:", critic_updates)
    print("Device:", device)

    train_gan_v3(
        generator=generator,
        discriminator=discriminator,
        optimizer_G=optimizer_G,
        optimizer_D=optimizer_D,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        latent_dim=LATENT_DIM,
        epochs=run_epochs,
        n_critic=critic_updates,
        lambda_gp=LAMBDA_GP,
        lambda_fm=LAMBDA_FM,
        lambda_presence=LAMBDA_PRESENCE,
        feature_matching_loss=feature_matching_loss,
        presence_loss=presence_loss,
        generate_composed_features=generate_composed_features,
        checkpoint_dir=MODEL_DIR,
        results_dir=RESULTS_DIR,
        max_train_batches=train_batches,
        max_val_batches=val_batches,
        checkpoint_prefix=prefix,
        save_every=1
    )
