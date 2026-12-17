import argparse
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.optim as optim

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from backend.gan_v3.generator import HybridMalwareGenerator
from backend.gan_v3.discriminator import HybridMalwareDiscriminator
from backend.gan_v3.data import HybridMalwareDataset
from backend.gan_v31.family_profile import FamilyFeatureProfile
from scripts.gan_v31.training_loop import train


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
SCALER_PATH = ROOT / "models" / "checkpoints" / "scaler.pkl"
PROFILE_PATH = ROOT / "results" / "gan_v31" / "family_feature_profile.json"

MODEL_DIR = ROOT / "models" / "checkpoints" / "gan_v31"
RESULTS_DIR = ROOT / "results" / "gan_v31"

INPUT_DIM = 2381
NUM_CLASSES = 57
LATENT_DIM = 128
BATCH_SIZE = 128
SEED = 42

LEARNING_RATE = 0.0001
LAMBDA_GP = 10.0
LAMBDA_FM = 1.0
LAMBDA_PRESENCE = 1.0

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--smoke", action="store_true")
group.add_argument("--pilot", action="store_true")
group.add_argument("--full", action="store_true")
args = parser.parse_args()

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

X = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
y = np.load(DATA_DIR / "y_train.npy")

if X.shape[1] != INPUT_DIM or len(np.unique(y)) != NUM_CLASSES:
    raise ValueError("Dataset dimensions or class count mismatch.")

indices = np.arange(len(y))
train_indices, val_indices = train_test_split(
    indices, test_size=0.2, random_state=SEED, stratify=y
)

train_dataset = HybridMalwareDataset(DATA_DIR, SCALER_PATH, train_indices)
val_dataset = HybridMalwareDataset(DATA_DIR, SCALER_PATH, val_indices)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, drop_last=True
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

scaler = joblib.load(SCALER_PATH)
profile = FamilyFeatureProfile(PROFILE_PATH, scaler, device)

generator = HybridMalwareGenerator(
    LATENT_DIM, NUM_CLASSES, INPUT_DIM
).to(device)

discriminator = HybridMalwareDiscriminator(
    INPUT_DIM, NUM_CLASSES
).to(device)

optimizer_g = optim.Adam(
    generator.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9)
)
optimizer_d = optim.Adam(
    discriminator.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9)
)

if args.smoke:
    epochs, train_batches, val_batches, n_critic, prefix = (
        1, 2, 1, 1, "gan_v31_smoke"
    )
elif args.pilot:
    epochs, train_batches, val_batches, n_critic, prefix = (
        1, 20, 5, 3, "gan_v31_pilot"
    )
else:
    epochs, train_batches, val_batches, n_critic, prefix = (
        10, None, 20, 1, "gan_v31"
    )

print("GAN V3.1")
print("Device:", device)
print("Train samples:", len(train_indices))
print("Validation samples:", len(val_indices))
print("Classes:", NUM_CLASSES)
print("Training mode:", prefix)

train(
    generator, discriminator, optimizer_g, optimizer_d,
    train_loader, val_loader, device, profile,
    LATENT_DIM, epochs, n_critic, LAMBDA_GP,
    LAMBDA_FM, LAMBDA_PRESENCE,
    MODEL_DIR, RESULTS_DIR, prefix,
    train_batches, val_batches
)
