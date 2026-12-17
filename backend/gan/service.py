import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch

from backend.gan.generator import MalwareGenerator

ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    ROOT / "models/checkpoints/gan_v2/gan_v2_final.pth"
)
SCALER_PATH = ROOT / "models/checkpoints/scaler.pkl"
MAPPING_PATH = ROOT / "data/metadata/family_mapping.json"

_gan = None


def ensure_gan_checkpoint():
    if CHECKPOINT_PATH.is_file() and CHECKPOINT_PATH.stat().st_size > 1_000_000:
        return

    file_id = os.getenv(
        "GAN_V2_DRIVE_FILE_ID",
        "130bRUCSo6h5r0Q9AoKGJQXO7l54LA5oj"
    )

    import gdown

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = CHECKPOINT_PATH.with_name(
        CHECKPOINT_PATH.name + ".download"
    )

    try:
        result = gdown.download(
            id=file_id,
            output=str(temp_path),
            quiet=False
        )

        if (
            result is None
            or not temp_path.is_file()
            or temp_path.stat().st_size < 1_000_000
        ):
            raise RuntimeError(
                "GAN V2 download failed. Check Google Drive sharing permissions."
            )

        temp_path.replace(CHECKPOINT_PATH)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_gan():
    global _gan

    if _gan is not None:
        return _gan

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    ensure_gan_checkpoint()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    if (
        checkpoint["latent_dim"] != 128
        or checkpoint["num_classes"] != 57
        or checkpoint["input_dim"] != 2381
    ):
        raise ValueError("GAN checkpoint dimensions do not match.")

    generator = MalwareGenerator(
        latent_dim=128,
        num_classes=57,
        output_dim=2381
    )

    generator.load_state_dict(
        checkpoint["generator"],
        strict=True
    )

    generator.to(device)
    generator.eval()

    scaler = joblib.load(SCALER_PATH)

    with open(MAPPING_PATH) as file:
        mapping = json.load(file)

    family_names = {
        int(class_id): family
        for family, class_id in mapping.items()
    }

    if len(family_names) != 57:
        raise ValueError("Expected 57 malware family labels.")

    _gan = {
        "generator": generator,
        "scaler": scaler,
        "device": device,
        "family_names": family_names,
        "checkpoint": checkpoint
    }

    return _gan


def get_gan_metadata():
    gan = load_gan()

    return {
        "model": "Conditional WGAN-GP with Feature Matching",
        "version": gan["checkpoint"].get("model_version", "GAN_v2"),
        "checkpoint_epoch": int(gan["checkpoint"]["epoch"]),
        "latent_dimensions": 128,
        "feature_dimensions": 2381,
        "family_classes": 57,
        "device": str(gan["device"]),
        "families": [
            {
                "class_id": class_id,
                "family": gan["family_names"][class_id]
            }
            for class_id in sorted(gan["family_names"])
        ]
    }


def generate_samples(class_id: int, count: int, seed=None):
    gan = load_gan()

    if class_id not in gan["family_names"]:
        raise ValueError("Invalid malware family class ID.")

    if seed is not None:
        torch.manual_seed(seed)

    labels = torch.full(
        (count,),
        class_id,
        dtype=torch.long,
        device=gan["device"]
    )

    noise = torch.randn(
        count,
        128,
        device=gan["device"]
    )

    with torch.inference_mode():
        generated_scaled = gan["generator"](noise, labels)

    scaled = generated_scaled.cpu().numpy()

    if scaled.shape != (count, 2381):
        raise ValueError("Unexpected generated feature dimensions.")

    if not np.isfinite(scaled).all():
        raise ValueError("GAN generated non-finite values.")

    original = gan["scaler"].inverse_transform(scaled)

    if not np.isfinite(original).all():
        raise ValueError("Inverse-scaled features contain invalid values.")

    return {
        "status": "success",
        "model": "GAN_v2",
        "family": gan["family_names"][class_id],
        "class_id": class_id,
        "generated_samples": count,
        "feature_dimensions": 2381,
        "device": str(gan["device"]),
        "scaled_statistics": {
            "minimum": float(scaled.min()),
            "maximum": float(scaled.max()),
            "mean": float(scaled.mean()),
            "standard_deviation": float(scaled.std())
        },
        "original_statistics": {
            "minimum": float(original.min()),
            "maximum": float(original.max()),
            "mean": float(original.mean()),
            "standard_deviation": float(original.std())
        },
        "first_sample_preview": [
            float(value) for value in original[0, :12]
        ],
        "quality_status": "Generation verified; realism not yet evaluated"
    }


def generate_samples_csv(class_id: int, count: int, seed=None):
    import csv
    import io

    gan = load_gan()

    if class_id not in gan["family_names"]:
        raise ValueError("Invalid malware family class ID.")

    if seed is not None:
        torch.manual_seed(seed)

    labels = torch.full(
        (count,),
        class_id,
        dtype=torch.long,
        device=gan["device"]
    )

    noise = torch.randn(count, 128, device=gan["device"])

    with torch.inference_mode():
        generated = gan["generator"](noise, labels)

    scaled = generated.cpu().numpy()

    if scaled.shape != (count, 2381) or not np.isfinite(scaled).all():
        raise ValueError("Generated feature data is invalid.")

    original = gan["scaler"].inverse_transform(scaled)

    if not np.isfinite(original).all():
        raise ValueError("Inverse-scaled feature data is invalid.")

    family = gan["family_names"][class_id]

    def csv_rows():
        buffer = io.StringIO()
        writer = csv.writer(buffer)

        headers = [
            "sample_index",
            "class_id",
            "family"
        ] + [f"feature_{i + 1}" for i in range(2381)]

        writer.writerow(headers)
        yield buffer.getvalue()

        for index, row in enumerate(original):
            buffer.seek(0)
            buffer.truncate(0)

            writer.writerow([
                index,
                class_id,
                family,
                *row.tolist()
            ])

            yield buffer.getvalue()

    return csv_rows(), family


def generate_feature_matrix_for_classification(class_id: int, count: int, seed=None):
    """Generate original-scale features for exploratory CNN classification."""
    gan = load_gan()

    if class_id not in gan["family_names"]:
        raise ValueError("Invalid malware family class ID.")

    if count < 1 or count > 500:
        raise ValueError("Count must be between 1 and 500.")

    if seed is not None:
        torch.manual_seed(seed)

    labels = torch.full(
        (count,),
        class_id,
        dtype=torch.long,
        device=gan["device"]
    )

    noise = torch.randn(count, 128, device=gan["device"])

    with torch.inference_mode():
        generated_scaled = gan["generator"](noise, labels)

    scaled = generated_scaled.cpu().numpy()

    if scaled.shape != (count, 2381) or not np.isfinite(scaled).all():
        raise ValueError("Generated feature data is invalid.")

    original = gan["scaler"].inverse_transform(scaled)

    if not np.isfinite(original).all():
        raise ValueError("Inverse-scaled feature data is invalid.")

    return original, gan["family_names"][class_id]
