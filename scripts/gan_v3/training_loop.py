import json
from pathlib import Path

import numpy as np
import torch


def gradient_penalty(discriminator, real, fake, labels, device):
    batch_size = real.size(0)

    alpha = torch.rand(batch_size, 1, device=device)
    interpolated = (
        alpha * real + (1.0 - alpha) * fake
    ).requires_grad_(True)

    scores = discriminator(interpolated, labels)

    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.reshape(batch_size, -1)
    norms = gradients.norm(2, dim=1)

    return ((norms - 1.0) ** 2).mean()


def validate(
    generator,
    discriminator,
    val_loader,
    device,
    latent_dim,
    generate_composed_features,
    presence_loss,
    max_batches=None
):
    generator.eval()
    discriminator.eval()

    total_presence_loss = 0.0
    batches = 0

    tp = 0
    fp = 0
    fn = 0

    real_sum = None
    fake_sum = None
    real_sq_sum = None
    fake_sq_sum = None
    feature_count = 0

    with torch.no_grad():
        for batch_index, (real, real_presence, labels) in enumerate(val_loader):
            if max_batches is not None and batch_index >= max_batches:
                break

            real = real.to(device)
            real_presence = real_presence.to(device)
            labels = labels.to(device)

            noise = torch.randn(
                real.size(0), latent_dim, device=device
            )

            fake, presence_logits, _ = generate_composed_features(
                noise, labels, straight_through=True
            )

            loss = presence_loss(presence_logits, real_presence)
            total_presence_loss += loss.item()

            # Evaluate only features whose presence varies in training.
            variable_mask = generate_composed_features.__globals__[
                "PRESENCE_VARIABLE_MASK"
            ]

            predicted = (
                torch.sigmoid(presence_logits[:, variable_mask]) >= 0.5
            )
            target = real_presence[:, variable_mask] >= 0.5

            tp += int((predicted & target).sum().item())
            fp += int((predicted & ~target).sum().item())
            fn += int((~predicted & target).sum().item())

            if real_sum is None:
                feature_count = 0
                real_sum = torch.zeros(real.shape[1], device=device)
                fake_sum = torch.zeros(real.shape[1], device=device)
                real_sq_sum = torch.zeros(real.shape[1], device=device)
                fake_sq_sum = torch.zeros(real.shape[1], device=device)

            real_sum += real.sum(dim=0)
            fake_sum += fake.sum(dim=0)
            real_sq_sum += (real ** 2).sum(dim=0)
            fake_sq_sum += (fake ** 2).sum(dim=0)
            feature_count += real.size(0)
            batches += 1

    if batches == 0 or feature_count == 0:
        raise RuntimeError("Validation loader produced no batches.")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    real_mean = real_sum / feature_count
    fake_mean = fake_sum / feature_count

    real_var = torch.clamp(
        real_sq_sum / feature_count - real_mean ** 2, min=0
    )
    fake_var = torch.clamp(
        fake_sq_sum / feature_count - fake_mean ** 2, min=0
    )

    mean_mae = torch.mean(torch.abs(real_mean - fake_mean)).item()
    std_mae = torch.mean(
        torch.abs(torch.sqrt(real_var) - torch.sqrt(fake_var))
    ).item()

    return {
        "presence_loss": total_presence_loss / batches,
        "presence_precision": precision,
        "presence_recall": recall,
        "presence_f1": f1,
        "feature_mean_mae": mean_mae,
        "feature_std_mae": std_mae,
        "validation_samples": feature_count
    }


def train_gan_v3(
    generator,
    discriminator,
    optimizer_G,
    optimizer_D,
    train_loader,
    val_loader,
    device,
    latent_dim,
    epochs,
    n_critic,
    lambda_gp,
    lambda_fm,
    lambda_presence,
    feature_matching_loss,
    presence_loss,
    generate_composed_features,
    checkpoint_dir,
    results_dir,
    max_train_batches=None,
    max_val_batches=None,
    checkpoint_prefix="gan_v3",
    save_every=5
):
    checkpoint_dir = Path(checkpoint_dir)
    results_dir = Path(results_dir)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    history = []

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()

        totals = {
            "critic_loss": 0.0,
            "generator_loss": 0.0,
            "gradient_penalty": 0.0,
            "feature_matching_loss": 0.0,
            "presence_loss": 0.0
        }

        batch_count = 0

        for batch_index, (real, real_presence, labels) in enumerate(train_loader):
            if (
                max_train_batches is not None
                and batch_index >= max_train_batches
            ):
                break

            real = real.to(device)
            real_presence = real_presence.to(device)
            labels = labels.to(device)

            batch_size = real.size(0)

            # -------------------------------
            # Critic updates
            # -------------------------------
            for _ in range(n_critic):
                optimizer_D.zero_grad(set_to_none=True)

                noise = torch.randn(
                    batch_size, latent_dim, device=device
                )

                with torch.no_grad():
                    fake, _, _ = generate_composed_features(
                        noise, labels, straight_through=True
                    )

                real_scores = discriminator(real, labels)
                fake_scores = discriminator(fake.detach(), labels)

                gp = gradient_penalty(
                    discriminator, real, fake.detach(), labels, device
                )

                critic_loss = (
                    fake_scores.mean()
                    - real_scores.mean()
                    + lambda_gp * gp
                )

                critic_loss.backward()
                optimizer_D.step()

            # -------------------------------
            # Generator update
            # -------------------------------
            optimizer_G.zero_grad(set_to_none=True)

            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)

            noise = torch.randn(
                batch_size, latent_dim, device=device
            )

            fake, presence_logits, _ = generate_composed_features(
                noise, labels, straight_through=True
            )

            fake_scores, fake_features = (
                discriminator.forward_with_features(fake, labels)
            )

            with torch.no_grad():
                _, real_features = (
                    discriminator.forward_with_features(real, labels)
                )

            fm_loss = feature_matching_loss(
                real_features, fake_features, labels
            )

            p_loss = presence_loss(
                presence_logits, real_presence
            )

            generator_loss = (
                -fake_scores.mean()
                + lambda_fm * fm_loss
                + lambda_presence * p_loss
            )

            generator_loss.backward()
            optimizer_G.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            totals["critic_loss"] += critic_loss.item()
            totals["generator_loss"] += generator_loss.item()
            totals["gradient_penalty"] += gp.item()
            totals["feature_matching_loss"] += fm_loss.item()
            totals["presence_loss"] += p_loss.item()

            batch_count += 1

        if batch_count == 0:
            raise RuntimeError("No training batches were processed.")

        train_metrics = {
            key: value / batch_count
            for key, value in totals.items()
        }

        validation_metrics = validate(
            generator,
            discriminator,
            val_loader,
            device,
            latent_dim,
            generate_composed_features,
            presence_loss,
            max_batches=max_val_batches
        )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics
        }

        history.append(record)

        print(f"\nEpoch {epoch}/{epochs}")
        for key, value in train_metrics.items():
            print(f"  {key}: {value:.6f}")

        for key, value in validation_metrics.items():
            print(f"  val_{key}: {value:.6f}")

        history_path = results_dir / f"{checkpoint_prefix}_history.json"
        with history_path.open("w") as file:
            json.dump(history, file, indent=2)

        checkpoint = {
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_G_state_dict": optimizer_G.state_dict(),
            "optimizer_D_state_dict": optimizer_D.state_dict(),
            "history": history,
            "latent_dim": latent_dim
        }

        latest_path = (
            checkpoint_dir / f"{checkpoint_prefix}_latest.pth"
        )
        torch.save(checkpoint, latest_path)

        if epoch % save_every == 0:
            epoch_path = (
                checkpoint_dir /
                f"{checkpoint_prefix}_epoch_{epoch}.pth"
            )
            torch.save(checkpoint, epoch_path)

        if device.type == "mps":
            torch.mps.empty_cache()

    final_path = checkpoint_dir / f"{checkpoint_prefix}_final.pth"

    torch.save(
        {
            "epoch": epochs,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_G_state_dict": optimizer_G.state_dict(),
            "optimizer_D_state_dict": optimizer_D.state_dict(),
            "history": history,
            "latent_dim": latent_dim
        },
        final_path
    )

    print("\nGAN v3 training completed.")
    print("Final checkpoint:", final_path)

    return history
