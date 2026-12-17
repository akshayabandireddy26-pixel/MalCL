import json
from pathlib import Path

import torch
import torch.nn.functional as F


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

    norms = gradients.reshape(batch_size, -1).norm(2, dim=1)
    return ((norms - 1.0) ** 2).mean()


def feature_matching_loss(real_features, fake_features, labels):
    losses = []

    for class_id in torch.unique(labels):
        mask = labels == class_id
        real_mean = real_features[mask].mean(dim=0).detach()
        fake_mean = fake_features[mask].mean(dim=0)
        losses.append(F.mse_loss(fake_mean, real_mean))

    if not losses:
        return fake_features.sum() * 0.0

    return torch.stack(losses).mean()


@torch.no_grad()
def validate(
    generator, discriminator, loader, device,
    latent_dim, profile, max_batches=None
):
    generator.eval()
    discriminator.eval()

    total_loss = 0.0
    batches = 0
    tp = fp = fn = 0

    real_sum = fake_sum = real_sq = fake_sq = None
    count = 0

    for batch_index, (real, real_presence, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        real = real.to(device)
        real_presence = real_presence.to(device)
        labels = labels.to(device)

        noise = torch.randn(real.size(0), latent_dim, device=device)
        logits, values = generator(noise, labels)

        fake = profile.compose(logits, values, labels, True)
        loss = profile.presence_loss(logits, real_presence, labels)
        total_loss += loss.item()

        variable = profile.variable[labels]
        predicted = (torch.sigmoid(logits) >= 0.5) & variable
        target = (real_presence >= 0.5) & variable

        tp += int((predicted & target).sum().item())
        fp += int((predicted & ~target & variable).sum().item())
        fn += int((~predicted & target).sum().item())

        if real_sum is None:
            dim = real.shape[1]
            real_sum = torch.zeros(dim, device=device)
            fake_sum = torch.zeros(dim, device=device)
            real_sq = torch.zeros(dim, device=device)
            fake_sq = torch.zeros(dim, device=device)

        real_sum += real.sum(dim=0)
        fake_sum += fake.sum(dim=0)
        real_sq += (real ** 2).sum(dim=0)
        fake_sq += (fake ** 2).sum(dim=0)

        count += real.size(0)
        batches += 1

    if batches == 0 or count == 0:
        raise RuntimeError("Validation loader produced no batches.")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    real_mean = real_sum / count
    fake_mean = fake_sum / count

    real_std = torch.sqrt(torch.clamp(real_sq / count - real_mean ** 2, min=0))
    fake_std = torch.sqrt(torch.clamp(fake_sq / count - fake_mean ** 2, min=0))

    return {
        "presence_loss": total_loss / batches,
        "presence_precision": precision,
        "presence_recall": recall,
        "presence_f1": f1,
        "feature_mean_mae": torch.mean(torch.abs(real_mean - fake_mean)).item(),
        "feature_std_mae": torch.mean(torch.abs(real_std - fake_std)).item(),
        "validation_samples": count
    }


def train(
    generator, discriminator, optimizer_g, optimizer_d,
    train_loader, val_loader, device, profile,
    latent_dim, epochs, n_critic, lambda_gp,
    lambda_fm, lambda_presence, checkpoint_dir,
    results_dir, checkpoint_prefix="gan_v31",
    max_train_batches=None, max_val_batches=None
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
            if max_train_batches is not None and batch_index >= max_train_batches:
                break

            real = real.to(device)
            real_presence = real_presence.to(device)
            labels = labels.to(device)
            batch_size = real.size(0)

            for _ in range(n_critic):
                optimizer_d.zero_grad(set_to_none=True)

                noise = torch.randn(batch_size, latent_dim, device=device)

                with torch.no_grad():
                    logits, values = generator(noise, labels)
                    fake = profile.compose(logits, values, labels, True)

                real_scores = discriminator(real, labels)
                fake_scores = discriminator(fake.detach(), labels)

                gp = gradient_penalty(
                    discriminator, real, fake.detach(), labels, device
                )

                critic_loss = (
                    fake_scores.mean() - real_scores.mean()
                    + lambda_gp * gp
                )

                critic_loss.backward()
                optimizer_d.step()

            optimizer_g.zero_grad(set_to_none=True)

            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)

            noise = torch.randn(batch_size, latent_dim, device=device)
            logits, values = generator(noise, labels)
            fake = profile.compose(logits, values, labels, True)

            fake_scores, fake_features = discriminator.forward_with_features(
                fake, labels
            )

            with torch.no_grad():
                _, real_features = discriminator.forward_with_features(
                    real, labels
                )

            fm_loss = feature_matching_loss(
                real_features, fake_features, labels
            )
            p_loss = profile.presence_loss(logits, real_presence, labels)

            generator_loss = (
                -fake_scores.mean()
                + lambda_fm * fm_loss
                + lambda_presence * p_loss
            )

            generator_loss.backward()
            optimizer_g.step()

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
            key: value / batch_count for key, value in totals.items()
        }

        val_metrics = validate(
            generator, discriminator, val_loader, device,
            latent_dim, profile, max_val_batches
        )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics
        }
        history.append(record)

        print(f"\nEpoch {epoch}/{epochs}")
        for key, value in train_metrics.items():
            print(f"  {key}: {value:.6f}")
        for key, value in val_metrics.items():
            print(f"  val_{key}: {value:.6f}")

        checkpoint = {
            "version": "GAN_V3.1",
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_G_state_dict": optimizer_g.state_dict(),
            "optimizer_D_state_dict": optimizer_d.state_dict(),
            "history": history,
            "latent_dim": latent_dim,
            "profile_path": "results/gan_v31/family_feature_profile.json"
        }

        torch.save(
            checkpoint,
            checkpoint_dir / f"{checkpoint_prefix}_latest.pth"
        )
        torch.save(
            checkpoint,
            checkpoint_dir / f"{checkpoint_prefix}_epoch_{epoch}.pth"
        )

        with (results_dir / f"{checkpoint_prefix}_history.json").open("w") as f:
            json.dump(history, f, indent=2)

        if device.type == "mps":
            torch.mps.empty_cache()

    final_path = checkpoint_dir / f"{checkpoint_prefix}_final.pth"
    torch.save(checkpoint, final_path)

    print("\nGAN V3.1 training completed.")
    print("Final checkpoint:", final_path)

    return history
