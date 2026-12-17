import torch
import torch.nn as nn


class HybridMalwareGenerator(nn.Module):

    def __init__(
        self,
        latent_dim=128,
        num_classes=57,
        output_dim=2381,
        embedding_dim=32
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.output_dim = output_dim

        self.label_embedding = nn.Embedding(
            num_classes,
            embedding_dim
        )

        self.backbone = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, 512),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(512),

            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(1024),

            nn.Linear(1024, 2048),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(2048)
        )

        self.presence_head = nn.Linear(2048, output_dim)
        self.value_head = nn.Linear(2048, output_dim)

    def forward(self, noise, labels):

        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError("Invalid noise dimensions.")

        if labels.ndim != 1 or labels.shape[0] != noise.shape[0]:
            raise ValueError("Invalid label dimensions.")

        embeddings = self.label_embedding(labels)

        combined = torch.cat(
            [noise, embeddings],
            dim=1
        )

        hidden = self.backbone(combined)

        presence_logits = self.presence_head(hidden)
        value_predictions = self.value_head(hidden)

        return presence_logits, value_predictions

    def compose_features(
        self,
        presence_logits,
        value_predictions,
        threshold=0.5
    ):

        probabilities = torch.sigmoid(presence_logits)

        mask = (
            probabilities >= threshold
        ).to(value_predictions.dtype)

        return mask * value_predictions
