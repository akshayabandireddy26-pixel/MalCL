import torch
import torch.nn as nn


class HybridMalwareDiscriminator(nn.Module):

    def __init__(
        self,
        input_dim=2381,
        num_classes=57,
        embedding_dim=32
    ):
        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes,
            embedding_dim
        )

        self.network = nn.Sequential(
            nn.Linear(input_dim + embedding_dim, 2048),
            nn.LeakyReLU(0.2),

            nn.Linear(2048, 1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2)
        )

        self.output_layer = nn.Linear(512, 1)

    def forward_with_features(self, features, labels):

        if features.ndim != 2 or features.shape[1] != 2381:
            raise ValueError("Invalid feature dimensions.")

        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise ValueError("Invalid label dimensions.")

        embeddings = self.label_embedding(labels)

        combined = torch.cat(
            [features, embeddings],
            dim=1
        )

        hidden_features = self.network(combined)

        scores = self.output_layer(
            hidden_features
        ).squeeze(1)

        return scores, hidden_features

    def forward(self, features, labels):

        scores, _ = self.forward_with_features(
            features, labels
        )

        return scores
