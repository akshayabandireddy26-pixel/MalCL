import json
from pathlib import Path

import numpy as np
import torch


class FamilyFeatureProfile:
    def __init__(self, profile_path, scaler, device):
        self.device = device
        self.scaler = scaler

        with Path(profile_path).open() as f:
            profile = json.load(f)

        self.num_classes = len(profile["classes"])
        self.feature_count = profile["feature_count"]

        if self.num_classes != 57 or self.feature_count != 2381:
            raise ValueError("Unexpected profile dimensions.")

        shape = (self.num_classes, self.feature_count)

        absent = np.zeros(shape, dtype=bool)
        present = np.zeros(shape, dtype=bool)
        variable = np.zeros(shape, dtype=bool)
        constant = np.zeros(shape, dtype=bool)
        constant_scaled = np.zeros(shape, dtype=np.float32)
        positive_weights = np.ones(shape, dtype=np.float32)

        zero_raw = np.zeros((1, self.feature_count), dtype=np.float32)
        self.zero_scaled = torch.tensor(
            scaler.transform(zero_raw).astype(np.float32),
            device=device
        )

        for class_id in range(self.num_classes):
            item = profile["classes"][str(class_id)]

            absent[class_id, item["always_absent_indices"]] = True
            present[class_id, item["always_present_indices"]] = True
            variable[class_id, item["variable_presence_indices"]] = True

            indices = np.asarray(
                item["constant_value_indices"], dtype=np.int64
            )
            values = np.asarray(
                item["constant_raw_values"], dtype=np.float32
            )

            if len(indices) != len(values):
                raise ValueError(f"Class {class_id}: constant-value mismatch.")

            constant[class_id, indices] = True

            raw_row = np.zeros((1, self.feature_count), dtype=np.float32)
            raw_row[0, indices] = values

            scaled_row = scaler.transform(raw_row)[0]
            constant_scaled[class_id, indices] = scaled_row[indices]

            counts = np.asarray(item["positive_counts"], dtype=np.float32)
            n = float(item["training_samples"])
            variable_indices = np.flatnonzero(variable[class_id])

            if len(variable_indices):
                pos = counts[variable_indices]
                neg = n - pos
                positive_weights[class_id, variable_indices] = np.minimum(
                    np.sqrt(neg / pos), 10.0
                )

            if np.any(absent[class_id] & present[class_id]):
                raise ValueError(f"Class {class_id}: overlapping masks.")

            if not np.all(
                absent[class_id] | present[class_id] | variable[class_id]
            ):
                raise ValueError(f"Class {class_id}: incomplete masks.")

            if np.any(constant[class_id] & variable[class_id]):
                raise ValueError(f"Class {class_id}: conflicting value mask.")

        self.absent = torch.tensor(absent, device=device)
        self.present = torch.tensor(present, device=device)
        self.variable = torch.tensor(variable, device=device)
        self.constant = torch.tensor(constant, device=device)

        self.constant_scaled = torch.tensor(
            constant_scaled, device=device
        )
        self.positive_weights = torch.tensor(
            positive_weights, device=device
        )

        for name in (
            "zero_scaled", "constant_scaled", "positive_weights"
        ):
            tensor = getattr(self, name)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite values in {name}.")

    def presence_loss(self, logits, targets, labels):
        variable_mask = self.variable[labels]
        weights = self.positive_weights[labels]

        element_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        ) * torch.where(
            targets > 0.5, weights, torch.ones_like(weights)
        )

        selected = element_loss * variable_mask.float()
        denominator = variable_mask.sum().clamp(min=1)

        return selected.sum() / denominator

    def compose(self, logits, values, labels, straight_through=True):
        variable_mask = self.variable[labels]
        fixed_present = self.present[labels]
        constant_mask = self.constant[labels]
        constant_values = self.constant_scaled[labels]
        zero_scaled = self.zero_scaled.expand_as(values)

        probabilities = torch.sigmoid(logits)

        if straight_through:
            hard = (probabilities >= 0.5).to(values.dtype)
            predicted_mask = hard - probabilities.detach() + probabilities
        else:
            predicted_mask = probabilities

        mask = (
            predicted_mask * variable_mask.to(values.dtype)
            + fixed_present.to(values.dtype)
        )

        generated = (
            mask * values
            + (1.0 - mask) * zero_scaled
        )

        generated = torch.where(
            constant_mask,
            constant_values,
            generated
        )

        return generated
