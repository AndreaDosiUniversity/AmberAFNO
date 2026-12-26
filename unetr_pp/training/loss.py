"""Dice plus cross-entropy (Equation 8) and the original multiscale weighting."""

import torch
from torch.nn import functional as F


def dice_ce(logits, labels):
    """Use squared probabilities in the denominator and average over classes."""
    labels = labels[:, 0].long()
    probabilities = logits.softmax(dim=1)
    target = torch.zeros_like(probabilities).scatter_(1, labels.unsqueeze(1), 1)
    spatial = (2, 3, 4)
    overlap = (probabilities * target).sum(spatial)
    denominator = probabilities.square().sum(spatial) + target.sum(spatial)
    dice = (2 * overlap / denominator.clamp_min(1e-8)).mean()
    return 1 - dice + F.cross_entropy(logits, labels)


def segmentation_loss(outputs, labels):
    if torch.is_tensor(outputs):
        return dice_ce(outputs, labels)
    # Derive the target grids from the auxiliary heads, including anisotropic merges.
    weights = (1.0, 0.5, 0.25)
    losses = [
        weight * dice_ce(logits, F.interpolate(labels, size=logits.shape[2:], mode="nearest-exact"))
        for weight, logits in zip(weights, outputs, strict=True)
    ]
    return sum(losses) / sum(weights)
