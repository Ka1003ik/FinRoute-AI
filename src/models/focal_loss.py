"""Focal Loss implementation for handling class imbalance in DistilBERT training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where p_t is the model's estimated probability for the true class.
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean',
        ignore_index: int = -100,
    ):
        """
        Args:
            alpha: Per-class weight tensor of shape (num_classes,). If None, uniform weights.
            gamma: Focusing parameter. Higher gamma = more focus on hard examples.
            reduction: 'mean', 'sum', or 'none'
            ignore_index: Target value to ignore
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits of shape (N, C) where C = num_classes
            targets: Ground truth labels of shape (N,) with values in [0, C-1]
        """
        # Compute cross entropy per sample
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction='none',
            ignore_index=self.ignore_index,
        )

        # Get probabilities for true class
        pt = torch.exp(-ce_loss)

        # Apply focal weight: (1 - pt)^gamma
        focal_weight = (1 - pt) ** self.gamma

        # Apply class weights if provided
        if self.alpha is not None:
            # Gather alpha for each target class
            alpha_t = self.alpha.gather(0, targets)
            focal_weight = focal_weight * alpha_t

        loss = focal_weight * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class ClassBalancedFocalLoss(FocalLoss):
    """
    Class-Balanced Focal Loss from "Class-Balanced Loss Based on Effective Number of Samples"
    (Cui et al., CVPR 2019).

    Uses effective number of samples to compute per-class weights.
    """

    def __init__(
        self,
        samples_per_class: List[int],
        gamma: float = 2.0,
        beta: float = 0.9999,
        reduction: str = 'mean',
        ignore_index: int = -100,
    ):
        """
        Args:
            samples_per_class: Number of training samples per class
            gamma: Focal loss focusing parameter
            beta: Hyperparameter for effective number calculation (0.9-0.9999)
            reduction: 'mean', 'sum', or 'none'
            ignore_index: Target value to ignore
        """
        # Compute effective number of samples
        effective_num = 1.0 - torch.pow(torch.tensor(beta), torch.tensor(samples_per_class, dtype=torch.float32))
        weights = (1.0 - beta) / effective_num
        weights = weights / weights.sum() * len(samples_per_class)  # Normalize

        super().__init__(alpha=weights, gamma=gamma, reduction=reduction, ignore_index=ignore_index)


class LabelSmoothingFocalLoss(nn.Module):
    """
    Focal Loss with Label Smoothing for better calibration.
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        smoothing: float = 0.1,
        reduction: str = 'mean',
        ignore_index: int = -100,
    ):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction
        self.ignore_index = ignore_index

        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = inputs.size(-1)

        # Create smoothed targets
        with torch.no_grad():
            true_dist = torch.zeros_like(inputs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        log_probs = F.log_softmax(inputs, dim=-1)
        ce_loss = -(true_dist * log_probs).sum(dim=-1)

        # Focal weighting
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_weight = focal_weight * alpha_t

        loss = focal_weight * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


def compute_class_weights(samples_per_class: List[int], method: str = 'balanced') -> torch.Tensor:
    """
    Compute class weights for imbalanced datasets.

    Args:
        samples_per_class: List of sample counts per class
        method: 'balanced' (sklearn style), 'effective_num' (CB loss), 'sqrt', 'log'

    Returns:
        Normalized weight tensor
    """
    samples = torch.tensor(samples_per_class, dtype=torch.float32)

    if method == 'balanced':
        # sklearn's balanced: n_samples / (n_classes * n_samples_per_class)
        weights = samples.sum() / (len(samples) * samples)
    elif method == 'effective_num':
        # Class-balanced loss effective number
        beta = 0.9999
        effective_num = 1.0 - torch.pow(beta, samples)
        weights = (1.0 - beta) / effective_num
    elif method == 'sqrt':
        weights = 1.0 / torch.sqrt(samples)
    elif method == 'log':
        weights = 1.0 / torch.log(samples + 1)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Normalize to mean=1
    weights = weights / weights.mean()
    return weights