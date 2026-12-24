"""Loss functions for BODIPY training.

Exp 0 uses the exact visible-pixel MSE loss from official_baseline.ipynb.
"""

from __future__ import annotations

import torch


def visible_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    visible: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error computed over visible pixels only.

    Args:
        prediction: [B, C, H, W] predicted scaled intensities (C=1 for BODIPY).
        target:     [B, C, H, W] target scaled intensities.
        visible:    [B, H, W] bool/float mask where target pixels are released.
    """
    squared_error = (prediction.float() - target) ** 2 * visible[:, None]
    return squared_error.sum() / (visible.sum() * target.shape[1]).clamp(min=1)


def build_loss(name: str):
    """Return loss callable by config name."""
    if name == "visible_mse":
        return visible_mse_loss
    raise ValueError(
        f"Unsupported loss {name!r} for Exp 0. "
        "Only 'visible_mse' is implemented before Exp 0 baseline results are recorded."
    )
