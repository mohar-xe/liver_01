"""MitoTracker-only (channel 1) baseline branch for CrunchDAO Broad Liver 1.

Mirrors the official U-Net baseline in `official_baseline.ipynb` for target[1]
(MitoTracker) while reusing the shared data, model, loss, and device helpers from
`src/`. Stores its checkpoint and summary separately so it never collides with
the BODIPY branch:
    - <model_directory_path>/mitotracker_unet.pt
    - <model_directory_path>/mitotracker_train_summary.json

Exports the exact hook interface expected by `main.py` and
`integration/submission_adapter.py`:
    - train_mitotracker(dataset, model_directory_path) -> dict
    - predict_mitotracker_batch(batch, model_directory_path, device) -> np.ndarray [B, 256, 256] uint16
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from crunch_broad_liver_1 import CellDataset, TrainingCell

from src.data import apply_batch_rot90, channel_scales, make_threaded_dataset, model_inputs
from src.losses import build_loss
from src.models import UNet, build_channel_model
from src.train_bodipy import _sanitized_config, resolve_device, set_seed

MITOTRACKER_INDEX = 1
MITOTRACKER_NAME = "MitoTracker"
DEFAULT_MITOTRACKER_CHECKPOINT_NAME = "mitotracker_unet.pt"
DEFAULT_MITOTRACKER_SUMMARY_NAME = "mitotracker_train_summary.json"
DEFAULT_MITOTRACKER_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "baseline_mitotracker.json"
)

# Cache key -> (model, input_scales, target_scales)
_MODEL_CACHE: dict[tuple[str, str, int, int], tuple[UNet, np.ndarray, np.ndarray]] = {}


def _load_config(config_path: str | Path = DEFAULT_MITOTRACKER_CONFIG_PATH) -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def clear_mitotracker_cache() -> None:
    """Release any cached MitoTracker model weights from memory."""
    _MODEL_CACHE.clear()


def train_mitotracker(
    dataset: CellDataset[TrainingCell],
    model_directory_path: str | os.PathLike[str],
    config: dict[str, Any] | None = None,
    device: str | None = None,
    checkpoint_name: str = DEFAULT_MITOTRACKER_CHECKPOINT_NAME,
    summary_name: str = DEFAULT_MITOTRACKER_SUMMARY_NAME,
) -> dict[str, Any]:
    """Train the MitoTracker-only U-Net (target[1]) and save checkpoint + summary."""
    cfg = _load_config() if config is None else config
    dev = resolve_device(device)
    seed = int(cfg["seed"])
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    lr = float(cfg["learning_rate"])
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    max_train_cells = cfg.get("max_train_cells", None)
    sample_size = int(cfg.get("scale_sample_size", 500))
    num_threads = int(cfg.get("num_threads", 4))
    rotation_aug = str(cfg.get("rotation_aug", "batch_rot90"))
    loss_name = str(cfg.get("loss", "visible_mse"))
    target_index = int(cfg.get("target_index", MITOTRACKER_INDEX))
    use_amp = bool(cfg.get("mixed_precision", True)) and dev.startswith("cuda")

    if target_index != MITOTRACKER_INDEX:
        raise ValueError(
            f"MitoTracker branch expects target_index={MITOTRACKER_INDEX}, got {target_index}"
        )

    out_dir = Path(model_directory_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if dev.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    t0 = time.perf_counter()
    input_scales = channel_scales(dataset, "inputs", seed, sample_size=sample_size)
    target_scales = channel_scales(
        dataset,
        "target",
        seed,
        sample_size=sample_size,
        target_indices=(MITOTRACKER_INDEX,),
    )

    model = build_channel_model(cfg, expected_out_channels=1).to(dev)
    criterion = build_loss(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wrapped: Any = make_threaded_dataset(dataset, num_threads=num_threads)
    train_cell_count = len(dataset)
    if max_train_cells is not None and len(dataset) > int(max_train_cells):
        rng = np.random.default_rng(seed)
        positions = rng.choice(len(dataset), int(max_train_cells), replace=False)
        wrapped = torch.utils.data.Subset(wrapped, np.sort(positions).tolist())
        train_cell_count = int(max_train_cells)
        print(f"[train_mitotracker] training on {train_cell_count} of {len(dataset)} cells")
    else:
        print(f"[train_mitotracker] training on all {train_cell_count} cells")

    loader = torch.utils.data.DataLoader(
        wrapped,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        pin_memory=dev.startswith("cuda"),
    )
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader produced 0 batches (train_cell_count={train_cell_count}, batch_size={batch_size})."
        )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        lr,
        total_steps=epochs * len(loader),
    )

    target_scales_t = torch.as_tensor(target_scales, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    epoch_losses: list[float] = []
    amp_device_type = "cuda" if dev.startswith("cuda") else "cpu"

    try:
        for epoch in range(epochs):
            model.train()
            batch_losses: list[float] = []

            for batch in tqdm(loader, desc=f"mito epoch {epoch + 1}/{epochs}", leave=False):
                x = model_inputs(
                    batch.inputs.to(dev, non_blocking=True),
                    batch.condition.to(dev, non_blocking=True),
                    input_scales,
                )
                y = (
                    batch.target[:, MITOTRACKER_INDEX : MITOTRACKER_INDEX + 1].to(dev, non_blocking=True)
                    / target_scales_t
                )
                visible = batch.visible.to(dev, non_blocking=True)

                x, y, visible = apply_batch_rot90(x, y, visible, generator, mode=rotation_aug)

                with torch.autocast(device_type=amp_device_type, dtype=torch.float16, enabled=use_amp):
                    prediction = model(x)

                loss = criterion(prediction, y, visible)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                batch_losses.append(float(loss.item()))

            mean_loss = float(np.mean(batch_losses))
            epoch_losses.append(mean_loss)
            print(f"[train_mitotracker] epoch {epoch + 1}/{epochs}: loss {mean_loss:.6f}")
    finally:
        base_threaded = wrapped.dataset if isinstance(wrapped, torch.utils.data.Subset) else wrapped
        if hasattr(base_threaded, "close"):
            base_threaded.close()

    elapsed_seconds = float(time.perf_counter() - t0)
    checkpoint_path = out_dir / checkpoint_name
    safe_cfg = _sanitized_config(cfg)

    checkpoint = {
        "state_dict": model.state_dict(),
        "in_channels": int(cfg.get("in_channels", 4)),
        "out_channels": int(cfg.get("out_channels", 1)),
        "target_index": MITOTRACKER_INDEX,
        "target_name": MITOTRACKER_NAME,
        "width": int(cfg.get("width", 32)),
        "depth": int(cfg.get("depth", 4)),
        "input_scales": input_scales.tolist(),
        "target_scales": target_scales.tolist(),
        "config": safe_cfg,
        "epoch_losses": epoch_losses,
        "train_cell_count": train_cell_count,
        "elapsed_seconds": elapsed_seconds,
    }
    torch.save(checkpoint, checkpoint_path)
    clear_mitotracker_cache()

    summary = {
        "experiment_name": safe_cfg.get("experiment_name"),
        "target_name": MITOTRACKER_NAME,
        "target_index": MITOTRACKER_INDEX,
        "checkpoint_path": str(checkpoint_path),
        "device": dev,
        "mixed_precision": use_amp,
        "train_cell_count": train_cell_count,
        "batches_per_epoch": len(loader),
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1],
        "input_scales": input_scales.tolist(),
        "target_scales": target_scales.tolist(),
        "elapsed_seconds": elapsed_seconds,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    (out_dir / summary_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_mitotracker] saved {checkpoint_path} ({elapsed_seconds:.1f}s)")
    return summary


def load_mitotracker_model(
    model_directory_path: str | os.PathLike[str],
    device: str | None = None,
    checkpoint_name: str = DEFAULT_MITOTRACKER_CHECKPOINT_NAME,
) -> tuple[UNet, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a saved MitoTracker checkpoint in eval mode."""
    dev = resolve_device(device)
    checkpoint_path = Path(model_directory_path) / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=True)

    model = UNet(
        in_channels=int(checkpoint.get("in_channels", 4)),
        out_channels=int(checkpoint.get("out_channels", 1)),
        width=int(checkpoint["width"]),
        depth=int(checkpoint.get("depth", 4)),
    ).to(dev).eval()
    model.load_state_dict(checkpoint["state_dict"])

    input_scales = np.asarray(checkpoint["input_scales"], dtype=np.float32)
    target_scales = np.asarray(checkpoint["target_scales"], dtype=np.float32)
    return model, input_scales, target_scales, checkpoint


def _get_cached_mitotracker_model(
    model_directory_path: str | os.PathLike[str],
    device: str,
    checkpoint_name: str = DEFAULT_MITOTRACKER_CHECKPOINT_NAME,
) -> tuple[UNet, np.ndarray, np.ndarray]:
    """Return cached (model, input_scales, target_scales), reloading only if file changes."""
    checkpoint_path = (Path(model_directory_path) / checkpoint_name).resolve()
    st = checkpoint_path.stat()
    key = (str(checkpoint_path), str(device), st.st_mtime_ns, st.st_size)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    # Drop stale entries for this checkpoint/device before caching the new one
    stale = [k for k in _MODEL_CACHE if k[0] == str(checkpoint_path) and k[1] == str(device)]
    for k in stale:
        del _MODEL_CACHE[k]

    model, input_scales, target_scales, _ = load_mitotracker_model(
        model_directory_path, device=device, checkpoint_name=checkpoint_name
    )
    entry = (model, input_scales, target_scales)
    _MODEL_CACHE[key] = entry
    return entry


def predict_mitotracker_images_batch(
    model: torch.nn.Module,
    input_scales: np.ndarray,
    target_scales: np.ndarray,
    inputs: torch.Tensor,
    condition: torch.Tensor,
    device: str,
) -> np.ndarray:
    """Predict [B, 256, 256] uint16 MitoTracker counts for one batch."""
    x = model_inputs(
        inputs.to(device, non_blocking=True),
        condition.to(device, non_blocking=True),
        input_scales,
    )
    scales = torch.as_tensor(target_scales, dtype=torch.float32).view(1, -1, 1, 1)
    with torch.no_grad():
        raw = model(x)
        if not torch.isfinite(raw).all():
            n_nan = int(torch.isnan(raw).sum().item())
            n_posinf = int(torch.isposinf(raw).sum().item())
            n_neginf = int(torch.isneginf(raw).sum().item())
            raise FloatingPointError(
                f"Non-finite raw MitoTracker model predictions: "
                f"total={raw.numel()}, nan={n_nan}, +inf={n_posinf}, -inf={n_neginf}"
            )
        y = raw.clamp(min=0).cpu() * scales
    arr = y[:, 0].numpy()
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_posinf = int(np.isposinf(arr).sum())
        n_neginf = int(np.isneginf(arr).sum())
        raise FloatingPointError(
            f"Non-finite scaled MitoTracker predictions before uint16 conversion: "
            f"total={arr.size}, nan={n_nan}, +inf={n_posinf}, -inf={n_neginf}, "
            f"target_scales={target_scales.tolist()}"
        )
    return np.round(arr.clip(0, 1) * 65535).astype(np.uint16)


def predict_mitotracker_batch(
    batch: Any,
    model_directory_path: str | os.PathLike[str],
    device: str,
) -> np.ndarray:
    """Hook matching `submission_adapter.MitoTrackerBatchPredictor`.

    Returns:
        np.ndarray of shape [B, 256, 256] and dtype uint16.
    """
    model, input_scales, target_scales = _get_cached_mitotracker_model(
        model_directory_path, device=device
    )
    return predict_mitotracker_images_batch(
        model, input_scales, target_scales, batch.inputs, batch.condition, device
    )
