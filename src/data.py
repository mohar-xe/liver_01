"""Data preparation, scaling, and top-band holdout helpers for BODIPY experiments.

Matches the preprocessing and holdout methodology documented in official_baseline.ipynb:
- Inputs: [3, 256, 256] float32 (Hoechst, Phalloidin/WGA, Brightfield) in counts / 65535.
- Condition: integer in 0..5 appended as a constant plane condition / 5.
- Target: BODIPY channel target[0:1] in counts / 65535, zeroed where visible is False.
- Scaling: 99.9th percentile over `sample_size=500` randomly sampled training cells.
- Holdout: top band per (plate, well) sorted by cell center `y`, with pixels inside the
  holdout band masked out (`target=0`, `visible=False`) in neighbor training crops.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
import torch

from crunch_broad_liver_1 import (
    CONDITION_NAMES,
    CROP_SIZE,
    FEATURE_NAMES_PER_CHANNEL,
    Cell,
    CellDataset,
    TrainingCell,
)

BODIPY_INDEX = 0
BODIPY_NAME = "BODIPY"
BODIPY_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES_PER_CHANNEL["BODIPY"]


def make_threaded_dataset(dataset: CellDataset[Any], num_threads: int = 4) -> Any:
    """Wrap `dataset` in `ThreadedCellDataset`, passing `threads=` only if supported."""
    from crunch_broad_liver_1 import ThreadedCellDataset

    try:
        params = inspect.signature(ThreadedCellDataset.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    if "threads" in params:
        return ThreadedCellDataset(dataset, threads=num_threads)
    return ThreadedCellDataset(dataset)


class _MaskedTrainingCell(NamedTuple):
    cell_id: str
    condition: int
    inputs: np.ndarray
    cell_mask: np.ndarray
    nucleus_mask: np.ndarray
    target: np.ndarray
    visible: np.ndarray


class _InferCellView(NamedTuple):
    cell_id: str
    condition: int
    inputs: np.ndarray
    cell_mask: np.ndarray
    nucleus_mask: np.ndarray


def channel_scales(
    dataset: CellDataset[TrainingCell],
    field: Literal["inputs", "target"],
    seed: int,
    sample_size: int = 500,
    target_indices: tuple[int, ...] = (BODIPY_INDEX,),
) -> np.ndarray:
    """Compute the 99.9th percentile of each channel over a random sample of cells.

    Matches official_baseline.ipynb exactly, except `field='target'` selects only
    `target_indices` (default: BODIPY channel 0).
    """
    rng = np.random.default_rng(seed)
    positions = rng.choice(len(dataset), min(sample_size, len(dataset)), replace=False)

    values: list[np.ndarray] = []
    for position in positions:
        cell = dataset[int(position)]
        if field == "target":
            selected = cell.target[list(target_indices)]
            values.append(selected[:, cell.visible])
        else:
            values.append(cell.inputs.reshape(len(cell.inputs), -1))

    scales = np.quantile(np.concatenate(values, axis=1), 0.999, axis=1).astype(np.float32)
    return np.maximum(scales, 1e-8)


def model_inputs(
    inputs: torch.Tensor,
    condition: torch.Tensor,
    input_scales: np.ndarray,
) -> torch.Tensor:
    """[B, 3, 256, 256] inputs + [B] conditions -> [B, 4, 256, 256].

    Exact replica of model_inputs() in official_baseline.ipynb.
    """
    x = inputs / torch.as_tensor(input_scales, device=inputs.device, dtype=inputs.dtype).view(1, -1, 1, 1)
    plane = (
        condition.to(x.dtype) / (len(CONDITION_NAMES) - 1)
    ).view(-1, 1, 1, 1).expand(-1, 1, *x.shape[-2:])
    return torch.cat([x, plane], dim=1)


def apply_batch_rot90(
    x: torch.Tensor,
    y: torch.Tensor,
    visible: torch.Tensor,
    generator: torch.Generator,
    mode: str = "batch_rot90",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply orientation augmentation matching official_baseline.ipynb."""
    if mode == "none":
        return x, y, visible
    if mode == "batch_rot90":
        turns = int(torch.randint(4, (1,), generator=generator).item())
        return (
            torch.rot90(x, turns, dims=(-2, -1)),
            torch.rot90(y, turns, dims=(-2, -1)),
            torch.rot90(visible, turns, dims=(-2, -1)),
        )
    raise ValueError(f"Unsupported rotation_aug mode: {mode!r}")


def make_top_band_split(
    train_dataset: CellDataset[TrainingCell],
    local_test_percent: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[tuple[str, str], float]]:
    """Hold out a top band of cells per (plate, well), matching Crunch's documented rule.

    Note: The exact boundary tie-breaking inside Crunch's remote runner is not part of
    the open-source package; for official Crunch runner parity, also run via
    `integration/submission_adapter.py` and `crunch_tools.test()`.

    Returns:
        train_positions: sorted integer positions in `train_dataset` for training.
        val_positions:   sorted integer positions in `train_dataset` for holdout evaluation.
        val_cell_ids:    cell_id list corresponding to `val_positions`.
        band_cutoffs:    (plate, well) -> `y_cut` where cells with `y < y_cut` are held out.
    """
    if not (0.0 < local_test_percent < 1.0):
        raise ValueError(f"local_test_percent must be in (0, 1), got {local_test_percent}")

    meta = train_dataset.metadata
    train_idx_parts: list[np.ndarray] = []
    val_idx_parts: list[np.ndarray] = []
    band_cutoffs: dict[tuple[str, str], float] = {}

    for (plate, well), group in meta.groupby(["plate", "well"], sort=True):
        order = group.sort_values(["y", "x", "cell_id"], kind="mergesort")
        n_total = len(order)
        n_val = max(1, int(round(n_total * local_test_percent)))
        val_rows = order.iloc[:n_val]
        train_rows = order.iloc[n_val:]

        # Boundary halfway between the lowest held-out cell center and the highest training center
        if len(train_rows) > 0:
            y_cut = 0.5 * (float(val_rows["y"].max()) + float(train_rows["y"].min()))
        else:
            y_cut = float(val_rows["y"].max()) + 1.0

        band_cutoffs[(str(plate), str(well))] = y_cut
        val_idx_parts.append(val_rows.index.to_numpy(dtype=np.int64))
        train_idx_parts.append(train_rows.index.to_numpy(dtype=np.int64))

    # Map metadata index labels back to positional indices
    index_to_pos = {idx: pos for pos, idx in enumerate(meta.index)}
    train_positions = np.sort(
        np.array([index_to_pos[i] for part in train_idx_parts for i in part], dtype=np.int64)
    )
    val_positions = np.sort(
        np.array([index_to_pos[i] for part in val_idx_parts for i in part], dtype=np.int64)
    )
    all_ids = train_dataset.cell_ids
    val_cell_ids = [all_ids[int(pos)] for pos in val_positions]
    return train_positions, val_positions, val_cell_ids, band_cutoffs


class TopBandMaskedDataset(CellDataset[TrainingCell]):
    """Subset of `train_dataset` excluding holdout cells and masking holdout-band pixels.

    Prevents target leakage from holdout regions overlapping neighbor training crops,
    while preserving the `CellDataset[TrainingCell]` protocol for `ThreadedCellDataset`.
    """

    def __init__(
        self,
        base_dataset: CellDataset[TrainingCell],
        positions: np.ndarray,
        band_cutoffs: Mapping[tuple[str, str], float],
        crop_size: int = CROP_SIZE,
    ) -> None:
        self._base = base_dataset
        self._positions = np.asarray(positions, dtype=np.int64)
        self._band_cutoffs = dict(band_cutoffs)
        self._crop_size = crop_size
        self._half = crop_size // 2

        if hasattr(base_dataset, "wells_directory"):
            self.wells_directory: Path = base_dataset.wells_directory

        self._metadata = base_dataset.metadata.iloc[self._positions].reset_index(drop=True)
        base_ids = base_dataset.cell_ids
        self._cell_ids = [base_ids[int(p)] for p in self._positions]
        self._id_to_local = {cid: i for i, cid in enumerate(self._cell_ids)}
        self._features = base_dataset.features.loc[self._cell_ids]
        self._embeddings = {
            name: arr[self._positions] for name, arr in base_dataset.embeddings.items()
        }

        # Precompute integer row metadata arrays for fast per-item lookup in worker threads
        self._plates = self._metadata["plate"].astype(str).to_numpy()
        self._wells = self._metadata["well"].astype(str).to_numpy()
        self._ys = self._metadata["y"].to_numpy(dtype=np.float64)

    @property
    def metadata(self) -> pd.DataFrame:
        return self._metadata

    @property
    def cell_ids(self) -> list[str]:
        return self._cell_ids

    @property
    def embeddings(self) -> Mapping[str, np.ndarray]:
        return self._embeddings

    @property
    def features(self) -> pd.DataFrame:
        return self._features

    def __len__(self) -> int:
        return len(self._positions)

    def _resolve_local(self, key: int | str) -> int:
        if isinstance(key, str):
            return self._id_to_local[key]
        return int(key)

    def __getitem__(self, key: int | str) -> _MaskedTrainingCell:
        local = self._resolve_local(key)
        base_pos = int(self._positions[local])
        cell = self._base[base_pos]

        y_cut = self._band_cutoffs[(self._plates[local], self._wells[local])]
        top = int(round(float(self._ys[local]))) - self._half
        hidden_rows = max(0, min(self._crop_size, int(np.ceil(y_cut)) - top))

        if hidden_rows > 0:
            visible = cell.visible.copy()
            visible[:hidden_rows, :] = False
            target = cell.target.copy()
            target[:, :hidden_rows, :] = 0.0
        else:
            visible = cell.visible
            target = cell.target

        return _MaskedTrainingCell(
            cell_id=cell.cell_id,
            condition=cell.condition,
            inputs=cell.inputs,
            cell_mask=cell.cell_mask,
            nucleus_mask=cell.nucleus_mask,
            target=target,
            visible=visible,
        )

    def cell_mask(self, key: int | str) -> np.ndarray:
        local = self._resolve_local(key)
        return self._base.cell_mask(int(self._positions[local]))


class InferSubsetDataset(CellDataset[Cell]):
    """Inference-only view over holdout positions (strips `target` and `visible`)."""

    def __init__(self, base_dataset: CellDataset[Any], positions: np.ndarray) -> None:
        self._base = base_dataset
        self._positions = np.asarray(positions, dtype=np.int64)
        if hasattr(base_dataset, "wells_directory"):
            self.wells_directory: Path = base_dataset.wells_directory

        self._metadata = base_dataset.metadata.iloc[self._positions].reset_index(drop=True)
        base_ids = base_dataset.cell_ids
        self._cell_ids = [base_ids[int(p)] for p in self._positions]
        self._id_to_local = {cid: i for i, cid in enumerate(self._cell_ids)}
        self._embeddings = {
            name: arr[self._positions]
            for name, arr in base_dataset.embeddings.items()
            if name in ("Hoechst", "Phalloidin_WGA")
        }

    @property
    def metadata(self) -> pd.DataFrame:
        return self._metadata

    @property
    def cell_ids(self) -> list[str]:
        return self._cell_ids

    @property
    def embeddings(self) -> Mapping[str, np.ndarray]:
        return self._embeddings

    @property
    def features(self) -> pd.DataFrame:
        raise AttributeError("InferSubsetDataset does not expose target features.")

    def __len__(self) -> int:
        return len(self._positions)

    def _resolve_local(self, key: int | str) -> int:
        if isinstance(key, str):
            return self._id_to_local[key]
        return int(key)

    def __getitem__(self, key: int | str) -> _InferCellView:
        local = self._resolve_local(key)
        cell = self._base[int(self._positions[local])]
        return _InferCellView(
            cell_id=cell.cell_id,
            condition=cell.condition,
            inputs=cell.inputs,
            cell_mask=cell.cell_mask,
            nucleus_mask=cell.nucleus_mask,
        )

    def cell_mask(self, key: int | str) -> np.ndarray:
        local = self._resolve_local(key)
        return self._base.cell_mask(int(self._positions[local]))
