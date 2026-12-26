"""BODIPY-only inference producing images, DINOv2 embeddings, and 9 BODIPY features.

Uses the competition's own DinoEmbedder and FeatureExtractor code without duplicating
any feature-extraction or embedding math.
"""

from __future__ import annotations

import gzip
import io
import multiprocessing
import os
import shutil
import sys
import tarfile
import tempfile
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from functools import lru_cache
from itertools import repeat
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import pandas as pd
import tifffile
import torch
from tqdm.auto import tqdm

from crunch_broad_liver_1 import (
    FEATURE_NAMES,
    FEATURE_NAMES_PER_CHANNEL,
    Cell,
    CellDataset,
    ThreadedCellDataset,
)
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1.feature_extraction import FeatureExtractor

from src.data import BODIPY_FEATURE_NAMES, BODIPY_NAME, make_threaded_dataset, model_inputs
from src.train_bodipy import DEFAULT_CHECKPOINT_NAME, load_bodipy_model, resolve_device

_START_METHOD = "fork" if sys.platform == "linux" else "spawn"
_BODIPY_FEATURE_INDICES = np.array(
    [FEATURE_NAMES.index(name) for name in FEATURE_NAMES_PER_CHANNEL["BODIPY"]],
    dtype=np.int64,
)
_IMAGE_SUFFIX = ".tif.gz"
BODIPY_EMBED_COLUMNS = tuple(f"BODIPY_{i}" for i in range(384))
BODIPY_IMAGES_FILE = "bodipy_images.tar"
BODIPY_EMBEDDING_FILE = "bodipy_embedding.parquet"
BODIPY_FEATURES_FILE = "bodipy_features.parquet"


@lru_cache(maxsize=1)
def _load_extractor(feature_models_directory_path: str) -> FeatureExtractor:
    return FeatureExtractor(feature_models_directory_path)


def _measure_bodipy_one(
    feature_models_directory_path: str,
    bodipy_uint16: np.ndarray,
    cell_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    bodipy_only: bool,
) -> np.ndarray:
    """Measure the 9 BODIPY features using the competition's exact FeatureExtractor."""
    extractor = _load_extractor(feature_models_directory_path)
    pair = np.zeros((2, bodipy_uint16.shape[0], bodipy_uint16.shape[1]), dtype=np.uint16)
    pair[0] = bodipy_uint16

    if bodipy_only and hasattr(extractor, "_measure_lipid"):
        try:
            from crunch_broad_liver_1.feature_extraction._extractor import _fill_outside
        except ImportError:
            _fill_outside = None
        if _fill_outside is not None:
            bodipy_filled, _ = _fill_outside(pair, cell_mask)
            nucleus = nucleus_mask & cell_mask
            feats = extractor._measure_lipid(bodipy_filled, cell_mask, nucleus)
            return np.array([feats.get(name, np.nan) for name in BODIPY_FEATURE_NAMES], dtype=np.float64)

    # Safe fallback using public measure() API
    full = extractor.measure(pair, cell_mask, nucleus_mask)
    return np.asarray(full[_BODIPY_FEATURE_INDICES], dtype=np.float64)


class BodipyFeaturePool:
    """Multiprocess wrapper around FeatureExtractor for fast BODIPY-only dev runs.

    Create BEFORE loading PyTorch models onto GPU (required for safe Linux fork).
    """

    def __init__(
        self,
        feature_models_directory_path: str | os.PathLike[str],
        processes: int | None = None,
        bodipy_only: bool = True,
    ) -> None:
        self._path = os.fspath(feature_models_directory_path)
        self._bodipy_only = bool(bodipy_only)
        _load_extractor(self._path)

        self._pool = ProcessPoolExecutor(
            processes or max(1, (os.cpu_count() or 1) // 2),
            mp_context=multiprocessing.get_context(_START_METHOD),
        )
        self._pool.submit(os.getpid).result()

    def __enter__(self) -> "BodipyFeaturePool":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def measure(
        self,
        bodipy_images: np.ndarray,
        cell_masks: np.ndarray,
        nucleus_masks: np.ndarray,
    ) -> np.ndarray:
        """[N, 256, 256] uint16 BODIPY counts -> [N, 9] float64 BODIPY features."""
        try:
            results = list(
                self._pool.map(
                    _measure_bodipy_one,
                    repeat(self._path),
                    bodipy_images,
                    cell_masks,
                    nucleus_masks,
                    repeat(self._bodipy_only),
                )
            )
            return np.stack(results, axis=0)
        except BrokenProcessPool as error:
            raise BrokenProcessPool(
                "A BODIPY feature worker process was killed (likely OOM). "
                "Try fewer processes or a smaller infer_batch_size."
            ) from error


def _to_tiff_gz(counts: np.ndarray) -> bytes:
    buf = io.BytesIO()
    tifffile.imwrite(buf, counts)
    return gzip.compress(buf.getvalue(), compresslevel=6, mtime=0)


class BodipyPredictionWriter:
    """Disk-backed store for BODIPY-only predictions (keeps RAM usage flat)."""

    def __init__(self, directory: str | os.PathLike[str], cell_ids: Sequence[str]) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._cell_ids = list(cell_ids)
        self._expected = frozenset(self._cell_ids)
        self._spool = Path(tempfile.mkdtemp(prefix="bodipy_pred.spool-", dir=self.directory))

    def __enter__(self) -> "BodipyPredictionWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if exc_type is None:
                self._pack()
        finally:
            shutil.rmtree(self._spool, ignore_errors=True)

    def write(
        self,
        cell_id: str,
        bodipy_uint16: np.ndarray,
        cell_mask: np.ndarray,
        embedding_384: np.ndarray,
        features_9: np.ndarray,
    ) -> None:
        if cell_id not in self._expected:
            raise KeyError(f"Unexpected cell_id {cell_id!r}")
        if bodipy_uint16.shape != (256, 256) or bodipy_uint16.dtype != np.uint16:
            raise ValueError(f"Expected uint16 (256, 256), got {bodipy_uint16.dtype} {bodipy_uint16.shape}")
        if embedding_384.shape != (384,) or not np.isfinite(embedding_384).all():
            raise ValueError(f"Invalid BODIPY embedding shape/values: {embedding_384.shape}")
        if features_9.shape != (9,) or np.isinf(features_9).any():
            raise ValueError(f"Invalid BODIPY features shape/values: {features_9.shape}")

        masked = (bodipy_uint16 * cell_mask).astype(np.uint16)
        with open(self._spool / f"{cell_id}{_IMAGE_SUFFIX}", "xb") as f:
            f.write(_to_tiff_gz(masked))
        vec = np.concatenate([embedding_384.astype(np.float64), features_9.astype(np.float64)])
        with open(self._spool / f"{cell_id}.bin", "xb") as f:
            f.write(vec.astype("<f8").tobytes())

    def _pack(self) -> None:
        written = {p.stem for p in self._spool.glob("*.bin")}
        ordered_ids = [cid for cid in self._cell_ids if cid in written]
        if len(ordered_ids) != len(self._cell_ids):
            missing = len(self._cell_ids) - len(ordered_ids)
            raise RuntimeError(f"Missing {missing} of {len(self._cell_ids)} BODIPY predictions.")

        nums = np.zeros((len(ordered_ids), 384 + 9), dtype=np.float64)
        for row, cid in enumerate(ordered_ids):
            nums[row] = np.fromfile(self._spool / f"{cid}.bin", dtype="<f8")
        emb, feat = np.split(nums, [384], axis=1)

        emb_df = pd.DataFrame(emb.astype(np.float32), columns=list(BODIPY_EMBED_COLUMNS))
        emb_df.insert(0, "cell_id", ordered_ids)
        emb_df.to_parquet(self.directory / BODIPY_EMBEDDING_FILE, index=False)

        feat_df = pd.DataFrame(feat, columns=list(BODIPY_FEATURE_NAMES))
        feat_df.insert(0, "cell_id", ordered_ids)
        feat_df.to_parquet(self.directory / BODIPY_FEATURES_FILE, index=False)

        with tarfile.open(self.directory / BODIPY_IMAGES_FILE, "w") as tar:
            for cid in ordered_ids:
                path = self._spool / f"{cid}{_IMAGE_SUFFIX}"
                data = path.read_bytes()
                info = tarfile.TarInfo(path.name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                path.unlink()


class BodipyPredictionStore:
    """Lazy reader for saved BODIPY predictions (mirrors PredictionFiles)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        path = Path(directory)
        self.directory = path
        self.embeddings = pd.read_parquet(path / BODIPY_EMBEDDING_FILE).set_index("cell_id")
        self.features = pd.read_parquet(path / BODIPY_FEATURES_FILE).set_index("cell_id")
        self._tar = tarfile.open(path / BODIPY_IMAGES_FILE)
        self._members = {
            m.name.removesuffix(_IMAGE_SUFFIX): m for m in self._tar.getmembers()
        }

    @property
    def cell_ids(self) -> list[str]:
        return list(self._members)

    def read_images(self, cell_ids: Sequence[str]) -> np.ndarray:
        """Return [N, 256, 256] uint16 BODIPY counts."""
        return np.stack([self._read_one(cid) for cid in cell_ids], axis=0)

    def _read_one(self, cell_id: str) -> np.ndarray:
        file = self._tar.extractfile(self._members[cell_id])
        assert file is not None, f"Missing image in tar: {cell_id}"
        return tifffile.imread(io.BytesIO(gzip.decompress(file.read())))

    def close(self) -> None:
        self._tar.close()

    def __enter__(self) -> "BodipyPredictionStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._members)


@contextmanager
def _use_batched_loader(
    dataset: CellDataset[Cell],
    batch_size: int,
    num_threads: int,
    device: str,
) -> Iterator[torch.utils.data.DataLoader]:
    cpu_threads = torch.get_num_threads()
    if device.startswith("cuda"):
        torch.set_num_threads(2)
    try:
        with make_threaded_dataset(dataset, num_threads=num_threads) as cells:
            yield torch.utils.data.DataLoader(
                cells,
                batch_size=batch_size,
                pin_memory=device.startswith("cuda"),
            )
    finally:
        torch.set_num_threads(cpu_threads)


def predict_bodipy_images_batch(
    model: torch.nn.Module,
    input_scales: np.ndarray,
    target_scales: np.ndarray,
    inputs: torch.Tensor,
    condition: torch.Tensor,
    device: str,
) -> np.ndarray:
    """Predict [B, 256, 256] uint16 BODIPY counts for one batch."""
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
                f"Non-finite raw BODIPY model predictions: "
                f"total={raw.numel()}, nan={n_nan}, +inf={n_posinf}, -inf={n_neginf}"
            )
        y = raw.clamp(min=0).cpu() * scales
    arr = y[:, 0].numpy()
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_posinf = int(np.isposinf(arr).sum())
        n_neginf = int(np.isneginf(arr).sum())
        raise FloatingPointError(
            f"Non-finite scaled BODIPY predictions before uint16 conversion: "
            f"total={arr.size}, nan={n_nan}, +inf={n_posinf}, -inf={n_neginf}, "
            f"target_scales={target_scales.tolist()}"
        )
    return np.round(arr.clip(0, 1) * 65535).astype(np.uint16)


def predict_bodipy_dataset(
    dataset: CellDataset[Cell],
    model_directory_path: str | os.PathLike[str],
    dino_directory_path: str | os.PathLike[str],
    feature_models_directory_path: str | os.PathLike[str],
    output_directory_path: str | os.PathLike[str],
    config: dict[str, Any],
    device: str | None = None,
    checkpoint_name: str = DEFAULT_CHECKPOINT_NAME,
) -> BodipyPredictionStore:
    """Run BODIPY inference on `dataset` and persist images, embeddings, and 9 features."""
    dev = resolve_device(device)
    batch_size = int(config.get("infer_batch_size", 64))
    num_threads = int(config.get("num_threads", 4))
    bodipy_only_features = bool(config.get("bodipy_only_features", True))

    def measure_and_write(
        writer: BodipyPredictionWriter,
        cell_ids: Sequence[str],
        images_u16: np.ndarray,
        embeddings: np.ndarray,
        cell_masks: np.ndarray,
        nucleus_masks: np.ndarray,
        pool: BodipyFeaturePool,
    ) -> None:
        features = pool.measure(images_u16, cell_masks, nucleus_masks)
        for cid, img, mask, emb, feat in zip(cell_ids, images_u16, cell_masks, embeddings, features):
            writer.write(cid, img, mask, emb, feat)

    # Create feature worker pool BEFORE loading PyTorch model onto GPU (safe fork on Linux)
    with (
        BodipyFeaturePool(feature_models_directory_path, bodipy_only=bodipy_only_features) as pool,
        _use_batched_loader(dataset, batch_size=batch_size, num_threads=num_threads, device=dev) as loader,
        ThreadPoolExecutor(2) as background,
        BodipyPredictionWriter(output_directory_path, dataset.cell_ids) as writer,
    ):
        model, input_scales, target_scales, _ = load_bodipy_model(
            model_directory_path, device=dev, checkpoint_name=checkpoint_name
        )
        embedder = DinoEmbedder(dino_directory_path, dev)
        measuring: deque = deque()

        for batch in tqdm(loader, desc="infer_bodipy"):
            images_u16 = predict_bodipy_images_batch(
                model, input_scales, target_scales, batch.inputs, batch.condition, dev
            )
            cell_masks = batch.cell_mask.numpy().astype(bool)
            nucleus_masks = batch.nucleus_mask.numpy().astype(bool)
            embeddings = embedder.embed(images_u16, cell_masks, BODIPY_NAME)

            measuring.append(
                background.submit(
                    measure_and_write,
                    writer,
                    batch.cell_id,
                    images_u16,
                    embeddings,
                    cell_masks,
                    nucleus_masks,
                    pool,
                )
            )
            if len(measuring) > 2:
                measuring.popleft().result()

        for future in measuring:
            future.result()

    return BodipyPredictionStore(output_directory_path)
