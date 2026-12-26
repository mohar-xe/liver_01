"""Comprehensive local verification & mocked end-to-end tests for Broad Liver 1.

Runs purely on CPU with tiny synthetic tensors (<15s).
- Does NOT download competition data
- Does NOT start real training or submit anything
- Does NOT read/print any auth tokens
- Does NOT modify `official_baseline.ipynb`
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import sys
import tempfile
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_TRAIN_PARAMS = ["dataset", "model_directory_path"]
REQUIRED_INFER_PARAMS = [
    "dataset",
    "prediction_writer",
    "model_directory_path",
    "dino_directory_path",
    "feature_models_directory_path",
]
REQUIRED_MD_HEADINGS = [
    "# Method Description",
    "# Rationale",
    "# Data and Resources Used",
]
EXPECTED_BASELINE_BYTES = 70808
EXPECTED_BASELINE_SHA256 = "be34b286c4c7986d73846408b83fa5f958a9638cb27383bb5c2610babf804cc4"

CONDITION_NAMES = [
    "normoxia_baseline",
    "normoxia_low",
    "normoxia_high",
    "hypoxia_baseline",
    "hypoxia_low",
    "hypoxia_high",
]
BODIPY_FEATS = tuple(f"BODIPY_feat_{i}" for i in range(9))
MITO_FEATS = tuple(f"MitoTracker_feat_{i}" for i in range(14))
ALL_FEATS = BODIPY_FEATS + MITO_FEATS

# Track how many times MitoTracker torch.load is called during infer() cache test
_MITO_LOAD_CALLS = 0


def _check(label: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}" + (f" -- {detail}" if detail else ""))
    return ok


def _install_mock_crunch_package() -> dict[str, Any]:
    """Install lightweight in-memory mock of `crunch_broad_liver_1` for local tests."""
    pkg = types.ModuleType("crunch_broad_liver_1")
    pkg.CONDITION_NAMES = CONDITION_NAMES
    pkg.CROP_SIZE = 256
    pkg.INPUT_CHANNEL_NAMES = ("Hoechst", "Phalloidin_WGA", "Brightfield")
    pkg.TARGET_CHANNEL_NAMES = ("BODIPY", "MitoTracker")
    pkg.FEATURE_NAMES = ALL_FEATS
    pkg.FEATURE_NAMES_PER_CHANNEL = {"BODIPY": BODIPY_FEATS, "MitoTracker": MITO_FEATS}
    pkg.ZERO_IF_MISSING = frozenset(BODIPY_FEATS[:6])

    class Cell:
        pass

    class TrainingCell(Cell):
        pass

    class PredictionWriter:
        pass

    class CellDataset:
        def __class_getitem__(cls, item):
            return cls

    class ThreadedCellDataset:
        def __init__(self, dataset, threads: int = 4):
            self._ds = dataset
            self.threads = threads
            self.closed = False

        def __len__(self):
            return len(self._ds)

        def __getitem__(self, idx):
            return self._ds[idx]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def close(self):
            self.closed = True

    pkg.Cell = Cell
    pkg.TrainingCell = TrainingCell
    pkg.PredictionWriter = PredictionWriter
    pkg.CellDataset = CellDataset
    pkg.ThreadedCellDataset = ThreadedCellDataset

    # crunch_broad_liver_1.embedding
    emb_mod = types.ModuleType("crunch_broad_liver_1.embedding")

    class DinoEmbedder:
        def __init__(self, dino_directory_path: str, device: str):
            self.dino_directory_path = dino_directory_path
            self.device = device
            self.embed_targets_calls = 0

        def embed_targets(self, images: np.ndarray, cell_masks: np.ndarray) -> np.ndarray:
            self.embed_targets_calls += 1
            assert images.ndim == 4 and images.shape[1] == 2 and images.dtype == np.uint16
            assert cell_masks.shape == (images.shape[0], 256, 256)
            means = images.astype(np.float32).mean(axis=(2, 3))[:, :, None] / 65535.0
            out = np.broadcast_to(means, (images.shape[0], 2, 384)).copy()
            return out.astype(np.float32)

        def embed(self, channel_images: np.ndarray, cell_masks: np.ndarray, name: str) -> np.ndarray:
            means = channel_images.astype(np.float32).mean(axis=(1, 2), keepdims=True) / 65535.0
            return np.broadcast_to(means, (channel_images.shape[0], 384)).astype(np.float32)

    emb_mod.DinoEmbedder = DinoEmbedder

    # crunch_broad_liver_1.feature_extraction
    fe_mod = types.ModuleType("crunch_broad_liver_1.feature_extraction")

    class FeatureExtractor:
        def __init__(self, path: str):
            self.path = path

        def measure(self, image: np.ndarray, cell_mask: np.ndarray, nucleus_mask: np.ndarray) -> np.ndarray:
            return np.linspace(0.0, 1.0, len(ALL_FEATS), dtype=np.float64)

        def _measure_lipid(self, filled: np.ndarray, cell_mask: np.ndarray, nucleus_mask: np.ndarray) -> dict[str, float]:
            return {name: float(i) for i, name in enumerate(BODIPY_FEATS)}

    class FeatureExtractorPool:
        def __init__(self, path: str, processes: int | None = None):
            self.path = path
            self.processes = processes

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def measure(self, images: np.ndarray, cell_masks: np.ndarray, nucleus_masks: np.ndarray) -> np.ndarray:
            assert images.ndim == 4 and images.shape[1] == 2 and images.dtype == np.uint16
            n = images.shape[0]
            out = np.zeros((n, len(ALL_FEATS)), dtype=np.float64)
            # Populate deterministic finite values plus one NaN (allowed per spec)
            out[:, :] = np.arange(len(ALL_FEATS), dtype=np.float64)[None, :]
            out[:, 0] = images[:, 0].mean(axis=(1, 2)) / 65535.0
            out[:, 9] = images[:, 1].mean(axis=(1, 2)) / 65535.0
            out[0, 2] = np.nan
            return out

    fe_mod.FeatureExtractor = FeatureExtractor
    fe_mod.FeatureExtractorPool = FeatureExtractorPool

    # crunch_broad_liver_1.scoring
    sc_mod = types.ModuleType("crunch_broad_liver_1.scoring")
    sc_mod.LocalScorer = object
    sc_mod.cosine_per_cell = lambda *a, **kw: np.zeros(1)
    sc_mod.pixel_scores_per_cell = lambda *a, **kw: None

    sys.modules["crunch_broad_liver_1"] = pkg
    sys.modules["crunch_broad_liver_1.embedding"] = emb_mod
    sys.modules["crunch_broad_liver_1.feature_extraction"] = fe_mod
    sys.modules["crunch_broad_liver_1.scoring"] = sc_mod
    return {"pkg": pkg, "emb_mod": emb_mod, "fe_mod": fe_mod}


class _SynthTrainingCell(NamedTuple):
    cell_id: str
    condition: int
    inputs: np.ndarray
    cell_mask: np.ndarray
    nucleus_mask: np.ndarray
    target: np.ndarray
    visible: np.ndarray


class _SynthInferCell(NamedTuple):
    cell_id: str
    condition: int
    inputs: np.ndarray
    cell_mask: np.ndarray
    nucleus_mask: np.ndarray


class _SynthDataset:
    def __init__(self, n: int, *, with_targets: bool, seed: int = 0):
        rng = np.random.default_rng(seed)
        self._with_targets = with_targets
        self._cell_ids = [f"cell_{i:03d}" for i in range(n)]
        self._id_to_pos = {cid: i for i, cid in enumerate(self._cell_ids)}
        self._metadata = pd.DataFrame(
            {
                "cell_id": self._cell_ids,
                "plate": ["P1"] * n,
                "well": ["A1" if i < n // 2 else "A2" for i in range(n)],
                "y": np.linspace(10.0, 500.0, n),
                "x": np.linspace(10.0, 500.0, n),
                "condition": [i % 6 for i in range(n)],
            }
        )
        self._features = pd.DataFrame(
            rng.random((n, len(ALL_FEATS))), index=self._cell_ids, columns=list(ALL_FEATS)
        )
        self._embeddings: Mapping[str, np.ndarray] = {
            "Hoechst": rng.random((n, 384), dtype=np.float32),
            "Phalloidin_WGA": rng.random((n, 384), dtype=np.float32),
        }
        self._inputs = rng.random((n, 3, 256, 256), dtype=np.float32) * 0.5
        # Make BODIPY (ch 0) markedly dimmer than MitoTracker (ch 1) to catch channel-swap bugs
        self._targets = np.zeros((n, 2, 256, 256), dtype=np.float32)
        self._targets[:, 0] = rng.random((n, 256, 256), dtype=np.float32) * 0.15 + 0.05
        self._targets[:, 1] = rng.random((n, 256, 256), dtype=np.float32) * 0.45 + 0.35
        self._masks = np.ones((n, 256, 256), dtype=bool)
        self._masks[:, :8, :] = False
        self._nuc = np.zeros((n, 256, 256), dtype=bool)
        self._nuc[:, 100:150, 100:150] = True
        self._visible = np.ones((n, 256, 256), dtype=bool)
        self._visible[:, :20, :] = False

    @property
    def metadata(self):
        return self._metadata

    @property
    def cell_ids(self):
        return self._cell_ids

    @property
    def embeddings(self):
        return self._embeddings

    @property
    def features(self):
        return self._features

    def __len__(self):
        return len(self._cell_ids)

    def _pos(self, key: int | str) -> int:
        return self._id_to_pos[key] if isinstance(key, str) else int(key)

    def __getitem__(self, key: int | str):
        p = self._pos(key)
        cond = int(self._metadata.iloc[p]["condition"])
        if self._with_targets:
            return _SynthTrainingCell(
                cell_id=self._cell_ids[p],
                condition=cond,
                inputs=self._inputs[p],
                cell_mask=self._masks[p],
                nucleus_mask=self._nuc[p],
                target=self._targets[p],
                visible=self._visible[p],
            )
        return _SynthInferCell(
            cell_id=self._cell_ids[p],
            condition=cond,
            inputs=self._inputs[p],
            cell_mask=self._masks[p],
            nucleus_mask=self._nuc[p],
        )

    def cell_mask(self, key: int | str) -> np.ndarray:
        return self._masks[self._pos(key)]


class _RecordingWriter:
    def __init__(self):
        self.records: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.duplicates: list[str] = []

    def write(self, cell_id: str, image: np.ndarray, embedding: np.ndarray, features: np.ndarray) -> None:
        if cell_id in self.records:
            self.duplicates.append(cell_id)
        self.records[cell_id] = (image.copy(), embedding.copy(), features.copy())


def check_baseline_untouched() -> bool:
    path = ROOT / "official_baseline.ipynb"
    if not path.exists():
        return _check("official_baseline.ipynb present", False, "file missing")
    data = path.read_bytes()
    size = len(data)
    sha = hashlib.sha256(data).hexdigest()
    ok = (size == EXPECTED_BASELINE_BYTES) and (sha == EXPECTED_BASELINE_SHA256)
    return _check(
        "official_baseline.ipynb untouched (size + SHA-256)",
        ok,
        f"{size} bytes, sha256={sha[:12]}...",
    )


def check_ast_all_py() -> bool:
    targets = [ROOT / "main.py"]
    targets.extend(sorted((ROOT / "integration").glob("*.py")))
    targets.extend(sorted((ROOT / "src").glob("*.py")))
    ok = True
    for p in targets:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            _check(f"AST parse {p.relative_to(ROOT)}", True)
        except SyntaxError as exc:
            _check(f"AST parse {p.relative_to(ROOT)}", False, str(exc))
            ok = False
    return ok


def check_main_signatures() -> bool:
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    ok = True
    for fname, expected in (("train", REQUIRED_TRAIN_PARAMS), ("infer", REQUIRED_INFER_PARAMS)):
        if fname not in funcs:
            ok &= _check(f"main.{fname} exists", False, "missing")
            continue
        actual = [a.arg for a in funcs[fname].args.args]
        ok &= _check(
            f"main.{fname} signature",
            actual == expected,
            f"got {actual}, expected {expected}",
        )
    return ok


def check_method_description() -> bool:
    path = ROOT / "Method description.md"
    if not path.exists():
        return _check("Method description.md present", False, "missing")
    text = path.read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    current = None
    for line in text.splitlines():
        if line.strip() in REQUIRED_MD_HEADINGS:
            current = line.strip()
            sections[current] = ""
        elif current is not None:
            sections[current] += line + " "
    ok = True
    for h in REQUIRED_MD_HEADINGS:
        body = sections.get(h, "").strip()
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        ok &= _check(
            f"Method description '{h}' (>=5 sentences)",
            len(sentences) >= 5,
            f"{len(sentences)} sentences",
        )
    mentions_both = ("BODIPY" in text) and ("MitoTracker" in text)
    ok &= _check("Method description covers both BODIPY and MitoTracker", mentions_both)
    return ok


def check_requirements_coverage() -> bool:
    req_path = ROOT / "requirements.txt"
    if not req_path.exists():
        return _check("requirements.txt present", False, "missing")
    req_lines = [
        ln.strip().lower()
        for ln in req_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    declared = set()
    for ln in req_lines:
        pkg = re.split(r"[<>=!~\[\s]", ln, maxsplit=1)[0].strip()
        declared.add(pkg.replace("_", "-"))

    # Map import names to PyPI dist names
    import_to_dist = {
        "crunch_broad_liver_1": "crunch-broad-liver-1",
        "numpy": "numpy",
        "pandas": "pandas",
        "tifffile": "tifffile",
        "torch": "torch",
        "tqdm": "tqdm",
    }
    py_files = [ROOT / "main.py"] + sorted((ROOT / "integration").glob("*.py")) + sorted((ROOT / "src").glob("*.py"))
    missing: set[str] = set()
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            root_mod = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in import_to_dist and import_to_dist[root_mod] not in declared:
                        missing.add(import_to_dist[root_mod])
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in import_to_dist and import_to_dist[root_mod] not in declared:
                    missing.add(import_to_dist[root_mod])
    no_bad_flags = all(not ln.startswith("-") for ln in req_lines)
    return _check(
        "requirements.txt covers all submission imports & no raw pip flags",
        (not missing) and no_bad_flags,
        f"declared={sorted(declared)}, missing={sorted(missing)}",
    )


def check_data_and_loss_semantics() -> bool:
    from src.data import TopBandMaskedDataset, make_top_band_split, model_inputs
    from src.losses import visible_mse_loss

    # 1. model_inputs math parity with official_baseline.ipynb
    inp = torch.full((2, 3, 256, 256), 0.2)
    cond = torch.tensor([0, 5])
    scales = np.array([0.2, 0.4, 0.5], dtype=np.float32)
    x = model_inputs(inp, cond, scales)
    ok_inp = (
        tuple(x.shape) == (2, 4, 256, 256)
        and torch.allclose(x[:, 0], torch.full((2, 256, 256), 1.0))
        and torch.allclose(x[:, 1], torch.full((2, 256, 256), 0.5))
        and torch.allclose(x[:, 2], torch.full((2, 256, 256), 0.4))
        and torch.allclose(x[0, 3], torch.zeros(256, 256))
        and torch.allclose(x[1, 3], torch.ones(256, 256))
    )
    ok = _check("model_inputs scaling & condition plane math", ok_inp)

    # 2. visible_mse_loss ignores hidden pixels (exact zero gradient)
    pred = torch.zeros(1, 1, 8, 8, requires_grad=True)
    target = torch.ones(1, 1, 8, 8)
    vis = torch.zeros(1, 8, 8, dtype=torch.bool)
    vis[:, 4:, :] = True
    loss = visible_mse_loss(pred, target, vis)
    loss.backward()
    hidden_grad_zero = bool((pred.grad[:, :, :4, :] == 0).all().item())
    vis_grad_nonzero = bool((pred.grad[:, :, 4:, :] != 0).all().item())
    ok &= _check("visible_mse_loss masks hidden pixels (grad=0)", hidden_grad_zero and vis_grad_nonzero)

    # 3. Top-band split & leakage-free masking
    ds = _SynthDataset(20, with_targets=True, seed=7)
    train_pos, val_pos, val_ids, cutoffs = make_top_band_split(ds, local_test_percent=0.2)
    disjoint = set(train_pos.tolist()).isdisjoint(set(val_pos.tolist()))
    masked_ds = TopBandMaskedDataset(ds, train_pos, cutoffs)
    cell0 = masked_ds[0]
    y_cut = cutoffs[(str(masked_ds.metadata.iloc[0]["plate"]), str(masked_ds.metadata.iloc[0]["well"]))]
    ok_split = disjoint and len(val_ids) == len(val_pos) and y_cut > 0 and cell0.target.shape == (2, 256, 256)
    ok &= _check(
        "make_top_band_split + TopBandMaskedDataset disjointness",
        ok_split,
        f"train={len(train_pos)}, val={len(val_pos)}",
    )
    return ok


def check_dual_channel_models() -> bool:
    from src.models import build_bodipy_model, build_channel_model

    b_cfg = json.loads((ROOT / "configs" / "baseline_bodipy.json").read_text(encoding="utf-8"))
    m_cfg = json.loads((ROOT / "configs" / "baseline_mitotracker.json").read_text(encoding="utf-8"))

    b_model = build_bodipy_model(b_cfg)
    m_model = build_channel_model(m_cfg, expected_out_channels=1)
    bx = torch.randn(2, int(b_cfg["in_channels"]), 256, 256)
    bp = b_model(bx)
    mp = m_model(bx)
    b_params = sum(p.numel() for p in b_model.parameters())
    m_params = sum(p.numel() for p in m_model.parameters())

    ok = (
        tuple(bp.shape) == (2, 1, 256, 256)
        and tuple(mp.shape) == (2, 1, 256, 256)
        and b_params == m_params == 7_766_273
        and int(m_cfg["target_index"]) == 1
        and m_cfg["target_name"] == "MitoTracker"
    )
    return _check(
        "Dual-channel UNet configs & shapes (BODIPY + MitoTracker)",
        ok,
        f"BODIPY={b_params:,} params, MitoTracker={m_params:,} params",
    )


def check_end_to_end_mocked_pipeline() -> bool:
    import main as entry
    import integration.mitotracker_branch as mito_mod
    import integration.submission_adapter as adapter_mod
    from src.infer_bodipy import _measure_bodipy_one

    orig_bodipy_load = adapter_mod._load_config
    orig_mito_load = mito_mod._load_config
    orig_mito_loader = mito_mod.load_mitotracker_model
    load_counter = {"mito": 0}

    def _tiny_bodipy_cfg(*args, **kwargs):
        cfg = orig_bodipy_cfg = json.loads((ROOT / "configs" / "baseline_bodipy.json").read_text(encoding="utf-8"))
        cfg.update({"epochs": 1, "batch_size": 2, "infer_batch_size": 2, "width": 4, "depth": 2, "scale_sample_size": 4, "max_train_cells": 4, "mixed_precision": False})
        return cfg

    def _tiny_mito_cfg(*args, **kwargs):
        cfg = json.loads((ROOT / "configs" / "baseline_mitotracker.json").read_text(encoding="utf-8"))
        cfg.update({"epochs": 1, "batch_size": 2, "infer_batch_size": 2, "width": 4, "depth": 2, "scale_sample_size": 4, "max_train_cells": 4, "mixed_precision": False})
        return cfg

    def _counting_mito_loader(*args, **kwargs):
        load_counter["mito"] += 1
        return orig_mito_loader(*args, **kwargs)

    tmp_dir = Path(tempfile.mkdtemp(prefix="broad_liver_test_"))
    try:
        adapter_mod._load_config = _tiny_bodipy_cfg
        mito_mod._load_config = _tiny_mito_cfg
        mito_mod.load_mitotracker_model = _counting_mito_loader

        train_ds = _SynthDataset(4, with_targets=True, seed=11)
        infer_ds = _SynthDataset(4, with_targets=False, seed=12)

        entry.train(train_ds, str(tmp_dir))

        expected_files = [
            "bodipy_unet.pt",
            "train_summary.json",
            "mitotracker_unet.pt",
            "mitotracker_train_summary.json",
        ]
        files_ok = all((tmp_dir / f).exists() and (tmp_dir / f).stat().st_size > 0 for f in expected_files)
        ok = _check("main.train() saves distinct BODIPY & MitoTracker artifacts", files_ok, str(expected_files))

        # Check target scales reflect distinct channels (BODIPY < MitoTracker)
        b_sum = json.loads((tmp_dir / "train_summary.json").read_text(encoding="utf-8"))
        m_sum = json.loads((tmp_dir / "mitotracker_train_summary.json").read_text(encoding="utf-8"))
        distinct_scales = b_sum["target_scales"][0] < m_sum["target_scales"][0]
        ok &= _check(
            "BODIPY & MitoTracker trained on distinct target channels (0 vs 1)",
            distinct_scales,
            f"bodipy_scale={b_sum['target_scales'][0]:.3f}, mito_scale={m_sum['target_scales'][0]:.3f}",
        )

        # Verify weights_only=True reload for both checkpoints
        b_ckpt = torch.load(tmp_dir / "bodipy_unet.pt", map_location="cpu", weights_only=True)
        m_ckpt = torch.load(tmp_dir / "mitotracker_unet.pt", map_location="cpu", weights_only=True)
        ok &= _check(
            "Both checkpoints reload with weights_only=True",
            "state_dict" in b_ckpt and "state_dict" in m_ckpt and m_ckpt["target_index"] == 1,
        )

        # Run main.infer() over 2 batches (batch_size=2, 4 cells)
        writer = _RecordingWriter()
        entry.infer(infer_ds, writer, str(tmp_dir), "mock_dino", "mock_feat")

        all_written = (set(writer.records.keys()) == set(infer_ds.cell_ids)) and (not writer.duplicates)
        shapes_ok = True
        for cid, (img, emb, feat) in writer.records.items():
            shapes_ok &= (
                img.shape == (2, 256, 256)
                and img.dtype == np.uint16
                and emb.shape == (2, 384)
                and emb.dtype == np.float32
                and bool(np.isfinite(emb).all())
                and feat.shape == (23,)
                and feat.dtype == np.float64
                and not bool(np.isinf(feat).any())
            )
        # Ensure channel caching worked (4 cells / batch_size 2 = 2 batches, only 1 load!)
        cached_once = load_counter["mito"] == 1
        cache_cleared = len(mito_mod._MODEL_CACHE) == 0

        # Verify end-to-end channel ordering deterministically by setting positive head biases
        # (ensures channel 0 uses bodipy_unet.pt & bodipy scale, channel 1 uses mitotracker_unet.pt & mito scale)
        for ckpt_name, bias_val in (("bodipy_unet.pt", 0.5), ("mitotracker_unet.pt", 0.5)):
            ckpt_p = tmp_dir / ckpt_name
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            ckpt["state_dict"]["head.weight"].zero_()
            ckpt["state_dict"]["head.bias"].fill_(bias_val)
            torch.save(ckpt, ckpt_p)

        order_writer = _RecordingWriter()
        entry.infer(infer_ds, order_writer, str(tmp_dir), "mock_dino", "mock_feat")
        ch0_mean = float(np.mean([rec[0][0].mean() for rec in order_writer.records.values()]))
        ch1_mean = float(np.mean([rec[0][1].mean() for rec in order_writer.records.values()]))
        # Expected: ~0.5 * 0.2 * 65535 = 6553.5 (BODIPY), ~0.5 * 0.8 * 65535 = 26214.0 (MitoTracker)
        ch_order_ok = (ch0_mean > 0) and (ch1_mean > ch0_mean * 2.0)

        ok &= _check("main.infer() writes every cell exactly once", all_written, f"written={len(writer.records)}")
        ok &= _check("main.infer() output shapes/dtypes match Crunch spec", shapes_ok)
        ok &= _check(
            "main.infer() preserves channel order (ch0=BODIPY, ch1=MitoTracker)",
            ch_order_ok,
            f"ch0_mean={ch0_mean:.1f}, ch1_mean={ch1_mean:.1f}",
        )
        ok &= _check(
            "MitoTracker checkpoint cached across batches & cleared after infer()",
            cached_once and cache_cleared,
            f"load_calls={load_counter['mito']}, remaining_cache={len(mito_mod._MODEL_CACHE)}",
        )

        # Verify _measure_bodipy_one safely falls back when _extractor._fill_outside is unavailable
        f9 = _measure_bodipy_one("mock_feat", np.zeros((256, 256), dtype=np.uint16), np.ones((256, 256), dtype=bool), np.zeros((256, 256), dtype=bool), bodipy_only=True)
        ok &= _check("src/infer_bodipy fallback without private _fill_outside", f9.shape == (9,) and np.isfinite(f9).all())

        # Verify CLI refuses wrong mito dtype cleanly
        bad_mito = lambda batch, model_dir, dev: np.zeros((len(batch.cell_id), 256, 256), dtype=np.float32)
        raised = False
        try:
            adapter_mod.infer(
                infer_ds,
                _RecordingWriter(),
                str(tmp_dir),
                "mock_dino",
                "mock_feat",
                bodipy_config=_tiny_bodipy_cfg(),
                mitotracker_predictor=bad_mito,
            )
        except ValueError:
            raised = True
        ok &= _check("submission_adapter rejects non-uint16 MitoTracker output", raised)
        return ok
    finally:
        adapter_mod._load_config = orig_bodipy_load
        mito_mod._load_config = orig_mito_load
        mito_mod.load_mitotracker_model = orig_mito_loader
        mito_mod.clear_mitotracker_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_crunch_cli() -> None:
    found = shutil.which("crunch")
    if found:
        print(f"[INFO] crunch CLI found: {found}")
    else:
        print("[INFO] crunch CLI not installed yet. Install via: pip install crunch-cli --upgrade")


def main() -> int:
    _install_mock_crunch_package()
    results = [
        check_baseline_untouched(),
        check_ast_all_py(),
        check_main_signatures(),
        check_method_description(),
        check_requirements_coverage(),
        check_data_and_loss_semantics(),
        check_dual_channel_models(),
        check_end_to_end_mocked_pipeline(),
    ]
    check_crunch_cli()
    if all(results):
        print("\nALL LOCAL CHECKS PASSED.")
        return 0
    print("\nONE OR MORE CHECKS FAILED.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
