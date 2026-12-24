# Broad Liver 1 (`broad-liver-1`) — Teammate Handoff

**Audit date:** 2026-12-24  
**Project path:** `C:\Users\Oviyazhini\broad-liver-bodipy`  
**Competition target:** CrunchDAO Broad Liver 1 (`broad-liver-1`, project `outside-quail`)  
**Status:** Local code, GitHub packaging, and **mocked** end-to-end pipeline checks pass. **NOT yet tested in CrunchDAO's real Linux/GPU environment, NOT yet trained on real data, and NOT yet submitted.** No performance or leaderboard scores exist.

---

## 1. Completed Implementation

- **Crunch CLI entrypoint (`main.py`)**
  - Exposes exact CrunchDAO runner signatures:
    - `train(dataset: CellDataset[TrainingCell], model_directory_path: str) -> None`
    - `infer(dataset: CellDataset[Cell], prediction_writer: PredictionWriter, model_directory_path: str, dino_directory_path: str, feature_models_directory_path: str) -> None`
  - Loads `integration/mitotracker_branch.py` dynamically, fails fast if `train_mitotracker` or `predict_mitotracker_batch` is missing, and always clears the MitoTracker model cache in `finally:`.
- **BODIPY branch (channel 0)**
  - `configs/baseline_bodipy.json`, `src/train_bodipy.py`, `src/infer_bodipy.py`, `src/eval_bodipy.py`.
  - Single-channel `UNet(in_channels=4, out_channels=1, width=32, depth=4)` (`7,766,273` params) trained with `visible_mse_loss`, AdamW (`lr=1e-3`, `weight_decay=1e-4`), `OneCycleLR`, `batch_rot90`, `max_train_cells=50000`, `epochs=2`, `batch_size=32`, mixed precision on CUDA.
  - Saves `bodipy_unet.pt` and `train_summary.json` into `model_directory_path`.
- **MitoTracker branch (channel 1)**
  - `configs/baseline_mitotracker.json`, `integration/mitotracker_branch.py`.
  - Identical baseline `UNet` architecture/hyperparameters trained on `target[:, 1:2]`.
  - Saves separately to `mitotracker_unet.pt` and `mitotracker_train_summary.json`.
  - Caches loaded checkpoint per `(resolved_path, device, mtime_ns, size)` across batches; cleared at end of `train()` and in `infer()`'s `finally:`.
- **Dual-channel submission adapter (`integration/submission_adapter.py`)**
  - Stacks predictions into `[B, 2, 256, 256]` `uint16` (`index 0 = BODIPY`, `index 1 = MitoTracker`).
  - Embeds both channels via official `DinoEmbedder.embed_targets(images, cell_masks)` → `float32 [B, 2, 384]`.
  - Measures all 23 features via `FeatureExtractorPool` → `float64 [B, 23]` (9 BODIPY + 14 MitoTracker; `NaN` allowed, `inf` rejected).
  - Creates `FeatureExtractorPool` before loading PyTorch models onto GPU (safe Linux `fork`).
  - Calls `prediction_writer.write(cell_id, img, emb, feat)` once per cell with strict dtype/shape/finiteness checks.
- **Submission & GitHub packaging**
  - `Method description.md` — all 3 required headings (`# Method Description`, `# Rationale`, `# Data and Resources Used`), 5 sentences each, covering both branches.
  - `requirements.txt` — minimal dependency list (`crunch-broad-liver-1[feature-extraction]>=0.2.0`, `numpy`, `pandas`, `tifffile`, `torch`, `tqdm`). No raw pip flags.
  - `.gitignore` — **fixed for GitHub collaboration**: keeps `main.py`, `src/`, `integration/`, `configs/`, `scripts/`, `notebooks/`, `official_baseline.ipynb`, `experiments/`, `kaggle_deploy/`, `README.md`, `requirements.txt`, `Method description.md`, `WORKFLOW_SIMPLIFIED.md`, and `HANDOFF.md` tracked, while excluding `data/`, `checkpoints/`, `resources/`, `prediction/`, `bodipy_work/`, `dist/`, `.crunch_staging/`, archives (`*.zip`, `*.tar`, `*.parquet`), caches, virtualenvs, and credentials.
  - `scripts/stage_crunch.ps1` — creates a separate minimal CrunchDAO staging folder (`.crunch_staging/`, gitignored) containing only `main.py`, `requirements.txt`, `Method description.md`, `src/`, `integration/`, `configs/`, optional `resources/`, and a Crunch-only `.gitignore`.
  - `scripts/crunch_workflow.ps1` — preserved intact (`check`, `setup-apikey`, `dry-push`, `push` with `-ConfirmSubmit` safety rail).
  - `scripts/verify_local.py` — local CPU checks + mocked `main.train()` → `main.infer()` integration test.
  - `README.md` and `WORKFLOW_SIMPLIFIED.md` — updated to reflect dual-channel implementation and separate GitHub vs Crunch packaging.
- **Untouched reference & legacy fallback**
  - `official_baseline.ipynb` — **untouched** (`70,808` bytes, `sha256: be34b286c4c7986d73846408b83fa5f958a9638cb27383bb5c2610babf804cc4`).
  - `notebooks/kaggle_bodipy_runner.ipynb` and `kaggle_deploy/*.template.json` — preserved as optional Kaggle fallbacks.

---

## 2. Important Files Reference

| File | Purpose |
|---|---|
| `main.py` | Root Crunch CLI entrypoint (`train`, `infer`) |
| `integration/submission_adapter.py` | Merges channel 0 + channel 1, embeds via `embed_targets()`, runs `FeatureExtractorPool`, validates & writes outputs |
| `integration/mitotracker_branch.py` | MitoTracker (channel 1) training, checkpoint caching, and batch inference |
| `configs/baseline_bodipy.json` | Exp 0 BODIPY hyperparameters |
| `configs/baseline_mitotracker.json` | Exp 0 MitoTracker hyperparameters |
| `src/models.py` | Official baseline `UNet`, `build_channel_model()`, `build_bodipy_model()` |
| `src/data.py` | `channel_scales()`, `model_inputs()`, `apply_batch_rot90()`, `make_threaded_dataset()`, `make_top_band_split()`, `TopBandMaskedDataset`, `InferSubsetDataset` |
| `src/losses.py` | `visible_mse_loss()`, `build_loss()` |
| `src/train_bodipy.py` | BODIPY training loop, checkpoint saving/loading (`weights_only=True`), `resolve_device()`, `set_seed()` |
| `src/infer_bodipy.py` | BODIPY-only inference, `predict_bodipy_images_batch()`, `_use_batched_loader()`, `BodipyFeaturePool`, `BodipyPredictionStore` |
| `src/eval_bodipy.py` | BODIPY-only evaluation via `crunch_broad_liver_1.scoring` + CSV logger (dev only, not imported by `main.py`) |
| `requirements.txt` | Cloud dependency declarations for `crunch push --no-pip-freeze` |
| `Method description.md` | Required 3-section CrunchDAO method description |
| `scripts/verify_local.py` | Automated local + mocked end-to-end verification suite |
| `scripts/crunch_workflow.ps1` | Windows PowerShell wrapper for `check`, `setup-apikey`, `dry-push`, `push` |
| `scripts/stage_crunch.ps1` | Stages only CrunchDAO submission files into ignored `.crunch_staging/` |
| `experiments/results.csv` | Experiment results log (header-only; 0 runs recorded) |
| `official_baseline.ipynb` | Untouched downloaded reference notebook (do not modify) |
| `notebooks/kaggle_bodipy_runner.ipynb` | Optional Kaggle T4 runner for BODIPY Exp 0 |
| `kaggle_deploy/*.template.json` | Optional Kaggle metadata templates |
| `dist/broad-liver-bodipy-src.zip` | **STALE** local archive from 2026-12-23 (kept on disk; excluded from GitHub via `.gitignore`) |
| `README.md` | Updated dual-channel project overview |
| `WORKFLOW_SIMPLIFIED.md` | Short Crunch CLI + staging workflow guide |

---

## 3. Commands to Run Existing Checks

On Windows (PowerShell):

```powershell
cd C:\Users\Oviyazhini\broad-liver-bodipy

# Full local verification suite (CPU, synthetic/mocked data, <15s)
python scripts/verify_local.py

# Via PowerShell helper
powershell -ExecutionPolicy Bypass -File scripts/crunch_workflow.ps1 -Action check

# Optional: stage minimal Crunch submission bundle (does NOT upload)
powershell -ExecutionPolicy Bypass -File scripts/stage_crunch.ps1
```

---

## 4. Tests Actually Performed vs Not Performed

### Tests actually performed (Windows 11, Python 3.13.5, `torch==2.7.1+cpu`)
- `python scripts/verify_local.py` — **PASS** (`exit 0`):
  - `official_baseline.ipynb` size + SHA-256 unchanged (`70,808` bytes, `sha256: be34b286c4c7...`).
  - AST parse of all 11 submission/source `.py` files.
  - Exact `main.train` and `main.infer` parameter signatures.
  - `Method description.md` headings (`>= 5` sentences each) and dual-channel coverage.
  - `requirements.txt` covers all direct third-party imports in submission code with no raw pip flags.
  - Pure-PyTorch unit checks: `model_inputs`, `visible_mse_loss` zero-gradient masking, `make_top_band_split` + `TopBandMaskedDataset` disjointness, dual U-Net configs/shapes (`7,766,273` params each).
  - **Mocked** end-to-end `main.train()` → `main.infer()`: separate checkpoint/summary outputs, distinct target scales (`0.200` vs `0.800`), `weights_only=True` reload, every cell written once with valid shapes/dtypes, deterministic channel ordering (`ch0_mean=6548.0 < ch1_mean=26200.0`), MitoTracker cache reuse & clearing (`load_calls=2` across 2 separate `infer()` calls of 2 batches each; `remaining_cache=0`), `_fill_outside` fallback, non-`uint16` rejection.
- `py_compile` across all 11 `.py` files — **PASS** (run during prior audit turn; no `.py` model files were modified since).
- JSON / notebook validity on all 4 `.json` and 2 `.ipynb` files — **PASS** (run during prior audit turn; unchanged since).
- Direct imports without mocks — **PARTIAL** (prior audit turn): `src`, `src.models`, `src.losses` OK; other 7 modules raise `ModuleNotFoundError: No module named 'crunch_broad_liver_1'`.
- PowerShell syntax check on `scripts/crunch_workflow.ps1` and `scripts/stage_crunch.ps1` — **PASS**.
- Safe secret/credential scan — **CLEAN** (0 real credentials; only Crunch's dummy placeholder `aaaabbbbccccddddeeeeffff` in `official_baseline.ipynb` and a benign local path note in `notebooks/kaggle_bodipy_runner.ipynb`).
- GitHub `.gitignore` inclusion/exclusion simulation — **PASS** (excludes `dist/broad-liver-bodipy-src.zip` and caches; includes all 26 required repo files).

### Tests NOT performed
- Real `crunch-broad-liver-1` package imports and API calls (`ThreadedCellDataset`, `DinoEmbedder.embed_targets`, `FeatureExtractorPool.measure`, `PredictionWriter.write`).
- Real Linux GPU execution (AMP float16, `fork` multiprocessing in `FeatureExtractorPool`, VRAM/RAM usage).
- `src/eval_bodipy.py` against real `LocalScorer`.
- `src/infer_bodipy.py` `BodipyFeaturePool` and `BodipyPredictionStore` on real TIFF/Parquet/TAR files.
- `crunch-cli` commands (`setup`, `push --dry`, `push`) and `scripts/crunch_workflow.ps1 -Action setup-apikey`.
- Any real training, validation, or CrunchDAO leaderboard scoring (`experiments/results.csv` is header-only).
- Actual Git initialization, remote creation, or push to GitHub.

---

## 5. Remaining CrunchDAO Validation Steps

> **Do NOT run `push` or start a cloud Run until packaging, dependencies, and runtime budget are verified.**

1. **Install Crunch CLI** (`pip install crunch-cli --upgrade`) in a clean environment.
2. **Authenticate** using the exact CLI setup command shown on Crunch Hub (**Submit → CLI** for `outside-quail`):  
   `https://hub.crunchdao.com/competitions/broad-liver-1/submit?projectName=outside-quail`  
   Use a persistent **API Key** (not expiring 3-minute setup tokens). Never paste keys into chat or commit them.
3. **Verify Whitelisted Libraries** on Crunch Hub: confirm `crunch-broad-liver-1[feature-extraction]>=0.2.0` is allowed and whether `vigra==1.12.3` and `fastfilters==0.3.post5` are already on the runner image (they come from `https://wheels.crunchdao.com/simple`, not PyPI).
4. **Stage and dry-run packaging (no upload)**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/stage_crunch.ps1
   cd .crunch_staging
   crunch push --no-pip-freeze --dry --main-file main.py -m "Dry run dual-branch baseline"
   ```
   *(If `crunch push` requires `.crunch/` inside `.crunch_staging/`, run the Hub's `crunch setup` there first, or run `crunch push --dry` from repo root — `.gitignore` still excludes `data/`, checkpoints, caches, and secrets.)*
5. **Run a small Linux/GPU smoke test** (tiny `max_train_cells`, `epochs=1`) with real `crunch-broad-liver-1[feature-extraction]>=0.2.0` before launching a full `50,000`-cell × `2`-epoch run per channel.
6. **Confirm `Method description.md` pickup** (whether CLI uploads it automatically or it must be entered on the Hub) before submitting.
7. **Submit only after approval** and create a Run on Crunch Hub with **Force first train? = Yes**.

---

## 6. Known Risks & Limitations

1. **Unverified Linux-only / Crunch-specific packages:** `vigra==1.12.3` and `fastfilters==0.3.post5` are not on PyPI (Linux wheel index or `conda` on Windows/Mac). `requirements.txt` omits `--index-url` to remain whitelist-safe — must be verified on Crunch Hub.
2. **Unpinned versions in `requirements.txt`:** `numpy`, `pandas`, `tifffile`, `torch`, `tqdm` are unpinned, so cloud runs rely on runner image defaults.
3. **Training runtime (~2× joint baseline):** Two separate U-Nets train sequentially (`50k` cells × `2` epochs each). `official_baseline.ipynb` estimates ~15 min/epoch for `50k` cells on the platform GPU → ~60 min total, plus data loading. Verify CrunchDAO runtime limits before increasing `epochs` or `max_train_cells`.
4. **AMP / `NaN` edge case:** `predict_bodipy_images_batch` and `predict_mitotracker_images_batch` clip and cast to `uint16` without explicit `np.nan_to_num`; any `NaN` silently becomes `0` with a runtime warning.
5. **Private API dependency in `src/eval_bodipy.py`:** Touches private `LocalScorer` internals (`_pixel_references`, `_read_real`, etc.). Not imported by `main.py`, so submissions are unaffected, but package bumps could break local evaluation.
6. **Stale ZIP on disk:** `dist/broad-liver-bodipy-src.zip` (excluded from GitHub) is outdated by 5 files and missing the CLI/MitoTracker files. Do not upload it as-is.
7. **Unverified `crunch_workflow.ps1 -Action setup-apikey` syntax:** Never tested against a real `crunch-cli` binary.
8. **Benign hardcoded local path in notebook markdown:** `notebooks/kaggle_bodipy_runner.ipynb` line 449 mentions `C:\Users\Oviyazhini\broad-liver-bodipy\experiments\` (documentation text only, no secret).
9. **Local hardware limit (current PC):** Windows 11, 8 CPUs, 8.3 GB RAM (~1.0 GB free), CPU-only PyTorch (`cuda: False`), no `conda`, no `crunch-cli` — unsuitable for real training or full local inference.
10. **No real baseline metrics yet:** Do not claim model quality or CrunchDAO compatibility until real Exp 0 runs complete.

---

## 7. Remaining Tasks (Priority Order)

1. **[P0]** Confirm Crunch Hub CLI setup syntax, whitelisted packages (`vigra`/`fastfilters`/`crunch-broad-liver-1`), and `Method description.md` upload behavior.
2. **[P0]** Install `crunch-cli` and run `crunch push --no-pip-freeze --dry --main-file main.py` from `.crunch_staging/`.
3. **[P0]** Run a tiny real Linux/GPU smoke test with `crunch-broad-liver-1[feature-extraction]>=0.2.0`.
4. **[P1]** Run Exp 0 dual-channel baseline on real data, record scores in `experiments/results.csv`, and check runtime against CrunchDAO limits.
5. **[P2]** Rebuild or delete stale `dist/broad-liver-bodipy-src.zip` if Kaggle fallback is ever needed.
6. **[P2]** Iterate on model quality after Exp 0 diagnostics are recorded (cell-masked / L1 / cosine loss, joint 2-channel U-Net, feature bias correction, full dataset).

---

## 8. What the Next Person Should Do First

1. Clone the repository and run `python scripts/verify_local.py` (CPU-only, <15s).
2. Review Section 5 above and verify Crunch Hub CLI setup + whitelisted packages.
3. Stage with `scripts/stage_crunch.ps1` and run `crunch push --no-pip-freeze --dry --main-file main.py` before running any real training or submission.
