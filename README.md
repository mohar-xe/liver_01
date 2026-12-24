# Broad Liver 1 (`broad-liver-1`) — Dual-Channel U-Net Baseline

Code repository for the CrunchDAO **Metabolic Liver Disease Machine Learning Competition — Part 1 (`broad-liver-1`)**, organized into independent single-channel branches behind a unified CrunchDAO submission entrypoint:

- **Channel 0 — BODIPY (lipid droplets):** `src/train_bodipy.py`, `src/infer_bodipy.py`, `src/eval_bodipy.py`, `configs/baseline_bodipy.json`
- **Channel 1 — MitoTracker (mitochondria):** `integration/mitotracker_branch.py`, `configs/baseline_mitotracker.json`
- **Combined CrunchDAO entrypoint:** `main.py` → `integration/submission_adapter.py`
- **Untouched reference baseline:** [`official_baseline.ipynb`](official_baseline.ipynb) (`70,808` bytes, downloaded reference copy — do not modify)

> **Current status (2026-12-24):** All local syntax, unit, and **mocked** end-to-end `main.train()` → `main.infer()` tests pass on Windows CPU. **Not yet tested in CrunchDAO's real Linux/GPU environment, not yet trained on real competition data, and not yet submitted.** No real training, validation, or leaderboard metrics exist yet ([`experiments/results.csv`](experiments/results.csv) is header-only). See [`HANDOFF.md`](HANDOFF.md) for the full audit and teammate onboarding guide.

## Repository Structure

| Path | Description |
|---|---|
| `main.py` | Root Crunch CLI entrypoint exposing `train(dataset, model_directory_path)` and `infer(dataset, prediction_writer, model_directory_path, dino_directory_path, feature_models_directory_path)`. |
| `integration/submission_adapter.py` | Combines BODIPY + MitoTracker into `[B, 2, 256, 256]` `uint16`, embeds via `DinoEmbedder.embed_targets()`, runs `FeatureExtractorPool`, validates shapes/dtypes, and writes once per cell. |
| `integration/mitotracker_branch.py` | MitoTracker (`target[1]`) U-Net trainer, checkpoint caching across batches, and batch inference (`mitotracker_unet.pt`, `mitotracker_train_summary.json`). |
| `configs/baseline_bodipy.json` | Exp 0 BODIPY hyperparameters (exact official baseline replica, `out_channels=1`). |
| `configs/baseline_mitotracker.json` | Exp 0 MitoTracker hyperparameters (exact official baseline replica, `out_channels=1`, `target_index=1`). |
| `src/models.py` | Baseline `UNet` (`in_channels=4`, `width=32`, `depth=4`, `7,766,273` params), `build_channel_model()`, `build_bodipy_model()`. |
| `src/data.py` | `channel_scales()`, `model_inputs()`, `apply_batch_rot90()`, `make_threaded_dataset()`, `make_top_band_split()`, `TopBandMaskedDataset`, `InferSubsetDataset`. |
| `src/losses.py` | `visible_mse_loss()` and `build_loss()`. |
| `src/train_bodipy.py` | BODIPY training loop (`bodipy_unet.pt`, `train_summary.json`), checkpoint loader (`weights_only=True`), `resolve_device()`, `set_seed()`. |
| `src/infer_bodipy.py` | BODIPY-only inference, `predict_bodipy_images_batch()`, `_use_batched_loader()`, `BodipyFeaturePool`, `BodipyPredictionStore`. |
| `src/eval_bodipy.py` | BODIPY-only evaluation wrapper around `crunch_broad_liver_1.scoring` + CSV logger (dev only; not imported by `main.py`). |
| `requirements.txt` | Minimal cloud dependencies for `crunch push --no-pip-freeze`. |
| `Method description.md` | Required 3-section CrunchDAO method description (both branches). |
| `scripts/verify_local.py` | Automated local CPU checks + mocked end-to-end `main.train()` → `main.infer()` test. |
| `scripts/crunch_workflow.ps1` | PowerShell helper for `check`, `setup-apikey`, `dry-push`, `push` (requires `-ConfirmSubmit`). |
| `scripts/stage_crunch.ps1` | Stages only CrunchDAO submission files into ignored `.crunch_staging/` (keeps GitHub packaging separate from Crunch packaging). |
| `notebooks/kaggle_bodipy_runner.ipynb` | Optional Kaggle T4 fallback runner for BODIPY Exp 0. |
| `kaggle_deploy/` | Optional Kaggle dataset/kernel metadata templates. |
| `experiments/results.csv` | Experiment log (header-only; 0 runs recorded). |
| `official_baseline.ipynb` | Untouched downloaded reference notebook. |
| `WORKFLOW_SIMPLIFIED.md` | Short Crunch CLI workflow guide. |
| `HANDOFF.md` | Full technical audit, risks, status breakdown, and teammate handoff. |

## Local Verification (no dataset, no GPU)

```powershell
python scripts/verify_local.py
```

Note: `crunch-broad-liver-1[feature-extraction]>=0.2.0` (along with Linux-only wheels `vigra==1.12.3` and `fastfilters==0.3.post5`) and `crunch-cli` are **not** required for `scripts/verify_local.py`, which mocks `crunch_broad_liver_1` locally. Real training, feature extraction, and Crunch CLI commands require a Linux/GPU or CrunchDAO environment (Windows requires `conda` for `vigra`/`fastfilters`).

## Packaging Separation: GitHub vs CrunchDAO

- **`.gitignore`** is configured for **GitHub collaboration** — it keeps all source code, configs, scripts, notebooks, experiments, and docs tracked while excluding datasets (`data/`), checkpoints (`*.pt`, `resources/`), generated outputs (`prediction/`, `bodipy_work/`, `dist/`, `.crunch_staging/`), caches, virtualenvs, and credentials.
- **CrunchDAO submission staging** is kept separate via `scripts/stage_crunch.ps1`, which copies only the files needed by Crunch (`main.py`, `requirements.txt`, `Method description.md`, `src/`, `integration/`, `configs/`, and optional `resources/`) into `.crunch_staging/` (ignored by Git).
- The existing `scripts/crunch_workflow.ps1` helper continues to work as before.

## Next Steps

See [`HANDOFF.md`](HANDOFF.md) for the complete prioritized checklist, exact CrunchDAO verification steps, and known risks before running real training or submitting.
