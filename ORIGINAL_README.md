# PRI-Aware Feature Engineering for Radar Pulse Deinterleaving

**Status: 🚧 Active research — DRDO Internship Project (Naval Warfare Division)**

An ablation study on the Turing Synthetic Radar Dataset (TSRD), investigating whether PRI-derived temporal features improve density-based clustering for radar pulse deinterleaving compared to raw PDW features alone.

---

## Attribution

This project builds directly on top of the **Turing Deinterleaving Challenge**, created by the Alan Turing Institute. All dataset access, the `PulseTrain` / `DeinterleavingChallengeDataset` classes, and the official baseline implementation are sourced from their work:

- **Original repository:** https://github.com/alan-turing-institute/turing-deinterleaving-challenge
- **Dataset (TSRD):** https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset
- **License:** Apache 2.0 (inherited from the original repository)

The original repository's README is preserved unmodified in [`ORIGINAL_README.md`](./ORIGINAL_README.md).

This repository contains my own experiments, bug fixes, analysis scripts, and (upcoming) feature engineering work built on top of their codebase — it is not a claim of authorship over the original dataset or library code.

---

## Project Status

This is an active internship project. The roadmap below reflects real progress, not a finished pipeline.

- [x] **Stage 0 — Understanding:** Read the official README, dataset card, and source code. Understood PDWs, PRI, stare vs. scan receiver modes, evaluation metrics (V-measure, ARI, AMI), and dataset scale (4+ billion pulses, up to ~90 emitters per pulse train).
- [x] **Stage 1 — Environment & Data:** Installed the package, resolved missing dependencies, fixed an environment variable mismatch, downloaded real `.h5` pulse train files from the dataset's HuggingFace repository, and verified `PulseTrain` loading end-to-end.
- [x] **Stage 2 — Baseline Reproduction:** Reproduced the official HDBSCAN baseline pipeline locally. Found and worked around a real bug in the official example notebook (`identity_model.ipynb`) where windowed-mode data loading does not return labels as expected. Ran controlled comparisons across both validation and test splits.
- [ ] **Stage 3 — PRI Feature Engineering:** *(in progress)* Building features derived from Time-of-Arrival sequences (PRI mean, PRI variance, PRI modulation type, RF stability, AoA concentration).
- [ ] **Stage 4 — Ablation Study:** Systematic comparison of raw PDW features vs. PRI-augmented features across multiple feature configurations and test scenarios.
- [ ] **Stage 5 — Failure Analysis & Report:** Scenario difficulty characterization and final technical writeup.

---

## What's Been Done So Far

### Environment Setup
Installed the official `turing_deinterleaving_challenge` package in a clean virtual environment. Resolved a missing `huggingface_hub` dependency and corrected an environment variable name mismatch (`HUGGING_FACE_TOKEN`, not `HF_TOKEN` as initially assumed from incomplete documentation).

### Data Access
Downloaded individual `.h5` pulse train files directly via `huggingface_hub.snapshot_download`, bypassing a bug in the package's own `download_dataset()` helper function — its hardcoded `allow_patterns` (e.g. `test/*.h5`) does not match the dataset's actual folder structure (`stare/test_stare/`, `scan/test_scan/`, etc.).

### Baseline Reproduction
Using the `DeinterleavingChallengeDataset` class in windowed mode (`window_length=1024`), I ran HDBSCAN clustering on real pulse train windows and computed V-measure and ARI against ground-truth emitter labels using the official `evaluate_labels` function.

**Key finding — feature scale matters a lot for this baseline:**

| Setup | Sample | Mean V-measure |
|---|---|---|
| Raw, unscaled PDWs (official baseline approach) | 50 windows, test_stare split | 0.367 |
| StandardScaler-normalized PDWs | 100 windows, test_stare split | 0.826 |

The official baseline applies HDBSCAN directly to raw PDWs with no normalization (confirmed by reading `IdentityModel.__call__` and the full evaluation call chain in the source code). On my own reproduction, simple feature normalization before clustering produced a substantial improvement in V-measure on the same clustering algorithm. This is a preliminary finding from a relatively small sample (compared to the full 250-file test set) and needs validation at larger scale — but it's a promising early signal for why feature engineering, including PRI-derived features, may meaningfully improve this baseline.

### Bug Found in Reference Implementation
The official `examples/identity_model.ipynb` notebook calls `pt_data, emitter_l = tdc_stare[0]` in windowed mode, but `DeinterleavingChallengeDataset.__getitem__` only returns a single sliced PDW array (no labels) when `window_length` is set. The same unpacking pattern also appears inside `evaluate_model_on_dataset`, suggesting this is a real, unaddressed bug in the current version of the library rather than a one-off notebook error. Worked around it by manually slicing both `data` and `labels` using `start_files_and_indices`.

---

## Project Structure
├── check_token.py              # Verify HuggingFace token is loading correctly

├── download_fixed.py           # Corrected download script (bypasses upstream bug)

├── download_test_files.py      # Downloads sample files from the test_stare split

├── inspect_pulse_train.py      # Loads and inspects a single pulse train

├── list_repo_files.py          # Lists actual folder structure on HuggingFace repo

├── baseline_test.py            # Patched single-window data loading (data + labels)

├── baseline_single_window.py   # HDBSCAN on one window, with/without normalization

├── baseline_multi_window.py    # HDBSCAN across multiple windows, full metrics

├── baseline_raw_unscaled.py    # Baseline reproduction without normalization

└── src/                        # Original package source (Alan Turing Institute)
## Setup

```bash
python -m venv tdc_env
tdc_env\Scripts\activate          # Windows
python -m pip install -e ".[dev]"
python -m pip install -r requirements.txt
```

Create a `.env` file with your HuggingFace token:

HUGGING_FACE_TOKEN=hf_your_token_here

---

## Next Steps

Currently moving into Stage 3 — building PRI-derived features (PRI mean, PRI variance, PRI modulation type classification, RF stability, AoA concentration) and running a structured ablation comparing them against the raw-PDW baseline above. Updates will follow as the ablation study and failure analysis are completed.