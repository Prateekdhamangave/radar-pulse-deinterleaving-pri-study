# PRI-Aware Feature Engineering for Radar Pulse Deinterleaving

**Status: Active research — DRDO Internship Project (Naval Warfare Division)**

An ablation study on the Turing Synthetic Radar Dataset (TSRD), investigating whether PRI-derived temporal features improve density-based clustering for radar pulse deinterleaving compared to raw PDW features alone.

---

## Attribution

This project builds on the **Turing Deinterleaving Challenge** by the Alan Turing Institute.

- **Original repository:** https://github.com/alan-turing-institute/turing-deinterleaving-challenge
- **Dataset (TSRD):** https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset
- **License:** Apache 2.0

Original README preserved in ORIGINAL_README.md.

---

## Key Findings

| Configuration | Mean V-measure | vs Raw Baseline |
|---|---|---|
| Raw PDWs (official baseline approach) | 0.4025 | — |
| Normalized PDWs (StandardScaler) | 0.8263 | +0.1038 |
| PRI features only | 0.0000 | -0.4025 |
| Normalized PDWs + PRI features | 0.8263 | +0.1038 |
| Post-cluster PRI validation (best threshold) | 0.8374 | +0.0007 |

**Finding 1:** Normalization alone doubles V-measure over the official raw-PDW baseline using the same HDBSCAN algorithm.

**Finding 2:** Window-level PRI features add no measurable benefit beyond normalization.

**Finding 3:** Post-clustering PRI validation provides no meaningful improvement at any tested threshold.

---

## Project Roadmap

- [x] Stage 0 — Understanding: PDWs, PRI, stare/scan modes, evaluation metrics, dataset scale
- [x] Stage 1 — Environment setup, data download, PulseTrain loading verified
- [x] Stage 2 — Baseline reproduction, bug found and fixed in official notebook
- [x] Stage 3 — PRI feature engineering (7 features: PRI mean, variance, CV, modulation type, RF stability, PW consistency, AoA concentration)
- [x] Stage 4 — Ablation study across 4 feature configurations, 100 windows, test_stare split
- [ ] Stage 5 — Failure analysis and final report

---

## Bug Found in Official Code

The official `examples/identity_model.ipynb` calls `pt_data, emitter_l = tdc_stare[0]` in windowed mode, but `DeinterleavingChallengeDataset.__getitem__` only returns data (no labels) when `window_length` is set. Confirmed across 4 layers of source code. Worked around using `start_files_and_indices` directly.

---

## Setup

```bash
python -m venv tdc_env
tdc_env\Scripts\activate
python -m pip install -e ".[dev]"
python -m pip install -r requirements.txt
```

Create `.env`:
```
HUGGING_FACE_TOKEN=hf_your_token_here
```