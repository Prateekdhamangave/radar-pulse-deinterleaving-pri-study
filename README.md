\# PRI-Aware Feature Engineering for Radar Pulse Deinterleaving



\*\*Status: 🚧 Active research — DRDO Internship Project (Naval Warfare Division)\*\*



An ablation study on the Turing Synthetic Radar Dataset (TSRD), investigating whether PRI-derived temporal features improve density-based clustering for radar pulse deinterleaving compared to raw PDW features alone.



\---



\## Attribution



This project builds directly on top of the \*\*Turing Deinterleaving Challenge\*\*, created by the Alan Turing Institute. All dataset access, the `PulseTrain` / `DeinterleavingChallengeDataset` classes, and the official baseline implementation are sourced from their work:



\- \*\*Original repository:\*\* https://github.com/alan-turing-institute/turing-deinterleaving-challenge

\- \*\*Dataset (TSRD):\*\* https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset

\- \*\*License:\*\* Apache 2.0 (inherited from the original repository)



The original repository's README is preserved unmodified in \[`ORIGINAL\_README.md`](./ORIGINAL\_README.md).



This repository contains my own experiments, bug fixes, analysis scripts, and (upcoming) feature engineering work built on top of their codebase — it is not a claim of authorship over the original dataset or library code.



\---



\## Project Status



This is an active internship project. The roadmap below reflects real progress, not a finished pipeline.



\- \[x] \*\*Stage 0 — Understanding:\*\* Read the official README, dataset card, and source code. Understood PDWs, PRI, stare vs. scan receiver modes, evaluation metrics (V-measure, ARI, AMI), and dataset scale (4+ billion pulses, up to \~90 emitters per pulse train).

\- \[x] \*\*Stage 1 — Environment \& Data:\*\* Installed the package, resolved missing dependencies, fixed an environment variable mismatch, downloaded real `.h5` pulse train files from the dataset's HuggingFace repository, and verified `PulseTrain` loading end-to-end.

\- \[x] \*\*Stage 2 — Baseline Reproduction:\*\* Reproduced the official HDBSCAN baseline pipeline locally. Found and worked around a real bug in the official example notebook (`identity\_model.ipynb`) where windowed-mode data loading does not return labels as expected. Ran controlled comparisons across both validation and test splits.

\- \[ ] \*\*Stage 3 — PRI Feature Engineering:\*\* \*(in progress)\* Building features derived from Time-of-Arrival sequences (PRI mean, PRI variance, PRI modulation type, RF stability, AoA concentration).

\- \[ ] \*\*Stage 4 — Ablation Study:\*\* Systematic comparison of raw PDW features vs. PRI-augmented features across multiple feature configurations and test scenarios.

\- \[ ] \*\*Stage 5 — Failure Analysis \& Report:\*\* Scenario difficulty characterization and final technical writeup.



\---



\## What's Been Done So Far



\### Environment Setup

Installed the official `turing\_deinterleaving\_challenge` package in a clean virtual environment. Resolved a missing `huggingface\_hub` dependency and corrected an environment variable name mismatch (`HUGGING\_FACE\_TOKEN`, not `HF\_TOKEN` as initially assumed from incomplete documentation).



\### Data Access

Downloaded individual `.h5` pulse train files directly via `huggingface\_hub.snapshot\_download`, bypassing a bug in the package's own `download\_dataset()` helper function — its hardcoded `allow\_patterns` (e.g. `test/\*.h5`) does not match the dataset's actual folder structure (`stare/test\_stare/`, `scan/test\_scan/`, etc.).



\### Baseline Reproduction

Using the `DeinterleavingChallengeDataset` class in windowed mode (`window\_length=1024`), I ran HDBSCAN clustering on real pulse train windows and computed V-measure and ARI against ground-truth emitter labels using the official `evaluate\_labels` function.



\*\*Key finding — feature scale matters a lot for this baseline:\*\*



| Setup | Sample | Mean V-measure |

|---|---|---|

| Raw, unscaled PDWs (official baseline approach) | 50 windows, test\_stare split | 0.367 |

| StandardScaler-normalized PDWs | 100 windows, test\_stare split | 0.826 |



The official baseline applies HDBSCAN directly to raw PDWs with no normalization (confirmed by reading `IdentityModel.\_\_call\_\_` and the full evaluation call chain in the source code). On my own reproduction, simple feature normalization before clustering produced a substantial improvement in V-measure on the same clustering algorithm. This is a preliminary finding from a relatively small sample (compared to the full 250-file test set) and needs validation at larger scale — but it's a promising early signal for why feature engineering, including PRI-derived features, may meaningfully improve this baseline.



\### Bug Found in Reference Implementation

The official `examples/identity\_model.ipynb` notebook calls `pt\_data, emitter\_l = tdc\_stare\[0]` in windowed mode, but `DeinterleavingChallengeDataset.\_\_getitem\_\_` only returns a single sliced PDW array (no labels) when `window\_length` is set. The same unpacking pattern also appears inside `evaluate\_model\_on\_dataset`, suggesting this is a real, unaddressed bug in the current version of the library rather than a one-off notebook error. Worked around it by manually slicing both `data` and `labels` using `start\_files\_and\_indices`.



\---



\## Project Structure

├── check\_token.py              # Verify HuggingFace token is loading correctly



├── download\_fixed.py           # Corrected download script (bypasses upstream bug)



├── download\_test\_files.py      # Downloads sample files from the test\_stare split



├── inspect\_pulse\_train.py      # Loads and inspects a single pulse train



├── list\_repo\_files.py          # Lists actual folder structure on HuggingFace repo



├── baseline\_test.py            # Patched single-window data loading (data + labels)



├── baseline\_single\_window.py   # HDBSCAN on one window, with/without normalization



├── baseline\_multi\_window.py    # HDBSCAN across multiple windows, full metrics



├── baseline\_raw\_unscaled.py    # Baseline reproduction without normalization



└── src/                        # Original package source (Alan Turing Institute)

\## Setup



```bash

python -m venv tdc\_env

tdc\_env\\Scripts\\activate          # Windows

python -m pip install -e ".\[dev]"

python -m pip install -r requirements.txt

```



Create a `.env` file with your HuggingFace token:



HUGGING\_FACE\_TOKEN=hf\_your\_token\_here



\---



\## Next Steps



Currently moving into Stage 3 — building PRI-derived features (PRI mean, PRI variance, PRI modulation type classification, RF stability, AoA concentration) and running a structured ablation comparing them against the raw-PDW baseline above. Updates will follow as the ablation study and failure analysis are completed.

