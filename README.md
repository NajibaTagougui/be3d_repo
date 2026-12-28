# BE-3D: Beta–Elliptic decomposition of 3D hand kinematics (Parkinson's-motivated)

Interpretable stroke-level features for 3D hand trajectories: each movement stroke is described by a
**Beta speed profile** (α, β, amplitude) and a **planar elliptic arc** (axes, sweep, plane).

## Status (read this first)
* **No patient data are used.** DexYCB contains healthy subjects only.
* Parkinson's-related experiments are **in silico** (assumed, uncalibrated perturbations) and test
  *identifiability* of effects, not clinical validity.
* DexYCB results in the paper are **[TBD]** until you run `run_dexycb.py` on the real dataset.

## Layout
```
src/data/synthetic.py        generator (Beta or lognormal speed profiles) + assumed PD-like perturbations
src/data/dexycb_loader.py    DexYCB label-file reader (wrist/finger-joint trajectories, mm)
src/kinematics/compute.py    kinematics, stroke segmentation, global baseline features (SPARC, ...)
src/fitting/                 Beta fit; lognormal fit (sigma-lognormal-style baseline); ellipse fit (Halir-Flusser)
                             + line fallback + time-warped reconstruction
src/models/pipeline.py       end-to-end pipeline + 30-feature vector
experiments/scripts/         validate_recovery.py, pd_sensitivity.py, neuro_checks.py, plane_compare.py, run_dexycb.py, make_paper_assets.py
paper/                       LaTeX; tables/figures/macros are generated from experiments/results/*.json
tests/                       recovery tests (planted parameters) + DexYCB format test (fake files)
```

## Main in-silico finding
Beta and lognormal speed profiles perform the same for detecting simulated PD changes (max AUC gap ~0.01 across both
generators); stroke-level features beat non-segmented global kinematics at mild severity. All effects are assumed.

## Neuromuscular descriptors
`d_MJ` (distance of the Beta shape from minimum jerk, Beta(3,3)) passes exact controls. The two-thirds power-law
slope (`power_law_fit`) FAILED its negative control (noise drives it to about -0.45) and is exploratory only.
Neither is evidence of neuromuscular mechanisms; see paper Sec. 6 for hypotheses and needed validation.

## UCI spiral dataset (Parkinson's, real patients)
Download "Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet" (UCI ID 395) and unzip it; the data are NOT bundled here.
```
python experiments/scripts/uci_spiral.py --root <unzipped folder> --n_perm 200     # features + LOSO classification + batch controls
python experiments/scripts/uci_spiral.py --root <unzipped folder> --reuse          # reuse saved features
python experiments/scripts/uci_extra.py                                            # cross-batch transfer, random forest
python experiments/scripts/uci_sensitivity.py <unzipped folder> [--reuse]          # preprocessing sensitivity incl. full audit + counterfactual (~1 h)
python experiments/scripts/make_uci_assets.py                                      # tables, macros, figure for the paper
```
Acquisition audit (the paper's main analysis; run after the commands above):
```
python experiments/scripts/shortcut_audit.py                                       # batch test, Holm, shortcut index on uci_features.csv
python experiments/scripts/calibrate.py --n_sim 1000 --n_perm 999                  # calibration of the batch test (~8 min)
python experiments/scripts/uci_counterfactual.py --root <unzipped folder>          # controls re-acquired at x1.25-x3 speed / 9 ms, 5 seeds (--basic: x2.2 + one 9 ms seed)
python experiments/scripts/uci_harmonise.py                                        # batch harmonisation comparison
python experiments/scripts/uci_baselines.py --root <unzipped folder>               # handcrafted + 1D-CNN (--cnn_seeds 3 --cnn_perm 19; ~2.6 h, needs torch)
python experiments/scripts/make_audit_assets.py                                    # audit tables, fig_audit, audit_macros for the paper
```
Key finding: the groups are confounded with recording batches (sampling interval, drawing speed); always report an
acquisition-only baseline and the patient-batch control (batch A vs batch B, both PD).

## Running on your DexYCB download (Windows / PowerShell)
```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install numpy scipy pandas scikit-learn matplotlib pyyaml h5py pytest
$env:PYTHONPATH = "src"
$env:DEX_YCB_DIR = "D:\path\to\dex-ycb-20210415"     # the folder that CONTAINS the subject folders
python experiments/scripts/check_dexycb.py                # 1. sanity check: subjects, cameras, units, figure
python experiments/scripts/run_dexycb.py --serials auto --max_sequences 10   # 2. smoke run
python experiments/scripts/run_dexycb.py --serials auto   # 3. full run -> paper/generated/dexycb_*.{csv,json,tex}
python experiments/scripts/make_paper_assets.py           # 4. refresh tables/figures
python experiments/scripts/dexycb_diagnostics.py --serial 0   # 5. per-stroke diagnostics (truncation, bound hits, clean strokes)
cd paper ; pdflatex main ; bibtex main ; pdflatex main ; pdflatex main
```
`--serials auto` uses the camera folders actually present. Sampling rate is assumed to be 30 Hz (`--fs`).

## Stroke quality flags
Each stroke is flagged `trunc_start`/`trunc_end` (speed > 30% of peak at an edge), `bound_hit` (Beta alpha/beta at a fit
bound) and `clean` (none of these and R^2 > 0.95). `feature_vector(..., clean_only=True)` aggregates clean strokes only.
On DexYCB about half of the strokes hit a bound and 60% are truncated, so use clean strokes for timing features.

## Reproduce
```bash
pip install numpy scipy pandas scikit-learn matplotlib pyyaml h5py pytest
PYTHONPATH=src pytest tests -q
PYTHONPATH=src python experiments/scripts/validate_recovery.py --n 200
PYTHONPATH=src python experiments/scripts/pd_sensitivity.py   # ~7 min
PYTHONPATH=src python experiments/scripts/neuro_checks.py
# real data (download from https://dex-ycb.github.io):
export DEX_YCB_DIR=/path/to/dex-ycb
PYTHONPATH=src python experiments/scripts/run_dexycb.py --serials 0 1
PYTHONPATH=src python experiments/scripts/make_paper_assets.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
DexYCB sampling rate is assumed to be 30 Hz (`--fs`); verify against the dataset specification.
The MANO models used by the original toolkit are **not** needed for this loader.
