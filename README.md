# Reproducibility package: Adaptive Memetic Multi-Objective Metaheuristic for Hybrid-Nanofluid Evacuated-Tube Solar Collector Design

Corresponding author: Muhammed Anaz Khan (mkhan@ub.edu.sa),
ORCID https://orcid.org/0000-0002-8837-9865,
Department of Mechanical Engineering, College of Engineering, University of Bisha,
Bisha 61922, P.O. Box 551, Saudi Arabia.

This archive contains the dataset, source code and trained models needed to
reproduce the computational study of an adaptive memetic multi-objective
metaheuristic (AMH) applied to the design of a hybrid-nanofluid evacuated-tube
solar collector (ETC). The associated manuscript is under review; its DOI and full
citation will be added on acceptance. The numerical results tables and the figures
are not included in this deposit; they are regenerated exactly by running the
pipeline below.

## Contents

- `data/`
  - `ETC_Hybrid_Nanofluid_Sweep.xlsx` : full-factorial simulation dataset (54,432 runs).
  - `model_data.csv` : modelling subset (8 inputs plus eta_thermal, Wp_W, Nu, Re, PEC).
  - `grid_primary.csv`, `grid_robust.csv` : 1,512-design grids at the two operating points.
  - `exact_pareto_primary.csv`, `exact_pareto_robust.csv` : brute-force non-dominated sets.
- `code/` : all Python scripts (see "Pipeline" below).
- `models/` : trained HistGradientBoosting surrogates (`surr_*.joblib`) and the
  reconstructed reduced-order model property fits (`rom_fits.json`).
- `LICENSE`, `CITATION.cff`, `requirements.txt`.

## Environment

Python 3.10 with the packages in `requirements.txt`: `pip install -r requirements.txt`.

## Method summary

A constrained, mixed-variable, three-objective problem (maximise thermal
efficiency, minimise pumping power, maximise Nusselt number) over the hybrid pair,
base fluid, weight fraction, component-one share and loop flow rate at a fixed
operating point. Nine optimisers (NSGA-II, NSGA-III, MOEA/D, SPEA2, and the
archive variants MOEDO, MOMPA, MOGNDO, plus two backbones of the proposed AMH)
are validated on twelve ZDT, DTLZ and constrained benchmarks over 30 trials
(master seed 42), then applied to the collector. A histogram gradient-boosted
surrogate is used for fast screening; a reconstructed reduced-order model is used
as the reference objective for the final continuous collector optimisation.

## Pipeline (regenerates all results and figures)

Run from `code/`. Scripts write into sibling `results/` and `figures/` folders,
which this deposit does not ship (adjust the BASE path constants at the top of the
scripts to your layout).

1. `train_surrogates.py` (or `retrain_light.py`) : train the four surrogates.
2. `gen_reference.py` : analytical/exact reference fronts and normalisation.
3. `runner.py all 40` : the 30-trial campaign (re-run until "ALL DONE"; checkpointed).
4. `rerun_con.py 40`, then `build_con_ref.py build` and `build_con_ref.py recompute`
   : pooled all-seed references for CONSTR, TNK, OSY.
5. `build_etc_ref.py`, then `recompute_etc.py primary|robust|metrics` : pooled ETC reference.
6. `stats.py`, `maketables.py` : Friedman/Nemenyi/Wilcoxon and summary tables.
7. `verify_rom.py`, `logo.py` : ROM ground-truth verification and LOGO generalisation.
8. `figs.py all` : all figures.

## Reproducibility notes

- All stochastic steps derive from the master seed 42; the 30 per-trial seeds are
  generated deterministically in `config.py`.
- The reconstructed reduced-order model reproduces the dataset to within
  0.005 to 0.016 percent.

## License

Released under the MIT License (see `LICENSE`), Copyright (c) 2026 Muhammed Anaz Khan.
