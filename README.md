# Physics-Informed Bayesian Optimization of FCS-MPC Weights and Commutation Angles for Switched Reluctance Motor Drives — code and data

Benchmark harness, simulator, raw seed-level results and hardware-in-the-loop (HIL) records accompanying the manuscript

> F. Sánchez, M. I. Milanés-Montero, E. Romero-Cadaval, C. García, A. Navas-Fonseca, M. Alegría,
> "Physics-Informed Bayesian Optimization of FCS-MPC Weights and Commutation Angles for Switched Reluctance Motor Drives",
> *International Journal of Electrical Power & Energy Systems* (manuscript IJEPES-D-26-02085, under review).

The repository is meant to let readers check the statistical claims independently. All statistical tables can be rebuilt from the raw per-seed CSVs in about ten seconds, with no simulation (see [Quick verification](#quick-verification)). The full simulation campaign can also be re-run, but that takes many CPU-hours.

## Contents

```
code/                     benchmark harness and simulator (run from this folder)
  TIE_benchmark_30seeds_v4_7D.ipynb   protocol, optimisers and statistics (single source of truth)
  srmbench.py                         local parallel, resumable driver that executes the notebook cells
  SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics_v5.py   SRM FCS-MPC simulator (8/6 SRM, 500 W)
  track_b_proxy_pipeline_7d_steady_v5.py                     7-D multi-operating-point evaluation pipeline
  numba_srm_accelerator.py            optional Numba acceleration of the simulator
  srm_revision.py, srm_revision2.py   additional experiments requested during review
  mpc_diag.py                         standalone diagnostic on the prior dataset (stdlib only)
data/raw/
  matlab_500W.mat                     current and torque lookup tables (vs. flux linkage and rotor position) of the 500 W 8/6 SRM used by the simulator
  trace_dataset_7D_steady_v5.csv      prior dataset (171 evaluations) used to build the physics-informed proxy
data/hil/
  model/                              PLECS plant model, Simulink controller, generated C controller (v6)
  recordings/Escenarios A|B/*.mat     HIL recordings (dSPACE ControlDesk export, MATLAB v7.3)
  recordings/orden_procesamiento_senales.txt   signal order note (Spanish)
results/
  main/benchmark_v4_7d_results.csv    main benchmark: 4 strategies x 30 seeds = 120 rows
  main/benchmark_v4_7d_traces.csv     every evaluation of every run: 120 runs x 40 = 4800 rows
  main/ablation_v3_results.csv        proxy ablation: 4 variants x 30 seeds = 120 rows
  main/logs/                          one console log per run (240 files)
  tables/                             statistical and robustness tables as produced by the notebook
  figures/                            figures produced by the notebook (PDF + PNG)
  revision/                           review round 1: extra BO arms, noise study, load step, OP1 sim-vs-HIL
  revision2/                          review round 2: equal-compute baselines and 10-seed noise study
scripts/
  regenerate_tables.py                rebuilds the statistical tables from the raw CSVs and compares them
```

## Protocol (summary)

The values below are defined in notebook cell "CELL 2 — Frozen Protocol".

- **Strategies:** `proxy_bo` (proposed), `direct_bo`, `random`, `moga` (NSGA-II).
- **Seeds:** 42, 49, 56, …, 245 (30 seeds, step 7). The `seed` column in every CSV uses these values.
- **Budget:** 40 online evaluations per run (15 initial + 25 BO iterations).
- **Search space (7-D):** `wT, wF, wI, wS, wC, theta_on, theta_off`. Bounds are in `BLO` / `BHI` in the notebook.
- **Strict-valid design:** feasible and `speed_rmse <= 0.12 rad/s`. The runs reported here used `srmbench.py --drop-mpc-time`. That flag disables the notebook's MPC-time gate (`SV_TMPC_MAX`) and gives `mpc_time_mean_us` zero weight in the merit. The value is still recorded. Each log in `results/main/logs/` prints this override.
- **Primary selection:** among strict-valid evaluations, the one with the lowest `torque_pp_pct`.

### Column key for `benchmark_v4_7d_results.csv` and `ablation_v3_results.csv`

| Columns | Meaning |
|---|---|
| `strategy`, `seed` | run identifier |
| `best_merit` | best scalarised merit over the 40 evaluations (lower is better) |
| `n_feasible`, `n_strict_valid` | number of feasible / strict-valid evaluations in the run |
| `sv_found`, `sv_found_trace` | 1 if a strict-valid design was found (`_trace`: obtained by scanning the full evaluation trace; this is the flag the statistics use) |
| `sv_*` | metrics and parameters of the selected strict-valid design |
| `fm_*` | metrics and parameters of the best-merit design |
| `speed_rmse` [rad/s], `torque_pp_pct` [%], `sw_mean`, `copper_mean` [A²], `imax_peak` [A], `mpc_time_mean_us` [µs] | performance metrics, as defined in the simulator header |

`benchmark_v4_7d_traces.csv` has one row per evaluation (`eval_idx`, `phase`, `merit`, `best_so_far`, `feasible`, `strict_valid`, the 7 parameters and the 6 metrics). Infeasible evaluations carry the penalty value 999.

## Python environment

The packages below are the versions installed when the experiments ran:

```
pip install -r requirements.txt
```

The original interpreter version was not recorded. `scripts/regenerate_tables.py` has been tested with Python 3.13 and should also work with 3.11 or newer.

## Quick verification

Run from the repository root:

```
python scripts/regenerate_tables.py --no-surrogate
```

This executes the statistics cell of the notebook (**CELL 8**) verbatim on `results/main/benchmark_v4_7d_results.csv`. It writes the tables to `results/regenerated/` and compares each one with `results/tables/`:

| File | Content |
|---|---|
| `table_success_strict.csv` | strict-valid success rate per strategy with Clopper–Pearson 95 % CI |
| `table_mcnemar.csv` | pairwise exact McNemar tests on success (Cochran's Q is printed) |
| `table_pairwise.csv` | Wilcoxon signed-rank tests on common strict-valid seeds, Holm-adjusted, rank-biserial effect size |
| `table_bootstrap.csv` | bootstrap 95 % CI of the median (10 000 resamples, seed 42) |
| `table_paired_bootstrap.csv` | paired bootstrap CI of the median difference, Proxy BO minus each baseline |

All five tables should report `identical`. Without `--no-surrogate`, the script also re-runs notebook **CELL 9**, the leakage-proof repeated 5-fold surrogate validation that produces `table_surrogate_validation.csv`. That step takes several minutes. Because it fits random-forest models, small numerical differences can appear with other scikit-learn versions.

The remaining tables cannot be rebuilt from CSVs alone, because they require new simulations:

- `table_robustness.csv` (parameter mismatch)
- `table_unseen_ops.csv` (unseen operating points)
- `table_cost.csv` (uses measured wall-clock time per evaluation)

The results in `results/revision/` are raw outputs of `code/srm_revision.py`. The printed summary is in `revision_summary.txt`:

- `rev_results.csv`: additional BO arms, 30 seeds each (150 rows). These are `gp_bo` and the Proxy BO sensitivity variants `proxy_bo_ninit10`, `proxy_bo_ninit20`, `proxy_bo_xi0.001` and `proxy_bo_xi0.1`. The columns match `benchmark_v4_7d_results.csv`.
- `noise_results.csv` and `noise/*.json`: measurement-noise study for each design and noise level (current, position, speed, combined).
- `loadstep_results.csv`, `loadstep_trace_*.npz` and `fig_loadstep.*`: load step at 700 rpm, 2 to 3 N·m, for each selected design and a hand-tuned reference. The `.npz` files hold the simulated waveforms.
- `fig5_op1_metrics.csv`, `fig5_trace_*.npz` and `fig6_waveforms_v2.*`: OP1 simulation metrics computed in the same way as the HIL post-processing, for comparison with the HIL records.

The results in `results/revision2/` are raw outputs of `code/srm_revision2.py`:

- `equal_results.csv`: equal-total-compute baselines, one row per run, with 29 and 28 rows in this snapshot
- `noise10_results.csv` and `noise10/*.json`: 10 noise seeds per design and noise level
- `revision2_summary.txt`: printed summary

## Full re-run (simulation)

The harness expects all inputs in one folder. Copy the two data files into `code/` first:

```
cp data/raw/* code/            # Windows PowerShell: Copy-Item data\raw\* code\
cd code
python srmbench.py check                                   # file and environment audit
python srmbench.py preflight                               # one timed evaluation
python srmbench.py run      --workers 8 --numba --drop-mpc-time   # main benchmark (resumable)
python srmbench.py ablation --workers 8 --numba --drop-mpc-time   # proxy ablation (resumable)
python srmbench.py merge
python srmbench.py analyze  --numba --drop-mpc-time --keep-going  # statistics, robustness, figures
```

Outputs are written to `code/results_30seeds/`. In the original campaign, one run took about 0.13 h per worker (see `results/main/logs/`), so a complete run of both phases needs many CPU-hours. For the review experiments, see the docstrings at the top of `srm_revision.py` and `srm_revision2.py`.

## HIL data

- `data/hil/model/`: the PLECS plant model (`Motor.plecs`), the Simulink controller (`Motor_controller.slx`) and the generated FCS-MPC controller code (`srm_fcsmpc_ctrl_v6.c/.h`). `Motor.plecs` contains a local code-generation output path, which you will need to change.
- `data/hil/recordings/`: dSPACE ControlDesk recordings in MATLAB v7.3 format. Each file holds one struct, named after the file, with fields `X` (time base) and `Y` (19 recorded channels, 30 000 samples each).
  - File names follow `<operating point><scenario set>[_<repetition>]`. Operating points are `OP2`, `OP3a`, `OP3b`, `OP3c`, `U1`, `U2` and `U3`; scenario sets are `A` and `B`. See the paper's HIL section for their definitions.
  - The channel order is described in `orden_procesamiento_senales.txt`. The channels are speed reference, measured outputs (speed, phase currents A–D, torque), gate inputs, and the controller's overrun counter, task-call counter and task turnaround time.
  - The note recommends computing execution-time statistics from the turnaround time.

Reading a recording in MATLAB:

```matlab
s = load('OP2A.mat');  r = s.OP2A;  t = r.X.Data;  y1 = r.Y(1).Data;
```

Reading a recording in Python (`pip install h5py`):

```python
import h5py
f = h5py.File("OP2A.mat", "r"); g = f["OP2A"]
t = f[g["X"]["Data"][0, 0]][()].ravel()
ch = [f[r][()].ravel() for r in g["Y"]["Data"][:, 0]]   # 19 channels
```

## Not included

- `*.pkl` checkpoints. They are intermediate optimiser state, all their information is in the CSVs, and loading pickles from an untrusted source can execute code.
- Files marked `INVALID`. They come from a superseded run.
- The pre-v5 simulator, which is superseded by `..._v5.py`.
- The five-design robustness, unseen-point and identifiability outputs of `srm_revision2.py` (`robust5.csv`, `unseen5.csv`, `jdt_identifiability.csv`). These will be added in a later version of this repository.

## Licence

- **Code** (`code/`, `scripts/`, `data/hil/model/`): MIT, see [`LICENSE`](LICENSE).
- **Data and results** (`data/raw/`, `data/hil/recordings/`, `results/`): CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).

## Citation

If you use this material, please cite the article above, or this archive using [`CITATION.cff`](CITATION.cff) and the Zenodo DOI shown on the repository page.

Contact: Franklin Sánchez, Universidad de las Fuerzas Armadas ESPE.
