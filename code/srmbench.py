#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
srmbench.py — local, parallel, resumable driver for TIE_benchmark_30seeds_v4_7D.ipynb

Replaces the Colab bootstrap (Google Drive mount) and the sequential Phase-B /
Phase-B2 loops. Everything else -- protocol constants, BO/MOGA runners,
statistics, robustness, figures -- is executed VERBATIM from the notebook file,
so the notebook stays the single source of truth.

WHY PARALLEL
------------
trace_dataset_7D_steady_v5.csv reports mean wall_s = 186 s per 7-D evaluation.
  Phase B  : 4 strategies x 30 seeds x 40 evals = 4800 evals ~ 248 h serial
  Phase B2 : 4 ablations   x 30 seeds x 40 evals = 4800 evals ~ 248 h serial
Each (strategy, seed) unit is independent, so it parallelises linearly.

LAYOUT EXPECTED (all in one folder, WORKDIR)
--------------------------------------------
  TIE_benchmark_30seeds_v4_7D.ipynb
  track_b_proxy_pipeline_7d_steady_v5.py
  SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics_v5.py   <-- must be the v5
  numba_srm_accelerator.py                                   (if the sim imports it)
  matlab_500W.mat
  trace_dataset_7D_steady_v5.csv
  benchmark_v4_fair_checkpoint.pkl    (optional, from Colab)
  moga_checkpoint.pkl                 (optional, from Colab)

USAGE
-----
  python srmbench.py check                      # environment + file audit, no sim
  python srmbench.py preflight                  # one real evaluation, timed
  python srmbench.py run      --workers 8       # Phase B  (resumable)
  python srmbench.py ablation --workers 8       # Phase B2 (resumable)
  python srmbench.py merge                      # build results CSVs + checkpoint
  python srmbench.py analyze --numba --drop-mpc-time --keep-going
                                                # Phases C, C2, D, E, F
  python srmbench.py status                     # progress table

  Add --loop to run/ablation to keep relaunching until everything is done.
  Ctrl-C is safe: work is checkpointed after every single evaluation.
"""

import os
import sys

# Must be set before numpy/sklearn/numba import in workers: each worker is a
# process, so library-level threading would oversubscribe the CPU.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import io
import re
import csv
import types
import json
import time
import shutil
import pickle
import argparse
import platform
import traceback
import subprocess
import importlib.util
from datetime import datetime

# Windows consoles default to cp1252 and the notebook prints box-drawing and
# check-mark characters; without this the run dies on a UnicodeEncodeError.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════
WORKDIR = os.path.dirname(os.path.abspath(__file__))

NOTEBOOK_NAME = "TIE_benchmark_30seeds_v4_7D.ipynb"
PIPELINE_NAME = "track_b_proxy_pipeline_7d_steady_v5.py"
SIM_NAME_V5   = "SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics_v5.py"
SIM_NAME_OLD  = "SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics.py"
MAT_NAME      = "matlab_500W.mat"
DATASET_NAME  = "trace_dataset_7D_steady_v5.csv"

OUTPUT_DIRNAME = "results_30seeds"
RUNS_DIRNAME   = "runs"          # one pickle per (kind, strategy, seed)
LOG_DIRNAME    = "logs"

MAIN_STRATEGIES = ["proxy_bo", "direct_bo", "random", "moga"]
ABL_STRATEGIES  = ["proxy_bo_full", "proxy_bo_prior_only",
                   "proxy_bo_trace_only", "proxy_bo_lehuy_only"]

MAX_RETRIES_PER_UNIT = 2
POLL_SECONDS = 5.0


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def find_file(name, required=True):
    p = os.path.join(WORKDIR, name)
    if os.path.isfile(p):
        return p
    for root, dirs, files in os.walk(WORKDIR):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if name in files:
            return os.path.join(root, name)
    if required:
        raise FileNotFoundError(f"Required file not found under {WORKDIR}: {name}")
    return None


def paths():
    out = os.path.join(WORKDIR, OUTPUT_DIRNAME)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, RUNS_DIRNAME), exist_ok=True)
    os.makedirs(os.path.join(out, LOG_DIRNAME), exist_ok=True)

    sim = find_file(SIM_NAME_V5, required=False)
    if sim is None:
        old = find_file(SIM_NAME_OLD, required=False)
        if old is not None:
            raise FileNotFoundError(
                f"Found '{SIM_NAME_OLD}' but not '{SIM_NAME_V5}'.\n"
                "The 7-D pipeline needs the v5 simulator (the one exposing "
                "JDT_MODE). The notebook's CELL 0 still lists the old v4 name; "
                "using it would silently benchmark the wrong controller.")
        raise FileNotFoundError(f"Required file not found under {WORKDIR}: {SIM_NAME_V5}")

    return {
        "workdir":     WORKDIR,
        "notebook":    find_file(NOTEBOOK_NAME),
        "simulator":   sim,
        "v4_pipeline": find_file(PIPELINE_NAME),
        "mat_file":    find_file(MAT_NAME),
        "dataset":     find_file(DATASET_NAME),
        "fair_ckpt":   find_file("benchmark_v4_fair_checkpoint.pkl", required=False),
        "moga_ckpt":   find_file("moga_checkpoint.pkl", required=False),
        "output_dir":  out,
        "runs_dir":    os.path.join(out, RUNS_DIRNAME),
        "log_dir":     os.path.join(out, LOG_DIRNAME),
    }


# ═══════════════════════════════════════════════════════════════════════
#  NOTEBOOK CELL EXTRACTION  (marker-based, survives cell reordering)
# ═══════════════════════════════════════════════════════════════════════
CELL_MARKERS = {
    "config":   "N_INIT, N_BO",
    "core":     "def eval_v4",
    "runners":  "class Ckpt",
    "csvbuild": "def build_results_csv",
    "phase_c":  "PHASE C: TIE ANALYSIS",
    "phase_c2": "LEAKAGE-PROOF",
    "phase_d":  "PHASE D: ROBUSTNESS",
    "phase_e":  "fig1_success",
    "phase_f":  "PHASE F: COST",
}


def load_cells(nb_path):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    found = {}
    for key, marker in CELL_MARKERS.items():
        hits = [s for s in codes if marker in s]
        if not hits:
            raise RuntimeError(
                f"Could not locate the '{key}' cell in the notebook "
                f"(marker: {marker!r}). Was the notebook edited?")
        found[key] = hits[0]
    return found


# ═══════════════════════════════════════════════════════════════════════
#  NAMESPACE BOOTSTRAP  (replaces notebook CELL 0 and CELL 1)
# ═══════════════════════════════════════════════════════════════════════
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_drop_mpc_time(ns):
    """Remove mpc_time_mean_us from the merit objectives and disable the
    strict-valid MPC-time gate.

    Simulated mpc_time is host-interpreter timing, not controller execution
    time: across the 115 feasible prior designs its strongest correlation with
    any design variable is |rho| = 0.20 (R^2 = 0.04). Under JIT its IQR
    collapses, so scheduler noise would dominate the merit. Real-time
    feasibility is measured on the HIL platform instead.
    """
    if os.environ.get("SRMBENCH_DROP_MPC", "") != "1":
        return
    # OCOLS is left INTACT: it drives both the merit and what gets written to
    # the results CSV, and Phase C/E read sv_mpc_time_mean_us. mpc_time stays
    # recorded and plotted; only its merit weight and its gate go away.
    ns["SV_TMPC_MAX"] = float("inf")
    print("  [override] SV_TMPC_MAX disabled; strict-valid = feasible AND "
          "speed_rmse gate")


def neutralize_mpc_in_merit(ns):
    """Give mpc_time zero weight in the scalar merit, without removing it.

    scalarize() is called both by load_dataset() for the prior dataset and by
    the online evaluation, so wrapping it here keeps prior and online merits
    consistent -- which setting ms afterwards would not.
    """
    if os.environ.get("SRMBENCH_DROP_MPC", "") != "1":
        return
    orig = ns.get("scalarize")
    if orig is None:
        return

    def scalarize_no_mpc(met, ms):
        ms2 = dict(ms)
        e = ms2.get("mpc_time_mean_us")
        if e is not None:
            e = dict(e)
            e["iqr"] = 1e12          # z -> ~0, contributes nothing
            ms2["mpc_time_mean_us"] = e
        return orig(met, ms2)

    ns["scalarize"] = scalarize_no_mpc
    print("  [override] mpc_time_mean_us given zero weight in the merit "
          "(still recorded)")


def apply_sv_override(ns):
    """Re-set the strict-valid MPC-time gate.

    SV_TMPC_MAX is calibrated against the prior dataset's mpc_time
    distribution. JIT changes that distribution by ~57x, so the gate must be
    recalibrated or it stops rejecting anything. See `srmbench.py calibrate`.
    """
    v = os.environ.get("SRMBENCH_SV_TMPC", "")
    if not v:
        return
    ns["SV_TMPC_MAX"] = float(v)
    print(f"  [override] SV_TMPC_MAX = {ns['SV_TMPC_MAX']:.2f} us")


def apply_smoke_override(ns):
    """Shrink the protocol for an end-to-end dry run.

    Enabled only by SRMBENCH_SMOKE=1, and smoke results are written under a
    separate 'smoke' kind, so they can never contaminate the real benchmark.
    """
    if os.environ.get("SRMBENCH_SMOKE", "") != "1":
        return
    budget = int(os.environ.get("SRMBENCH_BUDGET", "6"))
    nseeds = int(os.environ.get("SRMBENCH_NSEEDS", "2"))
    ns["TOTAL_BUDGET"] = budget
    ns["N_INIT"] = max(2, budget // 2)
    ns["N_BO"] = budget - ns["N_INIT"]
    ns["ALL_SEEDS"] = list(ns["ALL_SEEDS"])[:nseeds]
    ns["PILOT_SEEDS"] = list(ns["PILOT_SEEDS"])[:nseeds]
    ns["N_CAND"], ns["LOCAL_CAND"] = 200, 50
    mpop = 2
    ns["MPOP"], ns["MGEN"] = mpop, max(1, (budget - mpop) // mpop)
    print(f"  [SMOKE] budget={budget} seeds={ns['ALL_SEEDS']} "
          f"MPOP={ns['MPOP']} MGEN={ns['MGEN']}  -- results are NOT publishable")


def use_numba():
    return os.environ.get("SRMBENCH_NUMBA", "") == "1"


PLANT_PARAMS = ("R", "J", "B", "Vdc", "Tl")

_PRISTINE_DICTS = {}      # id(module) -> module.__dict__ before the first patch


def _plant_state(mod):
    return tuple(getattr(mod, p, None) for p in PLANT_PARAMS)


def apply_numba(P, moga_module, verbose=True):
    """Patch the simulator with the JIT accelerator. Must run BEFORE
    detect_module_interface, because the accelerated run_case_with_weights
    accepts theta_on_deg/theta_off_deg and the plain v5 one does not.

    Safe to call more than once on the same module: the accelerator snapshots
    R, J, B, Vdc, Tl into cfg at patch time, so Phase D has to re-patch after
    each perturbation. Before every re-patch the module is rewound to its
    pristine __dict__ (keeping the current plant parameters), so the
    accelerator is never handed its own output to wrap -- this holds whether
    or not patch_module_hybrid happens to be idempotent."""
    accel_dir = os.path.dirname(P["simulator"])
    if accel_dir not in sys.path:
        sys.path.insert(0, accel_dir)
    from numba_srm_accelerator import patch_module_hybrid

    key = id(moga_module)
    if key not in _PRISTINE_DICTS:
        _PRISTINE_DICTS[key] = dict(moga_module.__dict__)
    else:
        current = {p: getattr(moga_module, p) for p in PLANT_PARAMS
                   if hasattr(moga_module, p)}
        moga_module.__dict__.update(_PRISTINE_DICTS[key])
        moga_module.__dict__.update(current)

    buf = io.StringIO()
    old = sys.stdout
    try:
        if not verbose:
            sys.stdout = buf
        patch_module_hybrid(moga_module)
    finally:
        sys.stdout = old
    return moga_module


# ═══════════════════════════════════════════════════════════════════════
#  PHASE D PLANT-PERTURBATION FIX
# ═══════════════════════════════════════════════════════════════════════
#  The notebook's eval_mismatch() perturbs sim_mod.R/.J/.B/.Vdc, but eval_v4()
#  simulates through moga_module. build_namespace() loads the SAME simulator
#  file twice -- as "moga_sim" (sim_mod) and as "moga_sim_f" (moga_module) --
#  so those are two module objects with independent globals and the write
#  never reaches the simulation. That is why every row of the previous
#  table_robustness.csv is bit-identical, and why the robustness claim in the
#  submitted manuscript is unsupported.
#
#  Rather than edit the notebook cell, sim_mod is given a __setattr__ that
#  mirrors the plant parameters onto moga_module. Under --numba the JIT cfg
#  snapshot is refreshed by re-patching whenever those values have changed
#  since the last patch (see apply_numba above).
#
#  Installed from cmd_analyze only, so the Phase B / worker path that produced
#  the completed campaign is left byte-for-byte unchanged.

# One design from the completed campaign, used only as a gate probe.
PHASE_D_PROBE_X7 = [18.94, 3.80, 208.27, 0.0206, 177.51, 34.58, 50.82]


def install_plant_mirror(ns, P, verbose=True):
    """Make writes to sim_mod's plant parameters reach the simulator."""
    sim_mod = ns.get("sim_mod")
    moga_module = ns.get("moga_module")
    if sim_mod is None or moga_module is None or sim_mod is moga_module:
        log("  [phase-d fix] mirror not installed (single module object)")
        return

    class _MirroredSim(types.ModuleType):
        def __setattr__(self, name, value):
            types.ModuleType.__setattr__(self, name, value)
            if name in PLANT_PARAMS:
                setattr(moga_module, name, value)

    sim_mod.__class__ = _MirroredSim
    ns["_plant_nominal"] = {p: getattr(sim_mod, p) for p in PLANT_PARAMS
                            if hasattr(sim_mod, p)}

    if use_numba():
        _eval_v4 = ns.get("eval_v4")
        if _eval_v4 is None:
            raise RuntimeError("install_plant_mirror: eval_v4 not in namespace")
        last = [_plant_state(moga_module)]

        def eval_v4_synced(*a, **kw):
            now = _plant_state(moga_module)
            if now != last[0]:
                apply_numba(P, moga_module, verbose=False)
                last[0] = now
            return _eval_v4(*a, **kw)

        ns["eval_v4"] = eval_v4_synced

    if verbose:
        log(f"  [phase-d fix] mirror {sim_mod.__name__} -> "
            f"{moga_module.__name__} on {list(ns['_plant_nominal'])}"
            + ("  (+ JIT re-patch on change)" if use_numba() else ""))


def restore_plant_nominal(ns, verbose=True):
    """Undo anything the notebook cell left perturbed."""
    nominal = ns.get("_plant_nominal")
    sim_mod = ns.get("sim_mod")
    if not nominal or sim_mod is None:
        return
    drifted = sorted(p for p, v in nominal.items()
                     if getattr(sim_mod, p, None) != v)
    for p, v in nominal.items():
        setattr(sim_mod, p, v)          # mirrors onto moga_module
    if drifted and verbose:
        log(f"  [phase-d fix] the cell left {drifted} perturbed; "
            f"restored to nominal")


def check_perturbation_live(ns, P, x7=None):
    """Two evaluations proving a mismatch reaches the simulator.

    The original defect was silent -- it produced a full, plausible-looking
    table of identical numbers. Two evaluations up front make that failure
    mode loud instead."""
    sim_mod = ns.get("sim_mod")
    eval_v4 = ns.get("eval_v4")
    if sim_mod is None or eval_v4 is None:
        log("  [phase-d gate] skipped: namespace incomplete")
        return

    x7 = list(x7 if x7 is not None else PHASE_D_PROBE_X7)
    keys = ("speed_rmse", "torque_pp_pct")

    def take(r):
        return {k: r[k] for k in keys if isinstance(r, dict) and k in r}

    try:
        base = take(eval_v4(x7))
        saved = {p: getattr(sim_mod, p) for p in PLANT_PARAMS
                 if hasattr(sim_mod, p)}
        try:
            for p, v in saved.items():
                setattr(sim_mod, p, v * (0.8 if p == "Vdc" else 1.5))
            pert = take(eval_v4(x7))
        finally:
            for p, v in saved.items():
                setattr(sim_mod, p, v)
    except Exception as e:
        log(f"  [phase-d gate] could not run ({type(e).__name__}: {e}); "
            f"skipped -- check the CSV by hand")
        return

    if not base:
        log(f"  [phase-d gate] eval_v4 returned no {keys}; skipped")
        return

    for k in base:
        log(f"  [phase-d gate] {k:16s} nominal={base[k]!r}  "
            f"mismatch={pert.get(k)!r}")
    same = [k for k in base if base[k] == pert.get(k)]
    if same:
        raise RuntimeError(
            f"Phase D perturbation is NOT reaching the simulator: {same} "
            f"identical under a +50% / -20% mismatch. Refusing to write "
            f"another bit-identical table_robustness.csv.")
    log("  [phase-d gate] OK")


def build_namespace(P, cells, need_simulator=True, force_single_thread=True,
                    build_proxies=True, verbose=True):
    """Recreate the notebook's global namespace without Colab and without the
    186 s preflight evaluation."""
    import numpy as np
    import time as _time

    ns = {"__name__": "__srmbench__"}
    ns["os"] = os
    ns["sys"] = sys
    ns["np"] = np
    ns["_time"] = _time
    ns["PATHS"] = {k: v for k, v in P.items()}
    ns["load_module"] = load_module

    if need_simulator:
        sim_mod = load_module("moga_sim", P["simulator"])
        sim_mod.FILE_PATH_MAT = P["mat_file"]

        v4_mod = load_module("v4_pipeline", P["v4_pipeline"])
        v4_mod.MOGA_DIR = os.path.dirname(P["simulator"])
        v4_mod.MAT_PATH = P["mat_file"]
        v4_mod.OUT_DIR = P["output_dir"]

        def patched_load_moga():
            s = load_module("moga_sim_f", P["simulator"])
            s.FILE_PATH_MAT = P["mat_file"]
            return s
        v4_mod.load_moga = patched_load_moga

        moga_module = v4_mod.load_moga()
        if not hasattr(moga_module, "JDT_MODE"):
            raise RuntimeError(
                "Loaded simulator has no JDT_MODE attribute -- this is the old "
                "v4 module. The 7-D pipeline requires the v5 simulator.")

        if use_numba():
            apply_numba(P, moga_module, verbose=verbose)

        ns["sim_mod"] = sim_mod
        ns["v4_mod"] = v4_mod
        ns["moga_module"] = moga_module
        ns["module_info"] = v4_mod.detect_module_interface(moga_module)
        ns["scenarios"] = v4_mod.build_scenarios_steady_v4()

    # ── notebook CELL 2 (protocol) and CELL 3 (core functions) ──
    exec(compile(cells["config"], "<nb:config>", "exec"), ns)
    apply_smoke_override(ns)
    apply_drop_mpc_time(ns)
    apply_sv_override(ns)
    exec(compile(cells["core"], "<nb:core>", "exec"), ns)
    exec(compile(cells["runners"], "<nb:runners>", "exec"), ns)

    # Force every in-worker forest to a single thread. The notebook uses
    # n_jobs=-1 everywhere, which is right for one Colab process and wrong for
    # N concurrent workers. Functions resolve this name from ns at call time,
    # so replacing it here covers load_dataset, ProxyPrior and both runners.
    if force_single_thread:
        from sklearn.ensemble import ExtraTreesRegressor as _ETR

        def _etr_single_thread(*a, **kw):
            # A factory, not a subclass: sklearn introspects __init__ for
            # get_params, so a *args/**kwargs subclass would be rejected.
            kw["n_jobs"] = 1
            return _ETR(*a, **kw)
        ns["ExtraTreesRegressor"] = _etr_single_thread

    neutralize_mpc_in_merit(ns)

    # ── notebook CELL 5 / Phase A, minus the legacy-checkpoint import ──
    if build_proxies:
        buf = io.StringIO()
        old = sys.stdout
        try:
            if not verbose:
                sys.stdout = buf
            dt, pcols, tcols, lcols, ms = ns["load_dataset"]()
            ProxyPrior = ns["ProxyPrior"]
            pp_full  = ProxyPrior(dt, pcols, ms, label="full")
            pp_prior = ProxyPrior(dt, [],    ms, label="prior_only")
            pp_trace = ProxyPrior(dt, tcols, ms, label="trace_only")
            pp_lehuy = ProxyPrior(dt, lcols, ms, label="lehuy_only")
        finally:
            sys.stdout = old
        ns.update(dict(dt=dt, pcols=pcols, tcols=tcols, lcols=lcols, ms=ms,
                       pp_full=pp_full, pp_prior=pp_prior,
                       pp_trace=pp_trace, pp_lehuy=pp_lehuy))
        ns["PPMAP"] = {
            "proxy_bo": pp_full, "proxy_bo_full": pp_full,
            "proxy_bo_prior_only": pp_prior,
            "proxy_bo_trace_only": pp_trace,
            "proxy_bo_lehuy_only": pp_lehuy,
        }

    # EST_PER_EVAL: taken from the dataset instead of burning a 186 s preflight.
    ns["EST_PER_EVAL"] = dataset_median_wall(P["dataset"], default=186.0)
    return ns


def dataset_median_wall(csv_path, default=186.0):
    try:
        vals = []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    v = float(row.get("wall_s", ""))
                    if v > 0:
                        vals.append(v)
                except Exception:
                    pass
        if vals:
            vals.sort()
            return float(vals[len(vals) // 2])
    except Exception:
        pass
    return float(default)


# ═══════════════════════════════════════════════════════════════════════
#  WORK UNITS
# ═══════════════════════════════════════════════════════════════════════
def unit_path(P, kind, strategy, seed):
    return os.path.join(P["runs_dir"], f"{kind}__{strategy}__{seed}.pkl")


def unit_done(P, kind, strategy, seed):
    p = unit_path(P, kind, strategy, seed)
    if not os.path.exists(p):
        return False
    try:
        d = pickle.load(open(p, "rb"))
        return bool(d.get("runs"))
    except Exception:
        return False


def unit_progress(P, kind, strategy, seed):
    """Return (done, evals_completed)."""
    p = unit_path(P, kind, strategy, seed)
    if not os.path.exists(p):
        return False, 0
    try:
        d = pickle.load(open(p, "rb"))
        if d.get("runs"):
            return True, None
        ip = d.get("ip")
        return False, int(ip.get("ei", 0)) if ip else 0
    except Exception:
        return False, 0


def import_legacy_runs(P, kind, strategy, seed, pilot_seeds):
    """Seed a unit file from the Colab checkpoints so the pilot seeds are not
    recomputed. Returns True if a matching completed run was found."""
    if kind != "main":
        return False
    srcs = []
    if P.get("fair_ckpt"):
        srcs.append((P["fair_ckpt"], None))
    if P.get("moga_ckpt"):
        srcs.append((P["moga_ckpt"], "moga"))
    for extra in ("benchmark_30seeds_v3_checkpoint.pkl",
                  "benchmark_30seeds_v2_checkpoint.pkl",
                  "benchmark_30seeds_checkpoint.pkl"):
        q = os.path.join(P["output_dir"], extra)
        if os.path.exists(q):
            srcs.append((q, None))
        q2 = os.path.join(WORKDIR, extra)
        if os.path.exists(q2):
            srcs.append((q2, None))

    for path, sov in srcs:
        try:
            d = pickle.load(open(path, "rb"))
        except Exception:
            continue
        if isinstance(d, dict):
            rs = d.get("completed_runs", d.get("runs", []))
        elif isinstance(d, list):
            rs = d
        else:
            rs = []
        for r in rs:
            st = sov or r.get("strategy")
            if st != strategy or r.get("seed") != seed:
                continue
            if sov and pilot_seeds and r.get("seed") not in pilot_seeds:
                continue
            r = dict(r)
            r["strategy"] = strategy
            tgt = unit_path(P, kind, strategy, seed)
            tmp = tgt + ".tmp"
            pickle.dump({"runs": [r], "ip": None}, open(tmp, "wb"))
            os.replace(tmp, tgt)
            return True
    return False


# ═══════════════════════════════════════════════════════════════════════
#  WORKER  (one process = one strategy x seed)
# ═══════════════════════════════════════════════════════════════════════
def cmd_worker(args):
    P = paths()
    cells = load_cells(P["notebook"])
    kind, strat, seed = args.kind, args.strategy, args.seed

    if unit_done(P, kind, strat, seed):
        log(f"unit already complete: {kind}/{strat}/{seed}")
        return 0

    log(f"worker start  {kind}/{strat}/seed={seed}  pid={os.getpid()}")
    t0 = time.time()

    ns = build_namespace(P, cells, need_simulator=True,
                         force_single_thread=True, build_proxies=True,
                         verbose=False)

    Ckpt = ns["Ckpt"]
    ck = Ckpt(unit_path(P, kind, strat, seed))       # no legacy imports here

    if strat == "moga":
        ns["run_moga"](seed, ns["ms"], ck)
    else:
        pp = ns["PPMAP"].get(strat, ns["pp_full"])
        ns["run_bo"](strat, seed, pp, ns["ms"], ck)

    log(f"worker done   {kind}/{strat}/seed={seed}  "
        f"elapsed={(time.time()-t0)/3600:.2f} h")
    return 0


# ═══════════════════════════════════════════════════════════════════════
#  PARALLEL DRIVER
# ═══════════════════════════════════════════════════════════════════════
def build_unit_list(P, cells, kind):
    ns = build_namespace(P, cells, need_simulator=False,
                         force_single_thread=False, build_proxies=False)
    seeds = list(ns["ALL_SEEDS"])
    pilot = list(ns["PILOT_SEEDS"])
    strategies = ABL_STRATEGIES if kind == "abl" else MAIN_STRATEGIES
    return [(s, sd) for s in strategies for sd in seeds], pilot, ns


def cmd_run(args, kind="main"):
    if getattr(args, "drop_mpc_time", False):
        os.environ["SRMBENCH_DROP_MPC"] = "1"
        log("mpc_time removed from the merit objectives and its SV gate "
            "disabled")
    if getattr(args, "sv_tmpc", None) is not None:
        os.environ["SRMBENCH_SV_TMPC"] = str(args.sv_tmpc)
    if getattr(args, "numba", False):
        os.environ["SRMBENCH_NUMBA"] = "1"
        log("NUMBA MODE: JIT accelerator active")
        log("  mpc_time is NOT comparable with pure-Python runs. The prior "
            "dataset and every seed must come from the same mode.")
    if getattr(args, "smoke", False):
        os.environ["SRMBENCH_SMOKE"] = "1"
        kind = "smoke"
        log("SMOKE MODE: tiny protocol, separate output namespace, "
            "results are for plumbing validation only")
    P = paths()
    cells = load_cells(P["notebook"])
    units, pilot, ns = build_unit_list(P, cells, kind)
    est = ns["EST_PER_EVAL"]
    budget = int(ns["TOTAL_BUDGET"])

    # Reuse anything already computed in Colab.
    imported = 0
    for strat, seed in units:
        if not unit_done(P, kind, strat, seed):
            if import_legacy_runs(P, kind, strat, seed, pilot):
                imported += 1
    if imported:
        log(f"imported {imported} completed runs from Colab checkpoints")

    pending = [u for u in units if not unit_done(P, kind, *u)]
    nw = max(1, int(args.workers))
    log(f"phase={kind}  units={len(units)}  pending={len(pending)}  workers={nw}")
    log(f"est per eval = {est:.0f} s  ->  {len(pending)*budget*est/3600:.0f} h "
        f"serial, ~{len(pending)*budget*est/3600/nw:.0f} h at {nw} workers")
    if not pending:
        log("nothing to do")
        return 0

    retries = {}
    running = {}          # popen -> (strat, seed, logfile handle, t0)
    queue = list(pending)

    def launch(strat, seed):
        lp = os.path.join(P["log_dir"], f"{kind}__{strat}__{seed}.log")
        fh = open(lp, "a", encoding="utf-8", errors="replace")
        fh.write(f"\n===== launch {ts()} =====\n")
        fh.flush()
        env = dict(os.environ)
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                  "NUMBA_NUM_THREADS"):
            env[v] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if use_numba():
            env["SRMBENCH_NUMBA"] = "1"
        if os.environ.get("SRMBENCH_SV_TMPC"):
            env["SRMBENCH_SV_TMPC"] = os.environ["SRMBENCH_SV_TMPC"]
        if os.environ.get("SRMBENCH_DROP_MPC"):
            env["SRMBENCH_DROP_MPC"] = os.environ["SRMBENCH_DROP_MPC"]
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, os.path.abspath(__file__), "worker",
               "--kind", kind, "--strategy", strat, "--seed", str(seed)]
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             cwd=WORKDIR, env=env)
        running[p] = (strat, seed, fh, time.time())
        log(f"  -> launched {strat} seed={seed} (pid {p.pid})")

    t_start = time.time()
    try:
        while queue or running:
            while queue and len(running) < nw:
                strat, seed = queue.pop(0)
                if unit_done(P, kind, strat, seed):
                    continue
                launch(strat, seed)

            time.sleep(POLL_SECONDS)

            for p in list(running.keys()):
                if p.poll() is None:
                    continue
                strat, seed, fh, t0 = running.pop(p)
                try:
                    fh.close()
                except Exception:
                    pass
                ok = unit_done(P, kind, strat, seed)
                dur = (time.time() - t0) / 3600
                if ok:
                    log(f"  OK  {strat} seed={seed}  ({dur:.2f} h)")
                else:
                    k = (strat, seed)
                    retries[k] = retries.get(k, 0) + 1
                    if retries[k] <= MAX_RETRIES_PER_UNIT:
                        log(f"  FAIL {strat} seed={seed} rc={p.returncode} "
                            f"-> retry {retries[k]}/{MAX_RETRIES_PER_UNIT} "
                            f"(see logs/{kind}__{strat}__{seed}.log)")
                        queue.append(k)
                    else:
                        log(f"  GIVE UP {strat} seed={seed} after "
                            f"{MAX_RETRIES_PER_UNIT} retries")

                done = sum(1 for u in units if unit_done(P, kind, *u))
                log(f"  progress: {done}/{len(units)} units  "
                    f"elapsed {(time.time()-t_start)/3600:.1f} h")
    except KeyboardInterrupt:
        log("Ctrl-C: terminating workers (progress is checkpointed per eval)")
        for p in running:
            try:
                p.terminate()
            except Exception:
                pass
        return 130

    left = [u for u in units if not unit_done(P, kind, *u)]
    if left and getattr(args, "loop", False):
        log(f"{len(left)} units still missing; --loop set, restarting in 60 s")
        time.sleep(60)
        return cmd_run(args, kind=kind)

    log(f"phase {kind} finished: {len(units)-len(left)}/{len(units)} units complete")
    return 0 if not left else 1


def cmd_ablation(args):
    return cmd_run(args, kind="abl")


# ═══════════════════════════════════════════════════════════════════════
#  MERGE  -> notebook-compatible checkpoints and CSVs
# ═══════════════════════════════════════════════════════════════════════
def collect_runs(P, kind):
    out = []
    for fn in sorted(os.listdir(P["runs_dir"])):
        if not fn.startswith(kind + "__") or not fn.endswith(".pkl"):
            continue
        try:
            d = pickle.load(open(os.path.join(P["runs_dir"], fn), "rb"))
        except Exception:
            continue
        for r in d.get("runs", []):
            out.append(r)
    seen, ded = set(), []
    for r in out:
        k = (r.get("strategy"), r.get("seed"))
        if k in seen:
            continue
        seen.add(k)
        ded.append(r)
    return ded


def cmd_merge(args):
    P = paths()
    cells = load_cells(P["notebook"])
    ns = build_namespace(P, cells, need_simulator=False,
                         force_single_thread=False, build_proxies=False)

    main_runs = collect_runs(P, getattr(args, "kind", "main"))
    abl_runs = collect_runs(P, "abl")
    log(f"collected {len(main_runs)} main runs, {len(abl_runs)} ablation runs")

    Ckpt = ns["Ckpt"]
    ck = Ckpt(ns["CKPT_FILE"])
    ck.runs = main_runs
    ck.ip = None
    ck.save()
    ns["ck"] = ck

    # Exec the notebook's CSV-builder cell. Its sequential loop is neutralised
    # so merging never silently starts a 10-day serial simulation.
    ck.done = (lambda s, sd: True)
    exec(compile(cells["csvbuild"], "<nb:csvbuild>", "exec"), ns)
    del ck.done

    if abl_runs:
        ack = Ckpt(os.path.join(P["output_dir"], "ablation_v3_checkpoint.pkl"))
        ack.runs = abl_runs
        ack.ip = None
        ack.save()
        acsv = os.path.join(P["output_dir"], "ablation_v3_results.csv")
        ns["build_results_csv"](abl_runs, acsv)
        log(f"ablation CSV written: {acsv}")

    log("merge complete")
    return 0


# ═══════════════════════════════════════════════════════════════════════
#  ANALYZE  (Phases C, C2, D, E, F -- verbatim notebook cells)
# ═══════════════════════════════════════════════════════════════════════
def cmd_analyze(args):
    # These must be set before build_namespace(): use_numba() and
    # apply_drop_mpc_time() are both read during the bootstrap. Without them
    # Phase D and the unseen-OP table re-simulate in pure Python and re-apply
    # the 560 us gate, so strict_valid records host timing noise rather than
    # a control failure.
    if getattr(args, "drop_mpc_time", False):
        os.environ["SRMBENCH_DROP_MPC"] = "1"
        log("mpc_time removed from the merit objectives and its SV gate "
            "disabled")
    if getattr(args, "sv_tmpc", None) is not None:
        os.environ["SRMBENCH_SV_TMPC"] = str(args.sv_tmpc)
    if getattr(args, "numba", False):
        os.environ["SRMBENCH_NUMBA"] = "1"
        log("NUMBA MODE: JIT accelerator active")
        log("  this must match the mode the runs were produced in")

    P = paths()
    cells = load_cells(P["notebook"])
    need_sim = not args.skip_d
    ns = build_namespace(P, cells, need_simulator=need_sim,
                         force_single_thread=False, build_proxies=True)
    if need_sim:
        install_plant_mirror(ns, P)

    Ckpt = ns["Ckpt"]
    ck = Ckpt(ns["CKPT_FILE"])
    ck.runs = collect_runs(P, getattr(args, "kind", "main"))
    ck.ip = None
    ck.save()
    ns["ck"] = ck
    ck.done = (lambda s, sd: True)
    exec(compile(cells["csvbuild"], "<nb:csvbuild>", "exec"), ns)
    del ck.done

    order = [("phase_c", "C  statistics"),
             ("phase_c2", "C2 surrogate validation")]
    if not args.skip_d:
        order.append(("phase_d", "D  robustness (runs extra simulations)"))
    order += [("phase_e", "E  figures"), ("phase_f", "F  cost + export")]

    import matplotlib
    matplotlib.use("Agg")            # headless: no display on a lab PC
    os.makedirs(os.path.join(P["output_dir"], "figures"), exist_ok=True)

    for key, label in order:
        log(f"--- Phase {label} ---")
        try:
            if key == "phase_d":
                check_perturbation_live(ns, P)
            exec(compile(cells[key], f"<nb:{key}>", "exec"), ns)
            if key == "phase_d":
                restore_plant_nominal(ns)
        except Exception:
            log(f"Phase {label} FAILED:")
            traceback.print_exc()
            if key == "phase_d":
                restore_plant_nominal(ns)
            if not args.keep_going:
                return 1
    log("analysis complete")
    return 0


# ═══════════════════════════════════════════════════════════════════════
#  DATASET REGENERATION + SV CALIBRATION
# ═══════════════════════════════════════════════════════════════════════
def cmd_dataset(args):
    P = paths()
    if getattr(args, "numba", False):
        os.environ["SRMBENCH_NUMBA"] = "1"

    tag = "numba" if use_numba() else "python"
    out = os.path.join(WORKDIR, f"dataset_{tag}")
    os.makedirs(out, exist_ok=True)

    v4 = load_module("v4_pipeline_gen", P["v4_pipeline"])
    v4.MOGA_DIR = os.path.dirname(P["simulator"])
    v4.MAT_PATH = P["mat_file"]
    v4.OUT_DIR = out

    def patched_load_moga():
        m = load_module("moga_sim_gen", P["simulator"])
        m.FILE_PATH_MAT = P["mat_file"]
        if use_numba():
            apply_numba(P, m, verbose=True)
        return m
    v4.load_moga = patched_load_moga

    log(f"regenerating the prior dataset ({tag} mode) into {out}")
    log("  the generator checkpoints and resumes, so Ctrl-C is safe")
    v4.main()

    newcsv = os.path.join(out, DATASET_NAME)
    log(f"done: {newcsv}")
    print()
    print("  To make it the active dataset:")
    print(f"    move {DATASET_NAME} {DATASET_NAME}.python.bak")
    print(f"    copy dataset_{tag}\\{DATASET_NAME} .")
    print("  Then:  python srmbench.py calibrate")
    return 0


def cmd_calibrate(args):
    """Report the SV_TMPC_MAX that preserves the original gate selectivity."""
    P = paths()
    path = args.dataset or P["dataset"]
    rows = list(csv.DictReader(open(path, "r", encoding="utf-8")))

    def truthy(v):
        return str(v).strip() in ("1", "1.0", "True", "true")

    feas = [r for r in rows if truthy(r.get("feasible", ""))]
    mt = []
    for r in feas:
        try:
            v = float(r.get("mpc_time_mean_us", ""))
            if v == v and v < 990.0:      # 999 is the infeasible sentinel
                mt.append(v)
        except Exception:
            pass
    if not mt:
        print(f"  no usable mpc_time_mean_us values in {path}")
        return 1

    mt.sort()
    n = len(mt)
    pct = float(args.percentile)
    idx = min(n - 1, max(0, int(round(pct / 100.0 * n)) - 1))
    thr = mt[idx]

    print(f"  dataset      : {os.path.relpath(path, WORKDIR)}")
    print(f"  feasible rows: {len(feas)}   with usable mpc_time: {n}")
    print(f"  mpc_time_mean_us  min={mt[0]:.2f}  median={mt[n//2]:.2f}  "
          f"max={mt[-1]:.2f}")
    print()
    print(f"  The original gate (560 us) sat at the 93.0th percentile of the")
    print(f"  pure-Python feasible distribution, rejecting the slowest 7%.")
    print(f"  Matching that selectivity at the {pct:.1f}th percentile here:")
    print()
    print(f"      SV_TMPC_MAX = {thr:.2f} us")
    print()
    print(f"  Use it with:")
    print(f"      python srmbench.py run --numba --workers 3 "
          f"--sv-tmpc {thr:.2f}")
    print()
    # --- merit-domination diagnostic -------------------------------------
    def stats(name):
        v = []
        for r in feas:
            try:
                x = float(r.get(name, ""))
                if x == x and x < 990.0:
                    v.append(x)
            except Exception:
                pass
        if not v:
            return None
        v.sort()
        n_ = len(v)
        med = v[n_ // 2]
        iqr = max(v[int(0.75 * n_)] - v[int(0.25 * n_)], 1e-6)
        zmax = (v[-1] - med) / iqr
        zmin = (v[0] - med) / iqr
        return med, iqr, zmin, zmax

    OC = ["speed_rmse", "torque_pp_pct", "sw_mean", "copper_mean",
          "imax_peak", "mpc_time_mean_us"]
    print()
    print("  " + "=" * 66)
    print("  MERIT CONTRIBUTION  (z = (value - median)/IQR, clipped to [-5, 15])")
    print("  " + "=" * 66)
    worst_other = 0.0
    z_mpc = None
    for o in OC:
        st = stats(o)
        if st is None:
            continue
        med, iqr, zmin, zmax = st
        zc = min(zmax, 15.0)
        print(f"    {o:18s} median={med:10.3f} IQR={iqr:9.3f}  "
              f"z range [{max(zmin,-5):+6.2f}, {zc:+6.2f}]")
        if o == "mpc_time_mean_us":
            z_mpc = zc
        else:
            worst_other = max(worst_other, zc)

    # How much of mpc_time's spread is actually explained by the design
    # vector? If almost none, a wide z-range is a noise amplifier, not a
    # controller property.
    r2 = None
    dims = ["wT", "wF", "wI", "wS", "wC", "theta_on", "theta_off"]
    try:
        ys, Xs = [], {d: [] for d in dims}
        for r in feas:
            try:
                y = float(r.get("mpc_time_mean_us", ""))
                xs = {d: float(r.get(d, "")) for d in dims}
            except Exception:
                continue
            if y != y or y >= 990.0:
                continue
            ys.append(y)
            for d in dims:
                Xs[d].append(xs[d])

        def pearson(a, b):
            n_ = len(a)
            ma, mb = sum(a) / n_, sum(b) / n_
            sa = sum((v - ma) ** 2 for v in a) ** 0.5
            sb = sum((v - mb) ** 2 for v in b) ** 0.5
            if sa < 1e-12 or sb < 1e-12:
                return 0.0
            return sum((a[i] - ma) * (b[i] - mb) for i in range(n_)) / (sa * sb)

        best_d, best_r = None, 0.0
        for d in dims:
            rr = abs(pearson(ys, Xs[d]))
            if rr > best_r:
                best_r, best_d = rr, d
        r2 = best_r ** 2
        print()
        print(f"    strongest design-variable correlation: |rho| = {best_r:.3f} "
              f"({best_d}), R2 = {r2:.3f}")
        print(f"    => {100*(1-r2):.0f}% of its spread is NOT explained by the "
              f"controller")
    except Exception:
        pass

    if z_mpc is not None:
        print()
        if z_mpc >= 5.0 and (r2 is None or r2 < 0.15):
            print(f"    VERDICT: DROP IT. mpc_time can swing the merit by "
                  f"{z_mpc:+.1f},")
            print(f"    but the design vector explains almost none of that "
                  f"spread. The BO")
            print("    would be chasing host-scheduler noise, and the same noise "
                  "would leak")
            print("    into the strict-valid rate, which is a headline statistic.")
            print()
            print("    Recommended:")
            print("      python srmbench.py run --numba --workers 3 --drop-mpc-time")
        else:
            print(f"    VERDICT: KEEP. mpc_time swings the merit by at most "
                  f"{z_mpc:+.1f},")
            print(f"    against {worst_other:+.1f} for the worst real objective. "
                  f"Not a noise amplifier.")
    return 0


# ═══════════════════════════════════════════════════════════════════════
#  CHECK / PREFLIGHT / STATUS
# ═══════════════════════════════════════════════════════════════════════
def cmd_check(args):
    print("=" * 68)
    print("  ENVIRONMENT")
    print("=" * 68)
    print(f"  python      : {sys.version.split()[0]}  ({sys.executable})")
    print(f"  platform    : {platform.platform()}")
    try:
        cores = os.cpu_count()
    except Exception:
        cores = "?"
    print(f"  logical CPUs: {cores}")
    try:
        import psutil
        print(f"  RAM total   : {psutil.virtual_memory().total/2**30:.1f} GB")
    except Exception:
        print("  RAM total   : (install psutil to report)")
    try:
        free = shutil.disk_usage(WORKDIR).free / 2**30
        print(f"  free disk   : {free:.1f} GB")
    except Exception:
        pass

    print("\n  packages")
    ok = True
    for mod, minv in [("numpy", None), ("scipy", None), ("pandas", None),
                      ("sklearn", None), ("matplotlib", None), ("numba", None)]:
        try:
            m = __import__(mod)
            print(f"    {mod:12s} {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"    {mod:12s} MISSING")
            if mod != "numba":
                ok = False

    print("\n" + "=" * 68)
    print("  FILES")
    print("=" * 68)
    try:
        P = paths()
    except FileNotFoundError as e:
        print(f"  {e}")
        return 1
    for k in ("notebook", "simulator", "v4_pipeline", "mat_file", "dataset",
              "fair_ckpt", "moga_ckpt"):
        v = P.get(k)
        if v:
            print(f"    {k:12s} {os.path.relpath(v, WORKDIR)} "
                  f"({os.path.getsize(v)/1024:.0f} KB)")
        else:
            print(f"    {k:12s} (absent - optional)")

    acc = find_file("numba_srm_accelerator.py", required=False)
    print(f"    accelerator  {'present' if acc else 'ABSENT - check whether the simulator imports it'}")

    print("\n" + "=" * 68)
    print("  BUDGET")
    print("=" * 68)
    est = dataset_median_wall(P["dataset"])
    cells = load_cells(P["notebook"])
    ns = build_namespace(P, cells, need_simulator=False,
                         force_single_thread=False, build_proxies=False)
    nseeds, budget = len(ns["ALL_SEEDS"]), int(ns["TOTAL_BUDGET"])
    for kind, strats in (("main", MAIN_STRATEGIES), ("abl", ABL_STRATEGIES)):
        units = [(s, sd) for s in strats for sd in ns["ALL_SEEDS"]]
        pend = [u for u in units if not unit_done(P, kind, *u)]
        h = len(pend) * budget * est / 3600
        print(f"    {kind:5s}: {len(pend)}/{len(units)} units pending, "
              f"{len(pend)*budget} evals ~ {h:.0f} h serial "
              f"({h/8:.0f} h at 8 workers)")
    print(f"    median eval from dataset: {est:.0f} s")
    print("\n  " + ("READY" if ok else "MISSING PACKAGES - see above"))
    return 0 if ok else 1


def cmd_preflight(args):
    P = paths()
    cells = load_cells(P["notebook"])
    import numpy as np
    x_test = np.array([18.0, 8.0, 154.0, 0.016, 98.0, 36.0, 52.0])

    def one_run(with_numba):
        os.environ["SRMBENCH_NUMBA"] = "1" if with_numba else "0"
        ns = build_namespace(P, cells, need_simulator=True,
                             force_single_thread=False, build_proxies=False,
                             verbose=False)
        t0 = time.time()
        am, _, af, feas, _, av = ns["v4_mod"].simulate_7d_multiop_steady(
            module=ns["moga_module"], module_info=ns["module_info"],
            x7=x_test, scenarios=ns["scenarios"])
        return am, feas, av, time.time() - t0

    want_numba = getattr(args, "numba", False)

    log("running one 7-D multi-OP evaluation (pure Python) ...")
    am_py, feas_py, av_py, t_py = one_run(False)
    print(f"  speed_rmse      = {am_py['speed_rmse']:.6f}")
    print(f"  torque_pp_pct   = {am_py.get('torque_pp_pct', float('nan')):.4f}")
    print(f"  mpc_time_mean   = {am_py['mpc_time_mean_us']:.1f} us")
    print(f"  feasible        = {feas_py}   all_ops_valid = {av_py}")
    print(f"  wall time       = {t_py:.1f} s")

    if not want_numba:
        os.environ["SRMBENCH_NUMBA"] = "0"
        n = 4800
        print(f"\n  -> Phase B alone: {n} evals ~ {n*t_py/3600:.0f} h serial")
        return 0

    log("running the SAME point with the JIT accelerator ...")
    try:
        am_nb, feas_nb, av_nb, t_nb = one_run(True)
    except ImportError as e:
        os.environ["SRMBENCH_NUMBA"] = "0"
        print(f"\n  numba path unavailable: {e}")
        print("  Install Python 3.11 and `pip install numba`, and keep "
              "numba_srm_accelerator.py beside the simulator.")
        return 1
    finally:
        os.environ["SRMBENCH_NUMBA"] = "0"

    print(f"  wall time       = {t_nb:.2f} s")
    print()
    print("  " + "=" * 62)
    print("  EQUIVALENCE CHECK  (this is a gate, not a formality)")
    print("  " + "=" * 62)

    # mpc_time is EXPECTED to differ by orders of magnitude -- that is the
    # whole point of JIT. It is reported but not gated.
    gated = ["speed_rmse", "torque_pp_pct", "sw_mean", "copper_mean",
             "imax_peak"]
    worst = 0.0
    for k in gated:
        a, b = float(am_py.get(k, 0.0)), float(am_nb.get(k, 0.0))
        rel = abs(a - b) / max(abs(a), 1e-12)
        worst = max(worst, rel)
        mark = "ok" if rel < 1e-3 else "MISMATCH"
        print(f"    {k:16s} py={a:12.6f}  numba={b:12.6f}  rel={rel:.2e}  {mark}")

    a, b = am_py["mpc_time_mean_us"], am_nb["mpc_time_mean_us"]
    print(f"    {'mpc_time_mean_us':16s} py={a:12.1f}  numba={b:12.1f}  "
          f"ratio={a/max(b,1e-9):.0f}x   (expected to differ)")
    print(f"    feasible        py={feas_py} numba={feas_nb}   "
          f"all_ops_valid py={av_py} numba={av_nb}")

    print()
    print(f"  speedup: {t_py/max(t_nb,1e-9):.0f}x   ({t_py:.1f} s -> {t_nb:.2f} s)")

    if worst >= 1e-3 or feas_py != feas_nb or av_py != av_nb:
        print()
        print("  GATE FAILED. The accelerator is not reproducing the "
              "simulator. Do NOT run the campaign with --numba.")
        return 1

    n = 4800
    print()
    print(f"  GATE PASSED (worst relative difference {worst:.1e})")
    print(f"  -> Phase B alone: {n} evals ~ {n*t_nb/3600:.1f} h serial")
    print()
    print("  Reminder: mpc_time_mean_us is a merit objective and gates "
          "strict-validity at SV_TMPC_MAX.")
    print("  Numba runs are NOT comparable with pure-Python runs. "
          "Regenerate the prior dataset and rerun every seed.")
    return 0


def cmd_status(args):
    P = paths()
    cells = load_cells(P["notebook"])
    ns = build_namespace(P, cells, need_simulator=False,
                         force_single_thread=False, build_proxies=False)
    seeds = list(ns["ALL_SEEDS"])
    budget = int(ns["TOTAL_BUDGET"])
    for kind, strats in (("main", MAIN_STRATEGIES), ("abl", ABL_STRATEGIES)):
        print(f"\n  === {kind} ===")
        tot = don = 0
        for s in strats:
            marks, part = [], 0
            for sd in seeds:
                d, ev = unit_progress(P, kind, s, sd)
                tot += 1
                if d:
                    don += 1
                    marks.append("#")
                elif ev:
                    part += 1
                    marks.append(str(min(9, ev * 10 // budget)))
                else:
                    marks.append(".")
            nd = sum(1 for m in marks if m == "#")
            print(f"    {s:22s} {nd:2d}/{len(seeds)}  {''.join(marks)}"
                  + (f"  ({part} partial)" if part else ""))
        print(f"    total: {don}/{tot}")
    return 0


# ═══════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Local parallel driver for the "
                                             "7-D proxy-BO SRM benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check").set_defaults(func=cmd_check)
    pp = sub.add_parser("preflight")
    pp.add_argument("--numba", action="store_true",
                    help="run the same point with and without the JIT "
                         "accelerator and report the metric differences")
    pp.set_defaults(func=cmd_preflight)
    sub.add_parser("status").set_defaults(func=cmd_status)
    pm = sub.add_parser("merge")
    pm.add_argument("--kind", default="main", choices=["main", "abl", "smoke"])
    pm.set_defaults(func=cmd_merge)

    nw_default = max(1, (os.cpu_count() or 2) - 1)
    for name, fn in (("run", cmd_run), ("ablation", cmd_ablation)):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=nw_default)
        p.add_argument("--loop", action="store_true",
                       help="keep relaunching until every unit is complete")
        p.add_argument("--smoke", action="store_true",
                       help="tiny protocol end-to-end dry run (not publishable)")
        p.add_argument("--numba", action="store_true",
                       help="JIT accelerator (~50x). Requires a numba-only "
                            "prior dataset and a full rerun -- see preflight")
        p.add_argument("--sv-tmpc", type=float, default=None,
                       help="override SV_TMPC_MAX (us) -- see calibrate")
        p.add_argument("--drop-mpc-time", action="store_true",
                       help="remove mpc_time from the merit objectives and "
                            "disable its strict-valid gate -- see calibrate")
        p.set_defaults(func=fn)

    p = sub.add_parser("analyze")
    p.add_argument("--skip-d", action="store_true",
                   help="skip Phase D (it runs extra simulations)")
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--kind", default="main", choices=["main", "abl", "smoke"])
    p.add_argument("--numba", action="store_true",
                   help="JIT accelerator -- must match the mode the runs were "
                        "produced in, or Phase D and the unseen-OP table "
                        "re-simulate in pure Python")
    p.add_argument("--drop-mpc-time", action="store_true",
                   help="remove mpc_time from the merit and disable its "
                        "strict-valid gate -- must match the run mode")
    p.add_argument("--sv-tmpc", type=float, default=None,
                   help="override SV_TMPC_MAX (us) -- see calibrate")
    p.set_defaults(func=cmd_analyze)

    pd_ = sub.add_parser("dataset")
    pd_.add_argument("--numba", action="store_true")
    pd_.set_defaults(func=cmd_dataset)

    pc = sub.add_parser("calibrate")
    pc.add_argument("--dataset", default=None)
    pc.add_argument("--percentile", type=float, default=93.0)
    pc.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("worker")
    p.add_argument("--kind", required=True, choices=["main", "abl", "smoke"])
    p.add_argument("--strategy", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(func=cmd_worker)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
