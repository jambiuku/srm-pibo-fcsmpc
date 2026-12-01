#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
══════════════════════════════════════════════════════════════════════
  TRACK B: Physics-Informed Proxy Pipeline — 7D MULTI-OP STEADY V5
  track_b_proxy_pipeline_7d_steady_v5.py

  PURPOSE
  -------
  Generate a NEW 7D robust steady-state dataset using a stricter and more
  defensible window definition:

    1) detect when speed reaches the setpoint
    2) require it to stay there for a hold time
    3) wait an extra settling delay
    4) measure metrics in a 0.02 s post-settling window

  This separates:
    - tracking/settling success
    - true steady-state ripple quality

  IMPORTANT
  ---------
  This script does NOT overwrite older datasets.
  It creates a NEW V4 dataset under:

    C:\Users\User\OneDrive - Universidad de Extremadura\UEX\
    REINFORCEMENT LEARNING\NN FCS MPC\
    physics informed SURROGANT MODEL BAYESIAN OPTIMIZATION\V4

  RESUME SUPPORT
  --------------
  Yes. This version supports resume/checkpoint:
    - checkpoint written every 1 evaluated vector
    - partial CSV also saved during the run
    - if interrupted, rerun the script and it resumes from checkpoint

══════════════════════════════════════════════════════════════════════
"""

import os
import sys
import csv
import json
import time
import signal
import inspect
import traceback
import importlib.util
from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np


# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════
# Set these to None to search for the files automatically, starting from the
# folder this script lives in. Set an explicit path only if the file is
# somewhere the search will not reach.
SIM_FILENAME = "SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics_v5.py"
MOGA_DIR = None          # folder containing SIM_FILENAME
MAT_PATH = None          # full path to matlab_500W.mat
OUT_DIR = None           # defaults to <script folder>/V5_7D


def _here():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return os.getcwd()


def _find_file(filename, explicit=None):
    """Locate a file without depending on a hardcoded absolute path."""
    tried = []
    if explicit:
        tried.append(explicit)
        if os.path.isfile(explicit):
            return os.path.abspath(explicit)

    here = _here()
    for p in (os.path.join(here, filename), os.path.join(os.getcwd(), filename)):
        tried.append(p)
        if os.path.isfile(p):
            return os.path.abspath(p)

    d = here
    for _ in range(6):
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
        p = os.path.join(d, filename)
        tried.append(p)
        if os.path.isfile(p):
            return os.path.abspath(p)

    walk_roots = [here, os.path.dirname(here)]
    d = here
    for _ in range(8):
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
        if os.path.basename(d).upper() in ("UEX", "ONEDRIVE"):
            walk_roots.append(d)
            break

    for root_dir in walk_roots:
        for root, dirs, files in os.walk(root_dir):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            if filename in files:
                return os.path.abspath(os.path.join(root, filename))
        tried.append(os.path.join(root_dir, "**", filename))

    raise FileNotFoundError(
        "Could not find %s. Looked in:\n  %s" % (filename, "\n  ".join(tried)))

DATASET_NAME = "trace_dataset_7D_steady_v5.csv"
CONFIG_NAME = "trace_dataset_7D_steady_v5_config.json"
SUMMARY_NAME = "steady_dataset_v5_summary.json"
CHECKPOINT_NAME = "checkpoint_7D_steady_v5.json"
CORR_NAME = "proxy_correlation_7D_steady_v5.csv"

METRIC_NAMES = [
    "speed_rmse",
    "torque_pp_pct",
    "sw_mean",
    "copper_mean",
    "imax_peak",
    "mpc_time_mean_us",
]

# 7D bounds.
#
# The v4 search was nominally 8-D, but JT and JDT were the same expression at
# the same scale, so the cost depended only on the SUM (wT + wDT). Attempting
# to make the eighth dimension genuine (JDT redefined as a torque-derivative
# penalty) was ablated and rejected: it never reduced ripple and duplicated
# the effect of wS. See jdt_ablation.csv.
#
# wT here IS the old (wT + wDT). To span exactly the same identifiable region
# the v4 box covered, its upper bound is 30.0 + 20.0 = 50.0, NOT 30.0.
# Shrinking it to 30.0 would make the 7-D search cover less ground than the
# 8-D one and invalidate any efficiency comparison against the v4 results.
BOUNDS_LO_7D = np.array([0.2, 0.05, 5.0, 0.0005, 1.0, 30.0, 40.0], dtype=float)
BOUNDS_HI_7D = np.array([50.0, 10.0, 300.0, 0.20, 200.0, 52.0, 57.0], dtype=float)
DIM_NAMES_7D = ["wT", "wF", "wI", "wS", "wC", "theta_on", "theta_off"]

# Written as a constant column in the CSV so that downstream scripts expecting
# the v4 schema (01_statistics.py, 02_identifiability.py) keep working.
WDT_FIXED = 0.0

# Passed to the v5 simulator. With wDT = 0 the JDT term contributes nothing
# whichever mode is selected; both are pinned so the run is fully specified.
JDT_MODE_FIXED = "deriv"
DT_SCALE_FIXED = 0.0183
MIN_CONDUCTION_ARC = 5.0
EPS_SPEED_RMSE = 15.0

# V4 steady detection / evaluation
STEADY_ABS_BAND_RAD_S = 2.0
STEADY_REL_BAND = 0.02
STEADY_HOLD_S = 0.010
POST_SETTLE_DELAY_S = 0.030
STEADY_WINDOW_S = 0.020

# V4 simulation horizon
TSIM_V4 = 0.30

# Batch / runtime
RANDOM_SEED = 42
CHECKPOINT_EVERY = 1
VERBOSE = True

# Global stop flag for graceful interruption
STOP_REQUESTED = False


# ═══════════════════════════════════════════════════════════════
#  SIGNAL HANDLER
# ═══════════════════════════════════════════════════════════════
def _handle_stop_signal(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\n[signal] Stop requested. Will save checkpoint after current vector.")


signal.signal(signal.SIGINT, _handle_stop_signal)
try:
    signal.signal(signal.SIGTERM, _handle_stop_signal)
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════
#  SCENARIOS — V4 ROBUST STEADY VERSION
# ═══════════════════════════════════════════════════════════════
def build_scenarios_steady_v4() -> List[Dict[str, Any]]:
    """
    V4 benchmark scenarios:
      OP1: 400 rpm, 2 Nm
      OP2: 800 rpm, 2 Nm
      OP3 macro: 700 rpm family with 1, 2, 3 Nm
    """
    return [
        dict(
            name="OP1_400rpm_Tl2",
            kind="single",
            rpm=400.0,
            tl=2.0,
        ),
        dict(
            name="OP2_800rpm_Tl2",
            kind="single",
            rpm=800.0,
            tl=2.0,
        ),
        dict(
            name="OP3_700rpm_steadyFamily",
            kind="family",
            rpm=700.0,
            tl_family=[1.0, 2.0, 3.0],
        ),
    ]


# ═══════════════════════════════════════════════════════════════
#  FILE HELPERS — ATOMIC SAVE
# ═══════════════════════════════════════════════════════════════
def atomic_write_json(path: str, obj: Dict[str, Any]):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_json(path: str, obj: Dict[str, Any]):
    atomic_write_json(path, obj)


def write_rows_to_csv(rows: List[Dict[str, Any]], csv_path: str):
    if not rows:
        return

    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())

    priority = ["k"] + DIM_NAMES_7D + ["wDT"] + METRIC_NAMES + ["feasible", "all_ops_valid_window", "wall_s"]
    ordered = [k for k in priority if k in all_keys]
    ordered += sorted(k for k in all_keys if k not in ordered)

    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ordered, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, csv_path)


# ═══════════════════════════════════════════════════════════════
#  LOAD SIMULATOR MODULE
# ═══════════════════════════════════════════════════════════════
def load_moga():
    explicit = os.path.join(MOGA_DIR, SIM_FILENAME) if MOGA_DIR else None
    sim_path = _find_file(SIM_FILENAME, explicit)
    print(f"  simulator: {sim_path}")

    spec = importlib.util.spec_from_file_location("moga_sim", sim_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    mat = _find_file("matlab_500W.mat", MAT_PATH)
    module.FILE_PATH_MAT = mat
    print(f"  machine data: {mat}")

    if not hasattr(module, "JDT_MODE"):
        raise RuntimeError(
            "Loaded simulator has no JDT_MODE attribute -- this is the old v4 "
            "module. The 7-D pipeline requires the v5 simulator "
            "(SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics_v5.py).")
    return module


def detect_module_interface(module) -> Dict[str, Any]:
    info: Dict[str, Any] = {}

    sig = inspect.signature(module.run_case_with_weights)
    params = list(sig.parameters.keys())
    info["rcw_params"] = params
    info["has_theta_params"] = ("theta_on_deg" in params and "theta_off_deg" in params)

    angle_attrs = {}
    for name in ["BASE_THETA_ON_DEG", "theta_on_deg", "theta_on", "THETA_ON_DEG", "THETA_ON"]:
        if hasattr(module, name):
            angle_attrs[f"on_{name}"] = getattr(module, name)
    for name in ["BASE_THETA_OFF_DEG", "theta_off_deg", "theta_off", "THETA_OFF_DEG", "THETA_OFF"]:
        if hasattr(module, name):
            angle_attrs[f"off_{name}"] = getattr(module, name)
    info["angle_attrs"] = angle_attrs

    info["has_STEP_TIMES"] = hasattr(module, "STEP_TIMES")
    info["has_RPM_LEVELS"] = hasattr(module, "RPM_LEVELS")
    info["has_Tl"] = hasattr(module, "Tl")
    info["Tl_default"] = getattr(module, "Tl", None)
    info["RPM_default"] = getattr(module, "RPM_LEVELS", None)
    info["Tsim"] = float(getattr(module, "Tsim", 0.15))
    info["Ts"] = float(getattr(module, "Ts", 1e-5))

    return info


# ═══════════════════════════════════════════════════════════════
#  TEMPORARY MODULE PATCHING
# ═══════════════════════════════════════════════════════════════
class PatchModule:
    def __init__(self, module, patches: Dict[str, Any]):
        self.module = module
        self.patches = patches
        self.originals: Dict[str, Any] = {}

    def __enter__(self):
        for attr, val in self.patches.items():
            self.originals[attr] = getattr(self.module, attr) if hasattr(self.module, attr) else "__MISSING__"
            setattr(self.module, attr, val)
        return self.module

    def __exit__(self, exc_type, exc_val, exc_tb):
        for attr, orig in self.originals.items():
            if orig == "__MISSING__":
                try:
                    delattr(self.module, attr)
                except AttributeError:
                    pass
            else:
                setattr(self.module, attr, orig)


def build_patches(rpm: float, tl: float, theta_on: float, theta_off: float) -> Dict[str, Any]:
    return {
        "JDT_MODE": JDT_MODE_FIXED,
        "DT_SCALE": DT_SCALE_FIXED,
        "BASE_THETA_ON_DEG": float(theta_on),
        "theta_on_deg": float(theta_on),
        "BASE_THETA_OFF_DEG": float(theta_off),
        "theta_off_deg": float(theta_off),
        "STEP_TIMES": [0.0],
        "RPM_LEVELS": [float(rpm)],
        "Tl": float(tl),
        "Tsim": float(TSIM_V4),
    }


def run_sim_constant(module, module_info: Dict[str, Any], weights_dict: Dict[str, float],
                     theta_on: float, theta_off: float, rpm: float, tl: float):
    patches = build_patches(rpm=rpm, tl=tl, theta_on=theta_on, theta_off=theta_off)

    with PatchModule(module, patches):
        if module_info["has_theta_params"]:
            out = module.run_case_with_weights(
                weights=weights_dict,
                theta_on_deg=float(theta_on),
                theta_off_deg=float(theta_off),
                plot=False,
            )
        else:
            out = module.run_case_with_weights(weights=weights_dict, plot=False)

    if isinstance(out, tuple):
        out = out[0]
    return out


# ═══════════════════════════════════════════════════════════════
#  VALIDATION / UTILS
# ═══════════════════════════════════════════════════════════════
def validate_angles(theta_on: float, theta_off: float) -> bool:
    theta_on = float(np.clip(theta_on, BOUNDS_LO_7D[5], BOUNDS_HI_7D[5]))
    theta_off = float(np.clip(theta_off, BOUNDS_LO_7D[6], BOUNDS_HI_7D[6]))
    return bool(theta_off > theta_on + MIN_CONDUCTION_ARC)


def ensure_required_trace_keys(res: Dict[str, Any]):
    needed = ["time", "speed", "w_ref", "torque", "curr", "flux", "dsw", "Iref", "mpc_time"]
    missing = [k for k in needed if k not in res]
    if missing:
        raise KeyError(f"Simulation result missing keys: {missing}")


# ═══════════════════════════════════════════════════════════════
#  V4 POST-SETTLING WINDOW DETECTION
# ═══════════════════════════════════════════════════════════════
def detect_postsettle_window(speed, w_ref, t,
                             abs_band=STEADY_ABS_BAND_RAD_S,
                             rel_band=STEADY_REL_BAND,
                             hold_s=STEADY_HOLD_S,
                             post_delay_s=POST_SETTLE_DELAY_S,
                             window_s=STEADY_WINDOW_S) -> Dict[str, Any]:
    """
    V4 logic:
      1) speed enters band
      2) remains there for hold_s
      3) wait post_delay_s
      4) evaluate for window_s

    If not enough valid post-settling time exists, the OP is marked invalid.
    """
    t = np.asarray(t, dtype=float).ravel()
    speed = np.asarray(speed, dtype=float).ravel()
    w_ref = np.asarray(w_ref, dtype=float).ravel()

    if t.size < 5:
        return {
            "t_settle": np.nan,
            "t0": np.nan,
            "t1": np.nan,
            "idx0": -1,
            "idx1": -1,
            "settled_flag": 0,
            "valid_window_flag": 0,
            "reason": "too_short",
        }

    Ts = float(np.median(np.diff(t))) if t.size > 1 else 1e-5
    error = np.abs(speed - w_ref)
    band = np.maximum(abs_band, rel_band * np.abs(w_ref))
    inside = error <= band

    hold_n = max(1, int(round(hold_s / Ts)))
    delay_n = max(0, int(round(post_delay_s / Ts)))
    window_n = max(10, int(round(window_s / Ts)))

    count = 0
    settle_idx = None
    for i in range(t.size):
        if bool(inside[i]):
            count += 1
            if count >= hold_n:
                settle_idx = i - hold_n + 1
                break
        else:
            count = 0

    if settle_idx is None:
        return {
            "t_settle": np.nan,
            "t0": np.nan,
            "t1": np.nan,
            "idx0": -1,
            "idx1": -1,
            "settled_flag": 0,
            "valid_window_flag": 0,
            "reason": "no_settle_detected",
        }

    idx0 = settle_idx + hold_n - 1 + delay_n
    idx1 = idx0 + window_n

    if idx0 >= t.size or idx1 >= t.size:
        return {
            "t_settle": float(t[settle_idx]),
            "t0": np.nan,
            "t1": np.nan,
            "idx0": -1,
            "idx1": -1,
            "settled_flag": 1,
            "valid_window_flag": 0,
            "reason": "insufficient_postsettle_time",
        }

    return {
        "t_settle": float(t[settle_idx]),
        "t0": float(t[idx0]),
        "t1": float(t[idx1]),
        "idx0": int(idx0),
        "idx1": int(idx1),
        "settled_flag": 1,
        "valid_window_flag": 1,
        "reason": "postsettle_window_ok",
    }


# ═══════════════════════════════════════════════════════════════
#  METRICS INSIDE THE V4 WINDOW
# ═══════════════════════════════════════════════════════════════
def invalid_metrics() -> Dict[str, float]:
    return {k: 999.0 for k in METRIC_NAMES}


def compute_metrics_in_window(res: Dict[str, Any], win: Dict[str, Any]) -> Dict[str, float]:
    if int(win.get("valid_window_flag", 0)) != 1:
        return invalid_metrics()

    t = np.asarray(res["time"], dtype=float)
    i0 = int(win["idx0"])
    i1 = int(win["idx1"])

    i0 = max(0, min(i0, len(t) - 1))
    i1 = max(i0 + 1, min(i1, len(t) - 1))
    sl = slice(i0, i1 + 1)

    speed_w = np.asarray(res["speed"], dtype=float)[sl]
    w_ref_w = np.asarray(res["w_ref"], dtype=float)[sl]
    torque_w = np.asarray(res["torque"], dtype=float)[sl]
    curr_w = np.asarray(res["curr"], dtype=float)[sl]
    dsw_w = np.asarray(res["dsw"], dtype=float)[sl]
    mpc_w = np.asarray(res["mpc_time"], dtype=float)[sl]

    if speed_w.size < 5:
        return invalid_metrics()

    speed_rmse = float(np.sqrt(np.mean((speed_w - w_ref_w) ** 2)))

    T_mean_abs = float(np.mean(np.abs(torque_w)))
    T_pp = float(np.max(torque_w) - np.min(torque_w))
    torque_pp_pct = 100.0 * T_pp / max(T_mean_abs, 1e-9)

    sw_mean = float(np.mean(dsw_w))
    i_max_per_step = np.max(np.abs(curr_w), axis=1)
    copper_mean = float(np.mean(i_max_per_step ** 2))
    imax_peak = float(np.max(np.abs(curr_w)))
    mpc_time_mean_us = float(1e6 * np.mean(mpc_w))

    return {
        "speed_rmse": speed_rmse,
        "torque_pp_pct": torque_pp_pct,
        "sw_mean": sw_mean,
        "copper_mean": copper_mean,
        "imax_peak": imax_peak,
        "mpc_time_mean_us": mpc_time_mean_us,
    }


# ═══════════════════════════════════════════════════════════════
#  TRACE FEATURES INSIDE THE V4 WINDOW
# ═══════════════════════════════════════════════════════════════
def extract_trace_features(res: Dict[str, Any], Ts: float, win: Dict[str, Any]) -> Dict[str, float]:
    if int(win.get("valid_window_flag", 0)) != 1:
        return {}

    t = np.asarray(res["time"], dtype=float)
    i0 = int(win["idx0"])
    i1 = int(win["idx1"])
    i0 = max(0, min(i0, len(t) - 1))
    i1 = max(i0 + 1, min(i1, len(t) - 1))
    sl = slice(i0, i1 + 1)

    torque = np.asarray(res["torque"], dtype=float)[sl]
    curr = np.asarray(res["curr"], dtype=float)[sl]
    flux = np.asarray(res["flux"], dtype=float)[sl]
    speed = np.asarray(res["speed"], dtype=float)[sl]
    w_ref = np.asarray(res["w_ref"], dtype=float)[sl]
    dsw = np.asarray(res["dsw"], dtype=float)[sl]
    Iref = np.asarray(res["Iref"], dtype=float)[sl]
    mpc_time = np.asarray(res["mpc_time"], dtype=float)[sl]

    if torque.size < 10:
        return {}

    f: Dict[str, float] = {}

    # Torque features
    f["trace_torque_mean"] = float(np.mean(torque))
    f["trace_torque_std"] = float(np.std(torque))
    f["trace_torque_pp"] = float(np.max(torque) - np.min(torque))
    f["trace_torque_rms"] = float(np.sqrt(np.mean(torque ** 2)))
    dT = np.diff(torque) / max(Ts, 1e-12)
    f["trace_dT_std"] = float(np.std(dT)) if dT.size else 0.0
    f["trace_dT_max"] = float(np.max(np.abs(dT))) if dT.size else 0.0

    # Current features
    i_total = np.sum(curr, axis=1)
    iref_use = Iref
    if np.ndim(iref_use) > 1:
        iref_use = np.sum(np.asarray(iref_use, dtype=float), axis=1)
    f["trace_i_tracking_rmse"] = float(np.sqrt(np.mean((i_total - iref_use) ** 2)))
    f["trace_i_peak"] = float(np.max(np.abs(curr)))
    f["trace_i_rms"] = float(np.sqrt(np.mean(i_total ** 2)))
    n_ph = min(curr.shape[1], 4) if curr.ndim == 2 else 0
    for ph in range(n_ph):
        i_ph = curr[:, ph]
        f[f"trace_i_ph{ph}_rms"] = float(np.sqrt(np.mean(i_ph ** 2)))
        f[f"trace_i_ph{ph}_peak"] = float(np.max(np.abs(i_ph)))

    # Flux / Le Huy features
    n_flux_ph = min(flux.shape[1], 4) if flux.ndim == 2 else 0
    dflux_stds = []
    dflux_maxs = []
    for ph in range(n_flux_ph):
        f_ph = flux[:, ph]
        df = np.diff(f_ph) / max(Ts, 1e-12)
        f[f"trace_flux_ph{ph}_mean"] = float(np.mean(f_ph))
        f[f"trace_flux_ph{ph}_std"] = float(np.std(f_ph))
        f[f"lehuy_dflux_ph{ph}_std"] = float(np.std(df)) if df.size else 0.0
        f[f"lehuy_dflux_ph{ph}_max"] = float(np.max(np.abs(df))) if df.size else 0.0
        dflux_stds.append(f[f"lehuy_dflux_ph{ph}_std"])
        dflux_maxs.append(f[f"lehuy_dflux_ph{ph}_max"])

    f["lehuy_fluxdi_mean_std"] = float(np.mean(dflux_stds)) if dflux_stds else 0.0
    f["lehuy_fluxdi_mean_max"] = float(np.mean(dflux_maxs)) if dflux_maxs else 0.0
    f["lehuy_fluxdi_max_max"] = float(np.max(dflux_maxs)) if dflux_maxs else 0.0

    # Switching / speed / MPC time / copper proxy
    f["trace_dsw_mean"] = float(np.mean(dsw))
    f["trace_dsw_std"] = float(np.std(dsw))
    f["trace_speed_rmse"] = float(np.sqrt(np.mean((speed - w_ref) ** 2)))
    f["trace_speed_std"] = float(np.std(speed - w_ref))
    f["trace_mpc_time_mean"] = float(np.mean(mpc_time))
    f["trace_mpc_time_std"] = float(np.std(mpc_time))
    f["trace_copper_proxy"] = float(np.mean(np.sum(curr ** 2, axis=1))) if curr.ndim == 2 else 0.0

    return f


# ═══════════════════════════════════════════════════════════════
#  PER-SCENARIO EVALUATION
# ═══════════════════════════════════════════════════════════════
def evaluate_single_steady_op(module, module_info: Dict[str, Any], weights_dict: Dict[str, float],
                              theta_on: float, theta_off: float, rpm: float, tl: float) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Any]]:
    res = run_sim_constant(module, module_info, weights_dict, theta_on, theta_off, rpm, tl)
    ensure_required_trace_keys(res)

    win = detect_postsettle_window(
        speed=np.asarray(res["speed"], dtype=float),
        w_ref=np.asarray(res["w_ref"], dtype=float),
        t=np.asarray(res["time"], dtype=float),
    )

    metrics = compute_metrics_in_window(res, win)
    features = extract_trace_features(res, module_info["Ts"], win)

    meta = {
        "settle_t": float(win["t_settle"]) if np.isfinite(win.get("t_settle", np.nan)) else np.nan,
        "steady_t0": float(win["t0"]) if np.isfinite(win.get("t0", np.nan)) else np.nan,
        "steady_t1": float(win["t1"]) if np.isfinite(win.get("t1", np.nan)) else np.nan,
        "steady_idx0": int(win["idx0"]),
        "steady_idx1": int(win["idx1"]),
        "steady_n": int(win["idx1"] - win["idx0"] + 1) if int(win.get("valid_window_flag", 0)) == 1 else 0,
        "steady_settled_flag": int(win["settled_flag"]),
        "valid_window_flag": int(win["valid_window_flag"]),
        "steady_reason": str(win["reason"]),
    }
    return metrics, features, meta


def aggregate_metric_dicts(metric_dicts: List[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["speed_rmse"] = float(max(m["speed_rmse"] for m in metric_dicts))
    for k in METRIC_NAMES:
        if k == "speed_rmse":
            continue
        out[k] = float(np.mean([m[k] for m in metric_dicts]))
    return out


def aggregate_feature_dicts(feature_dicts: List[Dict[str, float]]) -> Dict[str, float]:
    keys = set()
    for fd in feature_dicts:
        keys.update(fd.keys())
    out: Dict[str, float] = {}
    for k in sorted(keys):
        vals = [fd.get(k, np.nan) for fd in feature_dicts]
        vals = [float(v) for v in vals if np.isfinite(v)]
        out[k] = float(np.mean(vals)) if vals else np.nan
    return out


def aggregate_meta_dicts(meta_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    settled_flags = [int(md.get("steady_settled_flag", 0)) for md in meta_dicts]
    valid_flags = [int(md.get("valid_window_flag", 0)) for md in meta_dicts]
    ns = [int(md.get("steady_n", 0)) for md in meta_dicts]
    t0s = [float(md.get("steady_t0", np.nan)) for md in meta_dicts if np.isfinite(md.get("steady_t0", np.nan))]
    t1s = [float(md.get("steady_t1", np.nan)) for md in meta_dicts if np.isfinite(md.get("steady_t1", np.nan))]
    settles = [float(md.get("settle_t", np.nan)) for md in meta_dicts if np.isfinite(md.get("settle_t", np.nan))]
    reasons = [str(md.get("steady_reason", "")) for md in meta_dicts]
    return {
        "settle_t": float(np.mean(settles)) if settles else np.nan,
        "steady_t0": float(np.mean(t0s)) if t0s else np.nan,
        "steady_t1": float(np.mean(t1s)) if t1s else np.nan,
        "steady_idx0": -1,
        "steady_idx1": -1,
        "steady_n": int(np.mean(ns)) if ns else 0,
        "steady_settled_flag": int(all(settled_flags)) if settled_flags else 0,
        "valid_window_flag": int(all(valid_flags)) if valid_flags else 0,
        "steady_reason": "|".join(reasons),
    }


def simulate_7d_multiop_steady(module, module_info: Dict[str, Any], x7: np.ndarray,
                               scenarios: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, float], int, Dict[str, Dict[str, Any]], int]:
    """
    Returns:
      agg_metrics,
      per_op_metrics,
      agg_features,
      feasible,
      per_op_meta,
      all_ops_valid_window
    """
    wT, wF, wI, wS, wC = map(float, x7[:5])
    theta_on, theta_off = map(float, x7[5:7])

    weights_dict = {
        "wT": wT,
        "wF": wF,
        "wI": wI,
        "wS": wS,
        "wC": wC,
        "wDT": WDT_FIXED,
    }

    per_op_metrics: Dict[str, Dict[str, float]] = {}
    per_op_features: Dict[str, Dict[str, float]] = {}
    per_op_meta: Dict[str, Dict[str, Any]] = {}

    for sc in scenarios:
        name = sc["name"]

        if sc["kind"] == "single":
            met, feat, meta = evaluate_single_steady_op(
                module=module,
                module_info=module_info,
                weights_dict=weights_dict,
                theta_on=theta_on,
                theta_off=theta_off,
                rpm=float(sc["rpm"]),
                tl=float(sc["tl"]),
            )
            per_op_metrics[name] = met
            per_op_features[name] = feat
            per_op_meta[name] = meta

        elif sc["kind"] == "family":
            fam_metrics = []
            fam_features = []
            fam_meta = []
            tl_family = list(sc["tl_family"])
            for tl in tl_family:
                sub_name = f"{name}__Tl{int(round(tl))}"
                met, feat, meta = evaluate_single_steady_op(
                    module=module,
                    module_info=module_info,
                    weights_dict=weights_dict,
                    theta_on=theta_on,
                    theta_off=theta_off,
                    rpm=float(sc["rpm"]),
                    tl=float(tl),
                )
                per_op_metrics[sub_name] = met
                per_op_features[sub_name] = feat
                per_op_meta[sub_name] = meta
                fam_metrics.append(met)
                fam_features.append(feat)
                fam_meta.append(meta)

            per_op_metrics[name] = aggregate_metric_dicts(fam_metrics)
            per_op_features[name] = aggregate_feature_dicts(fam_features)
            per_op_meta[name] = aggregate_meta_dicts(fam_meta)

        else:
            raise ValueError(f"Unknown scenario kind: {sc['kind']}")

    benchmark_op_names = [sc["name"] for sc in scenarios]
    agg_metrics = aggregate_metric_dicts([per_op_metrics[n] for n in benchmark_op_names])
    agg_features = aggregate_feature_dicts([per_op_features[n] for n in benchmark_op_names])

    all_ops_valid_window = int(all(int(per_op_meta[n].get("valid_window_flag", 0)) == 1 for n in benchmark_op_names))
    feasible = int((agg_metrics["speed_rmse"] <= EPS_SPEED_RMSE) and (all_ops_valid_window == 1))

    return agg_metrics, per_op_metrics, agg_features, feasible, per_op_meta, all_ops_valid_window


# ═══════════════════════════════════════════════════════════════
#  8D BATCH GENERATION
# ═══════════════════════════════════════════════════════════════
def generate_7d_batch(seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # v4 centre was wT=13, wDT=5 -> effective torque weight 18
    center = np.array([18.0, 8.0, 154.0, 0.016, 98.0, 36.0, 52.0], dtype=float)

    points = []

    # A) One-at-a-time sweeps
    for d in range(7):
        lo, hi = BOUNDS_LO_7D[d], BOUNDS_HI_7D[d]
        if d < 5 and lo > 0:
            levels = np.exp(np.linspace(np.log(max(lo, 1e-6)), np.log(hi), 8))
        else:
            levels = np.linspace(lo, hi, 8)
        for val in levels:
            x = center.copy()
            x[d] = val
            points.append(x)

    # B) Latin Hypercube
    n_lhs = 60
    u = rng.random((n_lhs, 7))
    a = (np.arange(n_lhs)[:, None] + u) / n_lhs
    for j in range(7):
        rng.shuffle(a[:, j])
    for i in range(n_lhs):
        x = np.zeros(7, dtype=float)
        for d in range(7):
            lo, hi = BOUNDS_LO_7D[d], BOUNDS_HI_7D[d]
            if d < 5 and lo > 0:
                x[d] = np.exp(np.log(max(lo, 1e-6)) + a[i, d] * (np.log(hi) - np.log(max(lo, 1e-6))))
            else:
                x[d] = lo + a[i, d] * (hi - lo)
        points.append(x)

    # C) Boundary probes
    ranges = BOUNDS_HI_7D - BOUNDS_LO_7D
    for d in range(7):
        for frac in [0.05, -0.05, 0.15, -0.15]:
            x = center.copy()
            x[d] = np.clip(center[d] + frac * ranges[d], BOUNDS_LO_7D[d], BOUNDS_HI_7D[d])
            points.append(x)

    # D) Known 5D seeds × angle pairs
    seeds_5d = [
        [3.6, 1.0, 80.0, 0.02, 10.0],
        [12.25, 8.28, 154.0, 0.016, 98.0],
        [5.0, 5.0, 50.0, 0.10, 100.0],
        [20.0, 3.0, 200.0, 0.001, 50.0],
        [8.0, 8.0, 100.0, 0.02, 150.0],
        [15.0, 2.0, 250.0, 0.05, 30.0],
        [1.0, 0.5, 20.0, 0.005, 5.0],
        [25.0, 9.0, 280.0, 0.15, 180.0],
        [10.0, 6.0, 150.0, 0.03, 70.0],
        [0.5, 2.0, 211.0, 0.09, 57.0],
    ]
    # The v4 batch paired each 5-D seed with wDT = 0 and wDT = 5. Under the
    # 7-D formulation those become wT and wT + 5, since only the sum mattered.
    for s5 in seeds_5d:
        points.append(np.array(s5 + [40.0, 55.0], dtype=float))
        s5b = list(s5)
        s5b[0] = s5b[0] + 5.0
        points.append(np.array(s5b + [36.0, 52.0], dtype=float))

    # E) Angle grid near good region
    for t_on in [30.0, 34.0, 36.0, 38.0, 40.0, 44.0, 48.0, 52.0]:
        for t_off in [40.0, 44.0, 48.0, 50.0, 52.0, 55.0, 57.0]:
            if t_off > t_on + MIN_CONDUCTION_ARC:
                x = center.copy()
                x[5], x[6] = t_on, t_off
                points.append(x)

    # F) wT sweep across the widened bound (was the wDT sweep in v4).
    # The old blocks F and G varied a direction that could not affect the
    # controller; the budget is redirected onto the identifiable sum.
    for wt in np.linspace(BOUNDS_LO_7D[0], BOUNDS_HI_7D[0], 9):
        x = center.copy()
        x[0] = wt
        points.append(x)

    # G) wT x wS: the trade-off the derivative term duplicated. Sampling it
    # directly supports the ablation argument in the response letter.
    for wt in [5.0, 18.0, 35.0, 50.0]:
        for ws in [0.0005, 0.005, 0.05, 0.20]:
            x = center.copy()
            x[0], x[3] = wt, ws
            points.append(x)

    valid = []
    for x in points:
        x = np.clip(np.asarray(x, dtype=float), BOUNDS_LO_7D, BOUNDS_HI_7D)
        if validate_angles(float(x[5]), float(x[6])):
            valid.append(x.copy())

    X = np.array(valid, dtype=float)
    rngs = BOUNDS_HI_7D - BOUNDS_LO_7D
    rngs[rngs < 1e-12] = 1.0

    keep = [0]
    for i in range(1, len(X)):
        is_dup = False
        for j in keep:
            if np.max(np.abs(X[i] - X[j]) / rngs) < 0.02:
                is_dup = True
                break
        if not is_dup:
            keep.append(i)

    return X[keep]


# ═══════════════════════════════════════════════════════════════
#  MAIN BATCH RUNNER WITH RESUME
# ═══════════════════════════════════════════════════════════════
def save_checkpoint(ckpt_path: str, next_idx: int, rows: List[Dict[str, Any]]):
    atomic_write_json(ckpt_path, {"next_idx": int(next_idx), "rows": rows})


def run_7d_multiop_batch_steady(module, module_info: Dict[str, Any], batch: np.ndarray,
                                outdir: str, checkpoint_every: int = CHECKPOINT_EVERY,
                                verbose: bool = VERBOSE) -> str:
    global STOP_REQUESTED

    os.makedirs(outdir, exist_ok=True)

    scenarios = build_scenarios_steady_v4()
    benchmark_op_names = [sc["name"] for sc in scenarios]
    family_sub_names = [
        "OP3_700rpm_steadyFamily__Tl1",
        "OP3_700rpm_steadyFamily__Tl2",
        "OP3_700rpm_steadyFamily__Tl3",
    ]
    all_op_names_for_export = benchmark_op_names + family_sub_names

    ckpt_path = os.path.join(outdir, CHECKPOINT_NAME)
    csv_path = os.path.join(outdir, DATASET_NAME)

    all_rows: List[Dict[str, Any]] = []
    start_idx = 0

    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            all_rows = ckpt.get("rows", [])
            start_idx = int(ckpt.get("next_idx", 0))
            if verbose:
                print(f"  ▶ Resuming from checkpoint: {start_idx}/{len(batch)} done")
        except Exception as e:
            print(f"  [warn] Failed to load checkpoint. Restarting from 0. Error: {e}")
            all_rows = []
            start_idx = 0

    t_start = time.perf_counter()
    n_total = len(batch)
    n_errors = 0

    try:
        for idx in range(start_idx, n_total):
            x7 = np.asarray(batch[idx], dtype=float)

            elapsed = time.perf_counter() - t_start
            done = idx - start_idx
            eta_m = (elapsed / max(done, 1) * (n_total - idx) / 60.0) if done > 0 else 0.0

            if verbose and (idx % 5 == 0 or idx == start_idx):
                print(
                    f"  [{idx+1}/{n_total}] "
                    f"wT={x7[0]:.2f} wS={x7[3]:.4f} "
                    f"θon={x7[5]:.1f}° θoff={x7[6]:.1f}° "
                    f"[ETA: {eta_m:.0f} min]"
                )

            t0_wall = time.perf_counter()
            error_message = ""

            try:
                agg_met, per_op_met, agg_feat, feasible, per_op_meta, all_ops_valid_window = simulate_7d_multiop_steady(
                    module=module,
                    module_info=module_info,
                    x7=x7,
                    scenarios=scenarios,
                )
            except Exception as e:
                n_errors += 1
                error_message = f"{type(e).__name__}: {e}"
                if verbose:
                    print(f"    [ERROR] idx={idx}: {error_message}")

                agg_met = {k: 999.0 for k in METRIC_NAMES}
                per_op_met = {op: {k: 999.0 for k in METRIC_NAMES} for op in all_op_names_for_export}
                per_op_meta = {
                    op: {
                        "settle_t": np.nan,
                        "steady_t0": np.nan,
                        "steady_t1": np.nan,
                        "steady_idx0": -1,
                        "steady_idx1": -1,
                        "steady_n": 0,
                        "steady_settled_flag": 0,
                        "valid_window_flag": 0,
                        "steady_reason": f"error:{error_message}",
                    } for op in all_op_names_for_export
                }
                agg_feat = {}
                feasible = 0
                all_ops_valid_window = 0

            wall_s = time.perf_counter() - t0_wall

            row: Dict[str, Any] = {"k": idx}
            for d, name in enumerate(DIM_NAMES_7D):
                row[name] = float(x7[d])
            row["wDT"] = WDT_FIXED          # v4 schema compatibility
            row["formulation"] = "7D_v5"

            for k in METRIC_NAMES:
                row[k] = agg_met.get(k, 999.0)

            for op in all_op_names_for_export:
                op_met = per_op_met.get(op, {})
                op_meta = per_op_meta.get(op, {})
                for k in METRIC_NAMES:
                    row[f"{op}__{k}"] = op_met.get(k, 999.0)
                row[f"{op}__settle_t"] = op_meta.get("settle_t", np.nan)
                row[f"{op}__steady_t0"] = op_meta.get("steady_t0", np.nan)
                row[f"{op}__steady_t1"] = op_meta.get("steady_t1", np.nan)
                row[f"{op}__steady_n"] = op_meta.get("steady_n", 0)
                row[f"{op}__steady_settled_flag"] = op_meta.get("steady_settled_flag", 0)
                row[f"{op}__valid_window_flag"] = op_meta.get("valid_window_flag", 0)
                row[f"{op}__steady_reason"] = op_meta.get("steady_reason", "")

            row["feasible"] = int(feasible)
            row["all_ops_valid_window"] = int(all_ops_valid_window)
            row["wall_s"] = float(wall_s)
            row["metric_mode"] = "postsettle_window_only"
            row["op_aggregation"] = "max_speed_mean_others"
            row["op3_definition"] = "700rpm_family_mean_over_1_2_3Nm_postsettle"
            row["error_message"] = error_message

            for fk, fv in sorted(agg_feat.items()):
                row[fk] = fv

            all_rows.append(row)

            if ((idx + 1) % checkpoint_every == 0) or STOP_REQUESTED:
                save_checkpoint(ckpt_path, idx + 1, all_rows)
                write_rows_to_csv(all_rows, csv_path)

                if verbose:
                    n_feas = sum(1 for r in all_rows if int(r.get("feasible", 0)) == 1)
                    print(f"    [ckpt {idx+1}/{n_total}] feas={n_feas}/{len(all_rows)} err={n_errors}")

            if STOP_REQUESTED:
                print("  [stop] Checkpoint saved. Safe to close. Re-run script later to resume.")
                return csv_path

    except KeyboardInterrupt:
        print("\n[keyboard] Interrupted. Saving checkpoint...")
        save_checkpoint(ckpt_path, min(len(all_rows), n_total), all_rows)
        write_rows_to_csv(all_rows, csv_path)
        print("  Checkpoint saved.")
        return csv_path

    write_rows_to_csv(all_rows, csv_path)

    if os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass

    n_feas = sum(1 for r in all_rows if int(r.get("feasible", 0)) == 1)
    t_total = time.perf_counter() - t_start

    summary = {
        "dataset_name": DATASET_NAME,
        "rows": len(all_rows),
        "feasible_rows": int(n_feas),
        "errors": int(n_errors),
        "wall_s": float(t_total),
        "wall_min": float(t_total / 60.0),
        "metric_mode": "postsettle_window_only",
        "steady_params": {
            "abs_band_rad_s": STEADY_ABS_BAND_RAD_S,
            "rel_band": STEADY_REL_BAND,
            "hold_s": STEADY_HOLD_S,
            "post_settle_delay_s": POST_SETTLE_DELAY_S,
            "window_s": STEADY_WINDOW_S,
            "Tsim_v4": TSIM_V4,
        },
        "benchmark_ops": [
            "OP1: 400 rpm, 2 Nm steady",
            "OP2: 800 rpm, 2 Nm steady",
            "OP3 macro: 700 rpm steady family aggregated from 1/2/3 Nm",
        ],
        "aggregation": {
            "across_ops_speed_rmse": "max",
            "across_ops_other_metrics": "mean",
            "within_op3_speed_rmse": "max",
            "within_op3_other_metrics": "mean",
        },
        "notes": [
            "V4 uses post-settling evaluation only.",
            "No old fallback-last-fraction metric logic is used.",
            "If an OP settles too late for +0.03 s delay + 0.02 s window, valid_window_flag=0.",
        ],
    }
    save_json(os.path.join(outdir, SUMMARY_NAME), summary)

    if verbose:
        print("\n" + "=" * 72)
        print(f"  ✓ {DATASET_NAME} saved")
        print(f"    Rows:     {len(all_rows)}")
        print(f"    Feasible: {n_feas}/{len(all_rows)} ({100.0 * n_feas / max(1, len(all_rows)):.0f}%)")
        print(f"    Errors:   {n_errors}")
        print(f"    Time:     {t_total:.0f}s ({t_total / 60.0:.1f} min)")
        print(f"    Path:     {csv_path}")

    return csv_path


# ═══════════════════════════════════════════════════════════════
#  QUICK PROXY ANALYSIS
# ═══════════════════════════════════════════════════════════════
def quick_proxy_analysis(csv_path: str, verbose: bool = True):
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []

    trace_cols = [k for k in rows[0] if k.startswith("trace_") or k.startswith("lehuy_")]
    input_cols = ["wT", "wS", "theta_on", "theta_off"]

    def spearman(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        v = np.isfinite(a) & np.isfinite(b)
        if np.sum(v) < 5:
            return np.nan
        a = a[v]
        b = b[v]
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
            return np.nan
        return float(np.corrcoef(ra, rb)[0, 1])

    results = []
    for m in METRIC_NAMES:
        mv = [float(r.get(m, "nan")) for r in rows]
        for feat in trace_cols + input_cols:
            fv = [float(r.get(feat, "nan")) for r in rows]
            rho = spearman(mv, fv)
            results.append({
                "metric": m,
                "feature": feat,
                "rho": rho,
                "abs_rho": abs(rho) if np.isfinite(rho) else 0.0,
            })

    results.sort(key=lambda x: -x["abs_rho"])

    out_csv = os.path.join(os.path.dirname(csv_path), CORR_NAME)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "feature", "rho", "abs_rho"])
        writer.writeheader()
        writer.writerows(results)

    if verbose:
        print("\n" + "=" * 76)
        print("  PROXY CORRELATIONS — 7D MULTI-OP STEADY DATASET V5")
        print("=" * 76)
        for m in METRIC_NAMES:
            mr = [r for r in results if r["metric"] == m]
            mr.sort(key=lambda x: -x["abs_rho"])
            print(f"\n  {m}:")
            for r in mr[:5]:
                rho = r["rho"]
                stars = "★★★" if abs(rho) > 0.8 else "★★" if abs(rho) > 0.6 else "★" if abs(rho) > 0.4 else ""
                tag = " ←INPUT" if r["feature"] in input_cols else ""
                print(f"    {r['feature']:<35s} ρ={rho:+.4f} {stars}{tag}")

    return results


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    global OUT_DIR
    if OUT_DIR is None:
        OUT_DIR = os.path.join(_here(), "V5_7D")
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 76)
    print("  TRACK B: 7D MULTI-OP STEADY DATASET GENERATOR — V5")
    print("  7D = [wT, wF, wI, wS, wC, theta_on, theta_off]")
    print("  wT is the v4 (wT + wDT); the 8th dimension was unidentifiable")
    print("  Metrics are computed ONLY after confirmed settling + extra delay")
    print("=" * 76)

    config = {
        "MOGA_DIR": MOGA_DIR,
        "MAT_PATH": MAT_PATH,
        "OUT_DIR": OUT_DIR,
        "DATASET_NAME": DATASET_NAME,
        "DIM_NAMES_7D": DIM_NAMES_7D,
        "BOUNDS_LO_7D": BOUNDS_LO_7D.tolist(),
        "BOUNDS_HI_7D": BOUNDS_HI_7D.tolist(),
        "WDT_FIXED": WDT_FIXED,
        "JDT_MODE": JDT_MODE_FIXED,
        "DT_SCALE": DT_SCALE_FIXED,
        "MIN_CONDUCTION_ARC": MIN_CONDUCTION_ARC,
        "EPS_SPEED_RMSE": EPS_SPEED_RMSE,
        "TSIM_V4": TSIM_V4,
        "POST_SETTLING_WINDOW": {
            "abs_band_rad_s": STEADY_ABS_BAND_RAD_S,
            "rel_band": STEADY_REL_BAND,
            "hold_s": STEADY_HOLD_S,
            "post_settle_delay_s": POST_SETTLE_DELAY_S,
            "window_s": STEADY_WINDOW_S,
        },
        "SCENARIOS": build_scenarios_steady_v4(),
        "METRIC_MODE": "postsettle_window_only",
        "NOTES": [
            "V5 steady-state 7D variant.",
            "wT absorbs the v4 (wT + wDT); its upper bound is widened to 50.0",
            "so the 7D box spans the identifiable projection of the 8D box.",
            "wDT is written as a constant 0.0 column for schema compatibility.",
            "It uses post-settling windows only.",
            "If there is not enough post-settling time, the OP is marked invalid.",
            "Checkpoint/resume is enabled.",
        ],
    }
    save_json(os.path.join(OUT_DIR, CONFIG_NAME), config)

    print("\nStep 0: Loading simulator...")
    module = load_moga()
    minfo = detect_module_interface(module)

    print(f"  Ts={minfo['Ts']}")
    print(f"  default simulator Tsim={minfo['Tsim']}")
    print(f"  V4 forced Tsim={TSIM_V4}")
    print(f"  run_case_with_weights params: {minfo['rcw_params']}")
    print(f"  Has theta in signature: {minfo['has_theta_params']}")
    print(f"  Angle attrs found: {minfo['angle_attrs']}")
    print(f"  Tl default: {minfo['Tl_default']}")
    print(f"  RPM default: {minfo['RPM_default']}")

    print("\nStep 0b: Sanity test...")
    test_w = {
        "wT": 18.0,
        "wF": 8.0,
        "wI": 154.0,
        "wS": 0.016,
        "wC": 98.0,
        "wDT": WDT_FIXED,
    }
    try:
        res_test = run_sim_constant(module, minfo, test_w, 36.0, 52.0, rpm=400.0, tl=2.0)
        ensure_required_trace_keys(res_test)
        t_test = np.asarray(res_test["time"], dtype=float)
        s_test = np.asarray(res_test["speed"], dtype=float)
        win_test = detect_postsettle_window(
            speed=np.asarray(res_test["speed"], dtype=float),
            w_ref=np.asarray(res_test["w_ref"], dtype=float),
            t=t_test,
        )
        print(f"  ✓ Sanity test passed: {len(t_test)} steps, final ω={s_test[-1]:.2f} rad/s")
        print(
            f"    settle_t={win_test.get('t_settle', np.nan):.5f}, "
            f"window=[{win_test.get('t0', np.nan):.5f}, {win_test.get('t1', np.nan):.5f}], "
            f"settled={win_test['settled_flag']}, valid={win_test['valid_window_flag']}, "
            f"reason={win_test['reason']}"
        )
    except Exception as e:
        print(f"  ✗ Sanity test FAILED: {type(e).__name__}: {e}")
        print(traceback.format_exc())
        sys.exit(1)

    print("\nStep 1: Generating 7D batch...")
    batch = generate_7d_batch(seed=RANDOM_SEED)
    print(f"  {len(batch)} unique 7D vectors")
    print(f"  wT:    [{batch[:, 0].min():.2f}, {batch[:, 0].max():.2f}]")
    print(f"  θ_on:  [{batch[:, 5].min():.1f}°, {batch[:, 5].max():.1f}°]")
    print(f"  θ_off: [{batch[:, 6].min():.1f}°, {batch[:, 6].max():.1f}°]")
    n_invalid = sum(1 for x in batch if not validate_angles(float(x[5]), float(x[6])))
    print(f"  Invalid angle pairs: {n_invalid} (should be 0)")

    sims_per_vector = 5  # 400/2 + 800/2 + 700/(1,2,3)
    est_per_sim_s = 35
    est_total_h = len(batch) * sims_per_vector * est_per_sim_s / 3600.0
    print(f"\n  Estimated runtime: {len(batch)} vectors × {sims_per_vector} sims × ~{est_per_sim_s}s = {est_total_h:.1f} hr")
    print("  Resume/checkpoint is ENABLED.")

    print("\nStep 2: Running V4 steady-state multi-OP simulations...")
    csv_path = run_7d_multiop_batch_steady(
        module=module,
        module_info=minfo,
        batch=batch,
        outdir=OUT_DIR,
        checkpoint_every=CHECKPOINT_EVERY,
        verbose=VERBOSE,
    )

    if csv_path and os.path.exists(csv_path):
        print("\nStep 3: Proxy correlation analysis...")
        quick_proxy_analysis(csv_path, verbose=True)

    print("\n" + "=" * 76)
    print("  COMPLETE")
    print(f"  → {DATASET_NAME} saved under: {OUT_DIR}")
    print("  → Re-run the same script later to resume if a checkpoint exists")
    print("=" * 76)


if __name__ == "__main__":
    main()