#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
srm_revision.py -- experiments requested by the IJEPES reviewers.

Put this file in the srmbench folder, next to srmbench.py, and run:

  python srm_revision.py check                  # ~3 min  reproduces a published value, tests the hooks
  python srm_revision.py fig5                   # R3.3    new Fig. 5 (Proxy vs Direct, OP1) + sim-vs-HIL metrics
  python srm_revision.py loadstep               # R3.5    D1: 700 rpm, load step 2 -> 3 N.m
  python srm_revision.py reference              # R1.1    hand-tuned FCS-MPC (controller default weights/angles)
  python srm_revision.py unseen                 # FIX     Table 12 recomputed on the NOMINAL plant
  python srm_revision.py noise --workers 3      # R2.6    measurement noise on the best designs
  python srm_revision.py gpbo  --workers 3      # R2.2    GP-based BO baseline, 30 seeds   (numba)
  python srm_revision.py hyper --workers 3      # R2.4    EI xi and N_init sensitivity     (numba)
  python srm_revision.py summary                # prints every table, writes revision_summary.txt

Outputs: results_30seeds/revision/ . BO runs: results_30seeds/runs/rev__*.pkl .
Every command is resumable: finished pieces are skipped when re-run.

Same protocol as the published benchmark: seeds, 40-evaluation budget, merit
without mpc_time (--drop-mpc-time) and strict-valid = feasible AND
speed_rmse <= 0.12 rad/s. fig5/loadstep/reference/noise run the plain
(interpreted) simulator, which the paper shows is equivalent to the JIT one;
`check` verifies that on a published number before anything else.
"""

import argparse
import re
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["SRMBENCH_DROP_MPC"] = "1"          # identical merit / SV rule to the paper
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import srmbench as sb                           # noqa: E402

P = sb.paths()
OUT = os.path.join(P["output_dir"], "revision")
os.makedirs(OUT, exist_ok=True)

ICOLS = ["wT", "wF", "wI", "wS", "wC", "theta_on", "theta_off"]
# Hand-tuned reference: the controller's own defaults (weights=None branch of
# srm_current_control_step_3level) and the simulator's default angles 40/55 deg.
HAND_TUNED = np.array([3.6, 1.0, 80.0, 0.02, 10.0, 40.0, 55.0])

# Measurement noise, white Gaussian per 10-us sample, on the signals the
# controller and the speed loop read. sig_i in A (I_max = 10 A), sig_th in
# mechanical degrees, sig_w in rad/s.
# One source at a time, then combined. Current: 1 % of the 10 A range (Hall
# sensor); position: 0.25 deg mech (resolver/encoder jitter); speed: 0.02 rad/s
# on a speed estimate low-pass filtered at 500 Hz, as in a real drive (white
# speed noise at 100 kHz would be amplified by Kp = 20 A/(rad/s)).
NOISE_LEVELS = {
    "none": None,
    "current":  dict(sig_i=0.10, sig_th_deg=0.00, sig_w=0.00),
    "position": dict(sig_i=0.00, sig_th_deg=0.25, sig_w=0.00),
    "speed":    dict(sig_i=0.00, sig_th_deg=0.00, sig_w=0.02, w_fc=500.0),
    "combined": dict(sig_i=0.10, sig_th_deg=0.25, sig_w=0.02, w_fc=500.0),
}
NOISE_SEEDS = [0, 1, 2]

HYPER = {                                        # one-at-a-time around xi=0.01, N_init=15
    "proxy_bo_xi0.001": dict(xi=0.001),
    "proxy_bo_xi0.1":   dict(xi=0.1),
    "proxy_bo_ninit10": dict(n_init=10),
    "proxy_bo_ninit20": dict(n_init=20),
}

LOAD_STEP = dict(rpm=700.0, t_step=0.20, tl0=2.0, tl1=3.0)
HIL_OP1_PROXY = dict(trip_med=32.5, thd=43.0, ipk=2.36, wrmse=0.072)   # processed HIL record OP1A


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ════════════════════════════════════════════════════════════════════
#  HOOKS (interpreted simulator only): measurement noise and load step
# ════════════════════════════════════════════════════════════════════
STATE = {"k": 0, "kp": 0, "noise": None, "rng": None, "step": None,
         "nI": None, "nT": None, "nW": None, "clean": None}


def _filtered_noise(rng, n, sig, fc, ts):
    x = rng.normal(0.0, 1.0, size=n)
    if sig <= 0:
        return np.zeros(n)
    if fc > 0:
        from scipy.signal import lfilter
        a = np.exp(-2 * np.pi * fc * ts)
        x = lfilter([1 - a], [1, -a], x)
    return x * (sig / max(float(np.std(x)), 1e-15))


def install_hooks(mod):
    """Wrap four simulator functions. With STATE['noise'] and STATE['step']
    left at None every wrapper is a pass-through, so results are unchanged."""
    if getattr(mod, "_rev_hooks", False):
        return
    orig_run = mod.run_case_with_weights
    orig_ctrl = mod.srm_current_control_step_3level
    orig_ref = mod.build_speed_reference
    orig_step = mod.SRM500W.step_switchbits

    def run_hooked(*a, **kw):
        STATE["k"] = 0
        STATE["kp"] = 0
        STATE["clean"] = None
        nz = STATE["noise"]
        if nz is not None:
            n = int(round(float(mod.Tsim) / float(mod.Ts))) + 2
            rng = STATE["rng"]
            STATE["nI"] = rng.normal(0.0, nz["sig_i"], size=(n, 4))
            STATE["nT"] = rng.normal(0.0, np.deg2rad(nz["sig_th_deg"]), size=n)
            STATE["nW"] = _filtered_noise(rng, n, nz["sig_w"], nz.get("w_fc", 0.0), float(mod.Ts))
        res = orig_run(*a, **kw)
        if nz is not None and STATE["clean"] is not None:
            res["rpm_ref"], res["w_ref"] = STATE["clean"]   # metrics use the clean reference
        return res

    def ref_hooked(t, step_times, rpm_levels):
        rpm_ref, w_ref = orig_ref(t, step_times, rpm_levels)
        if STATE["noise"] is None:
            return rpm_ref, w_ref
        STATE["clean"] = (np.array(rpm_ref, copy=True), np.array(w_ref, copy=True))
        # speed loop: e = w_ref - (w + n)  ==  (w_ref - n) - w
        return rpm_ref, np.asarray(w_ref) - STATE["nW"][:len(w_ref)]

    def ctrl_hooked(*a, **kw):
        k = STATE["k"]
        STATE["k"] = k + 1
        if STATE["noise"] is None:
            return orig_ctrl(*a, **kw)
        a = list(a)
        motor = a[13]
        a[2] = np.asarray(a[2], dtype=float) + STATE["nI"][k]           # phase currents
        th = (float(a[3]) + STATE["nT"][k]) % motor.sector              # rotor position
        a[3] = th
        a[4] = float(a[4]) + STATE["nW"][k]                             # speed seen by the MPC
        for j in range(4):
            a[6 + j] = (th + motor.phase_off[j]) % motor.sector
        return orig_ctrl(*a, **kw)

    def step_hooked(self, sw8, Tl=0.1, Vdc_demag=None):
        ls = STATE["step"]
        if ls is not None:
            t = STATE["kp"] * self.Ts
            STATE["kp"] += 1
            Tl = ls["tl0"] if t < ls["t_step"] else ls["tl1"]
        return orig_step(self, sw8, Tl=Tl, Vdc_demag=Vdc_demag)

    mod.run_case_with_weights = run_hooked
    mod.srm_current_control_step_3level = ctrl_hooked
    mod.build_speed_reference = ref_hooked
    mod.SRM500W.step_switchbits = step_hooked
    mod._rev_hooks = True


# ════════════════════════════════════════════════════════════════════
#  NAMESPACES
# ════════════════════════════════════════════════════════════════════
_NSI = None     # interpreted simulator
_NSB = None     # numba simulator + proxies (BO runs)


def ns_interp():
    global _NSI
    if _NSI is None:
        os.environ.pop("SRMBENCH_NUMBA", None)
        cells = sb.load_cells(P["notebook"])
        _NSI = sb.build_namespace(P, cells, need_simulator=True, force_single_thread=True,
                                  build_proxies=False, verbose=False)
        install_hooks(_NSI["moga_module"])
    return _NSI


def _gp_source(runners_cell):
    """Build run_bo_gp from the notebook's own run_bo, replacing only the
    Extra-Trees surrogate of the direct_bo branch by a GP. Candidate sets,
    EI, merit, bookkeeping and result format stay byte-identical."""
    i0 = runners_cell.index("def run_bo(")
    i1 = runners_cell.index("\ndef run_moga(") if "\ndef run_moga(" in runners_cell else len(runners_cell)
    src = runners_cell[i0:i1]
    cut = src.find("\n# ====")
    if cut > 0:
        src = src[:cut]
    reps = [
        ("def run_bo(strat, seed, pp, ms, ck):", "def run_bo_gp(strat, seed, pp, ms, ck):"),
        ('elif strat=="direct_bo":', 'elif strat=="gp_bo":'),
        ("mu,sig=tree_pred(md,Xc);", "mu,sig=_gp_fit_predict(Xa,ya,Xc,seed+eidx);"),
    ]
    for old, new in reps:
        n = src.count(old)
        if n != 1:
            raise RuntimeError(f"GP patch: expected 1 match of {old!r}, found {n}. "
                               "Was run_bo edited in the notebook?")
        src = src.replace(old, new)
    # remove the Extra-Trees fit INCLUDING its line indentation (v1 bug)
    src, n = re.subn(r"md=ExtraTreesRegressor\([^\n]*\)\n[ \t]*md\.fit\(Xa,ya\);Xc=lhs\(N_CAND,br\)",
                     "Xc=lhs(N_CAND,br)", src)
    if n != 1:
        raise RuntimeError(f"GP patch: Extra-Trees block matched {n} times (expected 1)")
    helper = '''
import warnings as _gpw
from sklearn.gaussian_process import GaussianProcessRegressor as _GPR
from sklearn.gaussian_process.kernels import Matern as _Matern, ConstantKernel as _CK, WhiteKernel as _WK
from sklearn.exceptions import ConvergenceWarning as _CW

def _gp_fit_predict(Xa, ya, Xc, rs):
    span = (BHI - BLO)
    kern = (_CK(1.0, (1e-3, 1e3))
            * _Matern(length_scale=np.full(NDIM, 0.3), length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + _WK(1e-3, (1e-6, 1e1)))
    gp = _GPR(kernel=kern, normalize_y=True, n_restarts_optimizer=2, random_state=int(rs))
    with _gpw.catch_warnings():
        _gpw.simplefilter("ignore", _CW)
        gp.fit((np.asarray(Xa) - BLO) / span, np.asarray(ya))
        mu, sd = gp.predict((np.asarray(Xc) - BLO) / span, return_std=True)
    return mu, np.maximum(sd, 1e-9)
'''
    return helper + "\n" + src


def ns_numba():
    global _NSB
    if _NSB is None:
        os.environ["SRMBENCH_NUMBA"] = "1"
        cells = sb.load_cells(P["notebook"])
        ns = sb.build_namespace(P, cells, need_simulator=True, force_single_thread=True,
                                build_proxies=True, verbose=False)
        exec(compile(_gp_source(cells["runners"]), "<rev:gp_bo>", "exec"), ns)
        _NSB = ns                      # cache only after the GP code compiled
    return _NSB


# ════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════
NOMINAL = dict(R=3.1, J=0.0032, B=0.001, Vdc=120.0)


def assert_nominal(ns):
    """Table 12 in v26 was computed with the worst-case plant left active.
    Refuse to run anything unless the plant is exactly nominal."""
    for mod in (ns["moga_module"], ns.get("sim_mod")):
        if mod is None:
            continue
        for k, v in NOMINAL.items():
            if abs(float(getattr(mod, k)) - v) > 1e-12:
                raise RuntimeError(f"plant not nominal: {k}={getattr(mod, k)} (expected {v})")


def best_designs(with_reference=True):
    import pandas as pd
    df = pd.read_csv(os.path.join(P["output_dir"], "benchmark_v4_7d_results.csv"))
    out = {}
    for s in ("proxy_bo", "direct_bo", "moga", "random"):
        sub = df[(df["strategy"] == s) & (df["sv_found_trace"] == 1)].dropna(subset=["sv_torque_pp_pct"])
        r = sub.nsmallest(1, "sv_torque_pp_pct").iloc[0]
        out[s] = dict(seed=int(r["seed"]), x=np.array([float(r[f"sv_{c}"]) for c in ICOLS]),
                      published_trip=float(r["sv_torque_pp_pct"]))
    if with_reference:
        out["hand_tuned"] = dict(seed=-1, x=HAND_TUNED.copy())
    return out


def wdict(x):
    d = {c: float(x[j]) for j, c in enumerate(ICOLS[:5])}
    d["wDT"] = 0.0
    return d


def sim_trace(ns, x, rpm, tl):
    return ns["v4_mod"].run_sim_constant(ns["moga_module"], ns["module_info"], wdict(x),
                                         float(x[5]), float(x[6]), float(rpm), float(tl))


def single_op(ns, x, rpm, tl):
    met, _f, meta = ns["v4_mod"].evaluate_single_steady_op(
        module=ns["moga_module"], module_info=ns["module_info"], weights_dict=wdict(x),
        theta_on=float(x[5]), theta_off=float(x[6]), rpm=float(rpm), tl=float(tl))
    met = dict(met)
    met["strict_valid"] = bool(ns["is_strict_valid"](met, int(meta.get("valid_window_flag", 0)) == 1))
    return met


def hil_style(res, rpm, span=0.150, nr=6):
    """Exactly the processing applied to the HIL records."""
    t = np.asarray(res["time"], float)
    ts = t[1] - t[0]
    a = len(t) - int(round(span / ts))
    T = np.asarray(res["torque"], float)[a:]
    w = np.asarray(res["speed"], float)[a:]
    wr = np.asarray(res["w_ref"], float)[a:]
    I = np.asarray(res["curr"], float)[a:]
    L = int(round(0.020 / ts))
    wins = [(T[i:i + L].max() - T[i:i + L].min()) / abs(T[i:i + L].mean()) * 100
            for i in range(0, len(T) - L + 1, L)]
    fe = nr * rpm / 60.0
    m = int(round(int(np.floor(len(T) * ts * fe)) / fe / ts))
    X = np.abs(np.fft.rfft(I[-m:, 0])) / m
    f = np.fft.rfftfreq(m, ts)
    Ih = [X[np.argmin(np.abs(f - h * fe))] for h in range(1, 41)]
    return dict(trip_med=float(np.median(wins)), trip_q1=float(np.percentile(wins, 25)),
                trip_q3=float(np.percentile(wins, 75)),
                thd=float(100 * np.sqrt(np.sum(np.square(Ih[1:]))) / Ih[0]),
                ipk=float(I.max()), wrmse=float(np.sqrt(np.mean((w - wr) ** 2))))


def save_trace(name, res):
    np.savez_compressed(os.path.join(OUT, name + ".npz"),
                        **{k: np.asarray(v) for k, v in res.items() if k in
                           ("time", "w_ref", "speed", "torque", "curr", "flux", "Iref", "dsw")})


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "stix",
                         "axes.linewidth": 0.6})
    return plt


# ════════════════════════════════════════════════════════════════════
#  COMMANDS
# ════════════════════════════════════════════════════════════════════
def cmd_check(args):
    ns = ns_interp()
    assert_nominal(ns)
    D = best_designs(with_reference=False)
    x = D["proxy_bo"]["x"]
    log("1/3 reproduce Table 8: Proxy BO best design, multi-OP protocol (~1-3 min)")
    r = ns["eval_v4"](x)
    pub = D["proxy_bo"]["published_trip"]
    log(f"    T_rip = {r['torque_pp_pct']:.4f} %   published = {pub:.4f} %")
    if abs(r["torque_pp_pct"] - pub) > 1e-3:
        log("    !! MISMATCH -- stop and send me this output")
        return 1
    log("2/3 noise hook changes the result (OP1, combined noise)")
    STATE["noise"] = NOISE_LEVELS["combined"]
    STATE["rng"] = np.random.default_rng(0)
    try:
        mn = single_op(ns, x, 400.0, 2.0)
    finally:
        STATE["noise"] = None
    m0 = single_op(ns, x, 400.0, 2.0)
    log(f"    T_rip no noise = {m0['torque_pp_pct']:.3f} %   with noise = {mn['torque_pp_pct']:.3f} %")
    if mn["torque_pp_pct"] == m0["torque_pp_pct"]:
        log("    !! noise hook not active")
        return 1
    log("3/3 load-step hook (700 rpm, 2 -> 3 N.m at 0.20 s)")
    STATE["step"] = LOAD_STEP
    try:
        res = sim_trace(ns, x, LOAD_STEP["rpm"], LOAD_STEP["tl0"])
    finally:
        STATE["step"] = None
    t = np.asarray(res["time"])
    T = np.asarray(res["torque"])
    pre = T[(t > 0.18) & (t < 0.20)].mean()
    post = T[t > 0.28].mean()
    log(f"    mean torque before = {pre:.3f}  after = {post:.3f} N.m  (expected +~1.0)")
    if post - pre < 0.8:
        log("    !! load-step hook not active")
        return 1
    log("CHECK PASSED")
    return 0


def cmd_fig5(args):
    import pandas as pd
    ns = ns_interp()
    D = best_designs(with_reference=False)
    rows, tr = [], {}
    for s in ("proxy_bo", "direct_bo"):
        log(f"OP1 simulation: {s} (seed {D[s]['seed']})")
        res = sim_trace(ns, D[s]["x"], 400.0, 2.0)
        tr[s] = res
        save_trace(f"fig5_trace_{s}", res)
        met = single_op(ns, D[s]["x"], 400.0, 2.0)
        h = hil_style(res, 400.0)
        rows.append({"strategy": s, "seed": D[s]["seed"],
                     **{f"protocol_{k}": met[k] for k in ("speed_rmse", "torque_pp_pct",
                                                           "imax_peak", "sw_mean")},
                     **{f"hilstyle_{k}": v for k, v in h.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "fig5_op1_metrics.csv"), index=False)
    plt = _plt()
    fig, ax = plt.subplots(3, 2, figsize=(7.1, 4.2), sharex=True)
    names = {"proxy_bo": "Proxy BO", "direct_bo": "Direct BO"}
    for j, s in enumerate(("proxy_bo", "direct_bo")):
        r = tr[s]
        t = np.asarray(r["time"])
        m = (t >= 0.20) & (t < 0.23)
        tt = (t[m] - 0.20) * 1e3
        for p, c in enumerate(("tab:blue", "tab:green", "tab:orange", "tab:purple")):
            ax[0, j].plot(tt, np.asarray(r["curr"])[m, p], c, lw=0.8, label=f"$i_{'ABCD'[p]}$")
        ax[1, j].plot(tt, np.asarray(r["torque"])[m], color="darkgreen", lw=0.6, label=r"$T_e$")
        ax[1, j].axhline(2.0, ls="--", c="k", lw=0.7, label=r"$T_L$")
        ax[2, j].plot(tt, np.asarray(r["speed"])[m], color="tab:blue", lw=0.8, label=r"$\omega$")
        ax[2, j].plot(tt, np.asarray(r["w_ref"])[m], "k--", lw=0.7, label=r"$\omega^\star$")
        wref = 400 * np.pi / 30
        ax[2, j].set_ylim(wref - 0.4, wref + 0.4)
        ax[0, j].set_title(names[s], fontsize=8)
        ax[2, j].set_xlabel("Time (ms)")
        for i in range(3):
            ax[i, j].grid(alpha=0.25, lw=0.4)
            ax[i, j].legend(fontsize=6, ncol=4, loc="upper right", frameon=False)
    ax[0, 0].set_ylabel("Current (A)")
    ax[1, 0].set_ylabel(r"Torque (N$\cdot$m)")
    ax[2, 0].set_ylabel("Speed (rad/s)")
    for i in range(3):
        lo = min(ax[i, 0].get_ylim()[0], ax[i, 1].get_ylim()[0])
        hi = max(ax[i, 0].get_ylim()[1], ax[i, 1].get_ylim()[1])
        ax[i, 0].set_ylim(lo, hi)
        ax[i, 1].set_ylim(lo, hi)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_waveforms_v2.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig6_waveforms_v2.png"), dpi=200, bbox_inches="tight")
    log("written: fig6_waveforms_v2.pdf, fig5_op1_metrics.csv")
    print(df.to_string(index=False))
    return 0


def loadstep_metrics(res, st):
    t = np.asarray(res["time"], float)
    ts = t[1] - t[0]
    w = np.asarray(res["speed"], float)
    wr = np.asarray(res["w_ref"], float)
    T = np.asarray(res["torque"], float)
    i0 = int(np.searchsorted(t, st["t_step"]))
    n20 = int(round(0.020 / ts))
    pre = slice(i0 - n20, i0)
    fin = slice(len(t) - n20, len(t))
    err = wr - w
    w_fin = w[fin].mean()
    bad = np.where(np.abs(w[i0:] - w_fin) > 0.1)[0]
    t_settle = (bad[-1] + 1) * ts if len(bad) else 0.0
    k = max(1, int(round(60.0 / (st["rpm"] * 24.0) / ts)))            # one stroke period
    Tma = np.convolve(T, np.ones(k) / k, mode="same")
    T0, T1 = Tma[pre].mean(), Tma[fin].mean()
    d = T1 - T0
    post = Tma[i0:len(t) - k]

    def tcross(frac):
        idx = np.where(post >= T0 + frac * d)[0]
        return idx[0] * ts if len(idx) else np.nan

    def trip(seg):
        return 100 * (seg.max() - seg.min()) / abs(seg.mean())

    band = max(2.0, 0.02 * abs(wr[i0]))
    return dict(settled_before_step=bool(np.all(np.abs(err[pre]) <= band)),
                speed_dip_rad_s=float(err[i0:].max()),
                speed_err_before=float(err[pre].mean()), speed_err_after=float(err[fin].mean()),
                t_settle_ms=float(1e3 * t_settle),
                torque_rise_10_90_ms=float(1e3 * (tcross(0.9) - tcross(0.1))),
                torque_overshoot_pct=float(100 * (post.max() - T1) / d),
                torque_peak_raw=float(T[i0:].max()),
                trip_before=float(trip(T[pre])), trip_after=float(trip(T[fin])),
                imax_after=float(np.asarray(res["curr"])[i0:].max()))


def cmd_loadstep(args):
    import pandas as pd
    ns = ns_interp()
    D = best_designs()
    rows, tr = [], {}
    for s, d in D.items():
        log(f"D1 load step: {s}")
        STATE["step"] = LOAD_STEP
        try:
            res = sim_trace(ns, d["x"], LOAD_STEP["rpm"], LOAD_STEP["tl0"])
        finally:
            STATE["step"] = None
        tr[s] = res
        save_trace(f"loadstep_trace_{s}", res)
        rows.append({"design": s, "seed": d["seed"], **loadstep_metrics(res, LOAD_STEP)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "loadstep_results.csv"), index=False)
    plt = _plt()
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    for s, c, lab in (("proxy_bo", "tab:green", "Proxy BO"), ("direct_bo", "tab:blue", "Direct BO")):
        r = tr[s]
        t = np.asarray(r["time"])
        m = (t >= LOAD_STEP["t_step"] - 0.02)
        tt = (t[m] - LOAD_STEP["t_step"]) * 1e3
        ax[0].plot(tt, (np.asarray(r["speed"]) - np.asarray(r["w_ref"]))[m], c, lw=0.8, label=lab)
        ax[1].plot(tt, np.asarray(r["torque"])[m], c, lw=0.5, alpha=0.85, label=lab)
    tl = np.where(tt < 0, LOAD_STEP["tl0"], LOAD_STEP["tl1"])
    ax[1].plot(tt, tl, "k--", lw=0.8, label=r"$T_L$")
    ax[0].set_ylabel(r"$\omega-\omega^\star$ (rad/s)")
    ax[1].set_ylabel(r"Torque (N$\cdot$m)")
    ax[1].set_xlabel("Time from load step (ms)")
    for a in ax:
        a.grid(alpha=0.25, lw=0.4)
        a.legend(fontsize=6, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_loadstep.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_loadstep.png"), dpi=200, bbox_inches="tight")
    log("written: loadstep_results.csv, fig_loadstep.pdf")
    print(df.to_string(index=False))
    return 0


def cmd_reference(args):
    import pandas as pd
    ns = ns_interp()
    x = HAND_TUNED
    rows = []
    log("hand-tuned FCS-MPC: protocol (OP1, OP2, OP3 family)")
    r = ns["eval_v4"](x)
    rows.append({"case": "protocol", **{k: r.get(k) for k in ns["OCOLS"]},
                 "feasible": r["feasible"], "strict_valid": r["strict_valid"]})
    for op in ns["UNSEEN_OPS"]:
        log(f"hand-tuned FCS-MPC: {op['name']}")
        m = single_op(ns, x, op["rpm"], op["tl"])
        rows.append({"case": op["name"], **{k: m.get(k) for k in ns["OCOLS"]},
                     "feasible": None, "strict_valid": m["strict_valid"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "reference_handtuned.csv"), index=False)
    print(df.to_string(index=False))
    return 0


def cmd_unseen(args):
    import pandas as pd
    ns = ns_interp()
    assert_nominal(ns)
    rows = []
    for s, d in best_designs().items():
        for op in ns["UNSEEN_OPS"]:
            m = single_op(ns, d["x"], op["rpm"], op["tl"])
            rows.append({"strategy": s, "op": op["name"], "rpm": op["rpm"], "tl": op["tl"],
                         **{k: m.get(k) for k in ns["OCOLS"]}, "strict_valid": m["strict_valid"]})
            log(f"  {s:<10} {op['name']:<13} T_rip={m['torque_pp_pct']:.2f}%  SV={m['strict_valid']}")
    assert_nominal(ns)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "table_unseen_ops_nominal.csv"), index=False)
    log("written: table_unseen_ops_nominal.csv  (replaces Table 12)")
    return 0


def _noise_task(task):
    name, x, level, nseed = task
    ns = ns_interp()
    STATE["noise"] = NOISE_LEVELS[level]
    STATE["rng"] = np.random.default_rng(1000 * nseed + 17)
    t0 = time.time()
    try:
        r = ns["eval_v4"](np.asarray(x, float))
    finally:
        STATE["noise"] = None
    row = {"design": name, "level": level, "noise_seed": nseed,
           **{k: r.get(k) for k in ns["OCOLS"]},
           "feasible": bool(r["feasible"]), "strict_valid": bool(r["strict_valid"]),
           "elapsed_s": time.time() - t0}
    with open(os.path.join(OUT, "noise", f"{name}__{level}__{nseed}.json"), "w") as f:
        json.dump(row, f)
    return row


def cmd_noise(args):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(os.path.join(OUT, "noise"), exist_ok=True)
    D = best_designs()
    tasks = []
    for name, d in D.items():
        for level in NOISE_LEVELS:
            for nseed in (NOISE_SEEDS if level != "none" else [0]):
                if not os.path.exists(os.path.join(OUT, "noise", f"{name}__{level}__{nseed}.json")):
                    tasks.append((name, d["x"].tolist(), level, nseed))
    log(f"noise tasks pending: {len(tasks)}  (~160 s each, interpreted)")
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(_noise_task, t) for t in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                log(f"  [{i}/{len(tasks)}] {r['design']:<10} {r['level']:<4} seed={r['noise_seed']} "
                    f"Trip={r['torque_pp_pct']:.2f}% wRMSE={r['speed_rmse']:.4f} SV={r['strict_valid']}")
    rows = [json.load(open(os.path.join(OUT, "noise", f)))
            for f in sorted(os.listdir(os.path.join(OUT, "noise"))) if f.endswith(".json")]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "noise_results.csv"), index=False)
    log("written: noise_results.csv")
    return 0


def _bo_task(task):
    strat, seed = task
    ns = ns_numba()
    ck = ns["Ckpt"](sb.unit_path(P, "rev", strat, seed))
    saved = {k: ns[k] for k in ("ei", "N_INIT")}
    t0 = time.time()
    try:
        if strat == "gp_bo":
            ns["run_bo_gp"]("gp_bo", seed, None, ns["ms"], ck)
        else:
            cfg = HYPER[strat]
            if "xi" in cfg:
                orig, xi = saved["ei"], float(cfg["xi"])
                ns["ei"] = (lambda mu, sig, yb, _o=orig, _x=xi, **_k: _o(mu, sig, yb, xi=_x))
            if "n_init" in cfg:
                ns["N_INIT"] = int(cfg["n_init"])
            ns["run_bo"](strat, seed, ns["pp_full"], ns["ms"], ck)
    finally:
        ns.update(saved)
    return strat, seed, (time.time() - t0) / 60


def _run_bo_units(strategies, workers, nseeds=0):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cells = sb.load_cells(P["notebook"])
    tmp = sb.build_namespace(P, cells, need_simulator=False, force_single_thread=False,
                             build_proxies=False, verbose=False)
    seeds = list(tmp["ALL_SEEDS"])
    if nseeds:
        seeds = seeds[:nseeds]
    units = [(s, sd) for s in strategies for sd in seeds if not sb.unit_done(P, "rev", s, sd)]
    log(f"BO units pending: {len(units)} of {len(strategies) * len(seeds)} "
        f"(~3 min each with numba)")
    if not units:
        return 0
    os.environ["SRMBENCH_NUMBA"] = "1"
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_bo_task, u) for u in units]
        failed = 0
        for i, f in enumerate(as_completed(futs), 1):
            try:
                s, sd, mins = f.result()
                log(f"  [{i}/{len(units)}] done {s} seed={sd}  {mins:.1f} min")
            except Exception as e:
                failed += 1
                log(f"  [{i}/{len(units)}] FAILED: {type(e).__name__}: {e}")
        if failed:
            log(f"{failed} unit(s) failed -- re-run the same command to retry them")
    return 0


def cmd_gpbo(args):
    return _run_bo_units(["gp_bo"], args.workers, args.nseeds)


def cmd_hyper(args):
    return _run_bo_units(list(HYPER), args.workers, args.nseeds)


def rev_results_csv():
    import pandas as pd
    rows = []
    for r in sb.collect_runs(P, "rev"):
        sm = r.get("sv_metrics") or {}
        sx = r.get("sv_x") or [np.nan] * 7
        rows.append({"strategy": r["strategy"], "seed": r["seed"], "best_merit": r.get("best_merit"),
                     "n_feasible": r.get("n_feasible"), "n_strict_valid": r.get("n_strict_valid"),
                     "sv_found": int(bool(r.get("sv_found"))),
                     "sv_torque_pp_pct": r.get("sv_torque_pp") if r.get("sv_found") else np.nan,
                     **{f"sv_{k}": sm.get(k, np.nan) for k in ("speed_rmse", "sw_mean",
                                                              "copper_mean", "imax_peak")},
                     **{f"sv_{c}": sx[j] for j, c in enumerate(ICOLS)}})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(os.path.join(OUT, "rev_results.csv"), index=False)
    return df


def cmd_summary(args):
    import pandas as pd
    from scipy.stats import wilcoxon, binomtest
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    main = pd.read_csv(os.path.join(P["output_dir"], "benchmark_v4_7d_results.csv"))
    rev = rev_results_csv()
    allr = pd.concat([main[["strategy", "seed", "sv_found", "sv_torque_pp_pct", "sv_speed_rmse"]],
                      rev[["strategy", "seed", "sv_found", "sv_torque_pp_pct", "sv_speed_rmse"]]
                      if len(rev) else None])

    def paired(s, ref="proxy_bo"):
        a = allr[allr.strategy == ref].set_index("seed")
        b = allr[allr.strategy == s].set_index("seed")
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        both = (a.sv_found == 1) & (b.sv_found == 1)
        d = (b.sv_torque_pp_pct - a.sv_torque_pp_pct)[both]
        pw = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
        bb = int(((a.sv_found == 1) & (b.sv_found == 0)).sum())   # solved only by ref
        cc = int(((a.sv_found == 0) & (b.sv_found == 1)).sum())   # solved only by s
        pm = binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc else 1.0
        return len(common), int(both.sum()), float(d.median()) if len(d) else np.nan, pw, bb, cc, pm

    out("=" * 78)
    out("R2.2 / R2.4  BO ARMS  (strict-valid rate, T_rip of strict-valid designs)")
    out("=" * 78)
    out(f"{'strategy':<20}{'SV':>7}{'med Trip':>10}{'mean':>8} | vs proxy_bo: n  dMed   p_wilc  McNemar(b,c,p)")
    for s in ["proxy_bo", "direct_bo", "moga", "random"] + sorted(rev.strategy.unique() if len(rev) else []):
        g = allr[allr.strategy == s]
        sv = g[g.sv_found == 1].sv_torque_pp_pct
        row = f"{s:<20}{int((g.sv_found == 1).sum()):>3}/{len(g):<3}{sv.median():>10.2f}{sv.mean():>8.2f}"
        if s != "proxy_bo":
            n, nb, dm, pw, bb, cc, pm = paired(s)
            row += f" | {nb:>3} {dm:>+6.2f} {pw:>8.4f}  ({bb},{cc},{pm:.3f})"
        out(row)
    out("  dMed = median of (strategy - proxy_bo) T_rip on seeds where both are strict-valid;")
    out("  b = seeds solved only by proxy_bo, c = only by the strategy; p values unadjusted.")

    f = os.path.join(OUT, "noise_results.csv")
    if os.path.exists(f):
        n = pd.read_csv(f)
        out()
        out("=" * 78)
        out("R2.6  MEASUREMENT NOISE  (multi-OP protocol, mean over noise seeds)")
        out("=" * 78)
        g = n.groupby(["design", "level"]).agg(Trip=("torque_pp_pct", "mean"),
                                               Trip_max=("torque_pp_pct", "max"),
                                               wRMSE_max=("speed_rmse", "max"),
                                               SV=("strict_valid", "sum"), n=("strict_valid", "size"))
        out(g.round(3).to_string())
    for fn, title in (("loadstep_results.csv", "R3.5  LOAD STEP D1 (700 rpm, 2->3 N.m)"),
                      ("reference_handtuned.csv", "R1.1  HAND-TUNED FCS-MPC REFERENCE"),
                      ("fig5_op1_metrics.csv", "R3.3  OP1 SIMULATION (compare with HIL)"),
                      ("table_unseen_ops_nominal.csv", "TABLE 12 (corrected, nominal plant)")):
        f = os.path.join(OUT, fn)
        if os.path.exists(f):
            out()
            out("=" * 78)
            out(title)
            out("=" * 78)
            out(pd.read_csv(f).round(4).to_string(index=False))
    out()
    out(f"HIL OP1 Proxy BO (processed record): {HIL_OP1_PROXY}")
    with open(os.path.join(OUT, "revision_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    log("written: revision_summary.txt (send me this file and the CSVs in results_30seeds/revision)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "fig5", "loadstep", "reference", "unseen", "summary"):
        sub.add_parser(name)
    for name in ("noise", "gpbo", "hyper"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--nseeds", type=int, default=0, help="limit seeds (test only)")
    a = ap.parse_args()
    fn = {"check": cmd_check, "fig5": cmd_fig5, "loadstep": cmd_loadstep,
          "reference": cmd_reference, "unseen": cmd_unseen, "noise": cmd_noise, "gpbo": cmd_gpbo,
          "hyper": cmd_hyper, "summary": cmd_summary}[a.cmd]
    t0 = time.time()
    rc = fn(a)
    log(f"{a.cmd} finished in {(time.time() - t0) / 60:.1f} min")
    return rc


if __name__ == "__main__":
    sys.exit(main())
