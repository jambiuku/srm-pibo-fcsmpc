#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
srm_revision2.py -- experiments for Reviewer 2, second review round.

Put this file in C:\\srmbench, next to srmbench.py and srm_revision.py, and run:

  python srm_revision2.py check                    #  ~3 min  sanity: reproduces Table 8
  python srm_revision2.py robust5                  #  ~25 min R2.7  5 designs per strategy
  python srm_revision2.py jdt                      #  ~15 min R2.9  identifiability across designs
  python srm_revision2.py equal   --workers 3      #  ~3 h    R2.5  equal-total-compute baselines
  python srm_revision2.py noise10 --workers 3      #  ~4 h    R2.8  10 seeds, measured noise levels
  python srm_revision2.py summary                  #  prints every table, writes revision2_summary.txt

START THE TWO LONG ONES FIRST (equal, noise10); they can run unattended and are
resumable -- re-running the same command only redoes what is missing.

Outputs: results_30seeds/revision2/ .  BO runs: results_30seeds/runs/rev2__*.pkl .
Same protocol as the published benchmark (seeds, merit without mpc_time,
strict-valid = feasible AND speed_rmse <= 0.12 rad/s).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["SRMBENCH_DROP_MPC"] = "1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import srmbench as sb                      # noqa: E402
import srm_revision as rv                  # noqa: E402  (helpers from the previous round)

P = sb.paths()
OUT = os.path.join(P["output_dir"], "revision2")
os.makedirs(OUT, exist_ok=True)

ICOLS = rv.ICOLS
N_TOP = 5                                  # designs per strategy for R2.7
EQUAL_BUDGET = 155                         # 40 online + 115 prior-dataset evaluations

MISMATCH = [
    dict(name="nominal",    R=1.0, J=1.0, B=1.0, Vdc=1.0),
    dict(name="R+20%",      R=1.2, J=1.0, B=1.0, Vdc=1.0),
    dict(name="R-20%",      R=0.8, J=1.0, B=1.0, Vdc=1.0),
    dict(name="J+20%",      R=1.0, J=1.2, B=1.0, Vdc=1.0),
    dict(name="J-20%",      R=1.0, J=0.8, B=1.0, Vdc=1.0),
    dict(name="B+50%",      R=1.0, J=1.0, B=1.5, Vdc=1.0),
    dict(name="B-50%",      R=1.0, J=1.0, B=0.5, Vdc=1.0),
    dict(name="Vdc-10%",    R=1.0, J=1.0, B=1.0, Vdc=0.9),
    dict(name="Vdc+10%",    R=1.0, J=1.0, B=1.0, Vdc=1.1),
    dict(name="R+20%J+20%", R=1.2, J=1.2, B=1.0, Vdc=1.0),
    dict(name="worst",      R=1.2, J=1.2, B=1.5, Vdc=0.9),
]

# Noise levels re-anchored to the HIL records of Section 6.13 (OP1A):
#   phase current  : 0.0018 A  = 0.018 % of the 10 A range (off-interval residual)
#   speed estimate : 0.0105 rad/s (high-frequency residual above 1 kHz)
#   rotor position : not observable in the records; a resolver-grade 0.05 deg is used
# "stress" keeps the levels of the previous round, which are 50x the measured
# current noise, so that the two can be compared.
NOISE_LEVELS = {
    "none":            None,
    "measured":        dict(sig_i=0.0018, sig_th_deg=0.05, sig_w=0.0105, w_fc=1000.0),
    "measured_x10":    dict(sig_i=0.018,  sig_th_deg=0.15, sig_w=0.105,  w_fc=1000.0),
    "measured_filt50": dict(sig_i=0.0018, sig_th_deg=0.05, sig_w=0.0105, w_fc=50.0),
    "stress":          dict(sig_i=0.10,   sig_th_deg=0.25, sig_w=0.02,   w_fc=500.0),
    "stress_filt50":   dict(sig_i=0.10,   sig_th_deg=0.25, sig_w=0.02,   w_fc=50.0),
}
NOISE_SEEDS = list(range(10))
NOISE_DESIGNS = ("proxy_bo", "direct_bo", "moga", "random")


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ════════════════════════════════════════════════════════════════════
#  design sets
# ════════════════════════════════════════════════════════════════════
def top_designs(n=N_TOP):
    """The n strict-valid designs with lowest T_rip for each strategy, one per
    seed, taken from the published benchmark table."""
    import pandas as pd
    df = pd.read_csv(os.path.join(P["output_dir"], "benchmark_v4_7d_results.csv"))
    out = {}
    for s in ("proxy_bo", "direct_bo", "moga", "random"):
        sub = (df[(df["strategy"] == s) & (df["sv_found_trace"] == 1)]
               .dropna(subset=["sv_torque_pp_pct"])
               .nsmallest(n, "sv_torque_pp_pct"))
        out[s] = [dict(seed=int(r["seed"]),
                       x=np.array([float(r[f"sv_{c}"]) for c in ICOLS]),
                       published_trip=float(r["sv_torque_pp_pct"]))
                  for _, r in sub.iterrows()]
    return out


# ════════════════════════════════════════════════════════════════════
#  R2.7  robustness and unseen operating points, 5 designs per strategy
# ════════════════════════════════════════════════════════════════════
def _plant(ns, mm, nominal, repatch=True):
    """Scale the plant parameters on every module object that carries them.
    Under numba the accelerator snapshots R, J, B, Vdc into cfg at patch time,
    so the module must be re-patched afterwards or the perturbation never
    reaches the simulation (this is the defect that produced the bit-identical
    rows of the original Phase D table)."""
    for mod in (ns["moga_module"], ns.get("sim_mod")):
        if mod is None:
            continue
        for k, v in nominal.items():
            if hasattr(mod, k):
                setattr(mod, k, v * float(mm.get(k, 1.0)))
    if repatch and os.environ.get("SRMBENCH_NUMBA") == "1":
        sb.apply_numba(P, ns["moga_module"], verbose=False)


def _assert_perturbation_live(ns, nominal, x):
    """Refuse to run the sweep unless a large mismatch actually changes the
    result. The original failure mode was silent."""
    a = ns["eval_v4"](x)
    _plant(ns, dict(R=1.5, J=1.5, B=1.5, Vdc=0.8), nominal)
    try:
        b = ns["eval_v4"](x)
    finally:
        _plant(ns, {}, nominal)
    c = ns["eval_v4"](x)
    if a["torque_pp_pct"] == b["torque_pp_pct"] and a["speed_rmse"] == b["speed_rmse"]:
        raise RuntimeError("perturbation is NOT reaching the simulator "
                           "(identical results under R/J/B x1.5, Vdc x0.8)")
    if abs(a["torque_pp_pct"] - c["torque_pp_pct"]) > 1e-9:
        raise RuntimeError("plant parameters were not restored cleanly")
    log(f"  perturbation check OK: T_rip {a['torque_pp_pct']:.3f} -> "
        f"{b['torque_pp_pct']:.3f} under the probe mismatch, restored exactly")


def cmd_robust5(args):
    import pandas as pd
    os.environ["SRMBENCH_NUMBA"] = "1"
    ns = rv.ns_numba()
    nominal = {k: float(getattr(ns["moga_module"], k)) for k in ("R", "J", "B", "Vdc")}
    D = top_designs()
    _assert_perturbation_live(ns, nominal, D["proxy_bo"][0]["x"])
    rows, urows = [], []
    fr = os.path.join(OUT, "robust5.csv")
    fu = os.path.join(OUT, "unseen5.csv")
    done = set()
    if os.path.exists(fr):
        old = pd.read_csv(fr)
        rows = old.to_dict("records")
        done = {(r["strategy"], r["seed"], r["mismatch"]) for r in rows}
    if os.path.exists(fu):
        urows = pd.read_csv(fu).to_dict("records")
    total = sum(len(v) for v in D.values()) * len(MISMATCH)
    log(f"R2.7 mismatch: {total - len(done)} of {total} evaluations pending")
    i = 0
    for strat, designs in D.items():
        for d in designs:
            for mm in MISMATCH:
                i += 1
                if (strat, d["seed"], mm["name"]) in done:
                    continue
                _plant(ns, mm, nominal)
                try:
                    r = ns["eval_v4"](d["x"])
                finally:
                    _plant(ns, {}, nominal)
                rows.append(dict(strategy=strat, seed=d["seed"], mismatch=mm["name"],
                                 **{k: r.get(k) for k in ns["OCOLS"]},
                                 feasible=bool(r["feasible"]),
                                 strict_valid=bool(r["strict_valid"])))
                if i % 10 == 0 or mm["name"] == "worst":
                    pd.DataFrame(rows).to_csv(fr, index=False)
                    log(f"  [{i}/{total}] {strat} seed={d['seed']} {mm['name']:<11} "
                        f"Trip={r['torque_pp_pct']:6.2f}  SV={r['strict_valid']}")
    pd.DataFrame(rows).to_csv(fr, index=False)

    log("R2.7 unseen operating points (nominal plant)")
    have = {(r["strategy"], r["seed"], r["op"]) for r in urows}
    for strat, designs in D.items():
        for d in designs:
            for op in ns["UNSEEN_OPS"]:
                if (strat, d["seed"], op["name"]) in have:
                    continue
                m = rv.single_op(ns, d["x"], op["rpm"], op["tl"])
                urows.append(dict(strategy=strat, seed=d["seed"], op=op["name"],
                                  **{k: m.get(k) for k in ns["OCOLS"]},
                                  strict_valid=bool(m["strict_valid"])))
        pd.DataFrame(urows).to_csv(fu, index=False)
        log(f"  {strat} done")
    log("written: robust5.csv, unseen5.csv")
    return 0


# ════════════════════════════════════════════════════════════════════
#  R2.9  identifiability of the torque-smoothness weight across designs
# ════════════════════════════════════════════════════════════════════
def cmd_jdt(args):
    """If J_T and J_DT share the same residual, then (w_T, w_DT = d) and
    (w_T + d, w_DT = 0) are the same controller.  Tested on several designs
    and several d, instead of the single design point of Appendix A."""
    import pandas as pd
    os.environ["SRMBENCH_NUMBA"] = "1"
    ns = rv.ns_numba()
    D = top_designs(3)
    rows = []
    for strat, designs in D.items():
        for d in designs:
            x = d["x"]
            for delta in (0.0, 2.0, 5.0, 10.0):
                res = {}
                for rpm, tl in ((400.0, 2.0), (800.0, 2.0)):
                    wA = rv.wdict(x)
                    wA["wDT"] = delta                       # split parameterization
                    wB = rv.wdict(x)
                    wB["wT"] = float(x[0]) + delta          # absorbed into w_T
                    wB["wDT"] = 0.0
                    mA = ns["v4_mod"].evaluate_single_steady_op(
                        module=ns["moga_module"], module_info=ns["module_info"],
                        weights_dict=wA, theta_on=float(x[5]), theta_off=float(x[6]),
                        rpm=rpm, tl=tl)[0]
                    mB = ns["v4_mod"].evaluate_single_steady_op(
                        module=ns["moga_module"], module_info=ns["module_info"],
                        weights_dict=wB, theta_on=float(x[5]), theta_off=float(x[6]),
                        rpm=rpm, tl=tl)[0]
                    res[rpm] = (mA["torque_pp_pct"], mB["torque_pp_pct"],
                                mA["speed_rmse"], mB["speed_rmse"])
                for rpm, (ta, tb, sa, sbb) in res.items():
                    rows.append(dict(strategy=strat, seed=d["seed"], delta=delta, rpm=rpm,
                                     trip_split=ta, trip_absorbed=tb,
                                     rmse_split=sa, rmse_absorbed=sbb,
                                     identical=bool(abs(ta - tb) < 1e-9 and abs(sa - sbb) < 1e-12)))
                log(f"  {strat} seed={d['seed']} dDT={delta:4.1f}  "
                    + "  ".join(f"{int(r)}rpm {v[0]:7.4f}/{v[1]:7.4f}" for r, v in res.items()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "jdt_identifiability.csv"), index=False)
    log(f"identical in {int(df.identical.sum())} of {len(df)} comparisons")
    return 0


# ════════════════════════════════════════════════════════════════════
#  R2.5  equal-total-compute baselines
# ════════════════════════════════════════════════════════════════════
def _equal_task(task):
    strat, seed = task
    ns = rv.ns_numba()
    ck = ns["Ckpt"](sb.unit_path(P, "rev2", strat + "_eq", seed))
    saved = ns["TOTAL_BUDGET"]
    t0 = time.time()
    try:
        ns["TOTAL_BUDGET"] = EQUAL_BUDGET
        if strat == "gp_bo":
            ns["run_bo_gp"]("gp_bo", seed, None, ns["ms"], ck)
        else:
            ns["run_bo"](strat, seed, ns.get("pp_full"), ns["ms"], ck)
    finally:
        ns["TOTAL_BUDGET"] = saved
    return strat, seed, (time.time() - t0) / 60


def cmd_equal(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cells = sb.load_cells(P["notebook"])
    tmp = sb.build_namespace(P, cells, need_simulator=False, force_single_thread=False,
                             build_proxies=False, verbose=False)
    seeds = list(tmp["ALL_SEEDS"])
    if args.nseeds:
        seeds = seeds[:args.nseeds]
    units = [(s, sd) for s in ("direct_bo", "gp_bo") for sd in seeds
             if not sb.unit_done(P, "rev2", s + "_eq", sd)]
    log(f"R2.5 equal-compute units pending: {len(units)} of {2 * len(seeds)} "
        f"(~11 min each at {EQUAL_BUDGET} evaluations)")
    if not units:
        return 0
    os.environ["SRMBENCH_NUMBA"] = "1"
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_equal_task, u) for u in units]
        failed = 0
        for i, f in enumerate(as_completed(futs), 1):
            try:
                s, sd, mins = f.result()
                log(f"  [{i}/{len(units)}] done {s}_eq seed={sd}  {mins:.1f} min")
            except Exception as e:
                failed += 1
                log(f"  [{i}/{len(units)}] FAILED {type(e).__name__}: {e}")
    if failed:
        log(f"{failed} unit(s) failed -- re-run the same command to retry them")
    return 0


# ════════════════════════════════════════════════════════════════════
#  R2.8  measurement noise, 10 seeds, levels anchored to the HIL records
# ════════════════════════════════════════════════════════════════════
def _noise_task(task):
    name, x, level, nseed = task
    ns = rv.ns_interp()
    rv.STATE["noise"] = NOISE_LEVELS[level]
    rv.STATE["rng"] = np.random.default_rng(1000 * nseed + 17)
    t0 = time.time()
    try:
        r = ns["eval_v4"](np.asarray(x, float))
    finally:
        rv.STATE["noise"] = None
    row = {"design": name, "level": level, "noise_seed": nseed,
           **{k: r.get(k) for k in ns["OCOLS"]},
           "feasible": bool(r["feasible"]), "strict_valid": bool(r["strict_valid"]),
           "elapsed_s": time.time() - t0}
    with open(os.path.join(OUT, "noise10", f"{name}__{level}__{nseed}.json"), "w") as f:
        json.dump(row, f)
    return row


def cmd_noise10(args):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(os.path.join(OUT, "noise10"), exist_ok=True)
    D = rv.best_designs(with_reference=False)
    tasks = []
    for name in NOISE_DESIGNS:
        for level in NOISE_LEVELS:
            for nseed in (NOISE_SEEDS if level != "none" else [0]):
                if not os.path.exists(os.path.join(OUT, "noise10",
                                                   f"{name}__{level}__{nseed}.json")):
                    tasks.append((name, D[name]["x"].tolist(), level, nseed))
    log(f"R2.8 noise tasks pending: {len(tasks)}  (~160 s each, interpreted simulator)")
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(_noise_task, t) for t in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    r = f.result()
                    log(f"  [{i}/{len(tasks)}] {r['design']:<10} {r['level']:<14} "
                        f"s={r['noise_seed']} Trip={r['torque_pp_pct']:7.2f} "
                        f"wRMSE={r['speed_rmse']:.4f} SV={r['strict_valid']}")
                except Exception as e:
                    log(f"  [{i}/{len(tasks)}] FAILED {type(e).__name__}: {e}")
    rows = [json.load(open(os.path.join(OUT, "noise10", f)))
            for f in sorted(os.listdir(os.path.join(OUT, "noise10"))) if f.endswith(".json")]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "noise10_results.csv"), index=False)
    log("written: noise10_results.csv")
    return 0


# ════════════════════════════════════════════════════════════════════
def cmd_check(args):
    ns = rv.ns_interp()
    D = rv.best_designs(with_reference=False)
    r = ns["eval_v4"](D["proxy_bo"]["x"])
    pub = D["proxy_bo"]["published_trip"]
    log(f"Table 8 reproduction: T_rip = {r['torque_pp_pct']:.4f} %  published = {pub:.4f} %")
    if abs(r["torque_pp_pct"] - pub) > 1e-3:
        log("  !! MISMATCH -- stop and send me this output")
        return 1
    log("CHECK PASSED")
    return 0


def cmd_summary(args):
    import pandas as pd
    from scipy.stats import wilcoxon
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    main = pd.read_csv(os.path.join(P["output_dir"], "benchmark_v4_7d_results.csv"))
    rows = []
    for r in sb.collect_runs(P, "rev2"):
        rows.append({"strategy": r["strategy"] + "_eq", "seed": r["seed"],
                     "sv_found": int(bool(r.get("sv_found"))),
                     "sv_torque_pp_pct": r.get("sv_torque_pp") if r.get("sv_found") else np.nan})
    eq = pd.DataFrame(rows)
    if len(eq):
        eq.to_csv(os.path.join(OUT, "equal_results.csv"), index=False)
        out("=" * 76)
        out(f"R2.5  EQUAL TOTAL COMPUTE ({EQUAL_BUDGET} evaluations, cold start)")
        out("=" * 76)
        ref = main[main.strategy == "proxy_bo"].set_index("seed")
        for s, g in eq.groupby("strategy"):
            sv = g[g.sv_found == 1].sv_torque_pp_pct
            g2 = g.set_index("seed")
            c = g2.index.intersection(ref.index)
            both = (g2.loc[c].sv_found == 1) & (ref.loc[c].sv_found == 1)
            d = (g2.loc[c].sv_torque_pp_pct - ref.loc[c].sv_torque_pp_pct)[both]
            p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
            out(f"  {s:<16} SV {int((g.sv_found == 1).sum())}/{len(g)}  "
                f"med {sv.median():6.2f}  mean {sv.mean():6.2f}  "
                f"vs proxy_bo: n={int(both.sum())} dMed={d.median():+6.2f} p={p:.4f}")

    for fn, title in (("robust5.csv", "R2.7  PARAMETRIC MISMATCH, 5 DESIGNS PER STRATEGY"),
                      ("unseen5.csv", "R2.7  UNSEEN OPERATING POINTS, 5 DESIGNS PER STRATEGY"),
                      ("noise10_results.csv", "R2.8  MEASUREMENT NOISE, 10 SEEDS"),
                      ("jdt_identifiability.csv", "R2.9  IDENTIFIABILITY ACROSS DESIGNS")):
        f = os.path.join(OUT, fn)
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        out()
        out("=" * 76)
        out(title)
        out("=" * 76)
        if fn == "robust5.csv":
            g = df.groupby("strategy").agg(n=("torque_pp_pct", "size"),
                                           med=("torque_pp_pct", "median"),
                                           mean=("torque_pp_pct", "mean"),
                                           worst=("torque_pp_pct", "max"),
                                           SV=("strict_valid", "sum"))
            out(g.round(2).to_string())
            out()
            out(df.pivot_table(index="mismatch", columns="strategy",
                               values="torque_pp_pct", aggfunc="median").round(2).to_string())
        elif fn == "unseen5.csv":
            out(df.pivot_table(index="op", columns="strategy",
                               values="torque_pp_pct", aggfunc="median").round(2).to_string())
        elif fn.startswith("noise10"):
            g = df.groupby(["design", "level"]).agg(med=("torque_pp_pct", "median"),
                                                    mean=("torque_pp_pct", "mean"),
                                                    wRMSE=("speed_rmse", "max"),
                                                    SV=("strict_valid", "sum"),
                                                    n=("strict_valid", "size"))
            out(g.round(3).to_string())
        else:
            out(f"  identical in {int(df.identical.sum())} of {len(df)} comparisons")
            bad = df[~df.identical]
            if len(bad):
                out(bad.round(8).to_string(index=False))
    with open(os.path.join(OUT, "revision2_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    log("written: revision2_summary.txt  (send me this file and the CSVs in "
        "results_30seeds/revision2)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "robust5", "jdt", "summary"):
        sub.add_parser(name)
    for name in ("equal", "noise10"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--nseeds", type=int, default=0, help="limit seeds (test only)")
    a = ap.parse_args()
    if not hasattr(a, "workers"):
        a.workers, a.nseeds = 1, 0
    fn = {"check": cmd_check, "robust5": cmd_robust5, "jdt": cmd_jdt,
          "equal": cmd_equal, "noise10": cmd_noise10, "summary": cmd_summary}[a.cmd]
    t0 = time.time()
    rc = fn(a)
    log(f"{a.cmd} finished in {(time.time() - t0) / 60:.1f} min")
    return rc


if __name__ == "__main__":
    sys.exit(main())
