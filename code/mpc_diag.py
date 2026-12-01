#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mpc_diag.py -- is mpc_time safe to keep in the merit function?

Run it in the folder holding trace_dataset_7D_steady_v5.csv:

    python mpc_diag.py

Standalone: no imports beyond the standard library, nothing to patch.

WHAT IT ANSWERS
---------------
The merit function is
    m(x) = sum_j clip( (f_j - median_j) / IQR_j , -5, 15 )
over OCOLS = [speed_rmse, torque_pp_pct, sw_mean, copper_mean, imax_peak,
              mpc_time_mean_us],
with median_j and IQR_j taken from the feasible subset of the prior dataset.

If mpc_time's IQR collapses (as it does under JIT, where interpreter overhead
no longer dominates), a single descheduled evaluation can reach the +15 clip
and outweigh every real objective. This prints each objective's reachable
z-range and how much of mpc_time's spread the design vector actually explains.
"""

import csv
import os
import sys

OCOLS = ["speed_rmse", "torque_pp_pct", "sw_mean", "copper_mean",
         "imax_peak", "mpc_time_mean_us"]
DIMS = ["wT", "wF", "wI", "wS", "wC", "theta_on", "theta_off"]
DEFAULT = "trace_dataset_7D_steady_v5.csv"


def truthy(v):
    return str(v).strip() in ("1", "1.0", "True", "true")


def numbers(rows, name):
    out = []
    for r in rows:
        try:
            v = float(r.get(name, ""))
        except (TypeError, ValueError):
            continue
        if v == v and v < 990.0:        # 999 is the infeasible sentinel
            out.append(v)
    return out


def med_iqr(v):
    v = sorted(v)
    n = len(v)
    med = v[n // 2]
    iqr = max(v[int(0.75 * n)] - v[int(0.25 * n)], 1e-6)
    return med, iqr, v[0], v[-1]


def pearson(a, b):
    n = len(a)
    if n < 3:
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    sa = sum((v - ma) ** 2 for v in a) ** 0.5
    sb = sum((v - mb) ** 2 for v in b) ** 0.5
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / (sa * sb)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    if not os.path.isfile(path):
        sys.exit(f"not found: {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    feas = [r for r in rows if truthy(r.get("feasible", ""))]

    print(f"  dataset       : {path}")
    print(f"  rows          : {len(rows)}   feasible: {len(feas)}")
    print()
    print("  " + "=" * 68)
    print("  MERIT CONTRIBUTION   z = (value - median) / IQR, clipped to [-5, 15]")
    print("  " + "=" * 68)

    z_mpc = None
    worst_other = 0.0
    for o in OCOLS:
        v = numbers(feas, o)
        if not v:
            print(f"    {o:18s}  (no usable values)")
            continue
        med, iqr, lo, hi = med_iqr(v)
        zlo = max((lo - med) / iqr, -5.0)
        zhi = min((hi - med) / iqr, 15.0)
        print(f"    {o:18s} median={med:10.3f}  IQR={iqr:9.3f}  "
              f"z [{zlo:+6.2f}, {zhi:+6.2f}]")
        if o == "mpc_time_mean_us":
            z_mpc = zhi
        else:
            worst_other = max(worst_other, zhi)

    if z_mpc is None:
        sys.exit("  no mpc_time_mean_us column -- nothing to decide")

    # How much of mpc_time's spread does the design vector explain?
    ys, Xs = [], {d: [] for d in DIMS}
    for r in feas:
        try:
            y = float(r.get("mpc_time_mean_us", ""))
            xs = {d: float(r.get(d, "")) for d in DIMS}
        except (TypeError, ValueError):
            continue
        if y != y or y >= 990.0:
            continue
        ys.append(y)
        for d in DIMS:
            Xs[d].append(xs[d])

    best_d, best_r = None, 0.0
    for d in DIMS:
        rr = abs(pearson(ys, Xs[d]))
        if rr > best_r:
            best_r, best_d = rr, d
    r2 = best_r ** 2

    print()
    print(f"  strongest design-variable correlation: |rho| = {best_r:.3f} "
          f"({best_d}),  R2 = {r2:.3f}")
    print(f"  => {100 * (1 - r2):.0f}% of mpc_time's spread is NOT explained "
          f"by the controller")
    print()

    if z_mpc >= 5.0 and r2 < 0.15:
        print(f"  VERDICT: DROP IT.")
        print(f"    mpc_time can swing the merit by {z_mpc:+.1f}, but the design")
        print(f"    vector explains {100*r2:.0f}% of that spread. The BO would "
              f"chase host-")
        print(f"    scheduler noise, and the same noise would leak into the")
        print(f"    strict-valid rate, which is a headline statistic.")
        print()
        print("  python srmbench.py run      --numba --workers 3 --drop-mpc-time")
        print("  python srmbench.py ablation --numba --workers 3 --drop-mpc-time")
    else:
        print(f"  VERDICT: KEEP.")
        print(f"    mpc_time swings the merit by at most {z_mpc:+.1f}, against "
              f"{worst_other:+.1f} for")
        print(f"    the worst real objective. Not a noise amplifier.")
        print()
        print("  python srmbench.py run      --numba --workers 3 --sv-tmpc <value>")
        print("  python srmbench.py ablation --numba --workers 3 --sv-tmpc <value>")


if __name__ == "__main__":
    main()
