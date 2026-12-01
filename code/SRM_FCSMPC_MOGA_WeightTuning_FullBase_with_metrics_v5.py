# ============================================================
# SRM_FCSMPC_MOGA_WeightTuning_FullBase_with_metrics.py
#
# Baseline SRM FCS-MPC simulator + NSGA-II style MOGA (no libs)
# AND: Q1 PAPER METRICS EXPORT (same style as PB-MOBO script)
#
# Metrics computed in a time window (default: 0.04–0.13 s):
#   - speed_rmse (rad/s)      (min)
#   - torque_pp_pct (%)       (min)
#   - sw_mean                 (min)
#   - copper_mean (A^2)       (min)
#   - imax_peak (A)           (min)
#   - mpc_time_mean (us)      (min)
#
# HARD constraint option:
#   - speed_rmse <= EPS_SPEED_RMSE in the window
#
# Q1 Export (saved next to THIS script):
#   ./paper_metrics_moga/
#     moga_all_evals.csv
#     moga_pareto_feasible.csv
#     moga_summary.json
#
# Only requirement: scipy, numpy, matplotlib
# ============================================================

import os
import json  # <<< FIX: needed for json.dump() in export_q1_tables_moga
import time as _time
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from datetime import datetime

# ============================================================
# Force output to script directory
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR_DEFAULT = os.path.join(SCRIPT_DIR, "paper_metrics_moga")

# ============================================================
# Helpers
# ============================================================

def norm_sq(err, scale):
    s = float(max(scale, 1e-12))
    e = float(err) / s
    return e * e

def i_ab_from_phases(I1, I2, I3, I4):
    alpha = 0.5 * (I1 - I2 - I3 + I4)
    beta  = 0.5 * (I1 + I2 - I3 - I4)
    return alpha + 1j * beta

def build_states_table():
    return np.array([
        [1, 1, 1, 1, 0, 0, 0, 1],
        [1, 1, 1, 1, 0, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 1],
        [0, 0, 0, 1, 1, 1, 1, 1],
        [0, 1, 0, 0, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 1, 1, 1],
        [1, 1, 0, 1, 0, 0, 1, 1],
    ], dtype=int)

def le_huy_f_theta(theta, Nr):
    theta = float(theta)
    if 0.0 <= theta <= np.pi/6.0:
        val = (np.pi/6.0) - theta
        f  = (2*Nr**3/np.pi**3)*val**3 - (3*Nr**2/np.pi**2)*val**2 + 1
        fp = (6*Nr**3/np.pi**3)*val**2 - (6*Nr**2/np.pi**2)*val
    elif np.pi/6.0 < theta <= np.pi/3.0:
        val = (np.pi/6.0) - (np.pi/3.0 - theta)
        f  = (2*Nr**3/np.pi**3)*val**3 - (3*Nr**2/np.pi**2)*val**2 + 1
        fp = -((6*Nr**3/np.pi**3)*val**2 - (6*Nr**2/np.pi**2)*val)
    else:
        f, fp = 0.0, 0.0
    return f, fp

# ============================================================
# SRM plant
# ============================================================

class SRM500W:
    def __init__(self, R, J, B, Vdc, Ts,
                 flux_grid, theta_grid, current_grid,
                 ITBL, TTBL, Nr=6):
        self.R, self.J, self.B = float(R), float(J), float(B)
        self.Vdc, self.Ts = float(Vdc), float(Ts)
        self.Nr = int(Nr)
        self.sector = 2*np.pi/self.Nr

        thg = np.squeeze(theta_grid).astype(float)
        if thg.max() > 2*np.pi*1.05:
            thg = np.deg2rad(thg)

        self.theta_grid = thg
        self.flux_grid  = np.squeeze(flux_grid).astype(float)
        self.current_grid = np.squeeze(current_grid).astype(float)

        self.i_lookup = RegularGridInterpolator(
            (self.theta_grid, self.flux_grid),
            ITBL, bounds_error=False, fill_value=None, method="linear"
        )
        self.T_lookup = RegularGridInterpolator(
            (self.theta_grid, self.current_grid),
            TTBL, bounds_error=False, fill_value=None, method="linear"
        )

        self.omega = 0.0
        self.theta_s = 0.0
        self.lambda_ph = np.zeros(4, dtype=float)
        self.i_ph = np.zeros(4, dtype=float)

        offs_deg = np.array([0.0, -15.0, -30.0, -45.0])
        self.phase_off = np.mod(np.deg2rad(offs_deg), self.sector)

        self.flux_min, self.flux_max = float(self.flux_grid.min()), float(self.flux_grid.max())
        self.curr_min, self.curr_max = float(self.current_grid.min()), float(self.current_grid.max())
        self.th_min,   self.th_max   = float(self.theta_grid.min()),  float(self.theta_grid.max())

    def _clamp_theta_arr(self, th_arr):
        return np.clip(th_arr, self.th_min, self.th_max)

    @staticmethod
    def phase_voltage(up, dn, Vdc, Vdc_demag):
        up = int(up); dn = int(dn)
        if up == 1 and dn == 1:
            return +Vdc
        if up == 0 and dn == 0:
            return -Vdc_demag
        return 0.0

    def step_switchbits(self, sw8, Tl=0.1, Vdc_demag=None):
        Ts = self.Ts
        Vdc = self.Vdc
        if Vdc_demag is None:
            Vdc_demag = Vdc

        th_p = (self.theta_s + self.phase_off) % self.sector
        th_p = self._clamp_theta_arr(th_p)

        v = np.empty(4, dtype=float)
        for p in range(4):
            up = int(sw8[2*p])
            dn = int(sw8[2*p+1])
            v[p] = self.phase_voltage(up, dn, Vdc, Vdc_demag)

        self.lambda_ph += (v - self.R * self.i_ph) * Ts
        self.lambda_ph = np.clip(self.lambda_ph, self.flux_min, self.flux_max)

        pts_i = np.column_stack((th_p, self.lambda_ph))
        i_new = self.i_lookup(pts_i).astype(float)
        i_new = np.clip(i_new, 0.0, self.curr_max)
        self.i_ph[:] = i_new

        pts_T = np.column_stack((th_p, self.i_ph))
        T_each = self.T_lookup(pts_T).astype(float)
        torque_sum = float(np.sum(T_each))

        T_net = torque_sum - float(Tl)
        self.omega += ((T_net - self.B * self.omega) / self.J) * Ts
        self.theta_s = (self.theta_s + self.omega * Ts) % self.sector

        return self.i_ph.copy(), self.lambda_ph.copy(), torque_sum, T_net, self.omega, self.theta_s

# ============================================================
# MPC step
# ============================================================

def srm_current_control_step_3level(
    T_ref, I_ref, i_ph,
    theta_s, omega, flux_ref,
    theta_a, theta_b, theta_c, theta_d,
    theta_on_deg, theta_off_deg,
    states, motor, Vdc_demag=None,
    weights=None, scales=None,
    prev_sw8=None,
    I_limit=10.0,
    T_prev=0.0
):
    Ts = motor.Ts
    R  = motor.R
    Nr = motor.Nr
    Vdc = motor.Vdc
    if Vdc_demag is None:
        Vdc_demag = Vdc

    if scales is None:
        scales = {"T": 6.0, "I": 10.0, "F": 0.2, "S": 8.0, "C": 10.0, "DT": 1.0}

    if prev_sw8 is None:
        prev_sw8 = np.zeros(8, dtype=int)

    # ============================================================
    # YOUR FIXED DEFAULT WEIGHTS (when weights=None)
    # ============================================================
    if weights is None:
        weights = {
            "wT":  0.1*36,   # 3.6
            "wF":  25*0.04,  # 1.0
            "wI":  0.8*100,  # 80.0
            "wS":  0.02,
            "wC":  10.0,
            "wDT": 0.0,
        }

    wDT = float(weights.get("wDT", 0.0))

    # Le Huy params
    L_u   = 5.9e-3
    L_a   = 23.6e-3
    FluxM = 0.486
    Imax  = 10.0
    L_sat = 0.15e-3

    A = FluxM - L_sat * Imax
    Bc = (L_a - L_sat) / (FluxM - L_sat * Imax)

    iA, iB, iC, iD = i_ph
    I_meas_ab = i_ab_from_phases(iA, iB, iC, iD)
    Iabs = float(np.abs(I_meas_ab))

    theta   = float(theta_s)
    theta_k = theta + float(omega)*Ts

    f_theta, f_theta_prime     = le_huy_f_theta(theta, Nr)
    f_theta_k, f_theta_prime_k = le_huy_f_theta(theta_k, Nr)

    Flux_di = L_u + (L_sat + A*Bc*np.exp(-Bc*Iabs) - L_u) * f_theta
    Flux_di = float(max(Flux_di, 1e-9))

    Flux_dtheta = (L_sat*Iabs + A*(1 - np.exp(-Bc*Iabs)) - L_u*Iabs) * f_theta_prime
    e_k = float(Flux_dtheta * omega)

    theta_on  = float(np.deg2rad(theta_on_deg))
    theta_off = float(np.deg2rad(theta_off_deg))

    def outside_bits(theta_phase):
        _, fp = le_huy_f_theta(theta_phase, Nr)
        if fp < 0.0:
            return 0, 0
        return 1, 0

    best_cost = np.inf
    best_sw = None
    best_dsw = 0.0
    best_violation = 0.0

    th_list = (theta_a, theta_b, theta_c, theta_d)

    for x in range(8):
        row = states[x, :]
        sw = np.zeros(8, dtype=int)

        sw[0:2] = row[0:2] if (theta_on <= th_list[0] <= theta_off) else outside_bits(th_list[0])
        sw[2:4] = row[2:4] if (theta_on <= th_list[1] <= theta_off) else outside_bits(th_list[1])
        sw[4:6] = row[4:6] if (theta_on <= th_list[2] <= theta_off) else outside_bits(th_list[2])
        sw[6:8] = row[6:8] if (theta_on <= th_list[3] <= theta_off) else outside_bits(th_list[3])

        vA = motor.phase_voltage(sw[0], sw[1], Vdc, Vdc_demag)
        vB = motor.phase_voltage(sw[2], sw[3], Vdc, Vdc_demag)
        vC = motor.phase_voltage(sw[4], sw[5], Vdc, Vdc_demag)
        vD = motor.phase_voltage(sw[6], sw[7], Vdc, Vdc_demag)
        V_ab = i_ab_from_phases(vA, vB, vC, vD)

        I_pred_ab  = I_meas_ab + (Ts/Flux_di) * (V_ab - R*I_meas_ab - e_k)
        I_pred_abs = float(np.abs(I_pred_ab))

        flux_pred = L_u*I_pred_abs + (L_sat*I_pred_abs +
                                      A*(1 - np.exp(-Bc*I_pred_abs)) -
                                      L_u*I_pred_abs) * f_theta_k

        T_pred = (((L_sat - L_u)*(I_pred_abs**2))/2.0 +
                  A*I_pred_abs -
                  (A*(1 - np.exp(-Bc*I_pred_abs)))/Bc) * f_theta_prime_k

        flux_abs = float(np.abs(flux_pred))
        T_abs    = float(np.abs(T_pred))

        JT = norm_sq(T_ref - T_abs, scales["T"])
        JF = norm_sq(flux_ref - flux_abs, scales["F"])
        JI = norm_sq(I_ref - I_pred_abs, scales["I"])

        dsw = float(np.sum(np.abs(sw - prev_sw8)))
        JS = norm_sq(dsw, scales.get("S", 8.0))

        viol = max(0.0, I_pred_abs - float(I_limit))
        JC = norm_sq(viol, scales.get("C", I_limit))

        # v5: J_dT depends on the module-level JDT_MODE, read at call time so
        # that the pipeline's PatchModule(setattr) takes effect.
        if JDT_MODE == "deriv":
            # True torque-smoothness penalty: predicted torque increment
            # against the last actual torque, normalised by DT_SCALE.
            JDT = norm_sq(T_abs - float(T_prev), max(float(DT_SCALE), 1e-12))
        else:
            # v4 legacy. Identical to JT because scales["DT"] == scales["T"],
            # hence only (wT + wDT) was identifiable. Kept for the appendix.
            JDT = norm_sq(T_ref - T_abs, scales.get("DT", scales["T"]))

        g = (weights["wT"] * JT +
             weights["wF"] * JF +
             weights["wI"] * JI +
             weights["wS"] * JS +
             weights["wC"] * JC +
             wDT * JDT)

        if g < best_cost:
            best_cost = g
            best_sw = sw
            best_dsw = dsw
            best_violation = viol

    return best_sw, best_dsw, best_violation

# ============================================================
# CONFIG (EDIT HERE)
# ============================================================

FILE_PATH_MAT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "matlab_500W.mat")
# v5: portable default. srmbench.py / the 7-D pipeline override this.

R = 3.1
J = 0.0032
B = 0.001
Vdc = 120.0
Ts  = 1e-5

Kp_speed = 20.0
Ki_speed = 0.1
I_max    = 10.0

flux_ref = 0.2
# ── v5: torque-smoothness term configuration ────────────────────────
# In v4, J_dT and J_T were the SAME expression (scales["DT"] == scales["T"]
# == 6.0), so the cost depended only on the sum (wT + wDT) and the eighth
# decision variable was unidentifiable. v5 makes the mode explicit.
#   "deriv"  : J_dT = ((T_pred(k+1) - T_e(k)) / DT_SCALE)^2
#   "legacy" : the v4 expression, reproduced exactly
# track_b_proxy_pipeline_7d_steady_v5.py overwrites both at run time
# (JDT_MODE_FIXED = "deriv", DT_SCALE_FIXED = 0.0183).
JDT_MODE = "deriv"
DT_SCALE = 0.0183

theta_on_deg  = 40.0
theta_off_deg = 55.0

Tl = 2
Vdc_demag = Vdc

Tsim = 0.15

STEP_TIMES = [0.00, 0.15, 0.25]
RPM_LEVELS = [400.0, 600.0, 800.0]

WINDOW_T0 = 0.04
WINDOW_T1 = 0.13

EPS_SPEED_RMSE = 2.0  # rad/s

# ============================================================
# Reference builder
# ============================================================

def build_speed_reference(time, step_times, rpm_levels):
    step_times = list(step_times) if len(step_times) else [0.0]
    if step_times[0] != 0.0:
        step_times = [0.0] + step_times
    if len(rpm_levels) != len(step_times):
        raise ValueError("RPM_LEVELS length must match STEP_TIMES length.")

    rpm_ref = np.zeros_like(time, dtype=float)
    for i, t0 in enumerate(step_times):
        t1 = step_times[i+1] if (i+1) < len(step_times) else (time[-1] + 1e-12)
        rpm_ref[(time >= t0) & (time < t1)] = float(rpm_levels[i])
    omega_ref = rpm_ref * 2.0*np.pi/60.0
    return rpm_ref, omega_ref

# ============================================================
# Main simulation function
# ============================================================

def run_case_with_weights(weights=None, plot=False):
    mat = sio.loadmat(FILE_PATH_MAT)
    flux    = np.squeeze(mat['flux500W'])
    theta   = np.squeeze(mat['teta500W'])
    current = np.squeeze(mat['current500W'])
    ITBL    = mat['ITBL500W']
    TTBL    = mat['TTBL500W']

    motor = SRM500W(R, J, B, Vdc, Ts, flux, theta, current, ITBL, TTBL, Nr=6)
    states = build_states_table()

    T_scale = 6.0
    I_scale = I_max
    F_scale = max(flux_ref, 1e-3)
    scales = {"T": T_scale, "I": I_scale, "F": F_scale, "S": 8.0, "C": I_max, "DT": T_scale}

    N = int(Tsim / Ts)
    time = np.arange(N) * Ts
    rpm_ref, omega_ref = build_speed_reference(time, STEP_TIMES, RPM_LEVELS)

    speed_log  = np.zeros(N)
    torque_log = np.zeros(N)
    curr_log   = np.zeros((N, 4))
    flux_log   = np.zeros((N, 4))
    Iref_log   = np.zeros(N)
    dsw_log    = np.zeros(N)
    viol_log   = np.zeros(N)
    mpc_t_log  = np.zeros(N)

    prev_sw8 = np.zeros(8, dtype=int)
    i_int = 0.0
    T_prev = 0.0          # v5: last actual torque, for the deriv J_dT mode

    for k in range(N):
        e_w  = omega_ref[k] - motor.omega
        u_pi = Kp_speed * e_w + i_int
        I_ref = float(np.clip(u_pi, 0.0, I_max))
        if (u_pi == I_ref) or (u_pi > I_max and e_w < 0) or (u_pi < 0 and e_w > 0):
            i_int += Ki_speed * e_w * Ts

        T_ref = float(np.clip(motor.T_lookup([[motor.theta_s, I_ref]])[0], 0.0, 6.0))

        theta_a = (motor.theta_s + motor.phase_off[0]) % motor.sector
        theta_b = (motor.theta_s + motor.phase_off[1]) % motor.sector
        theta_c = (motor.theta_s + motor.phase_off[2]) % motor.sector
        theta_d = (motor.theta_s + motor.phase_off[3]) % motor.sector

        t0 = _time.perf_counter()
        sw8, dsw, viol = srm_current_control_step_3level(
            T_ref, I_ref, motor.i_ph.copy(),
            motor.theta_s, motor.omega, flux_ref,
            theta_a, theta_b, theta_c, theta_d,
            theta_on_deg, theta_off_deg,
            states, motor, Vdc_demag=Vdc_demag,
            weights=weights, scales=scales,
            prev_sw8=prev_sw8, I_limit=I_max, T_prev=T_prev
        )
        mpc_t_log[k] = _time.perf_counter() - t0
        prev_sw8 = sw8.copy()

        i_new, lam_new, Te, _, w_new, _ = motor.step_switchbits(sw8, Tl=Tl, Vdc_demag=Vdc_demag)

        speed_log[k]  = w_new
        torque_log[k] = Te
        T_prev = float(Te)     # v5: feeds the next step's deriv J_dT
        curr_log[k]   = i_new
        flux_log[k]   = lam_new
        Iref_log[k]   = I_ref
        dsw_log[k]    = dsw
        viol_log[k]   = viol

    res = {
        "time": time,
        "rpm_ref": rpm_ref,
        "w_ref": omega_ref,
        "speed": speed_log,
        "torque": torque_log,
        "curr": curr_log,
        "flux": flux_log,
        "Iref": Iref_log,
        "dsw": dsw_log,
        "viol": viol_log,
        "mpc_time": mpc_t_log,
    }

    if plot:
        plt.figure(figsize=(13, 12))

        plt.subplot(5, 1, 1)
        plt.plot(time, speed_log, label="ω")
        plt.plot(time, omega_ref, "k--", label="ω_ref")
        plt.ylabel("Speed [rad/s]")
        plt.grid(True); plt.legend()

        plt.subplot(5, 1, 2)
        plt.plot(time, torque_log, label="T_e")
        plt.ylabel("Torque [Nm]")
        plt.grid(True); plt.legend()

        plt.subplot(5, 1, 3)
        for p in range(4):
            plt.plot(time, curr_log[:, p], label=f"i{p+1}")
        plt.ylabel("Currents [A]")
        plt.grid(True); plt.legend(ncol=4)

        plt.subplot(5, 1, 4)
        plt.plot(time, np.max(curr_log, axis=1), label="max(I)")
        plt.plot(time, Iref_log, "--", label="I_ref")
        plt.ylabel("Current [A]")
        plt.grid(True); plt.legend()

        plt.subplot(5, 1, 5)
        plt.plot(time, dsw_log, label="Δsw")
        plt.plot(time, viol_log, "--", label="pred viol")
        plt.ylabel("Switch/viol")
        plt.xlabel("Time [s]")
        plt.grid(True); plt.legend()

        plt.tight_layout()
        plt.show()

    return res

# ============================================================
# Metrics in a time window
# ============================================================

def _window_mask(t, t0, t1):
    t = np.asarray(t)
    return (t >= float(t0)) & (t <= float(t1))

def compute_metrics(res, t0=WINDOW_T0, t1=WINDOW_T1):
    t = res["time"]
    m = _window_mask(t, t0, t1)
    if not np.any(m):
        raise ValueError("Window mask is empty. Check WINDOW_T0/WINDOW_T1 vs Tsim.")

    w_meas = res["speed"][m]
    w_ref  = res["w_ref"][m]
    Te     = res["torque"][m]
    i_ph   = res["curr"][m, :]
    dsw    = res["dsw"][m]
    mpc_t  = res["mpc_time"][m]

    speed_rmse = float(np.sqrt(np.mean((w_ref - w_meas)**2)))

    Te_mean = float(np.mean(Te))
    Te_pp   = float(np.max(Te) - np.min(Te))
    torque_pp_pct = float(100.0 * Te_pp / max(abs(Te_mean), 1e-9))

    sw_mean = float(np.mean(dsw))

    i_max = np.max(i_ph, axis=1)
    copper_mean = float(np.mean(i_max**2))

    imax_peak = float(np.max(i_max))

    mpc_time_mean_us = float(np.mean(mpc_t) * 1e6)

    return {
        "speed_rmse": speed_rmse,
        "torque_pp_pct": torque_pp_pct,
        "sw_mean": sw_mean,
        "copper_mean": copper_mean,
        "imax_peak": imax_peak,
        "mpc_time_mean_us": mpc_time_mean_us,
    }

def print_metrics(title, met):
    print("="*60)
    print(title)
    print("="*60)
    for k in ["speed_rmse","torque_pp_pct","sw_mean","copper_mean","imax_peak","mpc_time_mean_us"]:
        v = met[k]
        if k == "mpc_time_mean_us":
            print(f"{k:18s}: {v:10.2f} us")
        elif k == "torque_pp_pct":
            print(f"{k:18s}: {v:10.3f} %")
        elif k == "copper_mean":
            print(f"{k:18s}: {v:10.4f} (A^2)")
        elif k == "imax_peak":
            print(f"{k:18s}: {v:10.4f} A")
        else:
            print(f"{k:18s}: {v:10.4f}")

# ============================================================
# Q1 PAPER METRICS EXPORT (same idea as PB-MOBO script)
# ============================================================

def _is_dominated(a, b):
    return np.all(b <= a) and np.any(b < a)

def nondominated_indices(Y, feas=None):
    Y = np.asarray(Y, float)
    if feas is not None:
        feas = np.asarray(feas, int).ravel()
        idx_all = np.where(feas == 1)[0]
        Yf = Y[idx_all]
    else:
        idx_all = np.arange(len(Y))
        Yf = Y

    nd = []
    for i in range(len(Yf)):
        dominated = False
        for j in range(len(Yf)):
            if j == i:
                continue
            if _is_dominated(Yf[i], Yf[j]):
                dominated = True
                break
        if not dominated:
            nd.append(idx_all[i])
    return np.array(nd, dtype=int)

def spacing_D(Y_front):
    P = np.asarray(Y_front, float)
    if len(P) < 3:
        return 0.0
    dmin = []
    for i in range(len(P)):
        di = np.inf
        for j in range(len(P)):
            if i == j:
                continue
            dij = np.linalg.norm(P[i] - P[j])
            if dij < di:
                di = dij
        dmin.append(di)
    dmin = np.asarray(dmin, float)
    dav = float(np.mean(dmin))
    if dav < 1e-12:
        return 0.0
    D = float(np.sqrt(np.sum((dmin - dav)**2) / max(len(dmin) - 1, 1)) / dav)
    return D

def _normalize_minmax(Y, lo=None, hi=None, eps=1e-12):
    Y = np.asarray(Y, float)
    if lo is None:
        lo = np.min(Y, axis=0)
    if hi is None:
        hi = np.max(Y, axis=0)
    den = np.maximum(hi - lo, eps)
    return (Y - lo) / den, lo, hi

def hypervolume_mc(Y_front, ref, nsamp=120000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.asarray(Y_front, float)
    ref = np.asarray(ref, float).ravel()
    if len(P) == 0:
        return 0.0
    U = rng.random((nsamp, P.shape[1])) * ref[None, :]
    dominated = np.zeros(nsamp, dtype=bool)
    for p in P:
        dominated |= np.all(p[None, :] <= U, axis=1)
    hv = float(np.mean(dominated) * np.prod(ref))
    return hv

def igd(Y_front, Y_ref):
    P = np.asarray(Y_front, float)
    R = np.asarray(Y_ref, float)
    if len(P) == 0 or len(R) == 0:
        return np.inf
    d = []
    for r in R:
        dmin = np.min(np.linalg.norm(P - r[None, :], axis=1))
        d.append(dmin)
    return float(np.mean(d))

def export_q1_tables_moga(log_dict, out_dir=OUT_DIR_DEFAULT, tag="moga"):
    os.makedirs(out_dir, exist_ok=True)

    evals = log_dict.get("evaluations", [])
    if not evals:
        raise RuntimeError("No evaluations found in log_dict.")

    Y = np.array([e["objectives"] for e in evals], float)
    feas = np.array([e.get("feasible", 0) for e in evals], int)
    tsec = np.array([e.get("elapsed_s", np.nan) for e in evals], float)
    W = np.array([e["weights"] for e in evals], float)

    nd_idx = nondominated_indices(Y, feas=feas)
    Ynd = Y[nd_idx]

    D = spacing_D(Ynd)

    Yf = Y[feas == 1] if np.any(feas == 1) else Y
    Yn, lo, hi = _normalize_minmax(Yf)
    ref = np.ones(Yn.shape[1]) * 1.1

    Ynd_n, _, _ = _normalize_minmax(Ynd, lo=lo, hi=hi)
    hv = hypervolume_mc(Ynd_n, ref=ref, nsamp=120000, seed=0)

    ref_idx = nondominated_indices(Yf, feas=None)
    Yref = Yf[ref_idx]
    Yref_n, _, _ = _normalize_minmax(Yref, lo=lo, hi=hi)
    igd_val = igd(Ynd_n, Yref_n)

    feasible_rate = float(np.mean(feas == 1))
    best_ripple_feas = float(np.min(Y[feas == 1, 1])) if np.any(feas == 1) else np.inf
    time_mean = float(np.nanmean(tsec))
    time_p95 = float(np.nanpercentile(tsec[np.isfinite(tsec)], 95)) if np.any(np.isfinite(tsec)) else np.nan

    all_csv = os.path.join(out_dir, f"{tag}_all_evals.csv")
    with open(all_csv, "w") as f:
        f.write("k,gen,slot,feasible,elapsed_s," +
                ",".join([f"w{i}" for i in range(W.shape[1])]) + "," +
                ",".join([f"obj{i}" for i in range(Y.shape[1])]) + "\n")
        for k, e in enumerate(evals):
            gen = int(e.get("gen", -1))
            slot = int(e.get("slot", -1))
            row = [k, gen, slot, int(feas[k]), float(tsec[k])] + W[k].tolist() + Y[k].tolist()
            f.write(",".join(map(str, row)) + "\n")

    pareto_csv = os.path.join(out_dir, f"{tag}_pareto_feasible.csv")
    with open(pareto_csv, "w") as f:
        f.write("idx," + ",".join([f"obj{i}" for i in range(Y.shape[1])]) + "\n")
        for idx in nd_idx.tolist():
            f.write(str(idx) + "," + ",".join(map(str, Y[idx].tolist())) + "\n")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "N_total_evals": int(len(Y)),
        "feasible_rate": feasible_rate,
        "pareto_feasible_count": int(len(nd_idx)),
        "spacing_D": D,
        "hypervolume_mc": hv,
        "igd_internal": igd_val,
        "best_ripple_feasible": best_ripple_feas,
        "elapsed_s_mean_per_eval": time_mean,
        "elapsed_s_p95_per_eval": time_p95,
        "normalization_lo": lo.tolist(),
        "normalization_hi": hi.tolist(),
        "hv_ref": ref.tolist(),
        "out_dir": out_dir,
        "config": log_dict.get("config", {}),
    }

    summ_path = os.path.join(out_dir, f"{tag}_summary.json")
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[Q1-METRICS] Exported:")
    print(" ", all_csv)
    print(" ", pareto_csv)
    print(" ", summ_path)
    print("[Q1-METRICS] Summary:", summary)

    return summary

# ============================================================
# NSGA-II style MOGA (no external libraries)
# ============================================================

def dominates(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return np.all(a <= b) and np.any(a < b)

def fast_nondominated_sort(F):
    N = F.shape[0]
    S = [[] for _ in range(N)]
    n = np.zeros(N, dtype=int)
    rank = np.zeros(N, dtype=int)

    fronts = [[]]
    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while len(fronts[i]) > 0:
        Q = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    Q.append(q)
        i += 1
        fronts.append(Q)

    fronts.pop()
    return fronts, rank

def crowding_distance(F, front):
    M = F.shape[1]
    dist = np.zeros(len(front), dtype=float)
    if len(front) == 0:
        return dist
    if len(front) <= 2:
        dist[:] = np.inf
        return dist

    vals = F[front, :]
    for m in range(M):
        order = np.argsort(vals[:, m])
        dist[order[0]]  = np.inf
        dist[order[-1]] = np.inf
        vmin = vals[order[0], m]
        vmax = vals[order[-1], m]
        denom = max(vmax - vmin, 1e-12)
        for k in range(1, len(front)-1):
            dist[order[k]] += (vals[order[k+1], m] - vals[order[k-1], m]) / denom
    return dist

def tournament_select(pop_idx, rank, crowd, rng):
    i, j = rng.choice(pop_idx, size=2, replace=False)
    if rank[i] < rank[j]:
        return i
    if rank[j] < rank[i]:
        return j
    return i if crowd[i] > crowd[j] else j

def clamp_vec(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)

def simulated_binary_crossover(p1, p2, lo, hi, rng, eta=15.0, p_cx=0.9):
    if rng.random() > p_cx:
        return p1.copy(), p2.copy()
    n = len(p1)
    c1 = p1.copy()
    c2 = p2.copy()
    for i in range(n):
        if rng.random() <= 0.5 and abs(p1[i]-p2[i]) > 1e-14:
            x1 = min(p1[i], p2[i])
            x2 = max(p1[i], p2[i])
            L  = lo[i]
            U  = hi[i]
            r  = rng.random()

            beta = 1.0 + (2.0*(x1 - L)/(x2 - x1))
            alpha = 2.0 - beta**(-(eta+1.0))
            if r <= 1.0/alpha:
                betaq = (r*alpha)**(1.0/(eta+1.0))
            else:
                betaq = (1.0/(2.0 - r*alpha))**(1.0/(eta+1.0))
            child1 = 0.5*((x1+x2) - betaq*(x2-x1))

            beta = 1.0 + (2.0*(U - x2)/(x2 - x1))
            alpha = 2.0 - beta**(-(eta+1.0))
            if r <= 1.0/alpha:
                betaq = (r*alpha)**(1.0/(eta+1.0))
            else:
                betaq = (1.0/(2.0 - r*alpha))**(1.0/(eta+1.0))
            child2 = 0.5*((x1+x2) + betaq*(x2-x1))

            child1 = float(np.clip(child1, L, U))
            child2 = float(np.clip(child2, L, U))

            if rng.random() <= 0.5:
                c1[i] = child2
                c2[i] = child1
            else:
                c1[i] = child1
                c2[i] = child2
    return c1, c2

def polynomial_mutation(x, lo, hi, rng, eta=20.0, p_mut=0.15):
    y = x.copy()
    n = len(y)
    for i in range(n):
        if rng.random() < p_mut:
            L, U = lo[i], hi[i]
            if U - L < 1e-15:
                continue
            u = rng.random()
            delta1 = (y[i] - L) / (U - L)
            delta2 = (U - y[i]) / (U - L)
            if u < 0.5:
                xy = 1.0 - delta1
                val = 2.0*u + (1.0 - 2.0*u)*(xy**(eta+1.0))
                deltaq = val**(1.0/(eta+1.0)) - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0*(1.0-u) + 2.0*(u-0.5)*(xy**(eta+1.0))
                deltaq = 1.0 - val**(1.0/(eta+1.0))
            y[i] = float(np.clip(y[i] + deltaq*(U - L), L, U))
    return y

# ============================================================
# Evaluation wrapper (weights -> objectives)
# ============================================================

def weights_dict_from_vec(w):
    return {"wT": float(w[0]), "wF": float(w[1]), "wI": float(w[2]),
            "wS": float(w[3]), "wC": float(w[4]), "wDT": float(w[5])}

def eval_candidate(w, t0=WINDOW_T0, t1=WINDOW_T1, hard_speed=True):
    weights = weights_dict_from_vec(w)

    tstart = _time.perf_counter()
    res = run_case_with_weights(weights=weights, plot=False)
    met = compute_metrics(res, t0=t0, t1=t1)
    elapsed = _time.perf_counter() - tstart

    f = np.array([
        met["speed_rmse"],
        met["torque_pp_pct"],
        met["sw_mean"],
        met["copper_mean"],
        met["imax_peak"],
        met["mpc_time_mean_us"],
    ], dtype=float)

    feasible = (met["speed_rmse"] <= EPS_SPEED_RMSE) if hard_speed else True
    return f, met, feasible, elapsed

# ============================================================
# MOGA runner (with full logging for Q1 export)
# ============================================================

def run_moga(
    pop_size=18,
    generations=8,
    seed=123,
    t0=WINDOW_T0, t1=WINDOW_T1,
    hard_speed=True,
    verbose=True,
    metrics_out_dir=OUT_DIR_DEFAULT,
    metrics_tag="moga"
):
    rng = np.random.default_rng(seed)

    w0 = np.array([3.6, 1.0, 80.0, 0.02, 10.0, 0.0], dtype=float)

    lo = np.array([0.2, 0.05,  5.0, 0.0005,  1.0, 0.0], dtype=float)
    hi = np.array([30., 10.0, 300., 0.20,   200., 0.0], dtype=float)

    log = {
        "config": {
            "timestamp": datetime.now().isoformat(),
            "seed": int(seed),
            "pop_size": int(pop_size),
            "generations": int(generations),
            "WINDOW": [float(t0), float(t1)],
            "hard_speed": bool(hard_speed),
            "EPS_SPEED_RMSE": float(EPS_SPEED_RMSE),
            "bounds_lo": lo.tolist(),
            "bounds_hi": hi.tolist(),
            "baseline_w0": w0.tolist(),
        },
        "evaluations": [],
        "gen_best": [],
    }

    P = np.zeros((pop_size, 6), dtype=float)
    P[0] = w0.copy()
    for i in range(1, pop_size):
        noise = np.exp(rng.normal(0.0, 0.6, size=6))
        cand = w0 * noise
        cand[5] = 0.0
        P[i] = clamp_vec(cand, lo, hi)

    F = np.zeros((pop_size, 6), dtype=float)
    feasible = np.zeros(pop_size, dtype=bool)
    meta = [None]*pop_size
    elapsed_s = np.zeros(pop_size, dtype=float)

    for i in range(pop_size):
        F[i], meta[i], feasible[i], elapsed_s[i] = eval_candidate(P[i], t0=t0, t1=t1, hard_speed=hard_speed)
        if hard_speed and (not feasible[i]):
            F[i, 0] = F[i, 0] + 1e3

        log["evaluations"].append({
            "gen": 0,
            "slot": i,
            "weights": P[i].tolist(),
            "objectives": F[i].tolist(),
            "feasible": int(bool(feasible[i])),
            "elapsed_s": float(elapsed_s[i]),
            "metrics": meta[i],
        })

    if verbose:
        print("\nInitial baseline validation (your weights):")
        print_metrics("FIXED DEFAULT WEIGHTS (weights=None in controller)", meta[0])

    for gen in range(generations):
        fronts, rank = fast_nondominated_sort(F)
        crowd = np.zeros(pop_size, dtype=float)
        for fr in fronts:
            cd = crowding_distance(F, fr)
            for k, idx in enumerate(fr):
                crowd[idx] = cd[k]

        offspring = []
        while len(offspring) < pop_size:
            a = tournament_select(np.arange(pop_size), rank, crowd, rng)
            b = tournament_select(np.arange(pop_size), rank, crowd, rng)
            c1, c2 = simulated_binary_crossover(P[a], P[b], lo, hi, rng)
            c1 = polynomial_mutation(c1, lo, hi, rng)
            c2 = polynomial_mutation(c2, lo, hi, rng)
            c1[5] = 0.0
            c2[5] = 0.0
            offspring.append(c1)
            if len(offspring) < pop_size:
                offspring.append(c2)
        Q = np.vstack(offspring)

        Fq = np.zeros((pop_size, 6), dtype=float)
        feasible_q = np.zeros(pop_size, dtype=bool)
        meta_q = [None]*pop_size
        elapsed_q = np.zeros(pop_size, dtype=float)

        for i in range(pop_size):
            Fq[i], meta_q[i], feasible_q[i], elapsed_q[i] = eval_candidate(Q[i], t0=t0, t1=t1, hard_speed=hard_speed)
            if hard_speed and (not feasible_q[i]):
                Fq[i, 0] = Fq[i, 0] + 1e3

            log["evaluations"].append({
                "gen": gen + 1,
                "slot": i,
                "weights": Q[i].tolist(),
                "objectives": Fq[i].tolist(),
                "feasible": int(bool(feasible_q[i])),
                "elapsed_s": float(elapsed_q[i]),
                "metrics": meta_q[i],
            })

        Rpop = np.vstack([P, Q])
        Robj = np.vstack([F, Fq])
        Rmeta = meta + meta_q
        Rfeas = np.hstack([feasible, feasible_q])

        frontsR, _ = fast_nondominated_sort(Robj)
        newP, newF, newMeta, newFeas = [], [], [], []
        for fr in frontsR:
            if len(newP) + len(fr) <= pop_size:
                for idx in fr:
                    newP.append(Rpop[idx])
                    newF.append(Robj[idx])
                    newMeta.append(Rmeta[idx])
                    newFeas.append(Rfeas[idx])
            else:
                cd = crowding_distance(Robj, fr)
                order = np.argsort(-cd)
                remain = pop_size - len(newP)
                for j in order[:remain]:
                    idx = fr[j]
                    newP.append(Rpop[idx])
                    newF.append(Robj[idx])
                    newMeta.append(Rmeta[idx])
                    newFeas.append(Rfeas[idx])
                break

        P = np.array(newP, dtype=float)
        F = np.array(newF, dtype=float)
        meta = list(newMeta)
        feasible = np.array(newFeas, dtype=bool)

        feas_idx = np.where(feasible)[0] if hard_speed else np.arange(pop_size)
        if len(feas_idx) == 0:
            best_i = int(np.argmin(F[:, 1]))
        else:
            best_i = int(feas_idx[np.argmin(F[feas_idx, 1])])

        log["gen_best"].append({
            "gen": gen + 1,
            "best_weights": P[best_i].tolist(),
            "best_objectives": F[best_i].tolist(),
            "feasible": int(bool(feasible[best_i])),
            "metrics": meta[best_i],
        })

        if verbose:
            m = meta[best_i]
            print(f"\n[Gen {gen+1}/{generations}] Best (min torque_pp_pct) candidate:")
            print(f"weights = {P[best_i]}")
            print_metrics("METRICS (window)", m)

    fronts, _ = fast_nondominated_sort(F)
    pareto = fronts[0] if len(fronts) else list(range(pop_size))

    export_q1_tables_moga(log, out_dir=metrics_out_dir, tag=metrics_tag)

    return {
        "population": P,
        "objectives": F,
        "metrics": meta,
        "feasible": feasible,
        "pareto_idx": pareto,
        "log": log,
    }

# ============================================================
# Utility: compare two weight sets and plot
# ============================================================

def compare_and_plot(wA, nameA, wB, nameB, t0=WINDOW_T0, t1=WINDOW_T1):
    resA = run_case_with_weights(weights=weights_dict_from_vec(wA), plot=False)
    resB = run_case_with_weights(weights=weights_dict_from_vec(wB), plot=False)

    metA = compute_metrics(resA, t0=t0, t1=t1)
    metB = compute_metrics(resB, t0=t0, t1=t1)

    print_metrics(nameA, metA)
    print_metrics(nameB, metB)

    t = resA["time"]
    plt.figure(figsize=(13, 10))

    plt.subplot(4, 1, 1)
    plt.plot(t, resA["speed"], label=f"ω {nameA}")
    plt.plot(t, resB["speed"], label=f"ω {nameB}")
    plt.plot(t, resA["w_ref"], "k--", label="ω_ref")
    plt.grid(True); plt.ylabel("rad/s"); plt.legend()

    plt.subplot(4, 1, 2)
    plt.plot(t, resA["torque"], label=f"T {nameA}")
    plt.plot(t, resB["torque"], label=f"T {nameB}")
    plt.grid(True); plt.ylabel("Nm"); plt.legend()

    plt.subplot(4, 1, 3)
    iA = np.max(resA["curr"], axis=1)
    iB = np.max(resB["curr"], axis=1)
    plt.plot(t, iA, label=f"imax {nameA}")
    plt.plot(t, iB, label=f"imax {nameB}")
    plt.grid(True); plt.ylabel("A"); plt.legend()

    plt.subplot(4, 1, 4)
    plt.plot(t, resA["dsw"], label=f"Δsw {nameA}")
    plt.plot(t, resB["dsw"], label=f"Δsw {nameB}")
    plt.grid(True); plt.ylabel("Δsw"); plt.xlabel("s"); plt.legend()

    for ax in plt.gcf().axes:
        ax.axvspan(t0, t1, alpha=0.15)

    plt.tight_layout()
    plt.show()

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\nRunning validation with weights=None (should use YOUR fixed weights)...")
    res_fixed = run_case_with_weights(weights=None, plot=False)
    met_fixed = compute_metrics(res_fixed, t0=WINDOW_T0, t1=WINDOW_T1)
    print_metrics(f"FIXED DEFAULT (weights=None) window=({WINDOW_T0},{WINDOW_T1})", met_fixed)

    out = run_moga(
        pop_size=18,
        generations=6,
        seed=123,
        t0=WINDOW_T0, t1=WINDOW_T1,
        hard_speed=True,
        verbose=True,
        metrics_out_dir=OUT_DIR_DEFAULT,
        metrics_tag="moga"
    )

    P = out["population"]
    F = out["objectives"]
    pareto = out["pareto_idx"]
    feasible = out["feasible"]
    mets = out["metrics"]

    print("\nPareto front (rank 0) candidates (first 10):")
    for idx in pareto[:min(len(pareto), 10)]:
        print(f" idx={idx:2d} feasible={feasible[idx]} weights={P[idx]}  "
              f"obj=[speed_rmse={F[idx,0]:.4f}, torque_pp_pct={F[idx,1]:.3f}, sw={F[idx,2]:.3f}, "
              f"cu={F[idx,3]:.3f}, imax={F[idx,4]:.3f}, mpc_us={F[idx,5]:.2f}]")

    pareto_feas = [i for i in pareto if feasible[i]]
    if len(pareto_feas) == 0:
        best_idx = int(pareto[np.argmin(F[pareto, 1])])
    else:
        best_idx = int(pareto_feas[np.argmin(F[pareto_feas, 1])])

    w_fixed = np.array([3.6, 1.0, 80.0, 0.02, 10.0, 0.0], dtype=float)
    w_best = P[best_idx].copy()

    print("\nChosen BEST (min torque_pp_pct on Pareto, feasible preferred):")
    print(f"best_idx={best_idx}, weights={w_best}")
    print_metrics("BEST METRICS (window)", mets[best_idx])

    compare_and_plot(
        w_fixed, "FIXED",
        w_best,  "MOGA_BEST",
        t0=WINDOW_T0, t1=WINDOW_T1
    )
