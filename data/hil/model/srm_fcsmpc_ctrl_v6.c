#include "srm_fcsmpc_ctrl_v6.h"
#include <math.h>
#include <float.h>
#include <stdbool.h>

#define PI_F 3.14159265358979323846f

static inline float c_fmax(float a, float b) { return (a > b) ? a : b; }
static inline float c_fmin(float a, float b) { return (a < b) ? a : b; }
static inline float c_fmod(float a, float b) { return (float)fmod((double)a, (double)b); }
static inline float c_floor(float a) { return (float)floor((double)a); }
static inline float c_exp(float a) { return (float)exp((double)a); }
static inline float c_sqrt(float a) { return (float)sqrt((double)a); }
static inline float c_fabs(float a) { return (float)fabs((double)a); }

static inline void le_huy(float theta, float *f, float *fp) {
    float Nr = 6.0f;
    float pi_6 = PI_F / 6.0f;
    float pi_3 = PI_F / 3.0f;
    float pi_sq = PI_F * PI_F;
    float pi_cb = PI_F * PI_F * PI_F;
    if (theta >= 0.0f && theta <= pi_6) {
        float val = pi_6 - theta;
        *f  = (2.0f * Nr * Nr * Nr / pi_cb) * val * val * val - (3.0f * Nr * Nr / pi_sq) * val * val + 1.0f;
        *fp = (6.0f * Nr * Nr * Nr / pi_cb) * val * val - (6.0f * Nr * Nr / pi_sq) * val;
    } else if (theta > pi_6 && theta <= pi_3) {
        float val = pi_6 - (pi_3 - theta);
        *f  = (2.0f * Nr * Nr * Nr / pi_cb) * val * val * val - (3.0f * Nr * Nr / pi_sq) * val * val + 1.0f;
        *fp = -((6.0f * Nr * Nr * Nr / pi_cb) * val * val - (6.0f * Nr * Nr / pi_sq) * val);
    } else {
        *f  = 0.0f;
        *fp = 0.0f;
    }
}

static inline void gcell_fast(float g_min, float inv_dg, int n, float x, int *i0, float *a) {
    float i = c_floor((x - g_min) * inv_dg);
    if (i < 0.0f) i = 0.0f;
    if (i > (float)(n - 2)) i = (float)(n - 2);
    *i0 = (int)i;
    *a  = (x - (g_min + i * (1.0f / inv_dg))) * inv_dg;
}

static inline float lut2_fast(const float *TB, float x_min, float inv_dx, int nx, float y_min, float inv_dy, int ny, float x, float y) {
    int ix, iy; float ax, ay;
    gcell_fast(x_min, inv_dx, nx, x, &ix, &ax);
    gcell_fast(y_min, inv_dy, ny, y, &iy, &ay);
    float v1 = TB[iy * nx + ix];
    float v2 = TB[(iy + 1) * nx + ix];
    float v3 = TB[iy * nx + (ix + 1)];
    float v4 = TB[(iy + 1) * nx + (ix + 1)];
    return v1 * ((1.0f - ax) * (1.0f - ay)) + v2 * ((1.0f - ax) * ay) + v3 * (ax * (1.0f - ay)) + v4 * (ax * ay);
}

static inline float lut2_fast_y(const float *TB, float y_min, float inv_dy, int ny, int ix, float ax, int nx, float y) {
    int iy; float ay;
    gcell_fast(y_min, inv_dy, ny, y, &iy, &ay);
    float v1 = TB[iy * nx + ix];
    float v2 = TB[(iy + 1) * nx + ix];
    float v3 = TB[iy * nx + (ix + 1)];
    float v4 = TB[(iy + 1) * nx + (ix + 1)];
    return v1 * ((1.0f - ax) * (1.0f - ay)) + v2 * ((1.0f - ax) * ay) + v3 * (ax * (1.0f - ay)) + v4 * (ax * ay);
}

void srm_fcsmpc_ctrl_v6(
    float w_ref, float w, float theta, float iA, float iB, float iC, float iD,
    const float sw8_prev[8], float i_int, float T_prev,
    const float p[7], const float cfg[20],
    const float *TH_G, int nTH, const float *CU_G, int nCU,
    const float *TTBL, const float *FTBL, const float *DFDI, const float *DFDTH,
    float gates[8], float sw8_next[8], float *i_int_n, float *T_prev_n,
    float *I_ref_out, float *T_ref_out, float *dsw_out, float *viol_out, float *J_best_out,
    float flux_out[4]
) {
    int i, q, x, n, k;
    float cc[20]; for (i = 0; i < 20; i++) cc[i] = cfg[i];
    float R = cc[0], Ts = cc[1], Vdc = cc[2], Vdc_dm = cc[3], Kp = cc[4], Ki = cc[5], I_max = cc[6], flux_ref = cc[7];
    float T_sc = cc[8], F_sc = cc[9], I_sc = cc[10], S_sc = cc[11], C_sc = cc[12], T_rmax = cc[13], MODEL = cc[14], GORD = cc[15], wDT = cc[16], DT_sc = cc[17], JDTM = cc[18], EKS = cc[19];
    float wT = p[0], wF = p[1], wI = p[2], wS = p[3], wC = p[4], theta_on = p[5] * (PI_F / 180.0f), theta_off = p[6] * (PI_F / 180.0f), SECTOR = PI_F / 3.0f;
    float inv_dTH = 1.0f / (TH_G[1] - TH_G[0]), inv_dCU = 1.0f / (CU_G[1] - CU_G[0]);
    float wT_sc2 = wT / (T_sc * T_sc), wF_sc2 = wF / (F_sc * F_sc), wI_sc2 = wI / (I_sc * I_sc), wS_sc2 = wS / (S_sc * S_sc), wC_sc2 = wC / (C_sc * C_sc), wDT_sc2 = wDT / (DT_sc * DT_sc);
    static const float STATES[8][8] = {{1,1,1,1,0,0,0,1},{1,1,1,1,0,1,0,0},{0,1,1,1,1,1,0,0},{0,0,1,1,1,1,0,1},{0,0,0,1,1,1,1,1},{0,1,0,0,1,1,1,1},{1,1,0,0,0,1,1,1},{1,1,0,1,0,0,1,1}};
    
    float PH_OFF[4];
    PH_OFF[0] = c_fmod(0.0f*(PI_F/180.0f), SECTOR);
    PH_OFF[1] = c_fmod(-15.0f*(PI_F/180.0f), SECTOR);
    PH_OFF[2] = c_fmod(-30.0f*(PI_F/180.0f), SECTOR);
    PH_OFF[3] = c_fmod(-45.0f*(PI_F/180.0f), SECTOR);
    for(i=0; i<4; i++) { if(PH_OFF[i] < 0.0f) PH_OFF[i] += SECTOR; }
    float L_u = 5.9e-3f, L_a = 23.6e-3f, FluxM = 0.486f, L_sat = 0.15e-3f, Ilh = 10.0f;
    float Alh = FluxM - L_sat * Ilh, Blh = (L_a - L_sat) / Alh;

    // Control PI de velocidad
    float e_w = w_ref - w, u_pi = Kp * e_w + i_int, I_ref = c_fmin(c_fmax(u_pi, 0.0f), I_max);
    *i_int_n = i_int; 
    if ((u_pi == I_ref) || (u_pi > I_max && e_w < 0.0f) || (u_pi < 0.0f && e_w > 0.0f)) {
        *i_int_n = i_int + Ki * e_w * Ts;
    }

    // Cálculo de ángulos acotados al sector
    float th_w = c_fmod(theta, SECTOR);
    if (th_w < 0.0f) th_w += SECTOR;
    float theta_k = theta + w * Ts;
    float thk_w = c_fmod(theta_k, SECTOR);
    if (thk_w < 0.0f) thk_w += SECTOR;

    // T_ref usando el ángulo acotado al sector
    float T_ref = lut2_fast(TTBL, TH_G[0], inv_dTH, nTH, CU_G[0], inv_dCU, nCU, th_w, I_ref); 
    T_ref = c_fmin(c_fmax(T_ref, 0.0f), T_rmax);

    // Ángulos de fase
    float th_ph[4]; 
    for(q = 0; q < 4; q++) { 
        th_ph[q] = c_fmod(theta + PH_OFF[q], SECTOR); 
        if(th_ph[q] < 0.0f) th_ph[q] += SECTOR; 
    }

    // Transformación de corriente
    float Ia = 0.5f * (iA - iB - iC + iD);
    float Ib = 0.5f * (iA + iB - iC - iD);
    float Iabs = c_sqrt(Ia * Ia + Ib * Ib); 
    float f_th = 0.0f, fp_th = 0.0f, f_thk = 0.0f, fp_thk = 0.0f, Flux_di = 0.0f, Flux_dth = 0.0f;
    if (MODEL < 0.5f) { 
        le_huy(theta, &f_th, &fp_th); 
        le_huy(theta_k, &f_thk, &fp_thk); 
        float exp_Iabs = c_exp(-Blh * Iabs); 
        Flux_di = c_fmax(L_u + (L_sat + Alh * Blh * exp_Iabs - L_u) * f_th, 1e-9f); 
        Flux_dth = (L_sat * Iabs + Alh * (1.0f - exp_Iabs) - L_u * Iabs) * fp_th; 
    } else { 
        Flux_di = c_fmax(lut2_fast(DFDI, TH_G[0], inv_dTH, nTH, CU_G[0], inv_dCU, nCU, th_w, Iabs), 1e-9f); 
        Flux_dth = EKS * lut2_fast(DFDTH, TH_G[0], inv_dTH, nTH, CU_G[0], inv_dCU, nCU, th_w, Iabs); 
    }
    float e_k = Flux_dth * w, inv_Flux_di_Ts = Ts / Flux_di;
    int ix_thk; float ax_thk; gcell_fast(TH_G[0], inv_dTH, nTH, thk_w, &ix_thk, &ax_thk);
    bool rise_ph[4]; 
    for (q = 0; q < 4; q++) { 
        if (MODEL < 0.5f) { 
            float dummy, fpq; 
            le_huy(th_ph[q], &dummy, &fpq); 
            rise_ph[q] = (fpq >= 0.0f); 
        } else { 
            rise_ph[q] = (EKS * lut2_fast(DFDTH, TH_G[0], inv_dTH, nTH, CU_G[0], inv_dCU, nCU, th_ph[q], I_max) >= 0.0f); 
        } 
    }

    float best_cost = FLT_MAX, best_sw[8] = {0}, best_dsw = 0.0f, best_viol = 0.0f, best_T = T_prev;
    for (x = 0; x < 8; x++) {
        float sw[8] = {0}; 
        for (q = 0; q < 4; q++) { 
            if ((th_ph[q] >= theta_on) && (th_ph[q] <= theta_off)) { 
                sw[2*q] = STATES[x][2*q]; 
                sw[2*q+1] = STATES[x][2*q+1]; 
            } else { 
                sw[2*q] = rise_ph[q] ? 1.0f : 0.0f; 
                sw[2*q+1] = 0.0f; 
            } 
        }
        float vv[4] = {0}; 
        for (q = 0; q < 4; q++) { 
            float up = sw[2*q], dn = sw[2*q+1]; 
            if (up == 1.0f && dn == 1.0f) vv[q] = Vdc; 
            else if (up == 0.0f && dn == 0.0f) vv[q] = -Vdc_dm; 
        }
        float Va = 0.5f * (vv[0] - vv[1] - vv[2] + vv[3]), Vb = 0.5f * (vv[0] + vv[1] - vv[2] - vv[3]);
        float Ipa = Ia + inv_Flux_di_Ts * (Va - R * Ia - e_k), Ipb = Ib + inv_Flux_di_Ts * (Vb - R * Ib), Ip = c_sqrt(Ipa * Ipa + Ipb * Ipb);
        float flux_p, T_p; 
        if (MODEL < 0.5f) { 
            float exp_Ip = c_exp(-Blh * Ip); 
            flux_p = L_u * Ip + (L_sat * Ip + Alh * (1.0f - exp_Ip) - L_u * Ip) * f_thk; 
            T_p = (((L_sat - L_u) * (Ip * Ip)) / 2.0f + Alh * Ip - (Alh * (1.0f - exp_Ip)) / Blh) * fp_thk; 
        } else { 
            flux_p = lut2_fast_y(FTBL, CU_G[0], inv_dCU, nCU, ix_thk, ax_thk, nTH, Ip); 
            T_p = lut2_fast_y(TTBL, CU_G[0], inv_dCU, nCU, ix_thk, ax_thk, nTH, Ip); 
        }
        float fa = c_fabs(flux_p), Ta = c_fabs(T_p);
        float e_T = T_ref - Ta, JT_scaled = e_T * e_T * wT_sc2, e_F = flux_ref - fa, JF_scaled = e_F * e_F * wF_sc2, e_I = I_ref - Ip, JI_scaled = e_I * e_I * wI_sc2;
        float dsw_x = 0.0f; for (n = 0; n < 8; n++) dsw_x += c_fabs(sw[n] - sw8_prev[n]);
        float JS_scaled = dsw_x * dsw_x * wS_sc2, viol_x = c_fmax(0.0f, Ip - I_max), JC_scaled = viol_x * viol_x * wC_sc2;
        float e_DT = (JDTM > 0.5f) ? (T_ref - Ta) : (Ta - T_prev), JDT_scaled = e_DT * e_DT * wDT_sc2;
        float g = JT_scaled + JF_scaled + JI_scaled + JS_scaled + JC_scaled + JDT_scaled;
        if (g < best_cost) { best_cost = g; for (k = 0; k < 8; k++) best_sw[k] = sw[k]; best_dsw = dsw_x; best_viol = viol_x; best_T = Ta; }
    }

    for (k = 0; k < 8; k++) sw8_next[k] = best_sw[k];
    if (GORD > 0.5f) { gates[0] = best_sw[0]; gates[1] = best_sw[2]; gates[2] = best_sw[4]; gates[3] = best_sw[6]; gates[4] = best_sw[1]; gates[5] = best_sw[3]; gates[6] = best_sw[5]; gates[7] = best_sw[7]; }
    else { for (k = 0; k < 8; k++) gates[k] = best_sw[k]; }

    *T_prev_n = best_T; 
    *I_ref_out = I_ref; 
    *T_ref_out = T_ref; 
    *dsw_out = best_dsw; 
    *viol_out = best_viol; 
    *J_best_out = best_cost;

    // --- CÁLCULO C89 COMPATIBLE DE FLUJOS MAGNÉTICOS POR FASE ---
    float i_phase[4];
    i_phase[0] = iA;
    i_phase[1] = iB;
    i_phase[2] = iC;
    i_phase[3] = iD;

    for (q = 0; q < 4; q++) {
        if (MODEL < 0.5f) {
            float f_q, fp_q;
            le_huy(th_ph[q], &f_q, &fp_q);
            float exp_I = c_exp(-Blh * i_phase[q]);
            flux_out[q] = L_u * i_phase[q] + (L_sat * i_phase[q] + Alh * (1.0f - exp_I) - L_u * i_phase[q]) * f_q;
        } else {
            flux_out[q] = lut2_fast(FTBL, TH_G[0], inv_dTH, nTH, CU_G[0], inv_dCU, nCU, th_ph[q], i_phase[q]);
        }
    }
}