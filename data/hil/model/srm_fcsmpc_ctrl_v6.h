#ifndef SRM_FCSMPC_CTRL_V6_H
#define SRM_FCSMPC_CTRL_V6_H

#ifdef __cplusplus
extern "C" {
#endif

// Prototipo de la función principal del algoritmo FCS-MPC
void srm_fcsmpc_ctrl_v6(
    float w_ref, float w, float theta, float iA, float iB, float iC, float iD,
    const float sw8_prev[8], float i_int, float T_prev,
    const float p[7], const float cfg[20],
    const float *TH_G, int nTH, const float *CU_G, int nCU,
    const float *TTBL, const float *FTBL, const float *DFDI, const float *DFDTH,
    float gates[8], float sw8_next[8], float *i_int_n, float *T_prev_n,
    float *I_ref_out, float *T_ref_out, float *dsw_out, float *viol_out, float *J_best_out, float flux_out[4]
);

#ifdef __cplusplus
}
#endif

#endif // SRM_FCSMPC_CTRL_V6_H