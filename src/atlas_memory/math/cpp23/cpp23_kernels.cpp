// V271: Native C++23 (-std=c++23) mdspan Kernels Dispatcher.
#include "stiefel_manifold.hpp"
#include "hierarchical_jepa_hopfield.hpp"
#include "latent_mcts_puct.hpp"
#include "notears_causal_dag.hpp"
#include "soa_tensor_fuser.hpp"

extern "C" {

int cpp23_ttt_adapt_and_forward(
    const float* x, const float* theta_q, float* w_t, float* out_y,
    int n_rows, int d_in, int d_hidden, float lr, float eps
) {
    return atlas::kernels::ttt_adapt_and_forward(x, theta_q, w_t, out_y, n_rows, d_in, d_hidden, lr, eps);
}

int cpp23_jepa_vicreg_step(
    const float* s_t, const float* a_t, const float* w_s, const float* w_a,
    const float* bias, const float* w_val, float* next_s, float* out_reward,
    float* out_uncertainty, int d_state, int d_action, float alpha_res, float eps
) {
    return atlas::kernels::jepa_vicreg_step(s_t, a_t, w_s, w_a, bias, w_val, next_s, out_reward, out_uncertainty, d_state, d_action, alpha_res, eps);
}

int cpp23_hierarchical_jepa_step(
    const float* s0, const float* s1, const float* s2, const float* a_t,
    const float* w_s, const float* w_a, const float* bias, const float* w_val,
    float* next_s0, float* next_s1, float* next_s2, float* out_f_hier,
    float* out_reward, float* out_uncertainty,
    int d_state, int d_action, float alpha_res, float eps,
    float kappa1, float kappa2, float alpha1, float alpha2
) {
    return atlas::kernels::hierarchical_jepa_step(s0, s1, s2, a_t, w_s, w_a, bias, w_val, next_s0, next_s1, next_s2, out_f_hier, out_reward, out_uncertainty, d_state, d_action, alpha_res, eps, kappa1, kappa2, alpha1, alpha2);
}

int cpp23_hopfield_retrieve(
    const float* memory_matrix, const float* query, float* out_retrieved,
    float* out_energy, int k_mem, int dim, float beta, float alpha_hop
) {
    return atlas::kernels::hopfield_retrieve(memory_matrix, query, out_retrieved, out_energy, k_mem, dim, beta, alpha_hop);
}

int cpp23_knapsack_01_dp(
    const float* values, const int* weights, int n_items,
    int budget, int* selected_indices, int* selected_count
) {
    return atlas::kernels::knapsack_01_dp(values, weights, n_items, budget, selected_indices, selected_count);
}

int cpp23_vector_whiten(
    const float* in_vec, const float* mu, const float* top_components, float* out_vec,
    int dim, int k_components, float eps
) {
    return atlas::kernels::vector_whiten(in_vec, mu, top_components, out_vec, dim, k_components, eps);
}

int cpp23_dbsf_fuse(const float* vec_scores, const float* graph_scores, float* out_fused, int n, float w_vec, float w_graph) {
    return atlas::kernels::dbsf_fuse(vec_scores, graph_scores, out_fused, n, w_vec, w_graph);
}

int cpp23_ttt_spectral_metrics(const float* mat, int dim, float* out_eff_rank, float* out_sigma_max) {
    return atlas::kernels::ttt_spectral_metrics(mat, dim, out_eff_rank, out_sigma_max);
}

int cpp23_ttt_adapt_step(
    const float* x, const float* theta_k, const float* theta_v, const float* theta_q,
    float* w_t, int n_rows, int d_in, int d_hidden, float lr, float weight_decay,
    float lambda_iso, float* out_loss, float* out_grad_norm, float* out_z, float eps
) {
    return atlas::kernels::ttt_adapt_step(x, theta_k, theta_v, theta_q, w_t, n_rows, d_in, d_hidden, lr, weight_decay, lambda_iso, out_loss, out_grad_norm, out_z, eps);
}

int cpp23_latent_mcts_search(
    const float* s0, const float* c_star, const float* actions,
    const float* action_hazards, const float* action_epistemic_priors,
    const float* w_s, const float* w_a, const float* bias,
    int n_actions, int n_sims, int max_depth,
    float c_puct, float gamma, float w_prag, float w_haz, float w_epist,
    int* out_best_policy, int* out_policy_len, float* out_action_probs,
    float* out_g_total, float* out_pragmatic_risk, float* out_hazard_cost, float* out_epistemic_gain
) {
    return atlas::kernels::latent_mcts_search(
        s0, c_star, actions, action_hazards, action_epistemic_priors, w_s, w_a, bias,
        n_actions, n_sims, max_depth, c_puct, gamma, w_prag, w_haz, w_epist,
        out_best_policy, out_policy_len, out_action_probs,
        out_g_total, out_pragmatic_risk, out_hazard_cost, out_epistemic_gain
    );
}

int cpp23_sphere_riemannian_exp(
    const double* s, const double* v, double step_scale, double* out, int d, int clamp_half_pi
) {
    return atlas::kernels::sphere_riemannian_exp_f64(s, v, step_scale, out, d, clamp_half_pi != 0) ? 0 : -1;
}

int cpp23_sphere_riemannian_log(
    const double* s, const double* s_prime, double* out, int d
) {
    return atlas::kernels::sphere_riemannian_log_f64(s, s_prime, out, d) ? 0 : -1;
}

int cpp23_sphere_parallel_transport(
    const double* s, const double* s_prime, const double* v, double* out, int d
) {
    return atlas::kernels::sphere_parallel_transport_f64(s, s_prime, v, out, d) ? 0 : -1;
}

int cpp23_notears_gram_f64(
    const double* z_prev, const double* z_curr, int n_steps, int dim,
    double* out_cxx, double* out_cxy
) {
    return atlas::kernels::notears_gram_f64(z_prev, z_curr, n_steps, dim, out_cxx, out_cxy);
}

int cpp23_notears_causal_discover(
    const double* z_prev, const double* z_curr, const double* te_prior,
    int n_steps, int dim, double lambda_l1, int max_iter, double tau_te,
    double* out_w, double* out_h, double* out_te
) {
    return atlas::kernels::notears_causal_discover(
        z_prev, z_curr, te_prior, n_steps, dim, lambda_l1, max_iter, tau_te,
        out_w, out_h, out_te
    );
}

int cpp23_stiefel_tangent_project_and_retract(
    const double* p, const double* g, double* out_p,
    int n, int p_dim, double step_size
) {
    return atlas::kernels::stiefel_tangent_project_and_retract(p, g, out_p, n, p_dim, step_size);
}

// V324 (P1-4): eksponencja macierzy NOTEARS jako mierzalny kontrakt (test vs scipy).
double cpp23_notears_expm_trace_minus_dim(const double* w, int dim) {
    if (!w || dim <= 0 || dim > 512) return -1.0;
    std::vector<float> work_m(dim * dim, 0.0f), work_e(dim * dim, 0.0f),
        work_curr(dim * dim, 0.0f), work_next(dim * dim, 0.0f);
    return atlas::kernels::matrix_exp_trace_and_grad(w, dim, nullptr, work_m, work_e, work_curr, work_next);
}

int cpp23_stiefel_project_batch(
    const float* x, const float* w1, const float* w2, float* out_y,
    int n_rows, int d_in, int d_mid, int d_out, int* out_degenerate
) {
    return atlas::kernels::stiefel_project_batch(x, w1, w2, out_y, n_rows, d_in, d_mid, d_out, out_degenerate);
}

int cpp23_soa_tensor_fuse(
    int n,
    const float* raw_bm25,
    const float* raw_dense,
    const float* raw_ppr,
    const uint8_t* channel_mask,
    const float* confidences,
    const float* cpof_severities,
    const int* token_counts,
    const float* vectors,
    int d_vec,
    const float* jepa_pred,
    int d_jepa,
    float jepa_divergence,
    float regime_mult,
    const float* ttt_proto,
    int d_ttt,
    const float* channel_weights,
    const float* pi_mult,
    int token_budget,
    float* out_fused_scores,
    float* out_b_jepa,
    float* out_b_ttt,
    float* out_cpof_pen,
    float* out_delta_syn,
    float* out_platt_dense,
    int* out_winner_indices,
    int* out_winner_count,
    const float* vectors_jepa,
    int d_vec_jepa,
    const float* vectors_ttt,
    int d_vec_ttt
) {
    return atlas::kernels::soa_tensor_fuse(
        n, raw_bm25, raw_dense, raw_ppr, channel_mask, confidences, cpof_severities,
        token_counts, vectors, d_vec, jepa_pred, d_jepa, jepa_divergence, regime_mult,
        ttt_proto, d_ttt, channel_weights, pi_mult, token_budget,
        out_fused_scores, out_b_jepa, out_b_ttt, out_cpof_pen, out_delta_syn,
        out_platt_dense, out_winner_indices, out_winner_count,
        vectors_jepa, d_vec_jepa, vectors_ttt, d_vec_ttt
    );
}

} // extern "C"
