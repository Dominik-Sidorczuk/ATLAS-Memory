// V271: Hierarchical JEPA, Modern Hopfield & TTT Kernels (-std=c++23).
#pragma once
#include <mdspan>
#include <cmath>
#include <numbers>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include "atlas_constants.hpp"
#include "riemannian_entropy_ops.hpp"

namespace atlas::kernels {

inline int ttt_adapt_and_forward(
    const float* __restrict__ x, const float* __restrict__ theta_q, float* __restrict__ w_t,
    float* __restrict__ out_y, int n_rows, int d_in, int d_hidden, float lr, float eps
) {
    (void)lr;
    if (!x || !theta_q || !w_t || !out_y || n_rows <= 0 || d_in <= 0 || d_hidden <= 0) return -1;
    std::vector<float> q(d_hidden, 0.0f), u(d_hidden, 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        const float* __restrict__ x_row = x + static_cast<size_t>(r) * d_in;
        std::fill(q.begin(), q.end(), 0.0f);
        for (int k = 0; k < d_in; ++k) {
            const float x_rk = x_row[k];
            const float* __restrict__ tq_row = theta_q + static_cast<size_t>(k) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) {
                q[j] += x_rk * tq_row[j];
            }
        }
        std::copy(q.begin(), q.end(), u.begin());
        for (int k = 0; k < d_hidden; ++k) {
            const float qk = q[k];
            const float* __restrict__ w_row = w_t + static_cast<size_t>(k) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) {
                u[j] += qk * w_row[j];
            }
        }
        float mean = 0.0f;
        for (int j = 0; j < d_hidden; ++j) mean += u[j];
        mean /= static_cast<float>(d_hidden);
        float var = 0.0f;
        for (int j = 0; j < d_hidden; ++j) {
            float diff = u[j] - mean;
            var += diff * diff;
        }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(d_hidden) + eps);
        float* __restrict__ y_row = out_y + static_cast<size_t>(r) * d_hidden;
        for (int j = 0; j < d_hidden; ++j) y_row[j] = (u[j] - mean) * inv_std;
    }

    ttt_clamp_spectral_radius(w_t, d_hidden, atlas::constants::kTttSpectralRadiusCap);
    return 0;
}

inline int jepa_vicreg_step(
    const float* __restrict__ s_t, const float* __restrict__ a_t,
    const float* __restrict__ w_s, const float* __restrict__ w_a,
    const float* __restrict__ bias, const float* __restrict__ w_val,
    float* __restrict__ next_s, float* __restrict__ out_reward,
    float* __restrict__ out_uncertainty, int d_state, int d_action, float alpha_res, float eps
) {
    (void)eps;
    if (!s_t || !a_t || !w_s || !w_a || !bias || !w_val || !next_s || d_state <= 0 || d_action <= 0) return -1;
    float raw_stack[64], h_stack[64];
    std::vector<float> raw_heap, h_heap;
    float* __restrict__ raw = (d_state <= 64) ? raw_stack : (raw_heap.resize(static_cast<size_t>(d_state)), raw_heap.data());
    float* __restrict__ h = (d_state <= 64) ? h_stack : (h_heap.resize(static_cast<size_t>(d_state)), h_heap.data());
    for (int j = 0; j < d_state; ++j) raw[j] = bias[j];
    for (int k = 0; k < d_state; ++k) {
        const float sk = s_t[k];
        const float* __restrict__ ws_row = w_s + static_cast<size_t>(k) * d_state;
        for (int j = 0; j < d_state; ++j) raw[j] += sk * ws_row[j];
    }
    for (int k = 0; k < d_action; ++k) {
        const float ak = a_t[k];
        const float* __restrict__ wa_row = w_a + static_cast<size_t>(k) * d_state;
        for (int j = 0; j < d_state; ++j) raw[j] += ak * wa_row[j];
    }
    for (int j = 0; j < d_state; ++j) {
        h[j] = std::tanh(raw[j]);
    }
    // V325 (Pillar 2): Riemannian tangent projection + geodesic exp map on S^{d-1}
    // with continuous-time leaky geodesic horizon tau(alpha_res) = -ln(1 - alpha_res).
    const float tau = geodesic_leaky_step(alpha_res);
    sphere_riemannian_exp(s_t, h, tau, next_s, d_state, true);

    float reward = 0.0f;
    for (int j = 0; j < d_state; ++j) {
        reward += next_s[j] * w_val[j];
    }
    if (out_reward) *out_reward = reward;
    float h_nats = 0.0f, h_norm = 0.0f;
    shannon_entropy_and_norm(h, d_state, h_nats, h_norm);
    if (out_uncertainty) *out_uncertainty = h_norm;
    return 0;
}

inline int hierarchical_jepa_step(
    const float* s0, const float* s1, const float* s2, const float* a_t,
    const float* w_s, const float* w_a, const float* bias, const float* w_val,
    float* next_s0, float* next_s1, float* next_s2, float* out_f_hier,
    float* out_reward, float* out_uncertainty,
    int d_state, int d_action, float alpha_res, float eps,
    float kappa1 = 0.15f, float kappa2 = 0.08f, float alpha1 = 0.125f, float alpha2 = 0.0f
) {
    if (!s0 || !s1 || !s2 || !a_t || !w_s || !w_a || !bias || !w_val ||
        !next_s0 || !next_s1 || !next_s2 || d_state <= 0 || d_action <= 0) return -1;

    double s_tot = 0.0;
    for (int j = 0; j < d_state; ++j) {
        s_tot += static_cast<double>(s0[j]) * s0[j] + static_cast<double>(s1[j]) * s1[j] + static_cast<double>(s2[j]) * s2[j];
    }
    if (!(s_tot > 1e-24)) return -2;

    float cand_s0_stack[64], prior_dir_stack[64], next_s2_pt_stack[64];
    std::vector<float> cand_s0_heap, prior_dir_heap, next_s2_pt_heap;
    float* __restrict__ cand_s0 = (d_state <= 64) ? cand_s0_stack : (cand_s0_heap.resize(static_cast<size_t>(d_state)), cand_s0_heap.data());
    float* __restrict__ prior_dir = (d_state <= 64) ? prior_dir_stack : (prior_dir_heap.resize(static_cast<size_t>(d_state)), prior_dir_heap.data());
    float* __restrict__ next_s2_pt = (d_state <= 64) ? next_s2_pt_stack : (next_s2_pt_heap.resize(static_cast<size_t>(d_state)), next_s2_pt_heap.data());

    float unc_local = 0.0f;
    int rc = jepa_vicreg_step(s0, a_t, w_s, w_a, bias, w_val, cand_s0, nullptr, &unc_local, d_state, d_action, alpha_res, eps);
    if (rc != 0) return rc;
    if (out_uncertainty) *out_uncertainty = unc_local;

    // V325 (Pillar 2): Top-down manifold pull via Riemannian exponential map on S^{d-1}.
    for (int j = 0; j < d_state; ++j) {
        prior_dir[j] = kappa1 * s1[j] + kappa2 * s2[j];
    }
    if (!sphere_riemannian_exp(cand_s0, prior_dir, 1.0f, next_s0, d_state, true)) return -2;
    if (out_reward) {
        float rew = 0.0f;
        for (int j = 0; j < d_state; ++j) rew += next_s0[j] * w_val[j];
        *out_reward = rew;
    }

    const float tau1 = 8.0f, inv_tau1 = 1.0f / tau1;
    const float rate1 = (alpha1 > 0.0f) ? alpha1 : inv_tau1;
    if (!sphere_geodesic_slerp(s1, next_s0, rate1, next_s1, d_state)) return -2;

    // V344b: Parallel-transport tau1 displacement tangent from s1 -> s2 and blend geodesically (matching Python).
    double s1_stack[64], s2_stack[64], ns1_stack[64], v1_stack[64], v2_stack[64], ns2_pt_d_stack[64];
    std::vector<double> s1_heap, s2_heap, ns1_heap, v1_heap, v2_heap, ns2_pt_d_heap;
    double* __restrict__ s1_d = (d_state <= 64) ? s1_stack : (s1_heap.resize(static_cast<size_t>(d_state)), s1_heap.data());
    double* __restrict__ s2_d = (d_state <= 64) ? s2_stack : (s2_heap.resize(static_cast<size_t>(d_state)), s2_heap.data());
    double* __restrict__ ns1_d = (d_state <= 64) ? ns1_stack : (ns1_heap.resize(static_cast<size_t>(d_state)), ns1_heap.data());
    double* __restrict__ v1_tan = (d_state <= 64) ? v1_stack : (v1_heap.resize(static_cast<size_t>(d_state)), v1_heap.data());
    double* __restrict__ v2_tr = (d_state <= 64) ? v2_stack : (v2_heap.resize(static_cast<size_t>(d_state)), v2_heap.data());
    double* __restrict__ ns2_pt_d = (d_state <= 64) ? ns2_pt_d_stack : (ns2_pt_d_heap.resize(static_cast<size_t>(d_state)), ns2_pt_d_heap.data());

    for (int j = 0; j < d_state; ++j) {
        s1_d[j] = static_cast<double>(s1[j]);
        s2_d[j] = static_cast<double>(s2[j]);
        ns1_d[j] = static_cast<double>(next_s1[j]);
    }
    if (sphere_riemannian_log_f64(s1_d, ns1_d, v1_tan, d_state)
        && sphere_parallel_transport_f64(s1_d, s2_d, v1_tan, v2_tr, d_state)
        && sphere_riemannian_exp_f64(s2_d, v2_tr, 0.25, ns2_pt_d, d_state, false)) {
        for (int j = 0; j < d_state; ++j) next_s2_pt[j] = static_cast<float>(ns2_pt_d[j]);
        const float tau2 = 64.0f, inv_tau2 = 1.0f / tau2;
        const float rate2 = (alpha2 > 0.0f) ? alpha2 : inv_tau2;
        if (!sphere_geodesic_slerp(next_s2_pt, next_s1, rate2, next_s2, d_state)) return -2;
    } else {
        const float tau2 = 64.0f, inv_tau2 = 1.0f / tau2;
        const float rate2 = (alpha2 > 0.0f) ? alpha2 : inv_tau2;
        if (!sphere_geodesic_slerp(s2, next_s1, rate2, next_s2, d_state)) return -2;
    }

    // V325 (Pillar 1A): Information-theoretic F_hier strictly in nats:
    // F_hier = H(p) [nats] + 2*kappa_01*sin^2(d_S(s0, s1)/2) + 2*kappa_12*sin^2(d_S(s1, s2)/2)
    const double h_nats = static_cast<double>(unc_local) * std::log(static_cast<double>(std::max(2, d_state)));
    const double d01 = sphere_geodesic_distance(next_s0, next_s1, d_state);
    const double d12 = sphere_geodesic_distance(next_s1, next_s2, d_state);
    const double sin01 = std::sin(0.5 * d01);
    const double sin12 = std::sin(0.5 * d12);
    const double kl_01 = 2.0 * 1.0 * (sin01 * sin01);
    const double kl_12 = 2.0 * 0.5 * (sin12 * sin12);
    if (out_f_hier) *out_f_hier = static_cast<float>(std::max(0.0, h_nats + kl_01 + kl_12));
    return 0;
}

inline int hopfield_retrieve(
    const float* __restrict__ memory_matrix, const float* __restrict__ query,
    float* __restrict__ out_retrieved, float* __restrict__ out_energy,
    int k_mem, int dim, float beta, float alpha_hop
) {
    if (!query || !out_retrieved || dim <= 0) return -1;
    const float eps = 1e-12f;
    float z_norm_sq = 0.0f;
    for (int j = 0; j < dim; ++j) z_norm_sq += query[j] * query[j];
    if (!(z_norm_sq > 0.0f)) return -2;  // V324 (P1-5): dokladnie-zerowe zapytanie -> fail-fast
    float inv_znorm = 1.0f / std::sqrt(z_norm_sq);
    float z_unit_stack[64];
    std::vector<float> z_unit_heap;
    float* __restrict__ z_unit = (dim <= 64) ? z_unit_stack : (z_unit_heap.resize(static_cast<size_t>(dim)), z_unit_heap.data());
    for (int j = 0; j < dim; ++j) z_unit[j] = query[j] * inv_znorm;

    if (!memory_matrix || k_mem <= 0) {
        for (int j = 0; j < dim; ++j) out_retrieved[j] = z_unit[j];
        if (out_energy) *out_energy = 0.0f;
        return 0;
    }

    // V325 (Pillar 4B): Auto-scale beta by latent dim & pattern capacity when sentinel beta < 0.
    // Explicit beta >= 0 is preserved verbatim for exact LSE oracle compatibility.
    const float eff_beta = (beta < 0.0f) ? hopfield_auto_beta(dim, k_mem) : beta;

    float logits_stack[64];
    float weights_stack[64];
    float retrieved_stack[64];
    std::vector<float> logits_heap;
    std::vector<float> weights_heap;
    std::vector<float> retrieved_heap;
    float* __restrict__ logits = (k_mem <= 64) ? logits_stack : (logits_heap.resize(static_cast<size_t>(k_mem)), logits_heap.data());
    float* __restrict__ weights = (k_mem <= 64) ? weights_stack : (weights_heap.resize(static_cast<size_t>(k_mem)), weights_heap.data());
    float* __restrict__ retrieved = (dim <= 64) ? retrieved_stack : (retrieved_heap.resize(static_cast<size_t>(dim)), retrieved_heap.data());
    std::fill(retrieved, retrieved + dim, 0.0f);

    float max_logit = -1e30f;
    double dot_sum = 0.0;
    for (int i = 0; i < k_mem; ++i) {
        const float* __restrict__ m_row = memory_matrix + static_cast<size_t>(i) * dim;
        float dot = 0.0f;
        for (int j = 0; j < dim; ++j) dot += m_row[j] * z_unit[j];
        dot_sum += static_cast<double>(dot);
        float val = eff_beta * dot;
        logits[i] = val;
        if (val > max_logit) max_logit = val;
    }
    float sum_exp = 0.0f;
    for (int i = 0; i < k_mem; ++i) {
        float e = std::exp(logits[i] - max_logit);
        weights[i] = e;
        sum_exp += e;
    }
    float inv_sum = 1.0f / std::max(sum_exp, eps);
    for (int i = 0; i < k_mem; ++i) weights[i] *= inv_sum;

    for (int i = 0; i < k_mem; ++i) {
        const float wi = weights[i];
        const float* __restrict__ m_row = memory_matrix + static_cast<size_t>(i) * dim;
        for (int j = 0; j < dim; ++j) retrieved[j] += wi * m_row[j];
    }

    float sum_sq = 0.0f;
    const float one_minus_alpha = 1.0f - alpha_hop;
    for (int j = 0; j < dim; ++j) {
        float zr = one_minus_alpha * z_unit[j] + alpha_hop * retrieved[j];
        retrieved[j] = zr;
        sum_sq += zr * zr;
    }
    float inv_norm = 1.0f / std::max(std::sqrt(sum_sq), eps);
    for (int j = 0; j < dim; ++j) out_retrieved[j] = retrieved[j] * inv_norm;

    if (out_energy) {
        double lse;
        if (eff_beta < 1e-8f) {
            lse = dot_sum / static_cast<double>(k_mem);
        } else {
            double avg_exp = std::max(static_cast<double>(sum_exp) / static_cast<double>(k_mem), static_cast<double>(eps));
            lse = (static_cast<double>(max_logit) + std::log(avg_exp)) / static_cast<double>(eff_beta);
        }
        *out_energy = static_cast<float>(std::clamp(0.5 * (1.0 - lse), 0.0, 1.0));
    }
    return 0;
}

inline int knapsack_01_dp(
    const float* __restrict__ values, const int* __restrict__ weights, int n_items,
    int budget, int* __restrict__ selected_indices, int* __restrict__ selected_count
) {
    if (n_items <= 0 || budget <= 0 || !selected_count || !selected_indices) {
        if (selected_count) *selected_count = 0;
        return 0;
    }
    if (budget <= 8192) {
        const size_t stride = static_cast<size_t>(budget) + 1;
        std::vector<float> dp(stride, 0.0f);
        std::vector<uint8_t> keep(static_cast<size_t>(n_items) * stride, 0U);
        for (int i = 0; i < n_items; ++i) {
            const float v = values[i];
            const int w = weights[i];
            if (w <= 0 || w > budget || !(v > 0.0f)) continue;
            uint8_t* __restrict__ keep_row = keep.data() + static_cast<size_t>(i) * stride;
            for (int b = budget; b >= w; --b) {
                const float cand = dp[b - w] + v;
                if (cand > dp[b]) {
                    dp[b] = cand;
                    keep_row[b] = 1U;
                }
            }
        }
        int count = 0;
        int b_rem = budget;
        for (int i = n_items - 1; i >= 0; --i) {
            if (keep[static_cast<size_t>(i) * stride + static_cast<size_t>(b_rem)]) {
                selected_indices[count++] = i;
                b_rem -= weights[i];
            }
        }
        std::reverse(selected_indices, selected_indices + count);
        *selected_count = count;
        return 0;
    }

    // V325 (Pillar 5B): Ibarra-Kim value-scaled FPTAS for large budgets > 8192 -> (1 - eps) OPT.
    std::vector<int> fit_idx;
    fit_idx.reserve(static_cast<size_t>(n_items));
    double v_max = 0.0;
    for (int i = 0; i < n_items; ++i) {
        if (weights[i] > 0 && weights[i] <= budget && values[i] > 0.0f) {
            fit_idx.push_back(i);
            if (static_cast<double>(values[i]) > v_max) v_max = static_cast<double>(values[i]);
        }
    }
    const int m = static_cast<int>(fit_idx.size());
    if (m == 0 || !(v_max > 0.0)) {
        *selected_count = 0;
        return 0;
    }
    if (m <= 48) {
        const double eps_fptas = 0.02;
        const double scale_k = std::max(1e-12, (eps_fptas * v_max) / static_cast<double>(m));
        std::vector<int> v_scaled(static_cast<size_t>(m));
        int v_tot = 0;
        for (int k = 0; k < m; ++k) {
            const int vs = std::max(1, static_cast<int>(std::floor(static_cast<double>(values[fit_idx[static_cast<size_t>(k)]]) / scale_k)));
            v_scaled[static_cast<size_t>(k)] = vs;
            v_tot += vs;
        }
        const int inf_w = budget + 1;
        const size_t v_stride = static_cast<size_t>(v_tot) + 1;
        std::vector<int> dp_w(v_stride, inf_w);
        dp_w[0] = 0;
        std::vector<uint8_t> keep_v(static_cast<size_t>(m) * v_stride, 0U);
        for (int k = 0; k < m; ++k) {
            const int vs = v_scaled[static_cast<size_t>(k)];
            const int wi = weights[fit_idx[static_cast<size_t>(k)]];
            uint8_t* __restrict__ krow = keep_v.data() + static_cast<size_t>(k) * v_stride;
            for (int u = v_tot; u >= vs; --u) {
                const int prev = dp_w[static_cast<size_t>(u - vs)];
                if (prev <= budget - wi && prev + wi < dp_w[static_cast<size_t>(u)]) {
                    dp_w[static_cast<size_t>(u)] = prev + wi;
                    krow[static_cast<size_t>(u)] = 1U;
                }
            }
        }
        int best_u = 0;
        for (int u = v_tot; u >= 0; --u) {
            if (dp_w[static_cast<size_t>(u)] <= budget) {
                best_u = u;
                break;
            }
        }
        int count = 0;
        int u_rem = best_u;
        for (int k = m - 1; k >= 0; --k) {
            if (u_rem >= v_scaled[static_cast<size_t>(k)] && keep_v[static_cast<size_t>(k) * v_stride + static_cast<size_t>(u_rem)]) {
                selected_indices[count++] = fit_idx[static_cast<size_t>(k)];
                u_rem -= v_scaled[static_cast<size_t>(k)];
            }
        }
        std::reverse(selected_indices, selected_indices + count);
        *selected_count = count;
        return 0;
    }

    // Large-N + large-budget fallback: conservative quantized 0/1 DP (B_q = 4096, weights rounded UP).
    constexpr int kBq = 4096;
    const size_t q_stride = static_cast<size_t>(kBq) + 1;
    std::vector<float> dp_q(q_stride, 0.0f);
    std::vector<uint8_t> keep_q(static_cast<size_t>(m) * q_stride, 0U);
    std::vector<int> w_q(static_cast<size_t>(m));
    for (int k = 0; k < m; ++k) {
        const int idx = fit_idx[static_cast<size_t>(k)];
        const int wi = weights[idx];
        const int wq = std::clamp(
            static_cast<int>(std::ceil(static_cast<double>(wi) * kBq / static_cast<double>(budget))),
            1, kBq
        );
        w_q[static_cast<size_t>(k)] = wq;
        const float val = values[idx];
        uint8_t* __restrict__ krow = keep_q.data() + static_cast<size_t>(k) * q_stride;
        for (int b = kBq; b >= wq; --b) {
            const float cand = dp_q[static_cast<size_t>(b - wq)] + val;
            if (cand > dp_q[static_cast<size_t>(b)]) {
                dp_q[static_cast<size_t>(b)] = cand;
                krow[static_cast<size_t>(b)] = 1U;
            }
        }
    }
    int count = 0;
    int q_rem = kBq;
    for (int k = m - 1; k >= 0; --k) {
        const int wq = w_q[static_cast<size_t>(k)];
        if (wq <= q_rem && keep_q[static_cast<size_t>(k) * q_stride + static_cast<size_t>(q_rem)]) {
            selected_indices[count++] = fit_idx[static_cast<size_t>(k)];
            q_rem -= wq;
        }
    }
    std::reverse(selected_indices, selected_indices + count);
    *selected_count = count;
    return 0;
}

inline int vector_whiten(
    const float* in_vec, const float* mu, const float* top_components, float* out_vec,
    int dim, int k_components, float eps
) {
    if (!in_vec || !mu || !top_components || !out_vec || dim <= 0 || k_components < 0) return -1;
    std::vector<float> qc(dim, 0.0f);
    for (int j = 0; j < dim; ++j) qc[j] = in_vec[j] - mu[j];
    for (int k = 0; k < k_components; ++k) {
        float alpha = 0.0f;
        for (int j = 0; j < dim; ++j) alpha += qc[j] * top_components[k * dim + j];
        for (int j = 0; j < dim; ++j) qc[j] -= alpha * top_components[k * dim + j];
    }
    float sum_sq = 0.0f;
    for (int j = 0; j < dim; ++j) sum_sq += qc[j] * qc[j];
    float norm = std::sqrt(sum_sq) + eps;
    for (int j = 0; j < dim; ++j) out_vec[j] = qc[j] / norm;
    return 0;
}

inline int dbsf_fuse(const float* vec_scores, const float* graph_scores, float* out_fused, int n, float w_vec, float w_graph) {
    if (!vec_scores || !graph_scores || !out_fused || n <= 0) return -1;
    for (int i = 0; i < n; ++i) out_fused[i] = w_vec * vec_scores[i] + w_graph * graph_scores[i];
    return 0;
}

inline int ttt_spectral_metrics(const float* __restrict__ mat, int dim, float* __restrict__ out_eff_rank, float* __restrict__ out_sigma_max) {
    if (!mat || dim <= 0 || !out_eff_rank || !out_sigma_max) return -1;
    std::vector<double> G(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0);
    for (int k = 0; k < dim; ++k) {
        const float* __restrict__ m_row = mat + static_cast<size_t>(k) * dim;
        for (int i = 0; i < dim; ++i) {
            const double m_ki = static_cast<double>(m_row[i]);
            double* __restrict__ g_row = G.data() + static_cast<size_t>(i) * dim;
            for (int j = i; j < dim; ++j) {
                g_row[j] += m_ki * static_cast<double>(m_row[j]);
            }
        }
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < i; ++j) {
            G[static_cast<size_t>(i) * dim + j] = G[static_cast<size_t>(j) * dim + i];
        }
    }

    double trace = 0.0;
    for (int i = 0; i < dim; ++i) trace += G[static_cast<size_t>(i) * dim + i];
    const double tol = 1e-13 * std::max(trace, 1.0);

    for (int sweep = 0; sweep < 35; ++sweep) {
        double off_diag = 0.0;
        for (int p = 0; p < dim - 1; ++p) {
            for (int q = p + 1; q < dim; ++q) {
                const double g_pq = G[static_cast<size_t>(p) * dim + q];
                off_diag += g_pq * g_pq;
                if (std::abs(g_pq) <= 1e-15 * std::max(trace, 1.0)) continue;

                const double g_pp = G[static_cast<size_t>(p) * dim + p];
                const double g_qq = G[static_cast<size_t>(q) * dim + q];
                const double tau = (g_qq - g_pp) / (2.0 * g_pq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                G[static_cast<size_t>(p) * dim + p] = g_pp - t * g_pq;
                G[static_cast<size_t>(q) * dim + q] = g_qq + t * g_pq;
                G[static_cast<size_t>(p) * dim + q] = 0.0;
                G[static_cast<size_t>(q) * dim + p] = 0.0;

                for (int r = 0; r < dim; ++r) {
                    if (r == p || r == q) continue;
                    const double g_rp = G[static_cast<size_t>(r) * dim + p];
                    const double g_rq = G[static_cast<size_t>(r) * dim + q];
                    const double new_rp = c * g_rp - s * g_rq;
                    const double new_rq = s * g_rp + c * g_rq;
                    G[static_cast<size_t>(r) * dim + p] = new_rp;
                    G[static_cast<size_t>(p) * dim + r] = new_rp;
                    G[static_cast<size_t>(r) * dim + q] = new_rq;
                    G[static_cast<size_t>(q) * dim + r] = new_rq;
                }
            }
        }
        if (std::sqrt(2.0 * off_diag) <= tol) break;
    }

    double sum_sigma = 0.0;
    double max_sigma = 0.0;
    std::vector<double> sigmas(dim, 0.0);
    for (int i = 0; i < dim; ++i) {
        double lam = G[static_cast<size_t>(i) * dim + i];
        double sig = (lam > 0.0) ? std::sqrt(lam) : 0.0;
        sigmas[i] = sig;
        sum_sigma += sig;
        if (sig > max_sigma) max_sigma = sig;
    }
    *out_sigma_max = static_cast<float>(max_sigma);
    if (sum_sigma < 1e-12) {
        *out_eff_rank = 1.0f;
        return 0;
    }
    double entropy = 0.0;
    for (int i = 0; i < dim; ++i) {
        double p = sigmas[i] / sum_sigma;
        if (p > 1e-15) entropy -= p * std::log(p);
    }
    *out_eff_rank = static_cast<float>(std::exp(entropy));
    return 0;
}

inline int ttt_adapt_step(
    const float* __restrict__ x, const float* __restrict__ theta_k,
    const float* __restrict__ theta_v, const float* __restrict__ theta_q,
    float* __restrict__ w_t, int n_rows, int d_in, int d_hidden, float lr, float weight_decay,
    float lambda_iso, float* __restrict__ out_loss, float* __restrict__ out_grad_norm,
    float* __restrict__ out_z, float eps
) {
    if (!x || !theta_k || !theta_v || !theta_q || !w_t || n_rows <= 0 || d_in <= 0 || d_hidden <= 0) return -1;
    std::mdspan<float, std::dextents<size_t, 2>> w_span(w_t, d_hidden, d_hidden);

    std::vector<float> k(static_cast<size_t>(n_rows) * d_hidden, 0.0f);
    std::vector<float> v(static_cast<size_t>(n_rows) * d_hidden, 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        const float* __restrict__ x_row = x + static_cast<size_t>(r) * d_in;
        float* __restrict__ k_row = k.data() + static_cast<size_t>(r) * d_hidden;
        float* __restrict__ v_row = v.data() + static_cast<size_t>(r) * d_hidden;
        for (int c = 0; c < d_in; ++c) {
            const float x_rc = x_row[c];
            const float* __restrict__ tk_row = theta_k + static_cast<size_t>(c) * d_hidden;
            const float* __restrict__ tv_row = theta_v + static_cast<size_t>(c) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) {
                k_row[j] += x_rc * tk_row[j];
                v_row[j] += x_rc * tv_row[j];
            }
        }
    }

    std::vector<float> u(static_cast<size_t>(n_rows) * d_hidden, 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        const float* __restrict__ k_row = k.data() + static_cast<size_t>(r) * d_hidden;
        float* __restrict__ u_row = u.data() + static_cast<size_t>(r) * d_hidden;
        std::copy(k_row, k_row + d_hidden, u_row);
        for (int c = 0; c < d_hidden; ++c) {
            const float k_rc = k_row[c];
            const float* __restrict__ w_row = w_t + static_cast<size_t>(c) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) u_row[j] += k_rc * w_row[j];
        }
    }

    float l_recon = 0.0f;
    std::vector<float> y(n_rows * d_hidden, 0.0f), v_norm(n_rows * d_hidden, 0.0f), std_u(n_rows, 1.0f);
    for (int r = 0; r < n_rows; ++r) {
        float mean_u = 0.0f, mean_v = 0.0f;
        for (int j = 0; j < d_hidden; ++j) { mean_u += u[r * d_hidden + j]; mean_v += v[r * d_hidden + j]; }
        mean_u /= d_hidden; mean_v /= d_hidden;
        float var_u = 0.0f, var_v = 0.0f;
        for (int j = 0; j < d_hidden; ++j) {
            float du = u[r * d_hidden + j] - mean_u, dv = v[r * d_hidden + j] - mean_v;
            var_u += du * du; var_v += dv * dv;
        }
        float su = std::sqrt(var_u / d_hidden + eps), sv = std::sqrt(var_v / d_hidden + eps);
        std_u[r] = su; float e_sum_sq = 0.0f;
        for (int j = 0; j < d_hidden; ++j) {
            float yj = (u[r * d_hidden + j] - mean_u) / su, vj = (v[r * d_hidden + j] - mean_v) / sv;
            y[r * d_hidden + j] = yj; v_norm[r * d_hidden + j] = vj;
            float err = yj - vj; e_sum_sq += err * err;
        }
        l_recon += 0.5f * (e_sum_sq / d_hidden);
    }
    l_recon /= n_rows;

    float l_iso = 0.0f;
    std::vector<float> A(d_hidden * d_hidden, 0.0f);
    for (int i = 0; i < d_hidden; ++i) {
        for (int j = 0; j < d_hidden; ++j) {
            float sum = 0.0f;
            for (int c = 0; c < d_hidden; ++c) sum += w_span[c, i] * w_span[c, j];
            float a = w_span[i, j] + w_span[j, i] + sum;
            A[i * d_hidden + j] = a; l_iso += a * a;
        }
    }
    l_iso *= (0.25f * lambda_iso);
    float total_loss = l_recon + l_iso;
    if (out_loss) *out_loss = total_loss;

    std::vector<float> delta(n_rows * d_hidden, 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        float mean_e = 0.0f, mean_ey = 0.0f;
        for (int j = 0; j < d_hidden; ++j) {
            float e = y[r * d_hidden + j] - v_norm[r * d_hidden + j];
            mean_e += e; mean_ey += e * y[r * d_hidden + j];
        }
        mean_e /= d_hidden; mean_ey /= d_hidden;
        float inv_std_n = 1.0f / (std_u[r] * (float)n_rows * (float)d_hidden);
        for (int j = 0; j < d_hidden; ++j) {
            float e = y[r * d_hidden + j] - v_norm[r * d_hidden + j];
            delta[r * d_hidden + j] = (e - mean_e - y[r * d_hidden + j] * mean_ey) * inv_std_n;
        }
    }

    std::vector<float> grad_w(static_cast<size_t>(d_hidden) * d_hidden, 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        const float* __restrict__ k_row = k.data() + static_cast<size_t>(r) * d_hidden;
        const float* __restrict__ d_row = delta.data() + static_cast<size_t>(r) * d_hidden;
        for (int i = 0; i < d_hidden; ++i) {
            const float ki = k_row[i];
            float* __restrict__ gw_row = grad_w.data() + static_cast<size_t>(i) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) gw_row[j] += ki * d_row[j];
        }
    }
    for (int i = 0; i < d_hidden; ++i) {
        float* __restrict__ gw_row = grad_w.data() + static_cast<size_t>(i) * d_hidden;
        const float* __restrict__ w_row = w_t + static_cast<size_t>(i) * d_hidden;
        const float* __restrict__ a_i = A.data() + static_cast<size_t>(i) * d_hidden;
        for (int j = 0; j < d_hidden; ++j) gw_row[j] += lambda_iso * a_i[j];
        for (int c = 0; c < d_hidden; ++c) {
            const float w_ic = lambda_iso * w_row[c];
            const float* __restrict__ a_c = A.data() + static_cast<size_t>(c) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) gw_row[j] += w_ic * a_c[j];
        }
    }
    float grad_norm_sq = 0.0f;
    for (size_t idx = 0; idx < grad_w.size(); ++idx) grad_norm_sq += grad_w[idx] * grad_w[idx];
    float grad_norm = std::sqrt(grad_norm_sq), eta_eff = lr * (1.0f + std::tanh(total_loss));
    if (out_grad_norm) *out_grad_norm = grad_norm;

    for (int i = 0; i < d_hidden; ++i) {
        for (int j = 0; j < d_hidden; ++j) {
            float w = w_span[i, j];
            w_span[i, j] = (1.0f - eta_eff * weight_decay) * w - eta_eff * grad_w[i * d_hidden + j];
        }
    }

    if (lr != 0.0f || weight_decay != 0.0f || lambda_iso != 0.0f) {
        ttt_clamp_spectral_radius(w_t, d_hidden, atlas::constants::kTttSpectralRadiusCap);
    }

    if (out_z) {
        std::vector<float> q(d_hidden, 0.0f), z_raw(d_hidden, 0.0f);
        for (int r = 0; r < n_rows; ++r) {
            const float* __restrict__ x_row = x + static_cast<size_t>(r) * d_in;
            std::fill(q.begin(), q.end(), 0.0f);
            for (int c = 0; c < d_in; ++c) {
                const float x_rc = x_row[c];
                const float* __restrict__ tq_row = theta_q + static_cast<size_t>(c) * d_hidden;
                for (int j = 0; j < d_hidden; ++j) q[j] += x_rc * tq_row[j];
            }
            std::copy(q.begin(), q.end(), z_raw.begin());
            for (int c = 0; c < d_hidden; ++c) {
                const float qc = q[c];
                const float* __restrict__ w_row = w_t + static_cast<size_t>(c) * d_hidden;
                for (int j = 0; j < d_hidden; ++j) z_raw[j] += qc * w_row[j];
            }
            float mean_z = 0.0f;
            for (int j = 0; j < d_hidden; ++j) mean_z += z_raw[j];
            mean_z /= static_cast<float>(d_hidden);
            float var_z = 0.0f;
            for (int j = 0; j < d_hidden; ++j) { float diff = z_raw[j] - mean_z; var_z += diff * diff; }
            float inv_sz = 1.0f / std::sqrt(var_z / static_cast<float>(d_hidden) + eps);
            float* __restrict__ z_out_row = out_z + static_cast<size_t>(r) * d_hidden;
            for (int j = 0; j < d_hidden; ++j) z_out_row[j] = (z_raw[j] - mean_z) * inv_sz;
        }
    }
    return 0;
}

} // namespace atlas::kernels
