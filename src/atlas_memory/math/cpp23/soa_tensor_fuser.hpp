// V278: Unified Zero-Copy SoA Tensor Fuser Kernel (-std=c++23).
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include "atlas_constants.hpp"

namespace atlas::kernels {

inline float platt_normalize_scalar(
    float v,
    float mu = atlas::constants::kPlattMu,
    float beta = atlas::constants::kPlattBeta
) noexcept {
    if (v <= atlas::constants::kPlattZeroFloor) return 0.0f;
    if (v < atlas::constants::kPlattHinge) {
        const float x_b = std::clamp(beta * (atlas::constants::kPlattHinge - mu), -40.0f, 40.0f);
        const float s_b = 1.0f / (1.0f + std::exp(-x_b));
        const float t = std::clamp(
            (v - atlas::constants::kPlattZeroFloor) / (atlas::constants::kPlattHinge - atlas::constants::kPlattZeroFloor),
            0.0f,
            1.0f
        );
        return (3.0f * t * t - 2.0f * t * t * t) * s_b;
    }
    const float x = std::clamp(beta * (v - mu), -40.0f, 40.0f);
    return 1.0f / (1.0f + std::exp(-x));
}

inline int soa_tensor_fuse(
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
    const float* vectors_jepa = nullptr,
    int d_vec_jepa = 0,
    const float* vectors_ttt = nullptr,
    int d_vec_ttt = 0
) {
    if (n <= 0 || !raw_bm25 || !raw_dense || !raw_ppr || !channel_mask || !confidences ||
        !cpof_severities || !token_counts || !channel_weights || !out_fused_scores ||
        !out_winner_indices || !out_winner_count) {
        if (out_winner_count) *out_winner_count = 0;
        return (n == 0) ? 0 : -1;
    }

    constexpr float kTaus[4] = {
        atlas::constants::kTauLex,
        atlas::constants::kTauDense,
        atlas::constants::kTauGraph,
        1.0f,
    };
    constexpr float kResonanceFloor = atlas::constants::kResonanceFloor;
    constexpr float kWinnerResonanceCosine = atlas::constants::kWinnerResonanceCosine;

    std::vector<float> S0(static_cast<size_t>(n));
    std::vector<float> S1(static_cast<size_t>(n));
    std::vector<float> S2(static_cast<size_t>(n));
    std::vector<float> S3(static_cast<size_t>(n));

    float min_s[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    float max_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    double sum_s[4] = {0.0, 0.0, 0.0, 0.0};

    for (int i = 0; i < n; ++i) {
        const float s0 = raw_bm25[i];
        const float s1 = platt_normalize_scalar(raw_dense[i]);
        const float s2 = raw_ppr[i];
        const float s3 = ((channel_mask[i] & 8U) != 0U) ? 1.0f : 0.0f;
        S0[i] = s0;
        S1[i] = s1;
        S2[i] = s2;
        S3[i] = s3;
        if (out_platt_dense) out_platt_dense[i] = s1;
        if (s0 < min_s[0]) min_s[0] = s0;
        if (s1 < min_s[1]) min_s[1] = s1;
        if (s2 < min_s[2]) min_s[2] = s2;
        if (s3 < min_s[3]) min_s[3] = s3;
        if (s0 > max_s[0]) max_s[0] = s0;
        if (s1 > max_s[1]) max_s[1] = s1;
        if (s2 > max_s[2]) max_s[2] = s2;
        if (s3 > max_s[3]) max_s[3] = s3;
        sum_s[0] += s0;
        sum_s[1] += s1;
        sum_s[2] += s2;
        sum_s[3] += s3;
    }

    // V325 (Pillar 5A): Adaptive scale-invariant entropy-precision weighting:
    //   pi_c = tanh(max_c / tau_c) * (1 - H_norm_c + 0.35)
    // Weakly-informative prior 0.35 preserves unanimous high-score consensus while rewarding sharp channels.
    const float* ch_ptrs[4] = {S0.data(), S1.data(), S2.data(), S3.data()};
    float w_eff[4];
    float w_ch_sum = 0.0f;
    float w_eff_sum = 0.0f;
    const double log_n = (n > 1) ? std::log(static_cast<double>(n)) : 1.0;
    std::vector<double> ch_probs(static_cast<size_t>(n));
    for (int c = 0; c < 4; ++c) {
        const float alpha_c = std::tanh(max_s[c] / kTaus[c]);
        float neg_ent_c = 0.0f;
        if (n <= 1) {
            neg_ent_c = (max_s[c] > 1e-9f) ? 1.0f : 0.0f;
        } else {
            const float span = max_s[c] - min_s[c];
            if (span > 1e-9f) {
                const float* sc = ch_ptrs[c];
                const double inv_span = 1.0 / static_cast<double>(span);
                double max_l = -1e30;
                for (int i = 0; i < n; ++i) {
                    const double s_tilde = static_cast<double>(sc[i] - min_s[c]) * inv_span;
                    const double l = 4.0 * s_tilde;
                    ch_probs[static_cast<size_t>(i)] = l;
                    if (l > max_l) max_l = l;
                }
                double sum_e = 0.0;
                for (int i = 0; i < n; ++i) {
                    const double e = std::exp(ch_probs[static_cast<size_t>(i)] - max_l);
                    ch_probs[static_cast<size_t>(i)] = e;
                    sum_e += e;
                }
                const double inv_sum_e = (sum_e > 1e-30) ? (1.0 / sum_e) : (1.0 / static_cast<double>(n));
                double h_c = 0.0;
                for (int i = 0; i < n; ++i) {
                    const double p = ch_probs[static_cast<size_t>(i)] * inv_sum_e;
                    if (p > 1e-30) h_c -= p * std::log(p);
                }
                const double h_norm = std::clamp(h_c / log_n, 0.0, 1.0);
                neg_ent_c = static_cast<float>(1.0 - h_norm);
            }
        }
        const float pi_c = alpha_c * (neg_ent_c + 0.35f);
        const float w_c = channel_weights[c];
        w_ch_sum += w_c;
        w_eff[c] = w_c * std::max(1e-6f, pi_c);
        w_eff_sum += w_eff[c];
    }
    if (w_eff_sum > 1e-9f) {
        const float scale = w_ch_sum / w_eff_sum;
        for (int c = 0; c < 4; ++c) w_eff[c] *= scale;
    }

    const float inv_n = 1.0f / static_cast<float>(n);
    const float mu[4] = {
        static_cast<float>(sum_s[0]) * inv_n,
        static_cast<float>(sum_s[1]) * inv_n,
        static_cast<float>(sum_s[2]) * inv_n,
        static_cast<float>(sum_s[3]) * inv_n,
    };
    double var_s[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i) {
        const double d0 = S0[i] - mu[0];
        const double d1 = S1[i] - mu[1];
        const double d2 = S2[i] - mu[2];
        const double d3 = S3[i] - mu[3];
        var_s[0] += d0 * d0;
        var_s[1] += d1 * d1;
        var_s[2] += d2 * d2;
        var_s[3] += d3 * d3;
    }
    float sigma_ch[4];
    float inv_denom[4];
    for (int c = 0; c < 4; ++c) {
        sigma_ch[c] = std::sqrt(static_cast<float>(var_s[c]) * inv_n);
        const float sig_mult = (c == 0) ? 3.0f : 6.0f;
        inv_denom[c] = 1.0f / (sig_mult * sigma_ch[c] + 1e-6f);
    }

    // Prepare unit JEPA & TTT prototypes (exact dim match OR orthogonal strided projection from d_vec)
    std::vector<float> jepa_unit;
    const bool use_jepa = ((vectors_jepa != nullptr && d_vec_jepa == d_jepa) || (vectors != nullptr && d_vec > 0)) && (jepa_pred != nullptr && d_jepa > 0);
    if (use_jepa) {
        double n2 = 0.0;
        for (int k = 0; k < d_jepa; ++k) n2 += static_cast<double>(jepa_pred[k]) * jepa_pred[k];
        if (n2 > 1e-18) {
            const float inv = static_cast<float>(1.0 / std::sqrt(n2));
            jepa_unit.resize(static_cast<size_t>(d_jepa));
            for (int k = 0; k < d_jepa; ++k) jepa_unit[k] = jepa_pred[k] * inv;
        }
    }
    const float jepa_scale = 0.15f * (1.0f + std::min(1.0f, 2.0f * jepa_divergence)) * regime_mult;

    std::vector<float> ttt_unit;
    const bool use_ttt = ((vectors_ttt != nullptr && d_vec_ttt == d_ttt) || (vectors != nullptr && d_vec > 0)) && (ttt_proto != nullptr && d_ttt > 0);
    if (use_ttt) {
        double n2 = 0.0;
        for (int k = 0; k < d_ttt; ++k) n2 += static_cast<double>(ttt_proto[k]) * ttt_proto[k];
        if (n2 > 1e-18) {
            const float inv = static_cast<float>(1.0 / std::sqrt(n2));
            ttt_unit.resize(static_cast<size_t>(d_ttt));
            for (int k = 0; k < d_ttt; ++k) ttt_unit[k] = ttt_proto[k] * inv;
        }
    }
    std::vector<float> fold_heap;

    auto cosine_with_proto = [&](const float* __restrict__ v, float inv_vn, const std::vector<float>& proto_unit) -> float {
        const int dp = static_cast<int>(proto_unit.size());
        if (dp == d_vec) {
            float dot = 0.0f;
            for (int k = 0; k < d_vec; ++k) dot += v[k] * proto_unit[k];
            return dot * inv_vn;
        }
        float fold_stack[256];
        float* __restrict__ fold = (dp <= 256)
            ? fold_stack
            : (fold_heap.resize(static_cast<size_t>(dp)), fold_heap.data());
        std::fill(fold, fold + dp, 0.0f);
        if (d_vec > dp) {
            for (int k = 0; k < d_vec; ++k) fold[k % dp] += v[k];
        } else {
            for (int k = 0; k < d_vec; ++k) fold[k] = v[k];
        }
        double fn2 = 0.0;
        float dot = 0.0f;
        for (int j = 0; j < dp; ++j) {
            const float fj = fold[j];
            fn2 += static_cast<double>(fj) * fj;
            dot += fj * proto_unit[j];
        }
        if (fn2 <= 1e-18) return 0.0f;
        return dot * static_cast<float>(1.0 / std::sqrt(fn2));
    };

    auto norm_ch = [&](float s_val, int c) noexcept -> float {
        if (s_val <= 1e-6f) return 0.0f;
        if (sigma_ch[c] < 1e-5f) return std::clamp(s_val, 0.0f, 1.0f);
        return std::clamp((s_val - mu[c]) * inv_denom[c] + 0.5f, 0.0f, 1.0f);
    };

    for (int i = 0; i < n; ++i) {
        const float st0 = norm_ch(S0[i], 0);
        float st1 = norm_ch(S1[i], 1);
        const float st2 = norm_ch(S2[i], 2);
        const float st3 = norm_ch(S3[i], 3);

        float g_dense = 1.0f;
        if (S0[i] <= 1e-6f && S2[i] <= 1e-6f && S3[i] <= 1e-6f) {
            const float td = std::clamp((raw_dense[i] - 0.14f) / 0.22f, 0.0f, 1.0f);
            g_dense = 0.35f + 0.65f * (td * td * (3.0f - 2.0f * td));
            st1 *= g_dense;
        }

        float s_base = st0 * w_eff[0] + st1 * w_eff[1] + st2 * w_eff[2] + st3 * w_eff[3];
        if (S0[i] >= 0.35f && (S1[i] >= 0.25f || S0[i] >= 0.50f)) {
            s_base += 0.10f * st0;
        }
        const bool is_grounded = (S0[i] > 1e-6f) || (raw_dense[i] >= kResonanceFloor) || (S2[i] > 1e-6f);

        float delta_syn = 0.0f;
        if (S1[i] > 1e-4f && S2[i] > 1e-4f) {
            delta_syn = 0.12f * std::sqrt(S1[i] * S2[i]);
        }
        const int ch_pop = std::popcount(static_cast<unsigned int>(channel_mask[i]));
        if (is_grounded && ch_pop >= 2) {
            delta_syn += 0.03f * static_cast<float>(ch_pop - 1);
        }
        s_base += delta_syn;

        float b_jepa = 0.0f;
        float b_ttt = 0.0f;
        if (is_grounded && (!jepa_unit.empty() || !ttt_unit.empty())) {
            auto exact_cos = [](const float* a, const std::vector<float>& unit_b, int dim_ab) -> float {
                double n2 = 0.0;
                float dot = 0.0f;
                for (int k = 0; k < dim_ab; ++k) {
                    const float ak = a[k];
                    n2 += static_cast<double>(ak) * ak;
                    dot += ak * unit_b[k];
                }
                return (n2 > 1e-18) ? (dot * static_cast<float>(1.0 / std::sqrt(n2))) : 0.0f;
            };
            if (!jepa_unit.empty()) {
                float dot = 0.0f;
                if (vectors_jepa != nullptr && d_vec_jepa == d_jepa) {
                    dot = exact_cos(vectors_jepa + static_cast<size_t>(i) * d_vec_jepa, jepa_unit, d_jepa);
                } else if (vectors != nullptr && d_vec > 0) {
                    const float* v = vectors + static_cast<size_t>(i) * d_vec;
                    double v_n2 = 0.0;
                    for (int k = 0; k < d_vec; ++k) v_n2 += static_cast<double>(v[k]) * v[k];
                    if (v_n2 > 1e-18) dot = cosine_with_proto(v, static_cast<float>(1.0 / std::sqrt(v_n2)), jepa_unit);
                }
                if (dot > 0.0f) {
                    const float proj = std::max(0.0f, dot);
                    b_jepa = jepa_scale * proj * g_dense;
                }
            }
            if (!ttt_unit.empty()) {
                float dot = 0.0f;
                if (vectors_ttt != nullptr && d_vec_ttt == d_ttt) {
                    dot = exact_cos(vectors_ttt + static_cast<size_t>(i) * d_vec_ttt, ttt_unit, d_ttt);
                } else if (vectors != nullptr && d_vec > 0) {
                    const float* v = vectors + static_cast<size_t>(i) * d_vec;
                    double v_n2 = 0.0;
                    for (int k = 0; k < d_vec; ++k) v_n2 += static_cast<double>(v[k]) * v[k];
                    if (v_n2 > 1e-18) dot = cosine_with_proto(v, static_cast<float>(1.0 / std::sqrt(v_n2)), ttt_unit);
                }
                if (dot > 0.0f) {
                    b_ttt = 0.15f * std::max(0.0f, dot) * g_dense;
                }
            }
        }

        const float c_sev = cpof_severities[i];
        const float conf = confidences[i];
        const float cpof_pen = is_grounded ? (0.22f * c_sev * (1.0f - 0.5f * conf)) : 0.0f;
        const float w_cpof = std::max(atlas::constants::kCpofDampingFloor, 1.0f - atlas::constants::kCpofDampingSlope * c_sev);

        float u_raw = s_base - cpof_pen + b_jepa * w_cpof + b_ttt;
        if (pi_mult != nullptr) u_raw *= pi_mult[i];
        if (!is_grounded) u_raw = std::min(u_raw, 0.05f);
        out_fused_scores[i] = std::clamp(u_raw, 0.0f, 1.0f);

        if (out_b_jepa) out_b_jepa[i] = b_jepa;
        if (out_b_ttt) out_b_ttt[i] = b_ttt;
        if (out_cpof_pen) out_cpof_pen[i] = cpof_pen;
        if (out_delta_syn) out_delta_syn[i] = delta_syn;
    }

    // 0/1 Knapsack Selection: exact DP for budget <= 4096 & n <= 512,
    // Ibarra-Kim value-scaled FPTAS (or quantized DP fallback) for larger budgets — zero greedy density.
    std::vector<int> selected;
    selected.reserve(static_cast<size_t>(std::min(n, 32)));
    constexpr float kMinWinnerScore = atlas::constants::kMinWinnerScore;
    constexpr float kMinGroundedDense = atlas::constants::kMinGroundedDense;
    if (token_budget > 0 && token_budget <= 4096 && n <= 512) {
        const int B = token_budget;
        std::vector<float> dp(static_cast<size_t>(B + 1), 0.0f);
        std::vector<uint8_t> keep(static_cast<size_t>(n) * static_cast<size_t>(B + 1), 0U);
        for (int i = 0; i < n; ++i) {
            const bool grounded_cand = (raw_dense[i] >= kMinGroundedDense) || (raw_bm25[i] > 1e-6f) || (raw_ppr[i] > 1e-6f);
            if (!grounded_cand || out_fused_scores[i] < kMinWinnerScore) continue;
            const int w = std::max(1, token_counts[i]);
            const float val = out_fused_scores[i];
            if (w > B) continue;
            uint8_t* keep_row = keep.data() + static_cast<size_t>(i) * static_cast<size_t>(B + 1);
            for (int b = B; b >= w; --b) {
                const float cand = dp[b - w] + val;
                if (cand > dp[b]) {
                    dp[b] = cand;
                    keep_row[b] = 1U;
                }
            }
        }
        int rem = B;
        for (int i = n - 1; i >= 0; --i) {
            const int w = std::max(1, token_counts[i]);
            if (w <= rem && keep[static_cast<size_t>(i) * static_cast<size_t>(B + 1) + rem]) {
                selected.push_back(i);
                rem -= w;
            }
        }
    } else if (token_budget > 0) {
        std::vector<int> elig;
        double v_max = 0.0;
        for (int i = 0; i < n; ++i) {
            const bool grounded_cand = (raw_dense[i] >= kMinGroundedDense) || (raw_bm25[i] > 1e-6f) || (raw_ppr[i] > 1e-6f);
            const int w = std::max(1, token_counts[i]);
            if (!grounded_cand || out_fused_scores[i] < kMinWinnerScore || w > token_budget) continue;
            elig.push_back(i);
            v_max = std::max(v_max, static_cast<double>(out_fused_scores[i]));
        }
        const int m = static_cast<int>(elig.size());
        if (m > 0 && m <= 48 && v_max > 0.0) {
            // Ibarra-Kim FPTAS -> V(SOL) >= (1 - eps) * OPT with exact weights <= token_budget
            const double eps_fptas = atlas::constants::kFptasEps;
            const double scale_k = std::max(1e-12, (eps_fptas * v_max) / static_cast<double>(m));
            std::vector<int> v_sc(static_cast<size_t>(m));
            int v_tot = 0;
            for (int k = 0; k < m; ++k) {
                const int vs = std::max(1, static_cast<int>(std::floor(static_cast<double>(out_fused_scores[elig[static_cast<size_t>(k)]]) / scale_k)));
                v_sc[static_cast<size_t>(k)] = vs;
                v_tot += vs;
            }
            const int inf_w = token_budget + 1;
            const size_t stride = static_cast<size_t>(v_tot) + 1;
            std::vector<int> dp_w(stride, inf_w);
            dp_w[0] = 0;
            std::vector<uint8_t> keep_v(static_cast<size_t>(m) * stride, 0U);
            for (int k = 0; k < m; ++k) {
                const int vs = v_sc[static_cast<size_t>(k)];
                const int wi = std::max(1, token_counts[elig[static_cast<size_t>(k)]]);
                uint8_t* krow = keep_v.data() + static_cast<size_t>(k) * stride;
                for (int u = v_tot; u >= vs; --u) {
                    const int prev = dp_w[static_cast<size_t>(u - vs)];
                    if (prev <= token_budget - wi && prev + wi < dp_w[static_cast<size_t>(u)]) {
                        dp_w[static_cast<size_t>(u)] = prev + wi;
                        krow[static_cast<size_t>(u)] = 1U;
                    }
                }
            }
            int u_rem = 0;
            for (int u = v_tot; u >= 0; --u) {
                if (dp_w[static_cast<size_t>(u)] <= token_budget) { u_rem = u; break; }
            }
            for (int k = m - 1; k >= 0; --k) {
                if (u_rem >= v_sc[static_cast<size_t>(k)] && keep_v[static_cast<size_t>(k) * stride + static_cast<size_t>(u_rem)]) {
                    selected.push_back(elig[static_cast<size_t>(k)]);
                    u_rem -= v_sc[static_cast<size_t>(k)];
                }
            }
        } else if (m > 0) {
            // Quantized DP fallback for m > 128 & large budget: weights rounded UP to B_q=2048
            constexpr int kBq = 2048;
            std::vector<float> dp(static_cast<size_t>(kBq + 1), 0.0f);
            std::vector<uint8_t> keep(static_cast<size_t>(m) * static_cast<size_t>(kBq + 1), 0U);
            for (int k = 0; k < m; ++k) {
                const int idx = elig[static_cast<size_t>(k)];
                const int wi = std::max(1, token_counts[idx]);
                const int wq = std::clamp(
                    static_cast<int>(std::ceil(static_cast<double>(wi) * kBq / static_cast<double>(token_budget))),
                    1, kBq
                );
                const float val = out_fused_scores[idx];
                uint8_t* krow = keep.data() + static_cast<size_t>(k) * static_cast<size_t>(kBq + 1);
                for (int b = kBq; b >= wq; --b) {
                    const float cand = dp[b - wq] + val;
                    if (cand > dp[b]) { dp[b] = cand; krow[b] = 1U; }
                }
            }
            int rem = kBq;
            for (int k = m - 1; k >= 0; --k) {
                const int idx = elig[static_cast<size_t>(k)];
                const int wi = std::max(1, token_counts[idx]);
                const int wq = std::clamp(
                    static_cast<int>(std::ceil(static_cast<double>(wi) * kBq / static_cast<double>(token_budget))),
                    1, kBq
                );
                if (wq <= rem && keep[static_cast<size_t>(k) * static_cast<size_t>(kBq + 1) + rem]) {
                    selected.push_back(idx);
                    rem -= wq;
                }
            }
        }
    }
    if (selected.empty() && n > 0 && token_budget > 0) {
        int best_i = -1;
        for (int i = 0; i < n; ++i) {
            const bool grounded_cand = (raw_dense[i] >= kMinGroundedDense) || (raw_bm25[i] > 1e-6f) || (raw_ppr[i] > 1e-6f);
            if (!grounded_cand) continue;
            if (best_i < 0 || out_fused_scores[i] > out_fused_scores[best_i]) best_i = i;
        }
        if (best_i >= 0) selected.push_back(best_i);
    }

    // Sort winners by fused score descending
    std::sort(selected.begin(), selected.end(), [&](int a, int b) {
        return out_fused_scores[a] > out_fused_scores[b];
    });

    // Promote first resonant winner to position 0 if top is non-resonant
    auto is_resonant = [&](int idx) -> bool {
        return (S0[idx] > 0.0f) || (S1[idx] >= kWinnerResonanceCosine);
    };
    if (!selected.empty() && !is_resonant(selected[0])) {
        for (size_t j = 1; j < selected.size(); ++j) {
            if (is_resonant(selected[j])) {
                const int winner = selected[j];
                selected.erase(selected.begin() + static_cast<std::ptrdiff_t>(j));
                selected.insert(selected.begin(), winner);
                break;
            }
        }
    }

    const int count = static_cast<int>(selected.size());
    for (int i = 0; i < count; ++i) {
        out_winner_indices[i] = selected[i];
    }
    *out_winner_count = count;
    return 0;
}

} // namespace atlas::kernels
