// V271: Riemannian Stiefel Manifold Kernel (-std=c++23).
#pragma once
#include <mdspan>
#include <vector>
#include <cmath>
#include <algorithm>

namespace atlas::kernels {

inline int stiefel_tangent_project_and_retract(
    const double* __restrict__ p, const double* __restrict__ g, double* __restrict__ out_p,
    int n, int p_dim, double step_size
) {
    if (!p || !g || !out_p || n <= 0 || p_dim <= 0 || n < p_dim) return -1;
    // 1. P^T G (p_dim x p_dim) using cache-friendly k-i-j order
    std::vector<double> pt_g(static_cast<size_t>(p_dim) * p_dim, 0.0);
    for (int k = 0; k < n; ++k) {
        const double* __restrict__ pk = p + static_cast<size_t>(k) * p_dim;
        const double* __restrict__ gk = g + static_cast<size_t>(k) * p_dim;
        for (int i = 0; i < p_dim; ++i) {
            const double p_ki = pk[i];
            double* __restrict__ row = pt_g.data() + static_cast<size_t>(i) * p_dim;
            for (int j = 0; j < p_dim; ++j) row[j] += p_ki * gk[j];
        }
    }
    // 2. sym(P^T G) = 0.5 * (P^T G + G^T P)
    std::vector<double> sym_pt_g(static_cast<size_t>(p_dim) * p_dim, 0.0);
    for (int i = 0; i < p_dim; ++i) {
        for (int j = 0; j < p_dim; ++j) {
            sym_pt_g[static_cast<size_t>(i) * p_dim + j] =
                0.5 * (pt_g[static_cast<size_t>(i) * p_dim + j] + pt_g[static_cast<size_t>(j) * p_dim + i]);
        }
    }
    // 3. Grad_tangent = G - P * sym(P^T G), P_cand = P - step_size * Grad_tangent
    std::vector<double> p_sym(static_cast<size_t>(n) * p_dim, 0.0);
    for (int i = 0; i < n; ++i) {
        const double* __restrict__ pi = p + static_cast<size_t>(i) * p_dim;
        double* __restrict__ ps_i = p_sym.data() + static_cast<size_t>(i) * p_dim;
        for (int k = 0; k < p_dim; ++k) {
            const double p_ik = pi[k];
            const double* __restrict__ sym_k = sym_pt_g.data() + static_cast<size_t>(k) * p_dim;
            for (int j = 0; j < p_dim; ++j) ps_i[j] += p_ik * sym_k[j];
        }
    }
    std::vector<double> p_cand(static_cast<size_t>(n) * p_dim, 0.0);
    for (size_t idx = 0; idx < static_cast<size_t>(n) * p_dim; ++idx) {
        p_cand[idx] = p[idx] - step_size * (g[idx] - p_sym[idx]);
    }
    // 4. Twice-is-Enough Modified Gram-Schmidt QR Retraction (||P^T P - I||_F < 1e-14)
    std::vector<double> q(static_cast<size_t>(n) * p_dim, 0.0);
    for (int j = 0; j < p_dim; ++j) {
        for (int i = 0; i < n; ++i) q[static_cast<size_t>(i) * p_dim + j] = p_cand[static_cast<size_t>(i) * p_dim + j];
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int i = 0; i < n; ++i) {
                    dot += q[static_cast<size_t>(i) * p_dim + k] * q[static_cast<size_t>(i) * p_dim + j];
                }
                for (int i = 0; i < n; ++i) {
                    q[static_cast<size_t>(i) * p_dim + j] -= dot * q[static_cast<size_t>(i) * p_dim + k];
                }
            }
        }
        double norm_sq = 0.0;
        for (int i = 0; i < n; ++i) {
            const double val = q[static_cast<size_t>(i) * p_dim + j];
            norm_sq += val * val;
        }
        double norm = std::sqrt(norm_sq);
        if (!(norm > 1e-12)) return -2;  // V324 (P1-4): kolaps rangi P_cand -> fail-fast
        const double inv_norm = 1.0 / norm;
        for (int i = 0; i < n; ++i) q[static_cast<size_t>(i) * p_dim + j] *= inv_norm;
        double r_jj = 0.0;
        for (int i = 0; i < n; ++i) {
            r_jj += q[static_cast<size_t>(i) * p_dim + j] * p_cand[static_cast<size_t>(i) * p_dim + j];
        }
        const double sign = (r_jj >= 0.0) ? 1.0 : -1.0;
        for (int i = 0; i < n; ++i) {
            const double q_ij = sign * q[static_cast<size_t>(i) * p_dim + j];
            q[static_cast<size_t>(i) * p_dim + j] = q_ij;
            out_p[static_cast<size_t>(i) * p_dim + j] = q_ij;
        }
    }
    return 0;
}

inline int stiefel_project_batch(
    const float* __restrict__ x, const float* __restrict__ w1, const float* __restrict__ w2,
    float* __restrict__ out_y, int n_rows, int d_in, int d_mid, int d_out,
    int* __restrict__ out_degenerate = nullptr
) {
    if (!x || !w1 || !out_y || n_rows <= 0 || d_in <= 0 || d_out <= 0) return -1;
    if (out_degenerate) *out_degenerate = 0;
    if (w2 != nullptr && d_mid > 0) {
        float mid_stack[128];
        std::vector<float> mid_heap;
        float* __restrict__ mid = (d_mid <= 128) ? mid_stack : (mid_heap.resize(static_cast<size_t>(d_mid)), mid_heap.data());
        for (int i = 0; i < n_rows; ++i) {
            const float* __restrict__ x_row = x + static_cast<size_t>(i) * d_in;
            std::fill(mid, mid + d_mid, 0.0f);
            for (int k = 0; k < d_in; ++k) {
                const float x_ik = x_row[k];
                const float* __restrict__ w1_row = w1 + static_cast<size_t>(k) * d_mid;
                for (int m = 0; m < d_mid; ++m) mid[m] += x_ik * w1_row[m];
            }
            float* __restrict__ row_out = out_y + static_cast<size_t>(i) * d_out;
            std::fill(row_out, row_out + d_out, 0.0f);
            for (int m = 0; m < d_mid; ++m) {
                const float mm = mid[m];
                const float* __restrict__ w2_row = w2 + static_cast<size_t>(m) * d_out;
                for (int j = 0; j < d_out; ++j) row_out[j] += mm * w2_row[j];
            }
            float norm_sq = 0.0f;
            for (int j = 0; j < d_out; ++j) norm_sq += row_out[j] * row_out[j];
            if (!(norm_sq > 0.0f)) {
                // V324 (P1-7): wektor zerowy NIGDY jako punkt na sferze -> kanoniczny e_0
                if (out_degenerate) *out_degenerate += 1;
                for (int j = 0; j < d_out; ++j) row_out[j] = (j == 0) ? 1.0f : 0.0f;
                continue;
            }
            const float inv_norm = 1.0f / std::sqrt(norm_sq);
            for (int j = 0; j < d_out; ++j) row_out[j] *= inv_norm;
        }
        return 0;
    }
    for (int i = 0; i < n_rows; ++i) {
        const float* __restrict__ x_row = x + static_cast<size_t>(i) * d_in;
        float* __restrict__ row_out = out_y + static_cast<size_t>(i) * d_out;
        std::fill(row_out, row_out + d_out, 0.0f);
        for (int k = 0; k < d_in; ++k) {
            const float x_ik = x_row[k];
            const float* __restrict__ w1_row = w1 + static_cast<size_t>(k) * d_out;
            for (int j = 0; j < d_out; ++j) row_out[j] += x_ik * w1_row[j];
        }
        float norm_sq = 0.0f;
        for (int j = 0; j < d_out; ++j) norm_sq += row_out[j] * row_out[j];
        if (!(norm_sq > 0.0f)) {
            // V324 (P1-7): wektor zerowy NIGDY jako punkt na sferze -> kanoniczny e_0
            if (out_degenerate) *out_degenerate += 1;
            for (int j = 0; j < d_out; ++j) row_out[j] = (j == 0) ? 1.0f : 0.0f;
            continue;
        }
        const float inv_norm = 1.0f / std::sqrt(norm_sq);
        for (int j = 0; j < d_out; ++j) row_out[j] *= inv_norm;
    }
    return 0;
}

} // namespace atlas::kernels
