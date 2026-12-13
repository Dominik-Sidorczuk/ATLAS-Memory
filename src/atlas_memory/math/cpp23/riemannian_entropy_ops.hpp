// V325: Riemannian Geometry, Information-Theoretic Shannon Entropy & Krylov-Lanczos Spectral Ops (-std=c++23).
#pragma once
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>
#include "atlas_constants.hpp"

namespace atlas::kernels {

// Exact continuous-time leaky geodesic horizon tau(alpha) = -ln(1 - alpha) on S^{d-1}.
inline float geodesic_leaky_step(float alpha_res) noexcept {
    if (alpha_res == 0.0f) return 0.0f;
    const double a = std::clamp(std::fabs(static_cast<double>(alpha_res)), 0.0, 1.0 - 1e-6);
    const double tau = -std::log(1.0 - a);
    return static_cast<float>((alpha_res >= 0.0f) ? tau : -tau);
}

// Stable geodesic distance on unit sphere S^{d-1} in [0, pi].
inline double sphere_geodesic_distance(const float* __restrict__ u, const float* __restrict__ v, int d) noexcept {
    if (!u || !v || d <= 0) return 0.0;
    double u_n2 = 0.0, v_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double uj = static_cast<double>(u[j]);
        const double vj = static_cast<double>(v[j]);
        u_n2 += uj * uj;
        v_n2 += vj * vj;
    }
    if (!(u_n2 > 1e-24) || !(v_n2 > 1e-24)) return 0.5 * std::numbers::pi_v<double>;
    const double inv_u = 1.0 / std::sqrt(u_n2);
    const double inv_v = 1.0 / std::sqrt(v_n2);
    double chord_sq = 0.0;
    for (int j = 0; j < d; ++j) {
        const double diff = static_cast<double>(u[j]) * inv_u - static_cast<double>(v[j]) * inv_v;
        chord_sq += diff * diff;
    }
    const double half_chord = std::clamp(0.5 * std::sqrt(chord_sq), 0.0, 1.0);
    return 2.0 * std::asin(half_chord);
}

// Exact double-precision geodesic exponential map on S^{d-1} with Taylor sinc branch.
inline bool sphere_riemannian_exp_f64(
    const double* __restrict__ s, const double* __restrict__ v, double step_scale,
    double* __restrict__ out, int d, bool clamp_half_pi = false
) {
    if (!s || !v || !out || d <= 0) return false;
    double s_n2 = 0.0, v_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double sj = s[j];
        const double vj = v[j];
        s_n2 += sj * sj;
        v_n2 += vj * vj;
    }
    const double s_norm = std::sqrt(s_n2);
    const double v_norm = std::sqrt(v_n2);
    if (!(s_norm > 1e-12)) {
        if (!(v_norm > 1e-12)) {
            std::fill(out, out + d, 0.0);
            return false;
        }
        const double inv_v = 1.0 / v_norm;
        for (int j = 0; j < d; ++j) out[j] = v[j] * inv_v;
        return true;
    }
    const double inv_s = 1.0 / s_norm;
    double dot = 0.0;
    for (int j = 0; j < d; ++j) {
        dot += v[j] * (s[j] * inv_s);
    }
    double g_stack[64];
    double tmp_stack[64];
    std::vector<double> g_heap, tmp_heap;
    double* __restrict__ g_vec = (d <= 64) ? g_stack : (g_heap.resize(static_cast<size_t>(d)), g_heap.data());
    double* __restrict__ tmp = (d <= 64) ? tmp_stack : (tmp_heap.resize(static_cast<size_t>(d)), tmp_heap.data());

    double g_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double s_u = s[j] * inv_s;
        const double gr = v[j] - dot * s_u;
        const double gv = step_scale * gr;
        g_vec[j] = gv;
        g_n2 += gv * gv;
    }
    const double theta = std::sqrt(g_n2);
    double out_n2 = 0.0;
    if (clamp_half_pi) {
        if (theta <= 1e-12) {
            for (int j = 0; j < d; ++j) out[j] = s[j] * inv_s;
            return true;
        }
        constexpr double kHalfPi = 0.5 * std::numbers::pi_v<double>;
        const double r = kHalfPi * std::tanh(theta / kHalfPi);
        const double c = std::cos(r);
        const double sn = std::sin(r) / theta;
        for (int j = 0; j < d; ++j) {
            const double val = c * (s[j] * inv_s) + sn * g_vec[j];
            tmp[j] = val;
            out_n2 += val * val;
        }
    } else {
        const double sinc = (theta < 1e-6) ? (1.0 - (theta * theta) / 6.0) : (std::sin(theta) / theta);
        const double cos_t = (theta < 1e-7) ? (1.0 - 0.5 * theta * theta) : std::cos(theta);
        for (int j = 0; j < d; ++j) {
            const double val = cos_t * (s[j] * inv_s) + sinc * g_vec[j];
            tmp[j] = val;
            out_n2 += val * val;
        }
    }
    const double o_norm = std::sqrt(out_n2);
    if (o_norm > 1e-12) {
        const double inv_o = 1.0 / o_norm;
        for (int j = 0; j < d; ++j) out[j] = tmp[j] * inv_o;
    } else {
        for (int j = 0; j < d; ++j) out[j] = s[j] * inv_s;
    }
    return true;
}

// Exact double-precision logarithmic map log_s(s') on S^{d-1}.
inline bool sphere_riemannian_log_f64(
    const double* __restrict__ s, const double* __restrict__ s_prime,
    double* __restrict__ out, int d
) {
    if (!s || !s_prime || !out || d <= 0) return false;
    double sn2 = 0.0, spn2 = 0.0;
    for (int j = 0; j < d; ++j) {
        sn2 += s[j] * s[j];
        spn2 += s_prime[j] * s_prime[j];
    }
    if (!(sn2 > 1e-24) || !(spn2 > 1e-24)) return false;
    const double inv_s = 1.0 / std::sqrt(sn2);
    const double inv_sp = 1.0 / std::sqrt(spn2);

    double dot = 0.0, diff2 = 0.0, sum2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = s[j] * inv_s;
        const double b = s_prime[j] * inv_sp;
        dot += a * b;
        const double dm = a - b;
        const double dp = a + b;
        diff2 += dm * dm;
        sum2 += dp * dp;
    }
    double tan_stack[64];
    std::vector<double> tan_heap;
    double* __restrict__ tan = (d <= 64) ? tan_stack : (tan_heap.resize(static_cast<size_t>(d)), tan_heap.data());
    double tan_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = s[j] * inv_s;
        const double b = s_prime[j] * inv_sp;
        const double tj = b - dot * a;
        tan[j] = tj;
        tan_n2 += tj * tj;
    }
    const double tan_norm = std::sqrt(tan_n2);
    const double theta = 2.0 * std::atan2(std::sqrt(diff2), std::sqrt(sum2));
    if (theta < 1e-6) {
        const double inv_sinc = 1.0 + (theta * theta) / 6.0;
        for (int j = 0; j < d; ++j) out[j] = inv_sinc * tan[j];
        return true;
    }
    if (tan_norm <= 1e-12) {
        if (theta > 0.5 * std::numbers::pi_v<double>) {
            int min_idx = 0;
            double min_abs = std::fabs(s[0] * inv_s);
            for (int j = 1; j < d; ++j) {
                const double av = std::fabs(s[j] * inv_s);
                if (av < min_abs) {
                    min_abs = av;
                    min_idx = j;
                }
            }
            const double a_min = s[min_idx] * inv_s;
            double on2 = 0.0;
            for (int j = 0; j < d; ++j) {
                const double a = s[j] * inv_s;
                const double val = ((j == min_idx) ? 1.0 : 0.0) - a_min * a;
                tan[j] = val;
                on2 += val * val;
            }
            const double on = std::sqrt(on2);
            if (on > 1e-12) {
                const double sc = std::numbers::pi_v<double> / on;
                for (int j = 0; j < d; ++j) out[j] = sc * tan[j];
            } else {
                std::fill(out, out + d, 0.0);
            }
        } else {
            std::fill(out, out + d, 0.0);
        }
        return true;
    }
    const double scale = theta / tan_norm;
    for (int j = 0; j < d; ++j) out[j] = scale * tan[j];
    return true;
}

// Exact double-precision Levi-Civita parallel transport Gamma_{s -> s'}(v) on S^{d-1}.
inline bool sphere_parallel_transport_f64(
    const double* __restrict__ s, const double* __restrict__ s_prime,
    const double* __restrict__ v, double* __restrict__ out, int d
) {
    if (!s || !s_prime || !v || !out || d <= 0) return false;
    double sn2 = 0.0, spn2 = 0.0;
    for (int j = 0; j < d; ++j) {
        sn2 += s[j] * s[j];
        spn2 += s_prime[j] * s_prime[j];
    }
    if (!(sn2 > 1e-24) || !(spn2 > 1e-24)) return false;
    const double inv_s = 1.0 / std::sqrt(sn2);
    const double inv_sp = 1.0 / std::sqrt(spn2);

    double dot_vs = 0.0, diff2 = 0.0, sum2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = s[j] * inv_s;
        const double b = s_prime[j] * inv_sp;
        dot_vs += v[j] * a;
        const double dm = a - b;
        const double dp = a + b;
        diff2 += dm * dm;
        sum2 += dp * dp;
    }
    double vt_stack[64], log_ab_stack[64], log_ba_stack[64];
    std::vector<double> vt_heap, log_ab_heap, log_ba_heap;
    double* __restrict__ vt = (d <= 64) ? vt_stack : (vt_heap.resize(static_cast<size_t>(d)), vt_heap.data());
    double* __restrict__ log_ab = (d <= 64) ? log_ab_stack : (log_ab_heap.resize(static_cast<size_t>(d)), log_ab_heap.data());
    double* __restrict__ log_ba = (d <= 64) ? log_ba_stack : (log_ba_heap.resize(static_cast<size_t>(d)), log_ba_heap.data());

    for (int j = 0; j < d; ++j) {
        vt[j] = v[j] - dot_vs * (s[j] * inv_s);
    }
    const double theta = 2.0 * std::atan2(std::sqrt(diff2), std::sqrt(sum2));
    if (theta < 1e-8) {
        double dot_b_vt = 0.0, dot_tr_b = 0.0;
        for (int j = 0; j < d; ++j) dot_b_vt += (s_prime[j] * inv_sp) * vt[j];
        for (int j = 0; j < d; ++j) {
            const double tr_j = vt[j] - dot_b_vt * (s[j] * inv_s);
            out[j] = tr_j;
            dot_tr_b += tr_j * (s_prime[j] * inv_sp);
        }
        for (int j = 0; j < d; ++j) out[j] -= dot_tr_b * (s_prime[j] * inv_sp);
        return true;
    }
    if (!sphere_riemannian_log_f64(s, s_prime, log_ab, d)) return false;
    if (!sphere_riemannian_log_f64(s_prime, s, log_ba, d)) return false;
    const double denom = std::max(theta * theta, 1e-24);
    double dot_log_vt = 0.0, dot_tr_b = 0.0;
    for (int j = 0; j < d; ++j) dot_log_vt += log_ab[j] * vt[j];
    const double coeff = dot_log_vt / denom;
    for (int j = 0; j < d; ++j) {
        const double tr_j = vt[j] - coeff * (log_ab[j] + log_ba[j]);
        out[j] = tr_j;
        dot_tr_b += tr_j * (s_prime[j] * inv_sp);
    }
    for (int j = 0; j < d; ++j) out[j] -= dot_tr_b * (s_prime[j] * inv_sp);
    return true;
}

// Riemannian tangent projection + geodesic exponential map on S^{d-1} (float API).
inline bool sphere_riemannian_exp(
    const float* __restrict__ s, const float* __restrict__ v, float step_scale,
    float* __restrict__ out, int d, bool clamp_half_pi = false
) {
    if (!s || !v || !out || d <= 0) return false;
    double s_stack[64], v_stack[64], out_stack[64];
    std::vector<double> s_heap, v_heap, out_heap;
    double* __restrict__ sd = (d <= 64) ? s_stack : (s_heap.resize(static_cast<size_t>(d)), s_heap.data());
    double* __restrict__ vd = (d <= 64) ? v_stack : (v_heap.resize(static_cast<size_t>(d)), v_heap.data());
    double* __restrict__ od = (d <= 64) ? out_stack : (out_heap.resize(static_cast<size_t>(d)), out_heap.data());
    for (int j = 0; j < d; ++j) {
        sd[j] = static_cast<double>(s[j]);
        vd[j] = static_cast<double>(v[j]);
    }
    if (!sphere_riemannian_exp_f64(sd, vd, static_cast<double>(step_scale), od, d, clamp_half_pi)) {
        std::fill(out, out + d, 0.0f);
        return false;
    }
    for (int j = 0; j < d; ++j) out[j] = static_cast<float>(od[j]);
    return true;
}

// Geodesic interpolation (SLERP) on S^{d-1}: exp_{s_from}(rate * log_{s_from}(s_to)) (zero-alloc for d <= 64).
inline bool sphere_geodesic_slerp(
    const float* __restrict__ s_from, const float* __restrict__ s_to, float rate,
    float* __restrict__ out, int d
) {
    if (!s_from || !s_to || !out || d <= 0) return false;
    double sf_n2 = 0.0, st_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = static_cast<double>(s_from[j]);
        const double b = static_cast<double>(s_to[j]);
        sf_n2 += a * a;
        st_n2 += b * b;
    }
    if (!(sf_n2 > 1e-24)) {
        if (!(st_n2 > 1e-24)) return false;
        const double inv_t = 1.0 / std::sqrt(st_n2);
        for (int j = 0; j < d; ++j) out[j] = static_cast<float>(static_cast<double>(s_to[j]) * inv_t);
        return true;
    }
    if (!(st_n2 > 1e-24)) {
        const double inv_f = 1.0 / std::sqrt(sf_n2);
        for (int j = 0; j < d; ++j) out[j] = static_cast<float>(static_cast<double>(s_from[j]) * inv_f);
        return true;
    }
    const double inv_f = 1.0 / std::sqrt(sf_n2);
    const double inv_t = 1.0 / std::sqrt(st_n2);
    double chord_sq = 0.0, dot = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = static_cast<double>(s_from[j]) * inv_f;
        const double b = static_cast<double>(s_to[j]) * inv_t;
        const double diff = a - b;
        chord_sq += diff * diff;
        dot += a * b;
    }
    const double theta = 2.0 * std::asin(std::clamp(0.5 * std::sqrt(chord_sq), 0.0, 1.0));
    double tan_stack[64];
    double tmp_stack[64];
    std::vector<double> tan_heap;
    std::vector<double> tmp_heap;
    double* __restrict__ tan_dir = (d <= 64) ? tan_stack : (tan_heap.resize(static_cast<size_t>(d)), tan_heap.data());
    double* __restrict__ tmp = (d <= 64) ? tmp_stack : (tmp_heap.resize(static_cast<size_t>(d)), tmp_heap.data());

    double tan_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = static_cast<double>(s_from[j]) * inv_f;
        const double b = static_cast<double>(s_to[j]) * inv_t;
        const double tj = b - dot * a;
        tan_dir[j] = tj;
        tan_n2 += tj * tj;
    }
    const double tan_norm = std::sqrt(tan_n2);
    if (theta < 1e-7 || tan_norm <= 1e-12) {
        for (int j = 0; j < d; ++j) out[j] = static_cast<float>(static_cast<double>(s_from[j]) * inv_f);
        return true;
    }
    const double t_clamped = std::clamp(static_cast<double>(rate), 0.0, 1.0);
    const double ang = t_clamped * theta;
    const double c = std::cos(ang);
    const double sn = std::sin(ang) / tan_norm;
    double out_n2 = 0.0;
    for (int j = 0; j < d; ++j) {
        const double a = static_cast<double>(s_from[j]) * inv_f;
        const double val = c * a + sn * tan_dir[j];
        tmp[j] = val;
        out_n2 += val * val;
    }
    const double inv_o = (out_n2 > 1e-24) ? (1.0 / std::sqrt(out_n2)) : 1.0;
    for (int j = 0; j < d; ++j) out[j] = static_cast<float>(tmp[j] * inv_o);
    return true;
}

// Information-theoretic Shannon entropy in nats & normalized [0, 1] (zero-alloc for d <= 64).
inline void shannon_entropy_and_norm(const float* __restrict__ h, int d, float& out_h_nats, float& out_h_norm) {
    if (!h || d <= 1) {
        out_h_nats = 0.0f;
        out_h_norm = 0.0f;
        return;
    }
    double buf_stack[64];
    std::vector<double> buf_heap;
    double* __restrict__ probs = (d <= 64) ? buf_stack : (buf_heap.resize(static_cast<size_t>(d)), buf_heap.data());

    const double beta_u = std::sqrt(static_cast<double>(d));
    double max_l = -1e30;
    for (int j = 0; j < d; ++j) {
        const double l = beta_u * std::fabs(static_cast<double>(h[j]));
        probs[j] = l;
        if (l > max_l) max_l = l;
    }
    double sum_e = 0.0;
    for (int j = 0; j < d; ++j) {
        const double e = std::exp(probs[j] - max_l);
        probs[j] = e;
        sum_e += e;
    }
    const double inv_sum = (sum_e > 1e-30) ? (1.0 / sum_e) : (1.0 / static_cast<double>(d));
    double h_nats = 0.0;
    for (int j = 0; j < d; ++j) {
        const double p = probs[j] * inv_sum;
        if (p > 1e-30) h_nats -= p * std::log(p);
    }
    const double max_h = std::log(static_cast<double>(d));
    out_h_nats = static_cast<float>(std::max(0.0, h_nats));
    out_h_norm = static_cast<float>(std::clamp(h_nats / max_h, 0.0, 1.0));
}

// Dimension & capacity-coupled Modern Hopfield inverse temperature.
inline float hopfield_auto_beta(int dim, int k_mem) noexcept {
    const double d = static_cast<double>(std::max(1, dim));
    const double m = static_cast<double>(std::max(1, k_mem));
    return static_cast<float>(std::sqrt(2.0 * d) * std::sqrt(1.0 + (2.0 * std::log(m)) / d));
}

// Exact symmetric eigenvalue max via double-precision cyclic Jacobi for small matrices (n <= 16).
inline double symmetric_jacobi_max_eig(double* __restrict__ mat, int n, int max_sweeps = 20) noexcept {
    double trace = 0.0;
    for (int i = 0; i < n; ++i) trace += mat[static_cast<size_t>(i) * n + i];
    const double scale_ref = std::max(std::fabs(trace), 1.0);
    const double tol = 1e-13 * scale_ref;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_diag = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double g_pq = mat[static_cast<size_t>(p) * n + q];
                off_diag += g_pq * g_pq;
                if (std::abs(g_pq) <= 1e-15 * scale_ref) continue;
                const double g_pp = mat[static_cast<size_t>(p) * n + p];
                const double g_qq = mat[static_cast<size_t>(q) * n + q];
                const double tau = (g_qq - g_pp) / (2.0 * g_pq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                mat[static_cast<size_t>(p) * n + p] = g_pp - t * g_pq;
                mat[static_cast<size_t>(q) * n + q] = g_qq + t * g_pq;
                mat[static_cast<size_t>(p) * n + q] = 0.0;
                mat[static_cast<size_t>(q) * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double g_rp = mat[static_cast<size_t>(r) * n + p];
                    const double g_rq = mat[static_cast<size_t>(r) * n + q];
                    const double new_rp = c * g_rp - s * g_rq;
                    const double new_rq = s * g_rp + c * g_rq;
                    mat[static_cast<size_t>(r) * n + p] = new_rp;
                    mat[static_cast<size_t>(p) * n + r] = new_rp;
                    mat[static_cast<size_t>(r) * n + q] = new_rq;
                    mat[static_cast<size_t>(q) * n + r] = new_rq;
                }
            }
        }
        if (std::sqrt(2.0 * off_diag) <= tol) break;
    }
    double max_lam = 0.0;
    for (int i = 0; i < n; ++i) {
        max_lam = std::max(max_lam, mat[static_cast<size_t>(i) * n + i]);
    }
    return max_lam;
}

// Spectral norm sigma_max(W_t): exact Jacobi on G=W^T W for d <= 16;
// Krylov-Lanczos tridiagonalization (m <= 16, full MGS reorthogonalization) on G = W^T W for d > 16.
inline double ttt_compute_sigma_max(const float* __restrict__ w_t, int d_hidden) {
    if (!w_t || d_hidden <= 0) return 0.0;
    if (d_hidden <= 16) {
        double g_stack[16 * 16]{};
        for (int k = 0; k < d_hidden; ++k) {
            const float* __restrict__ w_row = w_t + static_cast<size_t>(k) * d_hidden;
            for (int i = 0; i < d_hidden; ++i) {
                const double w_ki = static_cast<double>(w_row[i]);
                double* __restrict__ g_row = g_stack + static_cast<size_t>(i) * d_hidden;
                for (int j = i; j < d_hidden; ++j) {
                    g_row[j] += w_ki * static_cast<double>(w_row[j]);
                }
            }
        }
        for (int i = 0; i < d_hidden; ++i) {
            for (int j = 0; j < i; ++j) {
                g_stack[static_cast<size_t>(i) * d_hidden + j] = g_stack[static_cast<size_t>(j) * d_hidden + i];
            }
        }
        return std::sqrt(std::max(0.0, symmetric_jacobi_max_eig(g_stack, d_hidden, 28)));
    }

    constexpr int kMaxM = 16;
    const int m = std::min(d_hidden, kMaxM);
    double v_basis_stack[kMaxM * 64];
    double u_stack[64];
    double w_stack[64];
    double v_stack[64];
    std::vector<double> v_basis_heap, u_heap, w_heap, v_heap;
    double* __restrict__ v_basis = (d_hidden <= 64)
        ? v_basis_stack
        : (v_basis_heap.resize(static_cast<size_t>(m) * static_cast<size_t>(d_hidden)), v_basis_heap.data());
    double* __restrict__ u = (d_hidden <= 64) ? u_stack : (u_heap.resize(static_cast<size_t>(d_hidden)), u_heap.data());
    double* __restrict__ w = (d_hidden <= 64) ? w_stack : (w_heap.resize(static_cast<size_t>(d_hidden)), w_heap.data());
    double* __restrict__ v = (d_hidden <= 64) ? v_stack : (v_heap.resize(static_cast<size_t>(d_hidden)), v_heap.data());

    double frob_sq = 0.0;
    int max_row = 0;
    double max_row_sq = -1.0;
    for (int r = 0; r < d_hidden; ++r) {
        const float* __restrict__ wr = w_t + static_cast<size_t>(r) * d_hidden;
        double r_sq = 0.0;
        for (int c = 0; c < d_hidden; ++c) {
            const double val = static_cast<double>(wr[c]);
            r_sq += val * val;
        }
        frob_sq += r_sq;
        if (r_sq > max_row_sq) {
            max_row_sq = r_sq;
            max_row = r;
        }
    }
    const double frob_lb = std::sqrt(frob_sq / static_cast<double>(d_hidden));

    auto run_lanczos = [&](int seed_mode, double& out_alpha0) -> double {
        double n2_init = 0.0;
        const float* __restrict__ mr = w_t + static_cast<size_t>(max_row) * d_hidden;
        for (int i = 0; i < d_hidden; ++i) {
            double vi = 0.0;
            if (seed_mode == 2) {
                vi = (max_row_sq > 1e-24) ? static_cast<double>(mr[i]) : ((i == 0) ? 1.0 : 0.0);
            } else if (seed_mode == 1) {
                vi = std::sin((static_cast<double>(i) + 0.5) * 1.73) - 0.53 * std::cos(static_cast<double>(i + 1) * 0.89);
            } else {
                vi = std::cos((static_cast<double>(i) + 0.5) * 1.13) + 0.37 * std::sin(static_cast<double>(i + 1) * 2.71);
            }
            v[i] = vi;
            n2_init += vi * vi;
        }
        const double inv_init = (n2_init > 1e-24) ? (1.0 / std::sqrt(n2_init)) : 1.0;
        for (int i = 0; i < d_hidden; ++i) v[i] *= inv_init;

        double alphas[kMaxM]{};
        double betas[kMaxM]{};
        int k_used = 0;
        out_alpha0 = 0.0;

        for (int j = 0; j < m; ++j) {
            double* __restrict__ vj = v_basis + static_cast<size_t>(j) * d_hidden;
            for (int i = 0; i < d_hidden; ++i) vj[i] = v[i];
            k_used = j + 1;

            // u = W * v
            for (int r = 0; r < d_hidden; ++r) {
                const float* __restrict__ wr = w_t + static_cast<size_t>(r) * d_hidden;
                double acc = 0.0;
                for (int c = 0; c < d_hidden; ++c) acc += static_cast<double>(wr[c]) * v[c];
                u[r] = acc;
            }
            // w = W^T * u
            std::fill(w, w + d_hidden, 0.0);
            for (int r = 0; r < d_hidden; ++r) {
                const double ur = u[r];
                const float* __restrict__ wr = w_t + static_cast<size_t>(r) * d_hidden;
                for (int c = 0; c < d_hidden; ++c) w[c] += static_cast<double>(wr[c]) * ur;
            }
            if (j > 0) {
                const double bm1 = betas[j - 1];
                const double* __restrict__ vjm1 = v_basis + static_cast<size_t>(j - 1) * d_hidden;
                for (int i = 0; i < d_hidden; ++i) w[i] -= bm1 * vjm1[i];
            }
            double alpha = 0.0;
            for (int i = 0; i < d_hidden; ++i) alpha += v[i] * w[i];
            alphas[j] = alpha;
            if (j == 0) out_alpha0 = alpha;
            for (int i = 0; i < d_hidden; ++i) w[i] -= alpha * v[i];

            // Full MGS reorthogonalization against V[0..j]
            for (int p = 0; p <= j; ++p) {
                const double* __restrict__ vp = v_basis + static_cast<size_t>(p) * d_hidden;
                double dot_p = 0.0;
                for (int i = 0; i < d_hidden; ++i) dot_p += vp[i] * w[i];
                for (int i = 0; i < d_hidden; ++i) w[i] -= dot_p * vp[i];
            }
            double b2 = 0.0;
            for (int i = 0; i < d_hidden; ++i) b2 += w[i] * w[i];
            const double beta = std::sqrt(b2);
            if (beta <= 1e-12) break;
            if (j + 1 < m) {
                betas[j] = beta;
                const double inv_b = 1.0 / beta;
                for (int i = 0; i < d_hidden; ++i) v[i] = w[i] * inv_b;
            }
        }
        double tridiag[kMaxM * kMaxM]{};
        for (int i = 0; i < k_used; ++i) {
            tridiag[static_cast<size_t>(i) * k_used + i] = alphas[i];
            if (i + 1 < k_used) {
                tridiag[static_cast<size_t>(i) * k_used + (i + 1)] = betas[i];
                tridiag[static_cast<size_t>(i + 1) * k_used + i] = betas[i];
            }
        }
        return std::sqrt(std::max(0.0, symmetric_jacobi_max_eig(tridiag, k_used, 20)));
    };

    double alpha0 = 0.0;
    const double sig_main = run_lanczos(0, alpha0);
    if (alpha0 <= 1e-18 || sig_main < frob_lb * (1.0 - 1e-6)) {
        double alpha0_row = 0.0;
        double alpha0_alt = 0.0;
        const double sig_row = run_lanczos(2, alpha0_row);
        const double sig_alt = run_lanczos(1, alpha0_alt);
        return std::max({sig_main, sig_row, sig_alt});
    }
    return sig_main;
}

// C^2-smooth hinge-tanh spectral contraction:
//   sigma <= sigma_0  ->  phi(sigma) = sigma  (exact identity, zero distortion)
//   sigma >  sigma_0  ->  phi(sigma) = sigma_0 + (cap_eff - sigma_0) * tanh((sigma - sigma_0)/(cap_eff - sigma_0))
inline float ttt_clamp_spectral_radius(float* __restrict__ w_t, int d_hidden, float cap) {
    if (!w_t || d_hidden <= 0 || !(cap > 0.0f)) return 0.0f;
    const double eff_cap = static_cast<double>(cap) * (1.0 - 1e-6);
    const double sigma_0 = 0.80 * (static_cast<double>(cap) / atlas::constants::kTttSpectralRadiusCapD);
    const size_t total = static_cast<size_t>(d_hidden) * static_cast<size_t>(d_hidden);

    double frob_sq = 0.0;
    for (size_t idx = 0; idx < total; ++idx) {
        const double v = static_cast<double>(w_t[idx]);
        frob_sq += v * v;
    }
    const double frob = std::sqrt(frob_sq);
    if (frob <= sigma_0) {
        return static_cast<float>(frob);
    }

    const double sigma = ttt_compute_sigma_max(w_t, d_hidden);
    if (sigma <= sigma_0 || !(sigma > 0.0)) {
        return static_cast<float>(sigma);
    }
    const double band = std::max(1e-6, eff_cap - sigma_0);
    const double phi = sigma_0 + band * std::tanh((sigma - sigma_0) / band);
    const float scale = static_cast<float>(phi / sigma);
    for (size_t idx = 0; idx < total; ++idx) {
        w_t[idx] *= scale;
    }
    return static_cast<float>(phi);
}

} // namespace atlas::kernels
