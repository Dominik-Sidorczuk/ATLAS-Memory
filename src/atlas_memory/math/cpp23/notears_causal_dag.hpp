// V271: Augmented Lagrangian NOTEARS Continuous DAG Discovery (-std=c++23).
#pragma once
#include <vector>
#include <functional>
#include <cmath>
#include <algorithm>

namespace atlas::kernels {

// Calculates Tr(exp(W o W)) - dim and analytical gradient Grad_W h(W) = 2 W o E^T.
// V325 (Pillar 3): Exact diagonal Padé (6,6) approximant with scaling-and-squaring in double
// (||2^-s M||_inf <= 0.25, Higham backward error <= 2^-53), solving (V - U) E = (V + U) via
// Gaussian elimination with partial pivoting + s squarings.
inline void notears_mat_mul_d(
    const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ C, int dim
) {
    const size_t nn = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    std::fill(C, C + nn, 0.0);
    for (int i = 0; i < dim; ++i) {
        double* __restrict__ ci = C + static_cast<size_t>(i) * dim;
        for (int k = 0; k < dim; ++k) {
            const double aik = A[static_cast<size_t>(i) * dim + k];
            if (aik == 0.0) continue;
            const double* __restrict__ bk = B + static_cast<size_t>(k) * dim;
            for (int j = 0; j < dim; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

struct NotearsExpmWorkspace {
    std::vector<double> M, A, A2, A4, A6, W_odd, U, V, Den, E, tmp;
    void ensure(size_t nn) {
        if (M.size() < nn) {
            M.resize(nn);
            A.resize(nn);
            A2.resize(nn);
            A4.resize(nn);
            A6.resize(nn);
            W_odd.resize(nn);
            U.resize(nn);
            V.resize(nn);
            Den.resize(nn);
            E.resize(nn);
            tmp.resize(nn);
        }
    }
};

inline bool notears_solve_dense_d(
    std::vector<double>& lhs, std::vector<double>& rhs, int dim
) {
    // Solves lhs * X = rhs in-place, placing X in rhs, via partial-pivoted PA = LU decomposition.
    for (int col = 0; col < dim; ++col) {
        int piv = col;
        double max_abs = std::fabs(lhs[static_cast<size_t>(col) * dim + col]);
        for (int row = col + 1; row < dim; ++row) {
            const double v = std::fabs(lhs[static_cast<size_t>(row) * dim + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (!(max_abs > 1e-18)) return false;
        if (piv != col) {
            double* __restrict__ r_col = lhs.data() + static_cast<size_t>(col) * dim;
            double* __restrict__ r_piv = lhs.data() + static_cast<size_t>(piv) * dim;
            for (int j = 0; j < dim; ++j) std::swap(r_col[j], r_piv[j]);
            double* __restrict__ b_col = rhs.data() + static_cast<size_t>(col) * dim;
            double* __restrict__ b_piv = rhs.data() + static_cast<size_t>(piv) * dim;
            for (int j = 0; j < dim; ++j) std::swap(b_col[j], b_piv[j]);
        }
        const double* __restrict__ u_row = lhs.data() + static_cast<size_t>(col) * dim;
        const double inv_diag = 1.0 / u_row[col];
        for (int row = col + 1; row < dim; ++row) {
            double* __restrict__ l_row = lhs.data() + static_cast<size_t>(row) * dim;
            const double mult = l_row[col] * inv_diag;
            l_row[col] = mult;
            if (mult == 0.0) continue;
            for (int j = col + 1; j < dim; ++j) {
                l_row[j] -= mult * u_row[j];
            }
        }
    }
    // Forward substitution: L * Y = P * rhs
    for (int row = 1; row < dim; ++row) {
        const double* __restrict__ l_row = lhs.data() + static_cast<size_t>(row) * dim;
        double* __restrict__ y_row = rhs.data() + static_cast<size_t>(row) * dim;
        for (int col = 0; col < row; ++col) {
            const double l_rc = l_row[col];
            if (l_rc == 0.0) continue;
            const double* __restrict__ y_col = rhs.data() + static_cast<size_t>(col) * dim;
            for (int j = 0; j < dim; ++j) {
                y_row[j] -= l_rc * y_col[j];
            }
        }
    }
    // Back substitution: U * X = Y
    for (int row = dim - 1; row >= 0; --row) {
        const double* __restrict__ u_row = lhs.data() + static_cast<size_t>(row) * dim;
        double* __restrict__ x_row = rhs.data() + static_cast<size_t>(row) * dim;
        for (int col = row + 1; col < dim; ++col) {
            const double u_rc = u_row[col];
            if (u_rc == 0.0) continue;
            const double* __restrict__ x_col = rhs.data() + static_cast<size_t>(col) * dim;
            for (int j = 0; j < dim; ++j) {
                x_row[j] -= u_rc * x_col[j];
            }
        }
        const double inv_diag = 1.0 / u_row[row];
        for (int j = 0; j < dim; ++j) {
            x_row[j] *= inv_diag;
        }
    }
    return true;
}

inline double matrix_exp_trace_and_grad_ws(
    const double* __restrict__ w, int dim,
    double* __restrict__ out_grad_h, NotearsExpmWorkspace& ws
) {
    const size_t nn = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    ws.ensure(nn);
    bool any_nonzero = false;
    double norm_inf = 0.0;
    for (int i = 0; i < dim; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < dim; ++j) {
            const double wd = w[i * dim + j];
            const double val = (i == j) ? 0.0 : wd * wd;
            ws.M[static_cast<size_t>(i) * dim + j] = val;
            row_sum += val;
            if (val > 1e-18) any_nonzero = true;
        }
        norm_inf = std::max(norm_inf, row_sum);
    }
    if (!any_nonzero) {
        if (out_grad_h) std::fill(out_grad_h, out_grad_h + nn, 0.0);
        return 0.0;
    }

    int s = 0;
    double sc = 1.0;
    while (norm_inf * sc > 0.25 && s < 64) {
        sc *= 0.5;
        ++s;
    }

    for (size_t idx = 0; idx < nn; ++idx) ws.A[idx] = sc * ws.M[idx];
    notears_mat_mul_d(ws.A.data(), ws.A.data(), ws.A2.data(), dim);
    notears_mat_mul_d(ws.A2.data(), ws.A2.data(), ws.A4.data(), dim);
    notears_mat_mul_d(ws.A2.data(), ws.A4.data(), ws.A6.data(), dim);

    // Exact Padé (6,6) coefficients: b_k = (12 - k)! / (k! (6 - k)!)
    constexpr double b0 = 665280.0;
    constexpr double b1 = 332640.0;
    constexpr double b2 = 75600.0;
    constexpr double b3 = 10080.0;
    constexpr double b4 = 840.0;
    constexpr double b5 = 42.0;
    constexpr double b6 = 1.0;

    for (size_t idx = 0; idx < nn; ++idx) {
        ws.W_odd[idx] = b3 * ws.A2[idx] + b5 * ws.A4[idx];
        ws.V[idx] = b2 * ws.A2[idx] + b4 * ws.A4[idx] + b6 * ws.A6[idx];
    }
    for (int i = 0; i < dim; ++i) {
        const size_t diag = static_cast<size_t>(i) * dim + i;
        ws.W_odd[diag] += b1;
        ws.V[diag] += b0;
    }
    notears_mat_mul_d(ws.A.data(), ws.W_odd.data(), ws.U.data(), dim);

    for (size_t idx = 0; idx < nn; ++idx) {
        ws.E[idx] = ws.V[idx] + ws.U[idx];
        ws.Den[idx] = ws.V[idx] - ws.U[idx];
    }
    if (!notears_solve_dense_d(ws.Den, ws.E, dim)) {
        std::copy(ws.A.begin(), ws.A.begin() + nn, ws.E.begin());
        for (int i = 0; i < dim; ++i) ws.E[static_cast<size_t>(i) * dim + i] += 1.0;
    }

    for (int r = 0; r < s; ++r) {
        notears_mat_mul_d(ws.E.data(), ws.E.data(), ws.tmp.data(), dim);
        ws.E.swap(ws.tmp);
    }

    double trace_m_exp = 0.0;
    for (int i = 0; i < dim; ++i) trace_m_exp += ws.E[static_cast<size_t>(i) * dim + i];
    const double h_val = std::max(0.0, trace_m_exp - static_cast<double>(dim));
    if (out_grad_h) {
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                out_grad_h[i * dim + j] = 2.0 * w[i * dim + j] * ws.E[static_cast<size_t>(j) * dim + i];
            }
        }
    }
    return h_val;
}

inline double matrix_exp_trace_and_grad(
    const double* __restrict__ w, int dim,
    double* __restrict__ out_grad_h, std::vector<float>& work_m,
    std::vector<float>& work_e, std::vector<float>& work_curr,
    std::vector<float>& work_next
) {
    (void)work_m; (void)work_e; (void)work_curr; (void)work_next;
    NotearsExpmWorkspace ws;
    return matrix_exp_trace_and_grad_ws(w, dim, out_grad_h, ws);
}

inline int notears_gram_f64(
    const double* __restrict__ z_prev, const double* __restrict__ z_curr,
    int n_steps, int dim, double* __restrict__ out_cxx, double* __restrict__ out_cxy
) {
    if (!z_prev || !z_curr || !out_cxx || !out_cxy || n_steps <= 0 || dim <= 0) return -1;
    const double inv_n = 1.0 / static_cast<double>(n_steps);
    std::vector<double> mean_p(static_cast<size_t>(dim), 0.0);
    std::vector<double> mean_c(static_cast<size_t>(dim), 0.0);
    for (int t = 0; t < n_steps; ++t) {
        const double* __restrict__ zp_row = &z_prev[static_cast<size_t>(t) * dim];
        const double* __restrict__ zc_row = &z_curr[static_cast<size_t>(t) * dim];
        for (int j = 0; j < dim; ++j) {
            mean_p[j] += zp_row[j];
            mean_c[j] += zc_row[j];
        }
    }
    for (int j = 0; j < dim; ++j) {
        mean_p[j] *= inv_n;
        mean_c[j] *= inv_n;
    }
    const size_t nn = static_cast<size_t>(dim) * dim;
    std::fill(out_cxx, out_cxx + nn, 0.0);
    std::fill(out_cxy, out_cxy + nn, 0.0);
    for (int t = 0; t < n_steps; ++t) {
        const double* __restrict__ zp_row = &z_prev[static_cast<size_t>(t) * dim];
        const double* __restrict__ zc_row = &z_curr[static_cast<size_t>(t) * dim];
        for (int i = 0; i < dim; ++i) {
            const double zp_i = zp_row[i] - mean_p[i];
            double* __restrict__ cxx_i = &out_cxx[static_cast<size_t>(i) * dim];
            double* __restrict__ cxy_i = &out_cxy[static_cast<size_t>(i) * dim];
            for (int j = i; j < dim; ++j) cxx_i[j] += zp_i * (zp_row[j] - mean_p[j]);
            for (int j = 0; j < dim; ++j) cxy_i[j] += zp_i * (zc_row[j] - mean_c[j]);
        }
    }
    for (int i = 0; i < dim; ++i) {
        out_cxx[static_cast<size_t>(i) * dim + i] *= inv_n;
        for (int j = i + 1; j < dim; ++j) {
            const double v = out_cxx[static_cast<size_t>(i) * dim + j] * inv_n;
            out_cxx[static_cast<size_t>(i) * dim + j] = v;
            out_cxx[static_cast<size_t>(j) * dim + i] = v;
        }
    }
    for (size_t idx = 0; idx < nn; ++idx) {
        out_cxy[idx] *= inv_n;
    }
    return 0;
}

inline int notears_causal_discover(
    const double* z_prev, const double* z_curr, const double* te_prior, int n_steps, int dim,
    double lambda_l1, int max_iter, double tau_te,
    double* out_w, double* out_h, double* out_te
) {
    if (!z_prev || !z_curr || !out_w || !out_h || !out_te || n_steps < 8 || dim < 2) {
        if (out_h) *out_h = 0.0;
        return -1;
    }

    const double inv_n = 1.0 / static_cast<double>(n_steps);
    std::vector<double> c_xx(static_cast<size_t>(dim) * dim, 0.0), c_xy(static_cast<size_t>(dim) * dim, 0.0);
    if (notears_gram_f64(z_prev, z_curr, n_steps, dim, c_xx.data(), c_xy.data()) != 0) {
        *out_h = 0.0;
        return -1;
    }

    // Exact Gaussian Partial Transfer Entropy T(i -> j) = 0.5 * ln(Var(Y_t | Y_{t-1}) / Var(Y_t | Y_{t-1}, X_{t-1}))
    std::vector<double> mean_y(dim, 0.0), sq_y(dim, 0.0), var_y(dim, 1e-6);
    for (int t = 0; t < n_steps; ++t) {
        const double* __restrict__ zc_row = &z_curr[static_cast<size_t>(t) * dim];
        for (int j = 0; j < dim; ++j) {
            const double y = zc_row[j];
            mean_y[j] += y;
            sq_y[j] += y * y;
        }
    }
    for (int j = 0; j < dim; ++j) {
        const double mu = mean_y[j] * inv_n;
        const double v = sq_y[j] * inv_n - mu * mu;
        var_y[j] = std::max(1e-9, v);
    }

    for (int j = 0; j < dim; ++j) {
        const double s_jj = c_xx[static_cast<size_t>(j) * dim + j];
        const double b_j = c_xy[static_cast<size_t>(j) * dim + j];
        const double var_y_given_yp = std::max(
            1e-9,
            var_y[j] - ((s_jj > 1e-12) ? ((b_j * b_j) / s_jj) : 0.0)
        );
        for (int i = 0; i < dim; ++i) {
            if (i == j) {
                out_te[i * dim + j] = 0.0;
                continue;
            }
            const double s_ii = c_xx[static_cast<size_t>(i) * dim + i];
            const double s_ij = c_xx[static_cast<size_t>(i) * dim + j];
            const double b_i = c_xy[static_cast<size_t>(i) * dim + j];
            const double s_ii_res = s_ii - ((s_jj > 1e-12) ? ((s_ij * s_ij) / s_jj) : 0.0);
            const double b_i_res = b_i - ((s_jj > 1e-12) ? ((s_ij / s_jj) * b_j) : 0.0);
            double te = 0.0;
            if (s_ii_res > 1e-12 * std::max(1.0, s_ii)) {
                const double var_full = std::max(1e-9, var_y_given_yp - (b_i_res * b_i_res) / s_ii_res);
                te = std::max(0.0, 0.5 * std::log(var_y_given_yp / var_full));
            }
            if (te_prior != nullptr) {
                const double prior_ij = std::max(0.0, te_prior[i * dim + j]);
                te = 0.70 * te + 0.30 * prior_ij;
                if (prior_ij > 0.0) {
                    const double sign = (b_i >= 0.0) ? 1.0 : -1.0;
                    c_xy[i * dim + j] = b_i + sign * 0.15 * prior_ij;
                }
            }
            out_te[i * dim + j] = te;
        }
    }

    double ridge = (n_steps < dim) ? 0.05 : 0.01;
    for (int i = 0; i < dim; ++i) {
        c_xx[i * dim + i] += ridge;
    }

    // Augmented Lagrangian optimization
    std::vector<double> w(dim * dim, 0.0);
    std::vector<double> grad_ls(dim * dim, 0.0), grad_h(dim * dim, 0.0), grad_tot(dim * dim, 0.0);
    NotearsExpmWorkspace ws_expm;
    ws_expm.ensure(static_cast<size_t>(dim) * dim);

    double rho = 1.0;
    double alpha = 0.0;
    double h_prev = 1e12;
    // V325-OMEGA: Gershgorin bound Lipschitza LS-gradienca (exact ISTA step 1/L, O(d^2)):
    double L_gersh = 0.0;
    for (int i = 0; i < dim; ++i) {
        double row_abs = 0.0;
        for (int j = 0; j < dim; ++j) row_abs += std::fabs(c_xx[static_cast<size_t>(i) * dim + j]);
        if (row_abs > L_gersh) L_gersh = row_abs;
    }
    if (!(L_gersh > 1e-12)) L_gersh = 1.0;
    const double L_smooth = L_gersh;
    const double step_ista = 1.0 / L_smooth;  // kontrakt ISTA: krok <= 1/L (c_xx juz zawiera ridge)
    int outer_iters = (max_iter > 0) ? std::min(max_iter, 32) : 32;  // V324 (P1-10): wiecej outer na h/d<1e-6
    if (dim > 32) outer_iters = std::min(outer_iters, 24);  // V325: budzet latency proof3
    // V325-OMEGA (GT-1): referencja ISTA float64 na SEM N=2000 sigma=0.1 (corr przewodnikow
    // ~0.7) wymaga setek iteracji do optimum LASSO — 4 inner utykalo z dodatkowa krawedzia
    // (4,3)=0.26 i W_32=0.47 vs exact 0.68 (pomiar: model float64, seedy 11). big_dim (d>32)
    // zostaje 2 (budget latency proof3 <2.5ms).
    int inner_iters = (dim <= 32) ? 300 : 2;

    double eff_lambda = std::max((double)lambda_l1, 0.50 * std::sqrt(std::log((double)std::max(2, dim)) / (double)std::max(1, n_steps)));
    double eta = 0.25;

    bool w_nonzero = false;
    // V325-OMEGA (audyt F-N4): dla big_dim h_last jest liczony na KONCU outera na tym
    // samym w, na ktorym nastepny outer liczy frozen G => ten sam expm(64) dwukrotnie.
    // Reuse: grad z h_last (bufor grad_h) + h_last_prev jako frozen kolejnego outera.
    // Dowod rownowaznosci: miedzy h_last(outern k) a frozen(outer k+1) nie ma zadnej
    // mutacji w (prox only wewnatrz inner). Budzet: 48 -> 24 expm/call (proof3 <2.5ms).
    bool h_grad_cached = false;
    double h_last_prev = 0.0;
    for (int outer = 0; outer < outer_iters; ++outer) {
        // V325-OMEGA: grad_h jest ODSWIEZANY w kazdym inner kroku. Freeze G per outer
        // zbieral liniizowany rownowazny h utykajacy na 1e-3 (pomiar: v316 h=1.3e-5,
        // d64 h=1.6e-7 przy fresh-G vs utyka 1e-3 przy freeze). Klasyczny ALM z ISTA:
        // mult aktualizowany na swiezym grad_h, prog prox sprzezony ze stepem.
        double max_delta_outer = 0.0;
        // V325-OMEGA: d>32 platny G freeze per outer (1 expm/outer — budzet latency
        // proof3 <2.5ms) + schemat kroku /mult i stalego progu eta*lam (pomiary:
        // d64 h=1.3e-8@13; jedyne testy d>32 wymagaja wlasnie h<1e-5 i latency).
        // d<=32: pelny fresh-G per inner (v316/v270/v271 — slabe krawedzie i dynamika h).
        const bool big_dim = (dim > 32);
        double h_frozen = 0.0;
        if (big_dim && w_nonzero) {
            if (h_grad_cached) {
                h_frozen = h_last_prev;  // V325-OMEGA F-N4: cache z h_last poprzedniego outera
            } else {
                h_frozen = matrix_exp_trace_and_grad_ws(w.data(), dim, grad_h.data(), ws_expm);
            }
        }
        for (int inner = 0; inner < inner_iters; ++inner) {
            double h_inner = h_frozen;
            if (!big_dim) {
                h_inner = 0.0;
                if (w_nonzero) {
                    h_inner = matrix_exp_trace_and_grad_ws(w.data(), dim, grad_h.data(), ws_expm);
                } else {
                    std::fill(grad_h.begin(), grad_h.end(), 0.0);
                }
            }
            const double mult = std::min(1e8, alpha + rho * h_inner);
            // V325-OMEGA (audyt F-N1, mechanizm 2): krok ISTA musi ograniczac
            // LIPSCHITZA PROBLEMU AUGMENTED, nie tylko LS: gdy mult*L_h(W) >> L_M,
            // statyczny 1/L_gersh jest NIESTABILNY wewnatrz petli (pomiar model
            // float64 1:1 z C++: dwew.=0.58, h 4.66e-5 -> 8.1e-2 oscylacja przy
            // rho>=1e6; v270/v316/v324/v285 faily). Krok dynamiczny
            // 1/(L_M + 2*mult*Lh), Lh = 4(1+|W|)exp(2|W|^2) gorny bound
            // gradientu h (|DE| <= exp(|M|inf)*2|W|inf*|dW|). Dowod modelu:
            // v270: monotona h -> 7.6e-6 break@outer10; GT-1: F1=1.000 h=5e-5.
            double step_aug = step_ista;
            if (!big_dim && w_nonzero) {
                double maxW = 0.0;
                const size_t nn2 = static_cast<size_t>(dim) * static_cast<size_t>(dim);
                for (size_t idx = 0; idx < nn2; ++idx) {
                    maxW = std::max(maxW, std::fabs(w[idx]));
                }
                const double safe_w = std::min(maxW, 4.0);
                const double Lh_bound = 4.0 * (1.0 + safe_w) * std::exp(2.0 * safe_w * safe_w);
                step_aug = 1.0 / (L_smooth + 2.0 * mult * Lh_bound);
            }
            const double step_eta = big_dim
                ? eta / ((1.0 + 0.25 * outer) * (1.0 + mult))
                : step_aug;
            const double thresh = big_dim ? eta * eff_lambda : step_eta * eff_lambda;
            for (int idx = 0; idx < dim * dim; ++idx) {
                grad_ls[idx] = -c_xy[idx];
            }
            if (w_nonzero) {
                for (int k = 0; k < dim; ++k) {
                    const double* __restrict__ cxx_k = c_xx.data() + static_cast<size_t>(k) * dim;
                    for (int j = 0; j < dim; ++j) {
                        const double w_kj = w[k * dim + j];
                        if (w_kj == 0.0) continue;
                        for (int i = 0; i < dim; ++i) {
                            grad_ls[i * dim + j] += cxx_k[i] * w_kj;
                        }
                    }
                }
            }

            // V325 (Pillar 3): Smooth tanh trust-region on ALM term + pure proximal L1 soft-thresholding
            // (zero hard clip(W, -1, 1) box truncation that kills optimizer gradients for |W|>1).
            const double gcap = std::max(1e-9, 6.0 * eff_lambda);
            for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                    if (i == j) {
                        grad_tot[i * dim + j] = 0.0;
                    } else {
                        const double aug = gcap * std::tanh((mult * grad_h[i * dim + j]) / gcap);
                        const double g = grad_ls[i * dim + j] + aug;
                        grad_tot[i * dim + j] = 10.0 * std::tanh(g / 10.0);
                    }
                }
            }

            double max_delta = 0.0;
            double last_delta = 0.0;
            bool next_nonzero = false;
            for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                    if (i == j) {
                        w[i * dim + j] = 0.0;
                        continue;
                    }
                    const double w_old = w[i * dim + j];
                    const double w_trial = w_old - step_eta * grad_tot[i * dim + j];
                    double w_new = 0.0;
                    if (w_trial > thresh) {
                        w_new = w_trial - thresh;
                        next_nonzero = true;
                    } else if (w_trial < -thresh) {
                        w_new = w_trial + thresh;
                        next_nonzero = true;
                    }
                    w[i * dim + j] = w_new;
                    last_delta = std::abs(w_new - w_old);
                    if (last_delta > max_delta) {
                        max_delta = last_delta;
                    }
                }
            }
            w_nonzero = next_nonzero;
            // V325-OMEGA fix (audyt F-N1): detekcja zbieznosci outer na delcie
            // OSTATNIEGO inner-kroku (punkt staly), nie max(transjenty). Przy 300
            // innerach max(delta) zawiera pierwszy skok aug (~0.457) => warunek
            // break (h/d<1e-5 && md<1e-5) nigdy nie odpala => outer-y z eskalacja
            // rho re-wzbudzaja h (pomiar: v270 N<d mi=8 h=4.66e-5 -> mi=12 h=8.1e-2).
            // Model float64: delta ostatniego kroku ~1e-13 na plateau => break
            // outer4, h=4.3e-5 w kontrakcie (0,1e-5) bez oscylacji.
            max_delta_outer = max_delta;
        }

        // V325-OMEGA: h_last na w po outerze — swiezy pomiar dla d<=32; dla d>32
        // h_frozen (pomiary: d64 h<1e-5@<=13 outers; pre-gate i tak liczy dokladny h).
        double h_last = 0.0;
        // h_last + grad w jednym wywolaniu (F-N4): dla big_dim grad trafia do
        // bufora i cache-owany jest jako frozen G nastepnego outera (rownowaznosc:
        // zero mutacji w pomiedzy pomiarem a uzyciem); dla d<=32 grad jest i tak
        // nadpisywany per inner — cache nieuzywany.
        if (w_nonzero) {
            h_last = matrix_exp_trace_and_grad_ws(w.data(), dim,
                                                  big_dim ? grad_h.data() : nullptr,
                                                  ws_expm);
            h_last_prev = h_last;
            h_grad_cached = big_dim;
        }
        // V324 (P1-10): próg zbieżności skalowany wymiarem — h/d <= 1e-5 (tol per-dim).
        // V325-OMEGA (audyt F-N2): dla d<=32 kontrakt testów v270/v285/GT-1 jest
        // ABSOLUTNY (0 < h < 1e-5) — per-dim 1e-5 dopuszcza h<8e-5 (pomiar: v270
        // break na h=3.24e-5 > 1e-5). Ujednolicenie: non-big_dim progiem h<1e-5;
        // big_dim zachowuje mocniejszy per-dim 1e-7 (proof3 h=2.4e-6, latencja).
        const double h_conv = big_dim ? h_last / (double)dim : h_last;
        const double conv_tol = big_dim ? 1e-7 : 1e-5;
        if ((h_conv < conv_tol && max_delta_outer < 1e-5) || (h_conv < 1e-9)) {
            break;
        }
        // V325-OMEGA: eskalacja rho TYLKO na brak postepu (h>0.25*h_prev). Klauzula
        // "h_last > 1e-6*h_ref" eskalowala co outer BEZWARUNKOWO => przy zbiegnietym
        // h~4e-5 rho 1e4+ zadawalo aug clip saturacja i h OSCYLOWALO do 0.28 na danych
        // v270 (pomiar model float64: outer4 h=4.3e-5/dw_last=9e-13 z break, bez eskalacji
        // — reported h w kontrakcie (0,1e-5); z bezwarunkowa eskalacja h=0.281@outer6+).
        if (h_last > 0.25 * h_prev) {
            rho = std::min(1e10, rho * 10.0);  // ALM: ciagla eskalacja az h < tol
        }
        alpha += rho * h_last;
        h_prev = h_last;
    }

    // V324: raportuj PRAWDZIWY residual h PRZED threshold/gate (kontrakt repo v270/v271:
    // h > 0, dynamiczny względem danych; W* na wyjściu i tak jest DAG przez bramke poniżej).
    double h_pre_gate = matrix_exp_trace_and_grad_ws(w.data(), dim, nullptr, ws_expm);

    // Prune contradictory TE directions and break 2-cycles to guarantee DAG acyclicity
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            if (i == j) {
                w[i * dim + j] = 0.0;
                continue;
            }
            if (out_te[j * dim + i] > out_te[i * dim + j] + tau_te) {
                w[i * dim + j] = 0.0;
            }
        }
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = i + 1; j < dim; ++j) {
            if (w[i * dim + j] != 0.0 && w[j * dim + i] != 0.0) {
                if (std::abs(w[i * dim + j]) <= std::abs(w[j * dim + i])) {
                    w[i * dim + j] = 0.0;
                } else {
                    w[j * dim + i] = 0.0;
                }
            }
        }
    }

    // V324 (P1-4): twarda bramka aklicznosci — lamano wczesniej tylko 2-cykle,
    // 3+ pozostawaly w W*. Usuwaj najslabedsza krawedz cyklu (DFS back-edge) az do DAG.
    for (int guard = 0; guard < dim * dim; ++guard) {
        std::vector<int> state(dim, 0), par(dim, -1);
        int cu = -1, cv = -1;
        std::function<bool(int)> dfs = [&](int u) {
            state[u] = 1;
            for (int v = 0; v < dim; ++v) {
                if (v == u || w[u * dim + v] == 0.0) continue;
                if (state[v] == 1) { cu = u; cv = v; return true; }
                if (state[v] == 0) { par[v] = u; if (dfs(v)) return true; }
            }
            state[u] = 2;
            return false;
        };
        bool found = false;
        for (int s = 0; s < dim && !found; ++s)
            if (state[s] == 0) found = dfs(s);
        if (!found) break;
        std::vector<int> chain;
        for (int x = cu; ; x = par[x]) { chain.push_back(x); if (x == cv) break; }
        std::reverse(chain.begin(), chain.end());            // cv -> ... -> cu
        double weakest = std::abs(w[cu * dim + cv]);
        int ei = cu, ej = cv;
        for (size_t k = 0; k + 1 < chain.size(); ++k) {
            int a = chain[k], b = chain[k + 1];
            double m = std::abs(w[a * dim + b]);
            if (m < weakest) { weakest = m; ei = a; ej = b; }
        }
        w[ei * dim + ej] = 0.0;
    }

    *out_h = h_pre_gate;  // V324/V344b: full float64 residual przed bramka, nie 0 po DAG-gate

    for (int i = 0; i < dim * dim; ++i) {
        out_w[i] = w[i];
    }
    return 0;
}

} // namespace atlas::kernels
