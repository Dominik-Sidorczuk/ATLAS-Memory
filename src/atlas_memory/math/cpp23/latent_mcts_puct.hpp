// V271: System-2 Latent MCTS on S^31 Hypersphere with PUCT (-std=c++23).
#pragma once
#include <vector>
#include <cmath>
#include <numbers>
#include <algorithm>
#include <utility>

namespace atlas::kernels {

// V325 (Pillar 1B): Log-barrier + quadratic augmented-Lagrangian hazard penalty strictly in nats:
// B(h) = -ln(1 - h~) + 2 * max(0, h~ - 0.50)^2, h~ = min(max(h, 0), 1 - 1e-4).
// C^1 convex, B(0) = 0, strictly increasing everywhere on [0, 1) (preserves 1e-6 micro-spread).
inline float mcts_hazard_barrier_nats(float haz) noexcept {
    const double h = std::clamp(static_cast<double>(haz), 0.0, 1.0 - 1e-4);
    const double over = std::max(0.0, h - 0.50);
    return static_cast<float>(-std::log(1.0 - h) + 2.0 * over * over);
}

// V325 (Pillar 1B + 2): Geodesic von Mises-Fisher KL pragmatic surprise in nats (kappa_g = 0.5):
// R_prag = 2 * kappa_g * sin^2(d_S(s, c_star) / 2) = sin^2(d_S / 2) in [0, 1] nats.
inline float mcts_pragmatic_kl_nats(const float* __restrict__ s, const float* __restrict__ c_star) noexcept {
    double chord_sq = 0.0;
    for (int j = 0; j < 32; ++j) {
        const double diff = static_cast<double>(s[j]) - static_cast<double>(c_star[j]);
        chord_sq += diff * diff;
    }
    const double d_geo = 2.0 * std::asin(std::clamp(0.5 * std::sqrt(chord_sq), 0.0, 1.0));
    const double half_sin = std::sin(0.5 * d_geo);
    return static_cast<float>(half_sin * half_sin);
}

// V325 (Pillar 2): Riemannian tangent projection + geodesic exponential map on S^31.
inline void mcts_riemannian_transition(
    const float* __restrict__ parent_state, const float* __restrict__ raw, float* __restrict__ out_state
) noexcept {
    double h[32];
    double dot = 0.0;
    for (int j = 0; j < 32; ++j) {
        const double hj = std::tanh(static_cast<double>(raw[j]));
        h[j] = hj;
        dot += hj * static_cast<double>(parent_state[j]);
    }
    double g_r[32];
    double g_n2 = 0.0;
    for (int j = 0; j < 32; ++j) {
        const double gr = h[j] - dot * static_cast<double>(parent_state[j]);
        g_r[j] = gr;
        g_n2 += gr * gr;
    }
    const double g_norm = std::sqrt(g_n2);
    const double r = std::numbers::ln2_v<double> * g_norm;
    if (r <= 1e-12) {
        for (int j = 0; j < 32; ++j) out_state[j] = parent_state[j];
        return;
    }
    constexpr double kHalfPi = 0.5 * std::numbers::pi_v<double>;
    const double theta = kHalfPi * std::tanh(r / kHalfPi);
    const double c = std::cos(theta);
    const double sn = std::sin(theta) / g_norm;
    double out_n2 = 0.0;
    double tmp[32];
    for (int j = 0; j < 32; ++j) {
        const double val = c * static_cast<double>(parent_state[j]) + sn * g_r[j];
        tmp[j] = val;
        out_n2 += val * val;
    }
    const double inv_o = (out_n2 > 1e-24) ? (1.0 / std::sqrt(out_n2)) : 1.0;
    for (int j = 0; j < 32; ++j) out_state[j] = static_cast<float>(tmp[j] * inv_o);
}

struct MCTSNode {
    float state[32];
    int parent;
    int action_from_parent;
    int depth;
    int visits[16];
    int child[16];
    float total_g[16];
    float q_value[16];
    float step_g[16];
    float pragmatic[16];
    float hazard[16];
    float epistemic[16];
};

inline int latent_mcts_search(
    const float* s0, const float* c_star, const float* actions,
    const float* action_hazards, const float* action_epistemic_priors,
    const float* w_s, const float* w_a, const float* bias,
    int n_actions, int n_sims, int max_depth,
    float c_puct, float gamma, float w_prag, float w_haz, float w_epist,
    int* out_best_policy, int* out_policy_len, float* out_action_probs,
    float* out_g_total, float* out_pragmatic_risk, float* out_hazard_cost, float* out_epistemic_gain
) {
    if (!s0 || !c_star || !actions || !w_s || !w_a || !bias || n_actions <= 0 || n_sims <= 0 || max_depth <= 0) return -1;
    if (n_actions > 16) n_actions = 16;
    if (max_depth > 8) max_depth = 8;

    double s0_n2 = 0.0, cs_n2 = 0.0;
    for (int j = 0; j < 32; ++j) {
        s0_n2 += static_cast<double>(s0[j]) * s0[j];
        cs_n2 += static_cast<double>(c_star[j]) * c_star[j];
    }
    if (!(s0_n2 > 1e-24) || !(cs_n2 > 1e-24)) return -2;
    const double inv_s0 = 1.0 / std::sqrt(s0_n2);
    const double inv_cs = 1.0 / std::sqrt(cs_n2);
    float c_star_u[32];
    for (int j = 0; j < 32; ++j) c_star_u[j] = static_cast<float>(static_cast<double>(c_star[j]) * inv_cs);

    std::vector<MCTSNode> tree;
    tree.reserve(n_sims + n_actions + 4);

    MCTSNode root;
    for (int j = 0; j < 32; ++j) root.state[j] = static_cast<float>(static_cast<double>(s0[j]) * inv_s0);
    root.parent = -1; root.action_from_parent = -1; root.depth = 0;
    for (int a = 0; a < n_actions; ++a) {
        root.visits[a] = 0; root.child[a] = -1;
        root.total_g[a] = 0.0f; root.q_value[a] = 0.0f;
        float haz = action_hazards ? action_hazards[a] : 0.0f;
        float haz_bar = mcts_hazard_barrier_nats(haz);
        float epi = action_epistemic_priors ? action_epistemic_priors[a] : 0.0f;
        root.hazard[a] = haz_bar; root.epistemic[a] = epi; root.pragmatic[a] = 0.5f;
        root.step_g[a] = w_prag * 0.5f + w_haz * haz_bar - w_epist * epi;
    }
    tree.push_back(root);

    auto transition_step = [&](const float* __restrict__ parent_state, int act_idx, MCTSNode& out_node, float& out_prag) {
        float raw[32];
        for (int j = 0; j < 32; ++j) raw[j] = bias[j];
        for (int k = 0; k < 32; ++k) {
            const float ps_k = parent_state[k];
            const float* __restrict__ ws_row = w_s + static_cast<size_t>(k) * 32;
            const float ak = actions[act_idx * 32 + k];
            const float* __restrict__ wa_row = w_a + static_cast<size_t>(k) * 32;
            for (int j = 0; j < 32; ++j) {
                raw[j] += ps_k * ws_row[j] + ak * wa_row[j];
            }
        }
        mcts_riemannian_transition(parent_state, raw, out_node.state);
        float prag = mcts_pragmatic_kl_nats(out_node.state, c_star_u);
        out_prag = prag;
        float haz = action_hazards ? action_hazards[act_idx] : 0.0f;
        float haz_bar = mcts_hazard_barrier_nats(haz);
        float epi = action_epistemic_priors ? action_epistemic_priors[act_idx] : 0.0f;
        float step_cost = w_prag * prag + w_haz * haz_bar - w_epist * epi;

        for (int a = 0; a < n_actions; ++a) {
            out_node.visits[a] = 0; out_node.child[a] = -1;
            out_node.total_g[a] = 0.0f; out_node.q_value[a] = 0.0f;
            float a_haz = action_hazards ? action_hazards[a] : 0.0f;
            float a_haz_bar = mcts_hazard_barrier_nats(a_haz);
            float a_epi = action_epistemic_priors ? action_epistemic_priors[a] : 0.0f;
            out_node.hazard[a] = a_haz_bar;
            out_node.epistemic[a] = a_epi;
            out_node.pragmatic[a] = prag;
            out_node.step_g[a] = w_prag * prag + w_haz * a_haz_bar - w_epist * a_epi;
        }
        return step_cost;
    };

    // 1. Initial Evaluation Phase: evaluate all candidate actions at the root at least once
    for (int a = 0; a < n_actions; ++a) {
        MCTSNode child_node;
        child_node.parent = 0; child_node.action_from_parent = a;
        child_node.depth = 1;
        float step_prag = 0.5f;
        float step_cost = transition_step(tree[0].state, a, child_node, step_prag);
        int new_idx = (int)tree.size();
        tree.push_back(child_node);
        tree[0].child[a] = new_idx;
        tree[0].visits[a] = 1;
        tree[0].total_g[a] = step_cost;
        tree[0].q_value[a] = step_cost;
        tree[0].step_g[a] = step_cost;
        tree[0].pragmatic[a] = step_prag;
    }

    // 2. Subsequent PUCT simulations
    for (int sim = n_actions; sim < n_sims; ++sim) {
        int u = 0;
        std::pair<int, int> path[32];
        int path_len = 0;
        while (tree[u].depth < max_depth && path_len < 32) {
            int total_visits = 0;
            float min_g = 1e9f, max_g = -1e9f;
            float q_sel[16];
            for (int a = 0; a < n_actions; ++a) {
                total_visits += tree[u].visits[a];
                // V324 (P1-6): Q niezbadanych ramion = pesymistyczny default (krok-1).
                float q = (tree[u].visits[a] > 0) ? tree[u].q_value[a] : tree[u].step_g[a];
                q_sel[a] = q;
                if (tree[u].step_g[a] < min_g) min_g = tree[u].step_g[a];
                if (tree[u].step_g[a] > max_g) max_g = tree[u].step_g[a];
            }

            // V325 (Pillar 1B): Precision-annealed Active Inference Boltzmann prior in nats:
            // gamma_eff = max(12.0, 3.0 / (max_g - min_g)) when max_g > min_g:
            // baseline inverse temp 12.0/nat is invariant to log-barrier outliers (h->1),
            // while high precision resolves sub-microloop ties down to 1e-6.
            const float step_range = max_g - min_g;
            const float gamma_boltz = (step_range > 1e-12f) ? std::max(12.0f, 3.0f / step_range) : 0.0f;
            float p0[16];
            for (int a = 0; a < n_actions; ++a) {
                const float dg = std::max(0.0f, tree[u].step_g[a] - min_g);
                p0[a] = (gamma_boltz > 0.0f) ? std::exp(-std::min(30.0f, gamma_boltz * dg)) : 1.0f;
            }
            if (action_epistemic_priors) {
                float e_sum = 0.0f;
                for (int a = 0; a < n_actions; ++a) e_sum += std::max(0.0f, action_epistemic_priors[a]);
                if (e_sum > 0.0f) {
                    const float inv_e = 1.0f / e_sum;
                    for (int a = 0; a < n_actions; ++a) {
                        const float epi_norm = std::max(0.0f, action_epistemic_priors[a]) * inv_e;
                        p0[a] *= (0.15f + epi_norm);
                    }
                }
            }
            float p_sum = 0.0f;
            for (int a = 0; a < n_actions; ++a) p_sum += p0[a];
            float inv_sum = (p_sum > 1e-12f) ? (1.0f / p_sum) : (1.0f / (float)n_actions);
            float sqrt_n = std::sqrt((float)total_visits + 1.0f);

            int best_a = 0;
            float best_score = 1e9f;
            for (int a = 0; a < n_actions; ++a) {
                // V324 (P1-6): klasyczny PUCT w JEDNOLITYCH jednostkach kosztu:
                // score = q_raw - bonus. Wczesniejsza normalizacja min-max (q_norm)
                // mieszala jednostki: rozpietosc q ~0.01 z dyskonta gamma mapowana
                // na [0,1] przewazala bonus ~0.1 -> permanentny lock-in jednego ramienia.
                float u_bonus = c_puct * (p0[a] * inv_sum) * sqrt_n / (1.0f + (float)tree[u].visits[a]);
                float score = q_sel[a] - u_bonus;
                if (score < best_score || (score == best_score && q_sel[a] < q_sel[best_a])) {
                    best_score = score;
                    best_a = a;
                }
            }
            path[path_len++] = {u, best_a};
            if (tree[u].child[best_a] == -1) break;
            u = tree[u].child[best_a];
        }

        if (path_len == 0) continue;
        int leaf_u = path[path_len - 1].first, leaf_a = path[path_len - 1].second;
        float leaf_g = 0.0f;
        if (tree[leaf_u].child[leaf_a] == -1) {
            MCTSNode child_node;
            child_node.parent = leaf_u; child_node.action_from_parent = leaf_a;
            child_node.depth = tree[leaf_u].depth + 1;
            float leaf_prag = 0.5f;
            leaf_g = transition_step(tree[leaf_u].state, leaf_a, child_node, leaf_prag);
            int new_idx = (int)tree.size();
            tree.push_back(child_node);
            tree[leaf_u].child[leaf_a] = new_idx;
            tree[leaf_u].pragmatic[leaf_a] = leaf_prag;
            tree[leaf_u].step_g[leaf_a] = leaf_g;
        } else {
            leaf_g = tree[leaf_u].step_g[leaf_a];
        }

        // Exact discounted Bellman backup: G_t = r_t + gamma * G_{t+1}
        float acc_g = leaf_g;
        for (int step = path_len - 1; step >= 0; --step) {
            const int pu = path[step].first;
            const int pa = path[step].second;
            if (step < path_len - 1) {
                acc_g = tree[pu].step_g[pa] + gamma * acc_g;
            }
            tree[pu].visits[pa] += 1;
            tree[pu].total_g[pa] += acc_g;
            tree[pu].q_value[pa] = tree[pu].total_g[pa] / static_cast<float>(tree[pu].visits[pa]);
        }
    }

    int root_total_visits = 0;
    for (int a = 0; a < n_actions; ++a) root_total_visits += tree[0].visits[a];
    for (int a = 0; a < n_actions; ++a) {
        out_action_probs[a] = root_total_visits > 0 ? ((float)tree[0].visits[a] / (float)root_total_visits) : (1.0f / n_actions);
    }

    int cur = 0, plen = 0;
    float total_expected_g = 0.0f, sum_prag = 0.0f, sum_haz = 0.0f, sum_epi = 0.0f, disc = 1.0f;
    while (cur != -1 && plen < max_depth) {
        int best_a = 0, max_v = -1; float min_q = 1e9f;
        for (int a = 0; a < n_actions; ++a) {
            if (tree[cur].visits[a] > max_v || (tree[cur].visits[a] == max_v && tree[cur].q_value[a] < min_q)) {
                max_v = tree[cur].visits[a]; min_q = tree[cur].q_value[a]; best_a = a;
            }
        }
        if (max_v <= 0) break;
        out_best_policy[plen] = best_a;
        total_expected_g += disc * tree[cur].step_g[best_a];
        sum_prag += tree[cur].pragmatic[best_a];
        sum_haz += tree[cur].hazard[best_a];
        sum_epi += tree[cur].epistemic[best_a];
        disc *= gamma;
        plen++;
        cur = tree[cur].child[best_a];
    }

    if (out_policy_len) *out_policy_len = plen;
    if (out_g_total) *out_g_total = total_expected_g;
    if (out_pragmatic_risk) *out_pragmatic_risk = plen > 0 ? (sum_prag / plen) : 0.0f;
    if (out_hazard_cost) *out_hazard_cost = plen > 0 ? (sum_haz / plen) : 0.0f;
    if (out_epistemic_gain) *out_epistemic_gain = plen > 0 ? (sum_epi / plen) : 0.0f;
    return 0;
}

} // namespace atlas::kernels
