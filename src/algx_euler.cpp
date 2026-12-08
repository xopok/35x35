// Bespoke C++20 192-bit Bitset MRV Algorithm X + O(1) Euler & Zero-Split Pruning.
// Targets exact zero-split, 1-split, 2-split, and border-shell core exact-cover instances
// at 10^6 - 10^7 nodes/sec/core!
//
// Compile: g++ -O3 -march=native -shared -fPIC -std=c++20 algx_euler.cpp -o libalgx_euler.so

#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>

namespace {

struct Mask192 {
    uint64_t w[3] = {0, 0, 0};
    inline bool overlaps(const Mask192& o) const noexcept {
        return (w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]);
    }
    inline void set_bit(int b) noexcept { w[b >> 6] |= (1ULL << (b & 63)); }
    inline bool get_bit(int b) const noexcept { return (w[b >> 6] >> (b & 63)) & 1ULL; }
    inline int popcount() const noexcept {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) + __builtin_popcountll(w[2]);
    }
    inline Mask192 operator|(const Mask192& o) const noexcept {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2]}};
    }
};

struct PolyInfo {
    Mask192 cells;
    Mask192 dead_X;
    uint8_t area_idx;
    uint8_t reflex;
    uint16_t h_merged[16];
    uint16_t h_cut[16];
    uint16_t v_merged[16];
    uint16_t v_cut[16];
};

// Check zero-split violation on a single line: returns true if VIOLATED
// (an erased/merged edge sits strictly between two cut edges).
inline bool zs_violated(uint16_t cut_m, uint16_t mrg_m) noexcept {
    if (!cut_m || !mrg_m) return false;
    int lo = __builtin_ctz((unsigned)cut_m);
    int hi = 31 - __builtin_clz((unsigned)cut_m);
    if (hi - lo < 2) return false;
    uint16_t span = (uint16_t)(((1U << (hi - lo + 1)) - 1U) << lo);
    return (mrg_m & span) != 0;
}

// Minimum number of cut segments forced on a line given known cut_m and merged_m:
// Every time cut_m transitions 1 -> (one or more merged bits) -> 1, that forces +1 segment.
inline int min_line_segs(uint16_t cut_m, uint16_t mrg_m) noexcept {
    if (!cut_m) return 0;
    int segs = 1;
    // Walk bits from lowest cut bit to highest cut bit
    int lo = __builtin_ctz((unsigned)cut_m);
    int hi = 31 - __builtin_clz((unsigned)cut_m);
    bool seen_mrg = false;
    for (int b = lo + 1; b <= hi; ++b) {
        if ((mrg_m >> b) & 1U) {
            seen_mrg = true;
        } else if ((cut_m >> b) & 1U) {
            if (seen_mrg) {
                ++segs;
                seen_mrg = false;
            }
        }
    }
    return segs;
}

struct Solver {
    int H, W, n_cells, n_v, n_areas, target_cuts;
    uint32_t zs_h_mask, zs_v_mask;
    uint64_t forced_nonrect_mask; // bit a_idx = 1 if NO rect exists for area_idx
    uint64_t max_nodes;
    uint64_t nodes = 0;
    bool solved = false;
    bool aborted = false;

    std::vector<PolyInfo> polys;
    std::vector<std::vector<int>> cell_polys;
    std::vector<std::vector<int>> area_polys;
    std::vector<int> sol_chosen;

    // Initial line cut/merged state (e.g. from poke pins or boundary conditions)
    uint16_t init_h_cut[16] = {0}, init_h_mrg[16] = {0};
    uint16_t init_v_cut[16] = {0}, init_v_mrg[16] = {0};

    void dfs(
        int depth,
        const Mask192& occ,
        uint64_t used_areas,
        const Mask192& dead_X,
        int cur_NL,
        const uint16_t h_cut[16], const uint16_t h_mrg[16],
        const uint16_t v_cut[16], const uint16_t v_mrg[16]
    ) {
        if (solved || aborted) return;
        if (++nodes >= max_nodes) { aborted = true; return; }

        if (depth == n_areas) {
            // Final exact check
            int cuts = (n_areas - 1) + cur_NL - (n_v - dead_X.popcount());
            if (cuts <= target_cuts) {
                solved = true;
            }
            return;
        }

        // O(1) Euler cut bound: (n_areas - 1) + NL_min - NX_max > target_cuts -> PRUNE!
        uint64_t rem_areas = (((1ULL << n_areas) - 1ULL) ^ used_areas);
        int nl_min = cur_NL + __builtin_popcountll(rem_areas & forced_nonrect_mask);
        int nx_max = n_v - dead_X.popcount();
        if ((n_areas - 1) + nl_min - nx_max > target_cuts) return;

        // O(H+W) per-line minimum segment bound
        int lb_segs = 0;
        for (int i = 0; i < H - 1; ++i) lb_segs += min_line_segs(h_cut[i], h_mrg[i]);
        for (int j = 0; j < W - 1; ++j) lb_segs += min_line_segs(v_cut[j], v_mrg[j]);
        if (lb_segs > target_cuts) return;

        // Dynamic MRV: choose tightest uncovered cell OR tightest unused area!
        int best_cnt = 1e9;
        bool best_is_area = false;
        int best_id = -1;

        // Check unused areas first (often tightest for primes & small areas)
        for (int a = 0; a < n_areas; ++a) {
            if ((used_areas >> a) & 1ULL) continue;
            int cnt = 0;
            for (int pid : area_polys[a]) {
                const auto& P = polys[pid];
                if (occ.overlaps(P.cells)) continue;
                ++cnt;
                if (cnt >= best_cnt) break;
            }
            if (cnt == 0) return;
            if (cnt < best_cnt) {
                best_cnt = cnt; best_is_area = true; best_id = a;
                if (cnt == 1) break;
            }
        }

        if (best_cnt > 1) {
            for (int cl = 0; cl < n_cells; ++cl) {
                if (occ.get_bit(cl)) continue;
                int cnt = 0;
                for (int pid : cell_polys[cl]) {
                    const auto& P = polys[pid];
                    if ((used_areas >> P.area_idx) & 1ULL) continue;
                    if (occ.overlaps(P.cells)) continue;
                    ++cnt;
                    if (cnt >= best_cnt) break;
                }
                if (cnt == 0) return;
                if (cnt < best_cnt) {
                    best_cnt = cnt; best_is_area = false; best_id = cl;
                    if (cnt == 1) break;
                }
            }
        }

        const auto& cands = best_is_area ? area_polys[best_id] : cell_polys[best_id];
        uint16_t nhc[16], nhm[16], nvc[16], nvm[16];

        for (int pid : cands) {
            const auto& P = polys[pid];
            if ((used_areas >> P.area_idx) & 1ULL) continue;
            if (occ.overlaps(P.cells)) continue;

            // Update line masks & check zero-split violations immediately!
            bool bad = false;
            for (int i = 0; i < H - 1; ++i) {
                nhc[i] = h_cut[i] | P.h_cut[i];
                nhm[i] = h_mrg[i] | P.h_merged[i];
                if (((zs_h_mask >> i) & 1U) && zs_violated(nhc[i], nhm[i])) {
                    bad = true; break;
                }
            }
            if (bad) continue;
            for (int j = 0; j < W - 1; ++j) {
                nvc[j] = v_cut[j] | P.v_cut[j];
                nvm[j] = v_mrg[j] | P.v_merged[j];
                if (((zs_v_mask >> j) & 1U) && zs_violated(nvc[j], nvm[j])) {
                    bad = true; break;
                }
            }
            if (bad) continue;

            sol_chosen.push_back(pid);
            dfs(depth + 1, occ | P.cells, used_areas | (1ULL << P.area_idx),
                dead_X | P.dead_X, cur_NL + P.reflex, nhc, nhm, nvc, nvm);
            if (solved) return;
            sol_chosen.pop_back();
            if (aborted) return;
        }
    }
};

} // namespace

extern "C" {

// Returns: 1 = SOLVED (out_chosen filled with n_areas poly indices),
//          0 = PROVEN INFEASIBLE,
//         -1 = NODE LIMIT REACHED.
int solve_algx_euler_c(
    int H, int W, int n_areas, int target_cuts,
    uint32_t zs_h_mask, uint32_t zs_v_mask,
    int n_polys,
    const int* poly_cells, const int* poly_offsets,
    const int* poly_area_idx, const int* poly_reflex,
    uint64_t max_nodes,
    uint64_t* out_nodes,
    int* out_chosen
) {
    if (H * W > 192 || (H - 1) * (W - 1) > 192 || H > 16 || W > 16 || n_areas > 63) {
        return -2;
    }
    Solver S;
    S.H = H; S.W = W;
    S.n_cells = H * W;
    S.n_v = (H - 1) * (W - 1);
    S.n_areas = n_areas;
    S.target_cuts = target_cuts;
    S.zs_h_mask = zs_h_mask;
    S.zs_v_mask = zs_v_mask;
    S.max_nodes = max_nodes;
    S.polys.resize(n_polys);
    S.cell_polys.resize(S.n_cells);
    S.area_polys.resize(n_areas);

    uint64_t has_rect_mask = 0;
    std::vector<uint8_t> mark(S.n_cells, 0);

    for (int k = 0; k < n_polys; ++k) {
        PolyInfo& P = S.polys[k];
        std::memset(P.h_merged, 0, sizeof(P.h_merged));
        std::memset(P.h_cut, 0, sizeof(P.h_cut));
        std::memset(P.v_merged, 0, sizeof(P.v_merged));
        std::memset(P.v_cut, 0, sizeof(P.v_cut));
        P.area_idx = (uint8_t)poly_area_idx[k];
        P.reflex = (uint8_t)poly_reflex[k];
        if (P.reflex == 0) has_rect_mask |= (1ULL << P.area_idx);

        int s0 = poly_offsets[k], s1 = poly_offsets[k + 1];
        for (int p = s0; p < s1; ++p) {
            int cl = poly_cells[p];
            P.cells.set_bit(cl);
            mark[cl] = 1;
            S.cell_polys[cl].push_back(k);
        }
        S.area_polys[P.area_idx].push_back(k);

        // Compute dead_X vertices (vertices where poly covers >= 2 of 4 incident cells)
        for (int p = s0; p < s1; ++p) {
            int cl = poly_cells[p];
            int i = cl / W, j = cl % W;
            // H-edges incident to (i, j)
            if (i > 0) {
                if (mark[(i - 1) * W + j]) P.h_merged[i - 1] |= (uint16_t)(1U << j);
                else P.h_cut[i - 1] |= (uint16_t)(1U << j);
            }
            if (i + 1 < H) {
                if (mark[(i + 1) * W + j]) P.h_merged[i] |= (uint16_t)(1U << j);
                else P.h_cut[i] |= (uint16_t)(1U << j);
            }
            // V-edges incident to (i, j)
            if (j > 0) {
                if (mark[i * W + (j - 1)]) P.v_merged[j - 1] |= (uint16_t)(1U << i);
                else P.v_cut[j - 1] |= (uint16_t)(1U << i);
            }
            if (j + 1 < W) {
                if (mark[i * W + (j + 1)]) P.v_merged[j] |= (uint16_t)(1U << i);
                else P.v_cut[j] |= (uint16_t)(1U << i);
            }
            // Interior vertices incident to (i, j)
            for (int vi = std::max(0, i - 1); vi <= std::min(H - 2, i); ++vi) {
                for (int vj = std::max(0, j - 1); vj <= std::min(W - 2, j); ++vj) {
                    int cnt = mark[vi * W + vj] + mark[vi * W + vj + 1]
                            + mark[(vi + 1) * W + vj] + mark[(vi + 1) * W + vj + 1];
                    if (cnt >= 2) P.dead_X.set_bit(vi * (W - 1) + vj);
                }
            }
        }
        for (int p = s0; p < s1; ++p) mark[poly_cells[p]] = 0;
    }

    S.forced_nonrect_mask = (((1ULL << n_areas) - 1ULL) ^ has_rect_mask);
    S.sol_chosen.reserve(n_areas);

    Mask192 empty_occ, empty_dead;
    uint16_t z16[16] = {0};
    S.dfs(0, empty_occ, 0ULL, empty_dead, 0, z16, z16, z16, z16);

    *out_nodes = S.nodes;
    if (S.solved) {
        for (int i = 0; i < n_areas; ++i) out_chosen[i] = S.sol_chosen[i];
        return 1;
    }
    return S.aborted ? -1 : 0;
}

} // extern "C"
