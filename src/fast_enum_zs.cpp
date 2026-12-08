// Fixed & expanded C++20 polyomino enumerator for 35x35 grid puzzle.
// Fixes the silent `box > max_a + 64` and `max_l_span = 7` bugs!
// Computes exact 270-degree reflex corner count r(p) for every emitted polyomino.
//
// Modes:
//   mode = 0: Rectangles + Unbounded-Box L-shapes (r(p) in {0, 1})
//   mode = 1 (ZS_Pool): mode 0 + Zero-Split-Compatible C2 shapes:
//             U/C-shapes, 2-step Ferrers staircases, Tall 3x3+ Z/S-chairs (r(p) == 2)
//   mode = 2 (General_Pool): mode 1 + compact T-shapes & compact 2x3/3x2 Z/S-shapes (r(p) == 2)
//
// Compile: g++ -O3 -march=native -shared -fPIC -std=c++20 fast_enum_zs.cpp -o fast_enum_zs.so

#include <cstdint>
#include <vector>
#include <algorithm>
#include <unordered_set>

namespace {

struct VecHash {
    size_t operator()(const std::vector<int>& v) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int x : v) {
            h ^= (uint64_t)(x + 1);
            h *= 1099511628211ULL;
        }
        return (size_t)h;
    }
};

// Exact count of 270-degree reflex corners of a simply-connected grid polyomino
// on an H x W macro-grid (each interior macro-vertex where exactly 3 of 4 incident
// cells belong to the polyomino contributes +1 reflex corner).
inline int count_reflex(int H, int W, const std::vector<int>& cells, std::vector<uint8_t>& mark) {
    int i_min = H, i_max = -1, j_min = W, j_max = -1;
    for (int cl : cells) {
        int i = cl / W, j = cl % W;
        mark[cl] = 1;
        if (i < i_min) i_min = i;
        if (i > i_max) i_max = i;
        if (j < j_min) j_min = j;
        if (j > j_max) j_max = j;
    }
    int ref = 0;
    for (int i = i_min; i < i_max; ++i) {
        for (int j = j_min; j < j_max; ++j) {
            int s = mark[i * W + j] + mark[i * W + (j + 1)]
                  + mark[(i + 1) * W + j] + mark[(i + 1) * W + (j + 1)];
            if (s == 3) ++ref;
        }
    }
    for (int cl : cells) mark[cl] = 0;
    return ref;
}

// Check if a polyomino is strictly zero-split compatible:
// For every internal grid line, its pattern of MERGED edges (both sides in poly)
// cannot split a line's CUT pattern? Wait: a single polyomino forces a line split
// iff on some internal H-line or V-line, there is an edge NOT merged between two
// boundary-to-boundary... Actually, Theorem 2's exact local condition:
// A polyomino forces a split on H-line y (between row i and i+1) iff its merged
// edges on line y are strictly interior AND on the SAME line it has cut edges on
// BOTH left and right of a merged run (pattern CUT ... MERGED ... CUT on the poly's
// own boundary, like T-shape crossbar or compact 2-row Z-shape!).
inline bool is_zs_compatible_shape(int H, int W, const std::vector<int>& cells, std::vector<uint8_t>& mark) {
    int i_min = H, i_max = -1, j_min = W, j_max = -1;
    for (int cl : cells) {
        int i = cl / W, j = cl % W;
        mark[cl] = 1;
        if (i < i_min) i_min = i;
        if (i > i_max) i_max = i;
        if (j < j_min) j_min = j;
        if (j > j_max) j_max = j;
    }
    bool ok = true;
    // Check each internal H-line between row i and i+1 inside bbox
    for (int i = i_min; i < i_max && ok; ++i) {
        // Scan j from j_min to j_max: edge is CUT if mark[i,j] != mark[i+1,j],
        // MERGED if both 1, EMPTY if both 0.
        // Pattern CUT ... MERGED ... CUT on the same line forces a split!
        int state = 0; // 0=none, 1=seen_cut, 2=seen_cut_then_merged
        for (int j = j_min; j <= j_max; ++j) {
            uint8_t a = mark[i * W + j];
            uint8_t b = mark[(i + 1) * W + j];
            if (a != b) { // CUT
                if (state == 0) state = 1;
                else if (state == 2) { ok = false; break; }
            } else if (a == 1) { // MERGED
                if (state == 1) state = 2;
            }
        }
    }
    // Check each internal V-line between col j and j+1 inside bbox
    for (int j = j_min; j < j_max && ok; ++j) {
        int state = 0;
        for (int i = i_min; i <= i_max; ++i) {
            uint8_t a = mark[i * W + j];
            uint8_t b = mark[i * W + (j + 1)];
            if (a != b) { // CUT
                if (state == 0) state = 1;
                else if (state == 2) { ok = false; break; }
            } else if (a == 1) { // MERGED
                if (state == 1) state = 2;
            }
        }
    }
    for (int cl : cells) mark[cl] = 0;
    return ok;
}

} // namespace

extern "C" {

int enumerate_polys_zs_c(
    int H, int W,
    const int* r, const int* c,
    const uint8_t* free_mask,
    const uint8_t* area_mask, int max_area_len, // area_mask has length max_area_len+1 (e.g. 57 for 1..56)
    int mode,           // 0=Rect+UnboundedL, 1=ZS_Pool, 2=General_Pool
    int max_l_span,     // e.g. 20 (unbounded)
    int max_c2_cells,   // e.g. 5 or 6 for general Redelmeier C2 enumeration
    int* out_cells, int max_out_cells,
    int* out_offsets, int* out_areas, int* out_reflex, int max_out_polys
) {
    int max_a = 0;
    for (int a = 1; a <= max_area_len; ++a) if (area_mask[a]) max_a = a;
    if (max_a == 0) return 0;

    std::vector<int> rp(H + 1, 0), cp(W + 1, 0);
    for (int i = 0; i < H; ++i) rp[i + 1] = rp[i] + r[i];
    for (int j = 0; j < W; ++j) cp[j + 1] = cp[j] + c[j];

    std::vector<int> blk((H + 1) * (W + 1), 0);
    for (int i = 0; i < H; ++i) {
        int rs = 0;
        for (int j = 0; j < W; ++j) {
            rs += (free_mask[i * W + j] ? 0 : 1);
            blk[(i + 1) * (W + 1) + (j + 1)] = blk[i * (W + 1) + (j + 1)] + rs;
        }
    }
    auto rfree = [&](int i1, int j1, int i2, int j2) -> bool {
        return (blk[(i2 + 1) * (W + 1) + (j2 + 1)]
              - blk[i1 * (W + 1) + (j2 + 1)]
              - blk[(i2 + 1) * (W + 1) + j1]
              + blk[i1 * (W + 1) + j1]) == 0;
    };

    std::unordered_set<std::vector<int>, VecHash> seen;
    seen.reserve(32768);
    int count = 0;
    int cpos = 0;
    std::vector<uint8_t> mark(H * W, 0);

    auto emit = [&](std::vector<int>&& cells, int ar, int ref) {
        if (count >= max_out_polys || cpos + (int)cells.size() > max_out_cells) return;
        if (seen.insert(cells).second) {
            out_offsets[count] = cpos;
            out_areas[count] = ar;
            out_reflex[count] = ref;
            for (int cl : cells) out_cells[cpos++] = cl;
            ++count;
        }
    };

    // 1. All Rectangles (reflex = 0)
    for (int i1 = 0; i1 < H; ++i1) {
        for (int i2 = i1; i2 < H; ++i2) {
            int dh = rp[i2 + 1] - rp[i1];
            if (dh > max_a) break;
            for (int j1 = 0; j1 < W; ++j1) {
                for (int j2 = j1; j2 < W; ++j2) {
                    int ar = dh * (cp[j2 + 1] - cp[j1]);
                    if (ar > max_a) break;
                    if (!rfree(i1, j1, i2, j2)) break;
                    if (ar <= max_area_len && area_mask[ar]) {
                        std::vector<int> cells;
                        cells.reserve((i2 - i1 + 1) * (j2 - j1 + 1));
                        for (int i = i1; i <= i2; ++i)
                            for (int j = j1; j <= j2; ++j)
                                cells.push_back(i * W + j);
                        emit(std::move(cells), ar, 0);
                    }
                }
            }
        }
    }

    // 2. All Pure L-shapes (reflex = 1) with EXACT minimum-arm lower bound (NO box>max_a+64 bug!)
    for (int i1 = 0; i1 < H; ++i1) {
        int i2_lim = std::min(H, i1 + max_l_span);
        for (int i2 = i1 + 1; i2 < i2_lim; ++i2) {
            int dh = rp[i2 + 1] - rp[i1];
            int min_h = std::min(r[i1], r[i2]);
            for (int j1 = 0; j1 < W; ++j1) {
                int j2_lim = std::min(W, j1 + max_l_span);
                for (int j2 = j1 + 1; j2 < j2_lim; ++j2) {
                    int dw = cp[j2 + 1] - cp[j1];
                    int min_w = std::min(c[j1], c[j2]);
                    // Exact lower bound on any L-shape spanning [i1..i2] x [j1..j2]:
                    int min_l_area = min_h * dw + min_w * dh - min_h * min_w;
                    if (min_l_area > max_a) break; // increasing j2 only increases dw and min_l_area
                    int box = dh * dw;
                    for (int ci = i1; ci < i2; ++ci) {
                        int ht = rp[ci + 1] - rp[i1];
                        int hb = rp[i2 + 1] - rp[ci + 1];
                        for (int cj = j1; cj < j2; ++cj) {
                            int wl = cp[cj + 1] - cp[j1];
                            int wr = cp[j2 + 1] - cp[cj + 1];
                            // 4 corner-cut orientations
                            int a0 = box - ht * wl;
                            if (a0 >= 1 && a0 <= max_a && area_mask[a0] &&
                                rfree(i1, cj + 1, ci, j2) && rfree(ci + 1, j1, i2, j2)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i <= ci && j <= cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a0, 1);
                            }
                            int a1 = box - ht * wr;
                            if (a1 >= 1 && a1 <= max_a && area_mask[a1] &&
                                rfree(i1, j1, ci, cj) && rfree(ci + 1, j1, i2, j2)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i <= ci && j > cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a1, 1);
                            }
                            int a2 = box - hb * wl;
                            if (a2 >= 1 && a2 <= max_a && area_mask[a2] &&
                                rfree(i1, j1, ci, j2) && rfree(ci + 1, cj + 1, i2, j2)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i > ci && j <= cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a2, 1);
                            }
                            int a3 = box - hb * wr;
                            if (a3 >= 1 && a3 <= max_a && area_mask[a3] &&
                                rfree(i1, j1, ci, j2) && rfree(ci + 1, j1, i2, cj)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i > ci && j > cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a3, 1);
                            }
                        }
                    }
                }
            }
        }
    }

    if (mode == 0 || max_c2_cells < 4) {
        out_offsets[count] = cpos;
        return count;
    }

    // 3. Compact C2 shapes (reflex == 2, <= max_c2_cells macro-cells, simply connected)
    //    via clean Redelmeier DFS per starting cell.
    //    Since max_c2_cells <= 6, NO holes are possible (minimum hole needs 8 cells!).
    //    In mode == 1 (ZS_Pool), filter strictly to is_zs_compatible_shape == true
    //    (keeps U/C-shapes, 2-step Ferrers staircases, Tall 3x3+ Z/S-chairs; drops T & 2x3 Z!).
    //    In mode == 2 (General_Pool), keep all reflex == 2 shapes!
    std::vector<int> cell_area(H * W, 0);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j)
            cell_area[i * W + j] = r[i] * c[j];

    std::vector<int> cur;
    cur.reserve(max_c2_cells);
    std::vector<uint8_t> in_cur(H * W, 0);
    std::vector<uint8_t> blocked(H * W, 0);

    const int di[4] = {-1, 1, 0, 0};
    const int dj[4] = {0, 0, -1, 1};

    auto dfs = [&](auto&& self, int start_cl, int cur_area, std::vector<int>& frontier, int f_idx) -> void {
        if ((int)cur.size() >= 4 && cur_area <= max_a && area_mask[cur_area]) {
            // Only emit if reflex == 2 (Rect and L already emitted above with unbounded span!)
            int ref = count_reflex(H, W, cur, mark);
            if (ref == 2) {
                if (mode == 2 || is_zs_compatible_shape(H, W, cur, mark)) {
                    std::vector<int> sorted_c = cur;
                    std::sort(sorted_c.begin(), sorted_c.end());
                    emit(std::move(sorted_c), cur_area, 2);
                }
            }
        }
        if ((int)cur.size() >= max_c2_cells) return;
        if (count >= max_out_polys) return;

        int f_end = (int)frontier.size();
        for (int k = f_idx; k < f_end; ++k) {
            int nxt = frontier[k];
            int na = cur_area + cell_area[nxt];
            if (na > max_a) continue;

            cur.push_back(nxt);
            in_cur[nxt] = 1;
            int ni = nxt / W, nj = nxt % W;
            int pushed = 0;
            for (int d = 0; d < 4; ++d) {
                int ti = ni + di[d], tj = nj + dj[d];
                if (ti < 0 || ti >= H || tj < 0 || tj >= W) continue;
                int tcl = ti * W + tj;
                if (tcl <= start_cl || !free_mask[tcl] || in_cur[tcl] || blocked[tcl]) continue;
                blocked[tcl] = 1;
                frontier.push_back(tcl);
                ++pushed;
            }
            self(self, start_cl, na, frontier, k + 1);
            for (int p = 0; p < pushed; ++p) {
                blocked[frontier.back()] = 0;
                frontier.pop_back();
            }
            in_cur[nxt] = 0;
            cur.pop_back();
        }
    };

    std::vector<int> frontier;
    frontier.reserve(64);
    for (int s = 0; s < H * W; ++s) {
        if (!free_mask[s] || cell_area[s] > max_a) continue;
        cur.clear();
        cur.push_back(s);
        in_cur[s] = 1;
        frontier.clear();
        int si = s / W, sj = s % W;
        for (int d = 0; d < 4; ++d) {
            int ti = si + di[d], tj = sj + dj[d];
            if (ti < 0 || ti >= H || tj < 0 || tj >= W) continue;
            int tcl = ti * W + tj;
            if (tcl <= s || !free_mask[tcl]) continue;
            blocked[tcl] = 1;
            frontier.push_back(tcl);
        }
        dfs(dfs, s, cell_area[s], frontier, 0);
        for (int tcl : frontier) blocked[tcl] = 0;
        in_cur[s] = 0;
    }

    out_offsets[count] = cpos;
    return count;
}

} // extern "C"
