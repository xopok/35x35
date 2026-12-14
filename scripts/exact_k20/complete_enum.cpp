// Complete simply-connected polyomino enumerator for Shape-Pool Completeness Audit!
// Enumerates ALL 4-connected, simply-connected (hole-free) polyominoes on H x W grid (r, c)
// with area in [1..49], up to (max_cells, max_reflex), with optional strict 0H+0V filter
// (is_zs_compatible_shape, which is 100% mathematically necessary for any 0H+0V solution!).
//
// Compile: g++ -O3 -march=native -shared -fPIC -std=c++20 complete_enum.cpp -o libcomplete_enum.so

#include <cstdint>
#include <vector>
#include <algorithm>
#include <queue>

namespace {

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

// Check hole-free (simply connected) on the H x W macro-grid!
// Only needed when cells.size() >= 8 (a hole requires >= 8 surrounding cells).
inline bool is_simply_connected(int H, int W, const std::vector<int>& cells, std::vector<uint8_t>& mark) {
    if (cells.size() < 8) return true;
    int i_min = H, i_max = -1, j_min = W, j_max = -1;
    for (int cl : cells) {
        int i = cl / W, j = cl % W;
        mark[cl] = 1;
        if (i < i_min) i_min = i;
        if (i > i_max) i_max = i;
        if (j < j_min) j_min = j;
        if (j > j_max) j_max = j;
    }
    int bh = (i_max - i_min + 1) + 2;
    int bw = (j_max - j_min + 1) + 2;
    std::vector<uint8_t> vis(bh * bw, 0);
    std::vector<int> q;
    q.reserve(bh * bw);
    q.push_back(0);
    vis[0] = 1;
    int qh = 0;
    const int di[4] = {-1, 1, 0, 0};
    const int dj[4] = {0, 0, -1, 1};
    while (qh < (int)q.size()) {
        int u = q[qh++];
        int ui = u / bw, uj = u % bw;
        for (int d = 0; d < 4; ++d) {
            int vi = ui + di[d], vj = uj + dj[d];
            if (vi < 0 || vi >= bh || vj < 0 || vj >= bw) continue;
            int v = vi * bw + vj;
            if (vis[v]) continue;
            // Check if inside polyomino
            if (vi >= 1 && vi <= bh - 2 && vj >= 1 && vj <= bw - 2) {
                int gi = i_min + (vi - 1), gj = j_min + (vj - 1);
                if (mark[gi * W + gj]) continue;
            }
            vis[v] = 1;
            q.push_back(v);
        }
    }
    for (int cl : cells) mark[cl] = 0;
    return (int)q.size() == bh * bw - (int)cells.size();
}

// 100% mathematically necessary condition for ANY piece in a 0H+0V solution:
// On no internal H-line or V-line can the piece's own boundary exhibit CUT ... MERGED ... CUT.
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
    for (int i = i_min; i < i_max && ok; ++i) {
        int state = 0;
        for (int j = j_min; j <= j_max; ++j) {
            uint8_t a = mark[i * W + j];
            uint8_t b = mark[(i + 1) * W + j];
            if (a != b) {
                if (state == 0) state = 1;
                else if (state == 2) { ok = false; break; }
            } else if (a == 1) {
                if (state == 1) state = 2;
            }
        }
    }
    for (int j = j_min; j < j_max && ok; ++j) {
        int state = 0;
        for (int i = i_min; i <= i_max; ++i) {
            uint8_t a = mark[i * W + j];
            uint8_t b = mark[i * W + (j + 1)];
            if (a != b) {
                if (state == 0) state = 1;
                else if (state == 2) { ok = false; break; }
            } else if (a == 1) {
                if (state == 1) state = 2;
            }
        }
    }
    for (int cl : cells) mark[cl] = 0;
    return ok;
}

// Fast exact check: does ANY piece in a 0H+0V solution have a non-convex row/col?
// Actually, check if a polyomino has a "bad pocket" that already forces CUT..MERGED..CUT?
// Note: adding cells CAN fill a pocket, so we CANNOT prune mid-DFS by is_zs_compatible_shape!
// We ONLY filter emitted complete polyominoes, guaranteeing 100% completeness!

// 100% lossless necessary condition for ANY piece in an s <= 1 solution where line (split_dir, split_idx)
// is the ONLY line allowed <= 1 split (split_dir: 0=H, 1=V):
//   - Every other internal line cannot exhibit CUT ... MERGED ... CUT (0 splits).
//   - Line (split_dir, split_idx) itself cannot exhibit CUT ... MERGED ... CUT ... MERGED ... CUT (<= 1 split).
inline bool is_s1_compatible_shape(int H, int W, const std::vector<int>& cells, std::vector<uint8_t>& mark,
                                   int split_dir, int split_idx) {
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
    for (int i = i_min; i < i_max && ok; ++i) {
        int max_runs = (split_dir == 0 && i == split_idx) ? 2 : 1;
        int runs = 0;
        bool in_cut = false;
        bool seen_merged_after_cut = false;
        for (int j = j_min; j <= j_max; ++j) {
            uint8_t a = mark[i * W + j];
            uint8_t b = mark[(i + 1) * W + j];
            if (a != b) { // CUT
                if (!in_cut) {
                    if (runs == 0 || seen_merged_after_cut) ++runs;
                    in_cut = true;
                    seen_merged_after_cut = false;
                    if (runs > max_runs) { ok = false; break; }
                }
            } else if (a == 1) { // MERGED
                in_cut = false;
                if (runs > 0) seen_merged_after_cut = true;
            }
            // Note: if a==0 && b==0 (EMPTY outside poly), we do NOT know whether another piece cuts or merges it;
            // so EMPTY does NOT force a merged gap! Only MERGED (a==1 && b==1) forces a separation between cut runs!
        }
    }
    for (int j = j_min; j < j_max && ok; ++j) {
        int max_runs = (split_dir == 1 && j == split_idx) ? 2 : 1;
        int runs = 0;
        bool in_cut = false;
        bool seen_merged_after_cut = false;
        for (int i = i_min; i <= i_max; ++i) {
            uint8_t a = mark[i * W + j];
            uint8_t b = mark[i * W + (j + 1)];
            if (a != b) { // CUT
                if (!in_cut) {
                    if (runs == 0 || seen_merged_after_cut) ++runs;
                    in_cut = true;
                    seen_merged_after_cut = false;
                    if (runs > max_runs) { ok = false; break; }
                }
            } else if (a == 1) { // MERGED
                in_cut = false;
                if (runs > 0) seen_merged_after_cut = true;
            }
        }
    }
    for (int cl : cells) mark[cl] = 0;
    return ok;
}

} // namespace

extern "C" {

int enumerate_complete_s1_c(
    int H, int W,
    const int* r, const int* c,
    int max_area,
    int max_cells,
    int max_reflex,
    int split_dir,      // 0=H, 1=V
    int split_idx,
    int* out_cells, int max_out_cells,
    int* out_offsets, int* out_areas, int* out_reflex, int max_out_polys,
    int* out_truncated
) {
    *out_truncated = 0;
    std::vector<int> cell_area(H * W, 0);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j)
            cell_area[i * W + j] = r[i] * c[j];

    std::vector<uint8_t> mark(H * W, 0);
    std::vector<int> cur;
    cur.reserve(64);
    std::vector<uint8_t> in_cur(H * W, 0);
    std::vector<uint8_t> blocked(H * W, 0);

    int count = 0;
    int cpos = 0;
    long long dfs_nodes = 0;
    const long long MAX_DFS_NODES = 12000000LL;
    const int di[4] = {-1, 1, 0, 0};
    const int dj[4] = {0, 0, -1, 1};

    auto dfs = [&](auto&& self, int start_cl, int cur_area, std::vector<int>& frontier, int f_idx) -> void {
        if (++dfs_nodes > MAX_DFS_NODES) { *out_truncated = 2; return; }
        if (cur_area >= 1 && cur_area <= max_area) {
            if (is_simply_connected(H, W, cur, mark)) {
                int ref = count_reflex(H, W, cur, mark);
                if (ref <= max_reflex && is_s1_compatible_shape(H, W, cur, mark, split_dir, split_idx)) {
                    if (count >= max_out_polys || cpos + (int)cur.size() > max_out_cells) {
                        *out_truncated = 1;
                        return;
                    }
                    std::vector<int> sc = cur;
                    std::sort(sc.begin(), sc.end());
                    out_offsets[count] = cpos;
                    out_areas[count] = cur_area;
                    out_reflex[count] = ref;
                    for (int cl : sc) out_cells[cpos++] = cl;
                    ++count;
                }
            }
        }
        if ((int)cur.size() >= max_cells || *out_truncated) return;
        int f_end = (int)frontier.size();
        for (int k = f_idx; k < f_end; ++k) {
            int nxt = frontier[k];
            int na = cur_area + cell_area[nxt];
            if (na > max_area) continue;
            cur.push_back(nxt);
            in_cur[nxt] = 1;
            int ni = nxt / W, nj = nxt % W;
            int pushed = 0;
            for (int d = 0; d < 4; ++d) {
                int ti = ni + di[d], tj = nj + dj[d];
                if (ti < 0 || ti >= H || tj < 0 || tj >= W) continue;
                int tcl = ti * W + tj;
                if (tcl <= start_cl || in_cur[tcl] || blocked[tcl]) continue;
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
            if (*out_truncated) return;
        }
    };

    std::vector<int> frontier;
    frontier.reserve(128);
    for (int s = 0; s < H * W; ++s) {
        if (cell_area[s] > max_area) continue;
        cur.clear();
        cur.push_back(s);
        in_cur[s] = 1;
        frontier.clear();
        int si = s / W, sj = s % W;
        for (int d = 0; d < 4; ++d) {
            int ti = si + di[d], tj = sj + dj[d];
            if (ti < 0 || ti >= H || tj < 0 || tj >= W) continue;
            int tcl = ti * W + tj;
            if (tcl <= s) continue;
            blocked[tcl] = 1;
            frontier.push_back(tcl);
        }
        dfs(dfs, s, cell_area[s], frontier, 0);
        for (int tcl : frontier) blocked[tcl] = 0;
        in_cur[s] = 0;
        if (*out_truncated) break;
    }
    out_offsets[count] = cpos;
    return count;
}

int enumerate_complete_c(
    int H, int W,
    const int* r, const int* c,
    int max_area,       // 49
    int max_cells,      // e.g. 49 for unbounded!
    int max_reflex,     // e.g. 99 for unbounded!
    int zs_only,        // 1 => filter by is_zs_compatible_shape (100% complete for 0H+0V!)
    int* out_cells, int max_out_cells,
    int* out_offsets, int* out_areas, int* out_reflex, int max_out_polys,
    int* out_truncated  // set to 1 if buffer filled
) {
    *out_truncated = 0;
    std::vector<int> cell_area(H * W, 0);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j)
            cell_area[i * W + j] = r[i] * c[j];

    std::vector<uint8_t> mark(H * W, 0);
    std::vector<int> cur;
    cur.reserve(64);
    std::vector<uint8_t> in_cur(H * W, 0);
    std::vector<uint8_t> blocked(H * W, 0);

    int count = 0;
    int cpos = 0;
    long long dfs_nodes = 0;
    const long long MAX_DFS_NODES = 12000000LL;
    const int di[4] = {-1, 1, 0, 0};
    const int dj[4] = {0, 0, -1, 1};

    auto dfs = [&](auto&& self, int start_cl, int cur_area, std::vector<int>& frontier, int f_idx) -> void {
        if (++dfs_nodes > MAX_DFS_NODES) { *out_truncated = 2; return; }
        if (cur_area >= 1 && cur_area <= max_area) {
            if (is_simply_connected(H, W, cur, mark)) {
                int ref = count_reflex(H, W, cur, mark);
                if (ref <= max_reflex) {
                    if (!zs_only || is_zs_compatible_shape(H, W, cur, mark)) {
                        if (count >= max_out_polys || cpos + (int)cur.size() > max_out_cells) {
                            *out_truncated = 1;
                            return;
                        }
                        std::vector<int> sc = cur;
                        std::sort(sc.begin(), sc.end());
                        out_offsets[count] = cpos;
                        out_areas[count] = cur_area;
                        out_reflex[count] = ref;
                        for (int cl : sc) out_cells[cpos++] = cl;
                        ++count;
                    }
                }
            }
        }
        if ((int)cur.size() >= max_cells || *out_truncated) return;

        int f_end = (int)frontier.size();
        for (int k = f_idx; k < f_end; ++k) {
            int nxt = frontier[k];
            int na = cur_area + cell_area[nxt];
            if (na > max_area) continue;

            cur.push_back(nxt);
            in_cur[nxt] = 1;
            int ni = nxt / W, nj = nxt % W;
            int pushed = 0;
            for (int d = 0; d < 4; ++d) {
                int ti = ni + di[d], tj = nj + dj[d];
                if (ti < 0 || ti >= H || tj < 0 || tj >= W) continue;
                int tcl = ti * W + tj;
                if (tcl <= start_cl || in_cur[tcl] || blocked[tcl]) continue;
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
            if (*out_truncated) return;
        }
    };

    std::vector<int> frontier;
    frontier.reserve(128);
    for (int s = 0; s < H * W; ++s) {
        if (cell_area[s] > max_area) continue;
        cur.clear();
        cur.push_back(s);
        in_cur[s] = 1;
        frontier.clear();
        int si = s / W, sj = s % W;
        for (int d = 0; d < 4; ++d) {
            int ti = si + di[d], tj = sj + dj[d];
            if (ti < 0 || ti >= H || tj < 0 || tj >= W) continue;
            int tcl = ti * W + tj;
            if (tcl <= s) continue;
            blocked[tcl] = 1;
            frontier.push_back(tcl);
        }
        dfs(dfs, s, cell_area[s], frontier, 0);
        for (int tcl : frontier) blocked[tcl] = 0;
        in_cur[s] = 0;
        if (*out_truncated) break;
    }

    out_offsets[count] = cpos;
    return count;
}

} // extern "C"
