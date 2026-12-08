#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <unordered_set>

namespace {

struct Poly {
    std::vector<int> cells;
    int area;
    int kind; // 0=rect, 1=L, 2=2strip, 3=general
};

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

} // namespace

extern "C" {

// Returns number of polyominoes written, or -1 if buffer overflow.
// out_offsets has length (count + 1), cells of poly k are out_cells[out_offsets[k] .. out_offsets[k+1]).
int enumerate_free_polys_c(
    int H, int W,
    const int* r, const int* c,
    const uint8_t* free_mask,   // length H*W (0 or 1)
    const uint8_t* area_mask,   // length 50 (0 or 1), indices 0..49
    int max_poly_size,          // e.g. 5 or 6
    int max_l_span,             // e.g. 6 or 7
    int max_polys_keep,         // cap total returned polys (e.g. 15000); rects & Ls prioritized
    int* out_cells,
    int max_out_cells,
    int* out_offsets,
    int* out_areas,
    int max_out_polys
) {
    int HW = H * W;
    int max_a = 0;
    for (int a = 1; a <= 49; ++a) if (area_mask[a]) max_a = a;
    if (max_a == 0) return 0;

    std::vector<int> rp(H + 1, 0), cp(W + 1, 0);
    for (int i = 0; i < H; ++i) rp[i + 1] = rp[i] + r[i];
    for (int j = 0; j < W; ++j) cp[j + 1] = cp[j] + c[j];

    // 2D prefix sum of non-free cells for O(1) rectangle free check!
    std::vector<int> blk((H + 1) * (W + 1), 0);
    for (int i = 0; i < H; ++i) {
        int row_sum = 0;
        for (int j = 0; j < W; ++j) {
            row_sum += (free_mask[i * W + j] ? 0 : 1);
            blk[(i + 1) * (W + 1) + (j + 1)] = blk[i * (W + 1) + (j + 1)] + row_sum;
        }
    }
    auto rect_free = [&](int i1, int j1, int i2, int j2) -> bool {
        int s = blk[(i2 + 1) * (W + 1) + (j2 + 1)]
              - blk[i1 * (W + 1) + (j2 + 1)]
              - blk[(i2 + 1) * (W + 1) + j1]
              + blk[i1 * (W + 1) + j1];
        return s == 0;
    };

    std::unordered_set<std::vector<int>, VecHash> seen;
    seen.reserve(32768);
    std::vector<Poly> polys;
    polys.reserve(16384);

    auto try_add = [&](std::vector<int>&& cells, int area, int kind) {
        if (area < 1 || area > 49 || !area_mask[area]) return;
        auto it = seen.find(cells);
        if (it == seen.end()) {
            seen.insert(cells);
            polys.push_back({std::move(cells), area, kind});
        }
    };

    // 1. All rectangles inside free_mask
    for (int i1 = 0; i1 < H; ++i1) {
        for (int i2 = i1; i2 < H; ++i2) {
            int dh = rp[i2 + 1] - rp[i1];
            if (dh > max_a) break;
            for (int j1 = 0; j1 < W; ++j1) {
                for (int j2 = j1; j2 < W; ++j2) {
                    int dw = cp[j2 + 1] - cp[j1];
                    int ar = dh * dw;
                    if (ar > max_a) break;
                    if (!rect_free(i1, j1, i2, j2)) break;
                    if (area_mask[ar]) {
                        std::vector<int> cells;
                        cells.reserve((i2 - i1 + 1) * (j2 - j1 + 1));
                        for (int i = i1; i <= i2; ++i)
                            for (int j = j1; j <= j2; ++j)
                                cells.push_back(i * W + j);
                        try_add(std::move(cells), ar, 0);
                    }
                }
            }
        }
    }

    // 2. All L-shapes (bbox up to max_l_span x max_l_span) inside free_mask
    for (int i1 = 0; i1 < H; ++i1) {
        int i2_lim = std::min(H, i1 + max_l_span);
        for (int i2 = i1 + 1; i2 < i2_lim; ++i2) {
            int dh = rp[i2 + 1] - rp[i1];
            for (int j1 = 0; j1 < W; ++j1) {
                int j2_lim = std::min(W, j1 + max_l_span);
                for (int j2 = j1 + 1; j2 < j2_lim; ++j2) {
                    int dw = cp[j2 + 1] - cp[j1];
                    int box = dh * dw;
                    if (box > max_a + 64) continue;
                    for (int ci = i1; ci < i2; ++ci) {
                        int ht = rp[ci + 1] - rp[i1];
                        int hb = rp[i2 + 1] - rp[ci + 1];
                        for (int cj = j1; cj < j2; ++cj) {
                            int wl = cp[cj + 1] - cp[j1];
                            int wr = cp[j2 + 1] - cp[cj + 1];
                            // 4 missing corners:
                            // cid=0: top-left (i<=ci, j<=cj) -> need top-right & bottom-all free
                            int a0 = box - ht * wl;
                            if (a0 <= max_a && a0 >= 1 && area_mask[a0]) {
                                if (rect_free(i1, cj + 1, ci, j2) && rect_free(ci + 1, j1, i2, j2)) {
                                    std::vector<int> cells;
                                    for (int i = i1; i <= i2; ++i)
                                        for (int j = j1; j <= j2; ++j)
                                            if (!(i <= ci && j <= cj)) cells.push_back(i * W + j);
                                    try_add(std::move(cells), a0, 1);
                                }
                            }
                            // cid=1: top-right (i<=ci, j>cj)
                            int a1 = box - ht * wr;
                            if (a1 <= max_a && a1 >= 1 && area_mask[a1]) {
                                if (rect_free(i1, j1, ci, cj) && rect_free(ci + 1, j1, i2, j2)) {
                                    std::vector<int> cells;
                                    for (int i = i1; i <= i2; ++i)
                                        for (int j = j1; j <= j2; ++j)
                                            if (!(i <= ci && j > cj)) cells.push_back(i * W + j);
                                    try_add(std::move(cells), a1, 1);
                                }
                            }
                            // cid=2: bottom-left (i>ci, j<=cj)
                            int a2 = box - hb * wl;
                            if (a2 <= max_a && a2 >= 1 && area_mask[a2]) {
                                if (rect_free(i1, j1, ci, j2) && rect_free(ci + 1, cj + 1, i2, j2)) {
                                    std::vector<int> cells;
                                    for (int i = i1; i <= i2; ++i)
                                        for (int j = j1; j <= j2; ++j)
                                            if (!(i > ci && j <= cj)) cells.push_back(i * W + j);
                                    try_add(std::move(cells), a2, 1);
                                }
                            }
                            // cid=3: bottom-right (i>ci, j>cj)
                            int a3 = box - hb * wr;
                            if (a3 <= max_a && a3 >= 1 && area_mask[a3]) {
                                if (rect_free(i1, j1, ci, j2) && rect_free(ci + 1, j1, i2, cj)) {
                                    std::vector<int> cells;
                                    for (int i = i1; i <= i2; ++i)
                                        for (int j = j1; j <= j2; ++j)
                                            if (!(i > ci && j > cj)) cells.push_back(i * W + j);
                                    try_add(std::move(cells), a3, 1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. All 2-row and 2-col step/T/Z shapes inside free_mask (up to 10 cells)
    for (int i = 0; i < H - 1; ++i) {
        int r1 = r[i], r2 = r[i + 1];
        for (int a1 = 0; a1 < W; ++a1) {
            if (!free_mask[i * W + a1]) continue;
            for (int b1 = a1; b1 < W; ++b1) {
                if (!free_mask[i * W + b1]) break;
                int ar1 = r1 * (cp[b1 + 1] - cp[a1]);
                if (ar1 >= max_a) break;
                for (int a2 = 0; a2 <= b1; ++a2) {
                    if (!free_mask[(i + 1) * W + a2]) continue;
                    for (int b2 = a2; b2 < W; ++b2) {
                        if (!free_mask[(i + 1) * W + b2]) break;
                        if (b2 < a1) continue;
                        int ar = ar1 + r2 * (cp[b2 + 1] - cp[a2]);
                        if (ar > max_a) break;
                        int sz = (b1 - a1 + 1) + (b2 - a2 + 1);
                        if (area_mask[ar] && sz <= 10) {
                            std::vector<int> cells;
                            cells.reserve(sz);
                            for (int j = a1; j <= b1; ++j) cells.push_back(i * W + j);
                            for (int j = a2; j <= b2; ++j) cells.push_back((i + 1) * W + j);
                            try_add(std::move(cells), ar, 2);
                        }
                    }
                }
            }
        }
    }
    for (int j = 0; j < W - 1; ++j) {
        int c1 = c[j], c2 = c[j + 1];
        for (int a1 = 0; a1 < H; ++a1) {
            if (!free_mask[a1 * W + j]) continue;
            for (int b1 = a1; b1 < H; ++b1) {
                if (!free_mask[b1 * W + j]) break;
                int ar1 = c1 * (rp[b1 + 1] - rp[a1]);
                if (ar1 >= max_a) break;
                for (int a2 = 0; a2 <= b1; ++a2) {
                    if (!free_mask[a2 * W + j + 1]) continue;
                    for (int b2 = a2; b2 < H; ++b2) {
                        if (!free_mask[b2 * W + j + 1]) break;
                        if (b2 < a1) continue;
                        int ar = ar1 + c2 * (rp[b2 + 1] - rp[a2]);
                        if (ar > max_a) break;
                        int sz = (b1 - a1 + 1) + (b2 - a2 + 1);
                        if (area_mask[ar] && sz <= 10) {
                            std::vector<int> cells;
                            cells.reserve(sz);
                            int i1 = a1, i2 = a2;
                            while (i1 <= b1 || i2 <= b2) {
                                if (i1 <= b1 && (i2 > b2 || i1 <= i2)) {
                                    cells.push_back(i1 * W + j);
                                    ++i1;
                                } else {
                                    cells.push_back(i2 * W + j + 1);
                                    ++i2;
                                }
                            }
                            try_add(std::move(cells), ar, 2);
                        }
                    }
                }
            }
        }
    }

    // 4. All general connected polyominoes up to max_poly_size using Redelmeier DFS (no duplicates!)
    if (max_poly_size >= 3) {
        std::vector<int> cell_area(HW);
        std::vector<int> adj_cnt(HW, 0);
        std::vector<int> adj(HW * 4, -1);
        for (int i = 0; i < H; ++i) {
            for (int j = 0; j < W; ++j) {
                int cl = i * W + j;
                cell_area[cl] = r[i] * c[j];
                if (!free_mask[cl]) continue;
                int cnt = 0;
                if (i > 0 && free_mask[cl - W]) adj[cl * 4 + cnt++] = cl - W;
                if (i + 1 < H && free_mask[cl + W]) adj[cl * 4 + cnt++] = cl + W;
                if (j > 0 && free_mask[cl - 1]) adj[cl * 4 + cnt++] = cl - 1;
                if (j + 1 < W && free_mask[cl + 1]) adj[cl * 4 + cnt++] = cl + 1;
                adj_cnt[cl] = cnt;
            }
        }

        // Redelmeier algorithm: maintain `untried` stack of frontier cells and `in_poly`/`in_untried` arrays
        std::vector<uint8_t> blocked(HW, 0); // already in poly or already tried/in untried
        std::vector<int> cur_cells;
        cur_cells.reserve(max_poly_size);
        std::vector<int> untried;
        untried.reserve(64);
        int general_cap = max_polys_keep * 3;

        auto dfs = [&](auto& self, int start, int cur_area, int untried_pos) -> void {
            if ((int)polys.size() > general_cap) return;
            if ((int)cur_cells.size() >= 3 && area_mask[cur_area]) {
                std::vector<int> sc = cur_cells;
                std::sort(sc.begin(), sc.end());
                try_add(std::move(sc), cur_area, 3);
            }
            if ((int)cur_cells.size() == max_poly_size) return;

            int u_end = (int)untried.size();
            for (int idx = untried_pos; idx < u_end; ++idx) {
                int nb = untried[idx];
                int na = cur_area + cell_area[nb];
                if (na > max_a) continue;

                cur_cells.push_back(nb);
                int prev_sz = (int)untried.size();
                int dc = adj_cnt[nb];
                for (int k = 0; k < dc; ++k) {
                    int nb2 = adj[nb * 4 + k];
                    if (nb2 > start && !blocked[nb2]) {
                        blocked[nb2] = 1;
                        untried.push_back(nb2);
                    }
                }

                self(self, start, na, idx + 1);

                // Undo added untried cells
                while ((int)untried.size() > prev_sz) {
                    blocked[untried.back()] = 0;
                    untried.pop_back();
                }
                cur_cells.pop_back();
            }
        };

        for (int start = 0; start < HW; ++start) {
            if (!free_mask[start] || cell_area[start] > max_a) continue;
            cur_cells.clear();
            untried.clear();
            cur_cells.push_back(start);
            blocked[start] = 1;
            int dc = adj_cnt[start];
            for (int k = 0; k < dc; ++k) {
                int nb = adj[start * 4 + k];
                if (nb > start) {
                    blocked[nb] = 1;
                    untried.push_back(nb);
                }
            }
            dfs(dfs, start, cell_area[start], 0);
            for (int nb : untried) blocked[nb] = 0;
            blocked[start] = 0;
        }
    }

    // If too many polys, prioritize kind (0=rect, 1=L, 2=2strip, 3=general) and smaller cell count!
    if ((int)polys.size() > max_polys_keep) {
        std::sort(polys.begin(), polys.end(), [](const Poly& a, const Poly& b) {
            if (a.kind != b.kind) return a.kind < b.kind;
            return a.cells.size() < b.cells.size();
        });
        polys.resize(max_polys_keep);
    }

    int count = 0;
    int cell_pos = 0;
    for (const auto& p : polys) {
        if (count >= max_out_polys) break;
        if (cell_pos + (int)p.cells.size() > max_out_cells) break;
        out_offsets[count] = cell_pos;
        out_areas[count] = p.area;
        for (int cl : p.cells) out_cells[cell_pos++] = cl;
        ++count;
    }
    out_offsets[count] = cell_pos;
    return count;
}

} // extern "C"
