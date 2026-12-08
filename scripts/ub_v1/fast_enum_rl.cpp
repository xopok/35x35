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
} // namespace

extern "C" {

int enumerate_pure_rl_c(
    int H, int W,
    const int* r, const int* c,
    const uint8_t* free_mask,
    const uint8_t* area_mask,
    int max_l_span,
    int* out_cells, int max_out_cells,
    int* out_offsets, int* out_areas, int max_out_polys
) {
    int max_a = 0;
    for (int a = 1; a <= 49; ++a) if (area_mask[a]) max_a = a;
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
    seen.reserve(16384);
    int count = 0;
    int cpos = 0;

    auto emit = [&](std::vector<int>&& cells, int ar) {
        if (count >= max_out_polys || cpos + (int)cells.size() > max_out_cells) return;
        if (seen.insert(cells).second) {
            out_offsets[count] = cpos;
            out_areas[count] = ar;
            for (int cl : cells) out_cells[cpos++] = cl;
            ++count;
        }
    };

    // 1. All Rectangles
    for (int i1 = 0; i1 < H; ++i1) {
        for (int i2 = i1; i2 < H; ++i2) {
            int dh = rp[i2 + 1] - rp[i1];
            if (dh > max_a) break;
            for (int j1 = 0; j1 < W; ++j1) {
                for (int j2 = j1; j2 < W; ++j2) {
                    int ar = dh * (cp[j2 + 1] - cp[j1]);
                    if (ar > max_a) break;
                    if (!rfree(i1, j1, i2, j2)) break;
                    if (area_mask[ar]) {
                        std::vector<int> cells;
                        cells.reserve((i2 - i1 + 1) * (j2 - j1 + 1));
                        for (int i = i1; i <= i2; ++i)
                            for (int j = j1; j <= j2; ++j)
                                cells.push_back(i * W + j);
                        emit(std::move(cells), ar);
                    }
                }
            }
        }
    }

    // 2. All pure L-shapes (bbox up to max_l_span x max_l_span)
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
                            int a0 = box - ht * wl;
                            if (a0 >= 1 && a0 <= max_a && area_mask[a0] &&
                                rfree(i1, cj + 1, ci, j2) && rfree(ci + 1, j1, i2, j2)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i <= ci && j <= cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a0);
                            }
                            int a1 = box - ht * wr;
                            if (a1 >= 1 && a1 <= max_a && area_mask[a1] &&
                                rfree(i1, j1, ci, cj) && rfree(ci + 1, j1, i2, j2)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i <= ci && j > cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a1);
                            }
                            int a2 = box - hb * wl;
                            if (a2 >= 1 && a2 <= max_a && area_mask[a2] &&
                                rfree(i1, j1, ci, j2) && rfree(ci + 1, cj + 1, i2, j2)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i > ci && j <= cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a2);
                            }
                            int a3 = box - hb * wr;
                            if (a3 >= 1 && a3 <= max_a && area_mask[a3] &&
                                rfree(i1, j1, ci, j2) && rfree(ci + 1, j1, i2, cj)) {
                                std::vector<int> cells;
                                for (int i = i1; i <= i2; ++i)
                                    for (int j = j1; j <= j2; ++j)
                                        if (!(i > ci && j > cj)) cells.push_back(i * W + j);
                                emit(std::move(cells), a3);
                            }
                        }
                    }
                }
            }
        }
    }

    out_offsets[count] = cpos;
    return count;
}

} // extern "C"
