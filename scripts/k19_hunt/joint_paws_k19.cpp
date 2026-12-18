// Pillar 8 (K=19 Goal): Conflict-Directed PAWS + Parallel Tempering Joint (Cut-Intervals + Strip-Widths) Engine!
//
// Upgrades `joint_pt_k19.cpp` with the TWO exact breakthroughs from PAWS/WalkSAT:
//   1. Conflict-Directed Focused Moves (75% of moves): identifies the exact DUPLICATED or >49 rooms
//      (only 2-5 rooms when at 45-48/49!) and directly mutates walls or strip widths TOUCHING those
//      specific bad rooms, instead of wasting 95% of moves wrecking the 46 already-perfect rooms!
//   2. Dynamic Missing-Area PAWS Weights `w[1..49]`: whenever a chain stalls in a local minimum
//      (e.g. missing {31, 34}), increases the weight of those missing areas so the chain breaks
//      out specifically to construct them, periodically decaying weights smoothly!
//   3. Exact 49-room hole-free slit-free verification + deduplicated JSONL dump of all hot hits
//      (n_dist >= 47 or emd <= 4 or E == 0)!

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

static constexpr int MAX_HW = 14;
static constexpr int MAX_CELLS = 144;

struct Interval {
    int l, r;
};

struct State {
    int H, W;
    int allow_s1;
    int r[MAX_HW];
    int c[MAX_HW];
    Interval h_iv[MAX_HW];
    Interval v_iv[MAX_HW];
    int split_axis;
    int split_line;
    Interval s2_iv;
};

struct EvalFull {
    int true_E;     // Unweighted true energy (0 <=> EXACT VERIFIED SOLUTION!)
    double w_E;     // PAWS-weighted energy
    int n_rooms;
    int n_dist;
    int emd;
    int holes;
    int slits;
    int over49;
    uint8_t seen[50];
    // Bad-room geometry (bounding boxes of duplicated or >49 rooms) for conflict-directed moves!
    int n_bad;
    int bad_r0[16], bad_r1[16], bad_c0[16], bad_c1[16];
};

static inline void fill_cuts(const State& st, uint8_t hcut[MAX_HW][MAX_HW], uint8_t vcut[MAX_HW][MAX_HW]) {
    for (int i = 0; i < st.H - 1; ++i) {
        std::memset(hcut[i], 0, st.W);
        int l = std::max(0, st.h_iv[i].l), r = std::min(st.W, st.h_iv[i].r);
        for (int j = l; j < r; ++j) hcut[i][j] = 1;
    }
    for (int j = 0; j < st.W - 1; ++j) {
        std::memset(vcut[j], 0, st.H);
        int t = std::max(0, st.v_iv[j].l), b = std::min(st.H, st.v_iv[j].r);
        for (int i = t; i < b; ++i) vcut[j][i] = 1;
    }
    if (st.allow_s1) {
        int l = st.s2_iv.l, r = st.s2_iv.r;
        if (st.split_axis == 0 && st.split_line < st.H - 1) {
            l = std::max(0, l); r = std::min(st.W, r);
            for (int j = l; j < r; ++j) hcut[st.split_line][j] = 1;
        } else if (st.split_axis == 1 && st.split_line < st.W - 1) {
            l = std::max(0, l); r = std::min(st.H, r);
            for (int i = l; i < r; ++i) vcut[st.split_line][i] = 1;
        }
    }
}

static inline EvalFull evaluate(const State& st, const double w_miss[50]) {
    uint8_t hcut[MAX_HW][MAX_HW];
    uint8_t vcut[MAX_HW][MAX_HW];
    fill_cuts(st, hcut, vcut);

    const int H = st.H, W = st.W;
    const int N = H * W;
    int comp[MAX_CELLS];
    std::fill(comp, comp + N, -1);

    int q[MAX_CELLS];
    int areas[MAX_CELLS];
    int c_cnt[MAX_CELLS], e_cnt[MAX_CELLS], q_cnt[MAX_CELLS];
    int r0[MAX_CELLS], r1[MAX_CELLS], c0[MAX_CELLS], c1[MAX_CELLS];
    int n_rooms = 0;

    for (int idx = 0; idx < N; ++idx) {
        if (comp[idx] != -1) continue;
        int cid = n_rooms++;
        int head = 0, tail = 0;
        q[tail++] = idx;
        comp[idx] = cid;
        int ar = 0, cc = 0;
        int mn_r = H, mx_r = -1, mn_c = W, mx_c = -1;
        while (head < tail) {
            int u = q[head++];
            int i = u / W, j = u % W;
            ar += st.r[i] * st.c[j];
            ++cc;
            if (i < mn_r) mn_r = i; if (i > mx_r) mx_r = i;
            if (j < mn_c) mn_c = j; if (j > mx_c) mx_c = j;
            if (i > 0 && !hcut[i - 1][j] && comp[u - W] == -1) { comp[u - W] = cid; q[tail++] = u - W; }
            if (i + 1 < H && !hcut[i][j] && comp[u + W] == -1) { comp[u + W] = cid; q[tail++] = u + W; }
            if (j > 0 && !vcut[j - 1][i] && comp[u - 1] == -1) { comp[u - 1] = cid; q[tail++] = u - 1; }
            if (j + 1 < W && !vcut[j][i] && comp[u + 1] == -1) { comp[u + 1] = cid; q[tail++] = u + 1; }
        }
        areas[cid] = ar; c_cnt[cid] = cc; e_cnt[cid] = 0; q_cnt[cid] = 0;
        r0[cid] = mn_r; r1[cid] = mx_r; c0[cid] = mn_c; c1[cid] = mx_c;
    }

    int slits = 0;
    for (int i = 0; i < H - 1; ++i) {
        int base = i * W;
        for (int j = 0; j < W; ++j) {
            int a = comp[base + j], b = comp[base + W + j];
            if (a == b) { if (hcut[i][j]) ++slits; else ++e_cnt[a]; }
        }
    }
    for (int j = 0; j < W - 1; ++j) {
        for (int i = 0; i < H; ++i) {
            int a = comp[i * W + j], b = comp[i * W + j + 1];
            if (a == b) { if (vcut[j][i]) ++slits; else ++e_cnt[a]; }
        }
    }
    for (int i = 0; i < H - 1; ++i) {
        int b0 = i * W, b1 = b0 + W;
        for (int j = 0; j < W - 1; ++j) {
            int a = comp[b0 + j];
            if (a == comp[b0 + j + 1] && a == comp[b1 + j] && a == comp[b1 + j + 1]) {
                if (!hcut[i][j] && !hcut[i][j + 1] && !vcut[j][i] && !vcut[j][i + 1]) ++q_cnt[a];
            }
        }
    }
    int holes = 0;
    for (int k = 0; k < n_rooms; ++k) {
        int chi = c_cnt[k] - e_cnt[k] + q_cnt[k];
        if (chi != 1) holes += std::abs(1 - chi);
    }

    EvalFull res{};
    uint8_t acnt[50] = {0};
    int n_dist = 0, over49 = 0;
    for (int k = 0; k < n_rooms; ++k) {
        int a = areas[k];
        if (a >= 1 && a <= 49) {
            if (!acnt[a]) { res.seen[a] = 1; ++n_dist; }
            if (acnt[a] < 250) acnt[a]++;
        } else if (a > 49) {
            over49 += (a - 49);
        }
    }
    // Collect bounding boxes of conflicting rooms (duplicates or >49)
    int nb = 0;
    for (int k = 0; k < n_rooms && nb < 16; ++k) {
        int a = areas[k];
        if (a > 49 || (a >= 1 && a <= 49 && acnt[a] > 1)) {
            res.bad_r0[nb] = r0[k]; res.bad_r1[nb] = r1[k];
            res.bad_c0[nb] = c0[k]; res.bad_c1[nb] = c1[k];
            ++nb;
        }
    }
    res.n_bad = nb;

    // Exact EMD
    int sorted_a[MAX_CELLS];
    std::memcpy(sorted_a, areas, n_rooms * sizeof(int));
    std::sort(sorted_a, sorted_a + n_rooms);
    int emd = 0;
    if (n_rooms == 49) {
        for (int k = 0; k < 49; ++k) emd += std::abs(sorted_a[k] - (k + 1));
    } else {
        int m = std::min(n_rooms, 49);
        for (int k = 0; k < m; ++k) {
            int t = 1 + (k * 48) / std::max(1, m - 1);
            emd += std::abs(sorted_a[k] - t);
        }
    }

    int room_pen = std::abs(n_rooms - 49);
    int true_E = 80 * room_pen + 90 * holes + 70 * slits + 30 * (49 - n_dist) + 3 * emd + 4 * over49;
    double miss_w = 0.0;
    for (int a = 1; a <= 49; ++a) if (!res.seen[a]) miss_w += w_miss[a];
    double w_E = 80.0 * room_pen + 90.0 * holes + 70.0 * slits + miss_w + 3.0 * emd + 4.0 * over49;

    res.true_E = true_E;
    res.w_E = w_E;
    res.n_rooms = n_rooms;
    res.n_dist = n_dist;
    res.emd = emd;
    res.holes = holes;
    res.slits = slits;
    res.over49 = over49;
    return res;
}

static uint64_t hash_state(const State& st) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](int x) { h ^= (uint64_t)(x + 131); h *= 1099511628211ULL; };
    for (int i = 0; i < st.H; ++i) mix(st.r[i]);
    for (int j = 0; j < st.W; ++j) mix(st.c[j]);
    for (int i = 0; i < st.H - 1; ++i) { mix(st.h_iv[i].l); mix(st.h_iv[i].r); }
    for (int j = 0; j < st.W - 1; ++j) { mix(st.v_iv[j].l); mix(st.v_iv[j].r); }
    if (st.allow_s1) { mix(st.split_axis); mix(st.split_line); mix(st.s2_iv.l); mix(st.s2_iv.r); }
    return h;
}

static std::string state_to_json(const State& st, const EvalFull& ev) {
    std::string s = "{";
    s += "\"H\":" + std::to_string(st.H) + ",\"W\":" + std::to_string(st.W);
    s += ",\"allow_s1\":" + std::to_string(st.allow_s1);
    s += ",\"energy\":" + std::to_string(ev.true_E) + ",\"n_rooms\":" + std::to_string(ev.n_rooms);
    s += ",\"n_dist\":" + std::to_string(ev.n_dist) + ",\"emd\":" + std::to_string(ev.emd);
    s += ",\"holes\":" + std::to_string(ev.holes) + ",\"slits\":" + std::to_string(ev.slits);
    s += ",\"r\":[";
    for (int i = 0; i < st.H; ++i) { if (i) s += ","; s += std::to_string(st.r[i]); }
    s += "],\"c\":[";
    for (int j = 0; j < st.W; ++j) { if (j) s += ","; s += std::to_string(st.c[j]); }
    s += "],\"h_iv\":[";
    for (int i = 0; i < st.H - 1; ++i) {
        if (i) s += ",";
        s += "[" + std::to_string(st.h_iv[i].l) + "," + std::to_string(st.h_iv[i].r) + "]";
    }
    s += "],\"v_iv\":[";
    for (int j = 0; j < st.W - 1; ++j) {
        if (j) s += ",";
        s += "[" + std::to_string(st.v_iv[j].l) + "," + std::to_string(st.v_iv[j].r) + "]";
    }
    s += "]";
    if (st.allow_s1) {
        s += ",\"split_axis\":" + std::to_string(st.split_axis);
        s += ",\"split_line\":" + std::to_string(st.split_line);
        s += ",\"s2_iv\":[" + std::to_string(st.s2_iv.l) + "," + std::to_string(st.s2_iv.r) + "]";
    }
    s += "}";
    return s;
}

static void propose_focused_move(State& st, const EvalFull& ev, std::mt19937_64& rng) {
    bool use_focus = (ev.n_bad > 0 && (rng() % 100) < 72);
    int op = rng() % 100;

    if (use_focus) {
        int b = rng() % ev.n_bad;
        int br0 = ev.bad_r0[b], br1 = ev.bad_r1[b], bc0 = ev.bad_c0[b], bc1 = ev.bad_c1[b];
        if (op < 48) {
            // Mutate a wall directly bordering or crossing this bad room!
            if (rng() % 2 == 0) {
                int lo = std::max(0, br0 - 1), hi = std::min(st.H - 2, br1);
                int i = lo + (rng() % (hi - lo + 1));
                int d = (rng() % 2 == 0) ? 1 : -1;
                if (rng() % 2 == 0) st.h_iv[i].l = std::clamp(st.h_iv[i].l + d, 0, st.h_iv[i].r);
                else st.h_iv[i].r = std::clamp(st.h_iv[i].r + d, st.h_iv[i].l, st.W);
            } else {
                int lo = std::max(0, bc0 - 1), hi = std::min(st.W - 2, bc1);
                int j = lo + (rng() % (hi - lo + 1));
                int d = (rng() % 2 == 0) ? 1 : -1;
                if (rng() % 2 == 0) st.v_iv[j].l = std::clamp(st.v_iv[j].l + d, 0, st.v_iv[j].r);
                else st.v_iv[j].r = std::clamp(st.v_iv[j].r + d, st.v_iv[j].l, st.H);
            }
        } else if (op < 78) {
            // Paired wall move: 1 wall touching bad room + 1 wall touching another bad room (or random)
            int b2 = (ev.n_bad > 1 && rng() % 2 == 0) ? (int)(rng() % ev.n_bad) : b;
            for (int pass = 0; pass < 2; ++pass) {
                int dir = (pass == 0) ? 1 : -1;
                int rr0 = (pass == 0) ? br0 : ev.bad_r0[b2], rr1 = (pass == 0) ? br1 : ev.bad_r1[b2];
                int cc0 = (pass == 0) ? bc0 : ev.bad_c0[b2], cc1 = (pass == 0) ? bc1 : ev.bad_c1[b2];
                if (rng() % 2 == 0) {
                    int lo = std::max(0, rr0 - 1), hi = std::min(st.H - 2, rr1);
                    int i = lo + (rng() % (hi - lo + 1));
                    if (rng() % 2 == 0) st.h_iv[i].l = std::clamp(st.h_iv[i].l - dir, 0, st.h_iv[i].r);
                    else st.h_iv[i].r = std::clamp(st.h_iv[i].r + dir, st.h_iv[i].l, st.W);
                } else {
                    int lo = std::max(0, cc0 - 1), hi = std::min(st.W - 2, cc1);
                    int j = lo + (rng() % (hi - lo + 1));
                    if (rng() % 2 == 0) st.v_iv[j].l = std::clamp(st.v_iv[j].l - dir, 0, st.v_iv[j].r);
                    else st.v_iv[j].r = std::clamp(st.v_iv[j].r + dir, st.v_iv[j].l, st.H);
                }
            }
        } else {
            // Transfer +-1 on a row or col passing through this bad room!
            if (rng() % 2 == 0) {
                int i = br0 + (rng() % (br1 - br0 + 1));
                int j = rng() % st.H;
                if (i != j) {
                    if (rng() % 2 == 0 && st.r[i] > 1 && st.r[j] < 9) { st.r[i]--; st.r[j]++; }
                    else if (st.r[j] > 1 && st.r[i] < 9) { st.r[j]--; st.r[i]++; }
                }
            } else {
                int i = bc0 + (rng() % (bc1 - bc0 + 1));
                int j = rng() % st.W;
                if (i != j) {
                    if (rng() % 2 == 0 && st.c[i] > 1 && st.c[j] < 9) { st.c[i]--; st.c[j]++; }
                    else if (st.c[j] > 1 && st.c[i] < 9) { st.c[j]--; st.c[i]++; }
                }
            }
        }
        return;
    }

    // Unfocused global move (28%) for tunneling & s1 split moves
    if (op < 35) {
        bool is_h = (int)(rng() % (st.H + st.W - 2)) < (st.H - 1);
        int d = (rng() % 2 == 0) ? 1 : -1;
        if (is_h) {
            int i = rng() % (st.H - 1);
            if (rng() % 2 == 0) st.h_iv[i].l = std::clamp(st.h_iv[i].l + d, 0, st.h_iv[i].r);
            else st.h_iv[i].r = std::clamp(st.h_iv[i].r + d, st.h_iv[i].l, st.W);
        } else {
            int j = rng() % (st.W - 1);
            if (rng() % 2 == 0) st.v_iv[j].l = std::clamp(st.v_iv[j].l + d, 0, st.v_iv[j].r);
            else st.v_iv[j].r = std::clamp(st.v_iv[j].r + d, st.v_iv[j].l, st.H);
        }
    } else if (op < 65) {
        bool is_r = (rng() % 2 == 0);
        int L = is_r ? st.H : st.W;
        int* arr = is_r ? st.r : st.c;
        int i = rng() % L, j = rng() % L;
        if (i != j && arr[i] > 1 && arr[j] < 9) { arr[i]--; arr[j]++; }
    } else if (op < 82) {
        bool is_r = (rng() % 2 == 0);
        int L = is_r ? st.H : st.W;
        int* arr = is_r ? st.r : st.c;
        int i = rng() % L, j = rng() % L;
        std::swap(arr[i], arr[j]);
    } else if (st.allow_s1) {
        if (rng() % 4 == 0) {
            st.split_axis = rng() % 2;
            st.split_line = (st.split_axis == 0) ? (rng() % (st.H - 1)) : (rng() % (st.W - 1));
            int L = (st.split_axis == 0) ? st.W : st.H;
            int a = rng() % (L + 1), b = rng() % (L + 1);
            if (a > b) std::swap(a, b);
            st.s2_iv = {a, b};
        } else {
            int L = (st.split_axis == 0) ? st.W : st.H;
            int d = (rng() % 2) ? 1 : -1;
            if (rng() % 2 == 0) st.s2_iv.l = std::clamp(st.s2_iv.l + d, 0, st.s2_iv.r);
            else st.s2_iv.r = std::clamp(st.s2_iv.r + d, st.s2_iv.l, L);
        }
    } else {
        // Rigid cut shift
        bool is_h = (int)(rng() % (st.H + st.W - 2)) < (st.H - 1);
        int d = (rng() % 2 == 0) ? 1 : -1;
        if (is_h) {
            int i = rng() % (st.H - 1);
            if (st.h_iv[i].l + d >= 0 && st.h_iv[i].r + d <= st.W) { st.h_iv[i].l += d; st.h_iv[i].r += d; }
        } else {
            int j = rng() % (st.W - 1);
            if (st.v_iv[j].l + d >= 0 && st.v_iv[j].r + d <= st.H) { st.v_iv[j].l += d; st.v_iv[j].r += d; }
        }
    }
}

static State random_init_state(int H, int W, int allow_s1, std::mt19937_64& rng) {
    State st{};
    st.H = H; st.W = W; st.allow_s1 = allow_s1;
    auto gen_comp = [&](int L, int* arr, int max_v) {
        for (int i = 0; i < L; ++i) arr[i] = 1;
        int rem = 35 - L;
        while (rem > 0) {
            int idx = rng() % L;
            if ((idx == 0 || idx == L - 1) && (rng() % 3 != 0)) continue;
            if (arr[idx] < max_v) { arr[idx]++; rem--; }
        }
    };
    gen_comp(H, st.r, 7);
    gen_comp(W, st.c, (W <= 7) ? 8 : 7);
    for (int i = 0; i < H - 1; ++i) {
        int l = rng() % std::max(1, W / 3), r = W - (rng() % std::max(1, W / 3));
        if (l >= r) { l = 0; r = W; }
        st.h_iv[i] = {l, r};
    }
    for (int j = 0; j < W - 1; ++j) {
        int t = rng() % std::max(1, H / 3), b = H - (rng() % std::max(1, H / 3));
        if (t >= b) { t = 0; b = H; }
        st.v_iv[j] = {t, b};
    }
    st.split_axis = rng() % 2;
    st.split_line = (st.split_axis == 0) ? (rng() % (H - 1)) : (rng() % (W - 1));
    st.s2_iv = {0, 0};
    return st;
}

static std::vector<State> load_seeds(const std::string& path, int H, int W, int allow_s1) {
    std::vector<State> out;
    if (path.empty()) return out;
    std::ifstream f(path);
    if (!f) return out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<int> v;
        const char* p = line.c_str(); char* end = nullptr;
        while (*p) {
            long val = std::strtol(p, &end, 10);
            if (end == p) { ++p; continue; }
            v.push_back((int)val); p = end;
        }
        if ((int)v.size() < 3 || v[0] != H || v[1] != W || v[2] != allow_s1) continue;
        int need = 3 + H + W + 2 * (H - 1) + 2 * (W - 1);
        if ((int)v.size() < need) continue;
        State st{}; st.H = H; st.W = W; st.allow_s1 = allow_s1;
        int idx = 3;
        for (int i = 0; i < H; ++i) st.r[i] = v[idx++];
        for (int j = 0; j < W; ++j) st.c[j] = v[idx++];
        for (int i = 0; i < H - 1; ++i) { st.h_iv[i].l = v[idx++]; st.h_iv[i].r = v[idx++]; }
        for (int j = 0; j < W - 1; ++j) { st.v_iv[j].l = v[idx++]; st.v_iv[j].r = v[idx++]; }
        st.split_axis = 0; st.split_line = 0; st.s2_iv = {0, 0};
        out.push_back(st);
    }
    return out;
}

int main(int argc, char** argv) {
    int H = 12, W = 9, allow_s1 = 0, threads = 32, seconds = 300;
    uint64_t seed_base = 20261225ULL;
    std::string out_jsonl = "jpt_paws_hits.jsonl", seed_file = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--H" && i + 1 < argc) H = std::atoi(argv[++i]);
        else if (a == "--W" && i + 1 < argc) W = std::atoi(argv[++i]);
        else if (a == "--s1" && i + 1 < argc) allow_s1 = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed_base = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_jsonl = argv[++i];
        else if (a == "--seeds" && i + 1 < argc) seed_file = argv[++i];
    }

    auto seeds = load_seeds(seed_file, H, W, allow_s1);
    std::printf("=== JOINT PAWS+PT K<=%d: %dx%d (s1=%d) | threads=%d | seconds=%d | seeds=%zu ===\n",
                H + W - 2 + allow_s1, H, W, allow_s1, threads, seconds, seeds.size());
    std::fflush(stdout);

    std::atomic<bool> stop_flag{false}, found_exact{false};
    std::atomic<uint64_t> total_steps{0};
    std::atomic<int> global_best_E{1000000000}, global_best_dist{0}, global_best_emd{1000000};
    std::mutex io_mtx;
    std::unordered_set<uint64_t> logged_hashes;
    std::ofstream outf(out_jsonl, std::ios::app);
    auto t_start = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        std::mt19937_64 rng(seed_base + 1000003ULL * (tid + 1));
        constexpr int NREP = 6;
        const double temps[NREP] = {1.5, 4.0, 10.0, 24.0, 60.0, 160.0};
        State reps[NREP];
        EvalFull evs[NREP];
        double w_miss[50];
        auto reset_w = [&]() { for (int a = 0; a < 50; ++a) w_miss[a] = 30.0; };
        reset_w();

        auto init_all = [&]() {
            reset_w();
            for (int r = 0; r < NREP; ++r) {
                if (!seeds.empty() && (r % 2 == 0)) {
                    reps[r] = seeds[(tid * NREP + r) % seeds.size()];
                    EvalFull tmp = evaluate(reps[r], w_miss);
                    for (int k = 0; k < r; ++k) { propose_focused_move(reps[r], tmp, rng); tmp = evaluate(reps[r], w_miss); }
                } else {
                    reps[r] = random_init_state(H, W, allow_s1, rng);
                }
                evs[r] = evaluate(reps[r], w_miss);
            }
        };
        init_all();

        std::uniform_real_distribution<double> u01(0.0, 1.0);
        uint64_t local_steps = 0, since_improve = 0, epoch = 0;
        int best_local_E = 1000000000;

        while (!stop_flag.load(std::memory_order_relaxed)) {
            for (int r = 0; r < NREP; ++r) {
                double invT = 1.0 / temps[r];
                for (int s = 0; s < 512; ++s) {
                    State cand = reps[r];
                    propose_focused_move(cand, evs[r], rng);
                    EvalFull cev = evaluate(cand, w_miss);
                    double dE = cev.w_E - evs[r].w_E;
                    if (dE <= 0.0 || u01(rng) < std::exp(-dE * invT)) {
                        reps[r] = cand;
                        evs[r] = cev;
                        if (cev.true_E < best_local_E) { best_local_E = cev.true_E; since_improve = 0; }
                        if (cev.true_E < global_best_E.load(std::memory_order_relaxed))
                            global_best_E.store(cev.true_E, std::memory_order_relaxed);
                        if (cev.n_rooms == 49 && cev.holes == 0 && cev.slits == 0) {
                            if (cev.n_dist > global_best_dist.load(std::memory_order_relaxed))
                                global_best_dist.store(cev.n_dist, std::memory_order_relaxed);
                            if (cev.emd < global_best_emd.load(std::memory_order_relaxed))
                                global_best_emd.store(cev.emd, std::memory_order_relaxed);
                        }
                        bool is_exact = (cev.true_E == 0);
                        bool is_hot = (cev.n_rooms == 49 && cev.holes == 0 && cev.slits == 0 &&
                                       (cev.n_dist >= 47 || cev.emd <= 4));
                        if (is_exact || is_hot) {
                            uint64_t sh = hash_state(cand);
                            std::lock_guard<std::mutex> lk(io_mtx);
                            if (is_exact || (logged_hashes.size() < 25000 && logged_hashes.insert(sh).second)) {
                                outf << state_to_json(cand, cev) << "\n";
                                outf.flush();
                            }
                            if (is_exact) {
                                std::printf("!!! EXACT E=0 PAWS SOLUTION FOUND BY TID=%d: %s !!!\n",
                                            tid, state_to_json(cand, cev).c_str());
                                std::fflush(stdout);
                                found_exact.store(true);
                                stop_flag.store(true);
                                return;
                            }
                        }
                    }
                    ++local_steps;
                    ++since_improve;
                }
            }
            // Replica exchange
            int sp = rng() % 2;
            for (int r = sp; r + 1 < NREP; r += 2) {
                double dB = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
                double dE = evs[r + 1].w_E - evs[r].w_E;
                if (dE <= 0.0 || u01(rng) < std::exp(-dB * dE)) {
                    std::swap(reps[r], reps[r + 1]);
                    std::swap(evs[r], evs[r + 1]);
                }
            }
            // PAWS weight update on coldest replica every 16 epochs (~50k steps)
            if ((++epoch & 15ULL) == 0) {
                for (int a = 1; a <= 49; ++a) {
                    if (!evs[0].seen[a]) w_miss[a] = std::min(120.0, w_miss[a] + 5.0);
                    else w_miss[a] = std::max(30.0, w_miss[a] * 0.92 + 30.0 * 0.08);
                }
                for (int r = 0; r < NREP; ++r) evs[r] = evaluate(reps[r], w_miss);
            }
            if (since_improve > 3500000ULL) {
                init_all(); best_local_E = 1000000000; since_improve = 0;
            }
            if ((local_steps & 0xFFFFULL) == 0) total_steps.fetch_add(65536, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    while (!stop_flag.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        uint64_t stp = total_steps.load();
        std::printf("  [%6.1fs] steps=%.2fM (%.2fM/s) | best_E=%d | best_dist=%d/49 | best_emd=%d\n",
                    el, stp / 1e6, stp / (1e6 * std::max(0.1, el)),
                    global_best_E.load(), global_best_dist.load(), global_best_emd.load());
        std::fflush(stdout);
        if (el >= seconds) { stop_flag.store(true); break; }
    }
    for (auto& th : pool) th.join();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("=== DONE in %.1fs | total_steps=%.2fM | exact=%d | best_E=%d | best_dist=%d/49 | best_emd=%d ===\n",
                el, total_steps.load() / 1e6, (int)found_exact.load(),
                global_best_E.load(), global_best_dist.load(), global_best_emd.load());
    return 0;
}
