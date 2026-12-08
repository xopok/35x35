"""Track 2 Engine: C++20 Bitset Algorithm X + Bounded-Split (0/1/2-Split) Tier-1 Sweeper.
Generates high-scoring Tier-1 & Zero-Split profiles using Geometry Analyst's verified rules:
  - Dual width-2+ outer lanes (c[0]>=2, c[-1]>=2), 0 border 1-cols
  - Super-column contiguous band sums covering {5, 8, 9, 11, 13, 17, 19, 23}
  - Exact anti-duplication (max(r)*max(c) <= 49, no duplicate forced singletons)
Sweeps with libalgx_euler.so at 10^6+ nodes/sec/core!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import random
import time
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from algx_euler import solve_algx_euler
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

KEY_FACTORS = (5, 8, 9, 11, 13, 17, 19, 23)


def contiguous_sums(vec):
    s = set()
    n = len(vec)
    for i in range(n):
        acc = 0
        for j in range(i, n):
            acc += vec[j]
            if acc > 25: break
            s.add(acc)
    return s


def score_tier1_profile(r, c):
    """Score (r, c) by Geometry Analyst's Family-F laws (NOT raw 1x1 mult-table!)."""
    if max(r) * max(c) > 49:
        return -1
    H, W = len(r), len(c)
    # Forced singleton anti-duplication
    forced = set()
    for i in range(H):
        for j in range(W):
            a = r[i] * c[j]
            mnb = 999
            if i > 0: mnb = min(mnb, r[i - 1] * c[j])
            if i + 1 < H: mnb = min(mnb, r[i + 1] * c[j])
            if j > 0: mnb = min(mnb, r[i] * c[j - 1])
            if j + 1 < W: mnb = min(mnb, r[i] * c[j + 1])
            if a + mnb > 49:
                if a > 49 or a in forced:
                    return -1
                forced.add(a)
    sr = contiguous_sums(r)
    sc = contiguous_sums(c)
    both = sr | sc
    fac_hits = sum(1 for f in KEY_FACTORS if f in both)
    bonus23 = 2 if (23 in both) else 0
    border_ok = 2 if (c[0] in (2, 3) and c[-1] in (2, 3)) else 0
    ones_pen = 0 if (r.count(1) <= 3 and c.count(1) <= 2) else -4
    return fac_hits * 3 + bonus23 + border_ok + ones_pen


def sample_profile(H, W, rng, dual_w2=True):
    def part(tot, k, border_min=1, max_p=7):
        for _ in range(80):
            if border_min >= 2:
                b0 = rng.choice([2, 2, 3])
                b1 = rng.choice([2, 2, 3])
                rem = tot - b0 - b1
                if rem < k - 2: continue
                cuts = sorted(rng.sample(range(1, rem), k - 3))
                pts = [0] + cuts + [rem]
                mid = [pts[i + 1] - pts[i] for i in range(k - 2)]
                v = [b0] + mid + [b1]
            else:
                cuts = sorted(rng.sample(range(1, tot), k - 1))
                pts = [0] + cuts + [tot]
                v = [pts[i + 1] - pts[i] for i in range(k)]
            if max(v) <= max_p and v.count(7) <= 1 and v.count(1) <= 3:
                return v
        return None

    r = part(35, H, border_min=1, max_p=7)
    c = part(35, W, border_min=(2 if dual_w2 else 1), max_p=7)
    return r, c


def algx_sweep_worker(args):
    worker_id, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    # Priority grid specs: (H, W, target_cuts, split_mode)
    # split_mode: "zs2" (0H+0V), "1split" (all-H zs + 1 V-split), "2split" (all-H zs + 2 V-splits)
    specs = [
        (11, 11, 20, "zs2"),    # base 20 -> 0 splits = 20 cuts!
        (11, 12, 21, "zs2"),    # base 21 -> 0 splits = 21 cuts!
        (12, 12, 22, "zs2"),    # base 22 -> 0 splits = 22 cuts!
        (12, 10, 21, "1split"), # base 20 -> 1 split = 21 cuts!
        (12, 10, 22, "2split"), # base 20 -> 2 splits = 22 cuts!
        (12, 9,  22, "2split"), # base 19 -> 2 splits = 21 cuts!
        (11, 10, 22, "2split"), # base 19 -> 2 splits = 21 cuts!
        (13, 10, 22, "1split"), # base 21 -> 1 split = 22 cuts!
    ]
    tested = 0
    solved_cnt = 0
    all49 = list(range(1, 50))

    while time.time() < t_end:
        H, W, target_cuts, smode = specs[(worker_id + tested) % len(specs)]
        # Sample 30 candidates and pick highest Tier-1 score
        best_sc, best_rc = -1, None
        for _ in range(30):
            r, c = sample_profile(H, W, rng, dual_w2=(smode != "zs2" or rng.random() < 0.7))
            if r is None or c is None: continue
            sc = score_tier1_profile(r, c)
            if sc > best_sc:
                best_sc, best_rc = sc, (r, c)
        if best_rc is None:
            continue
        r, c = best_rc
        polys = enumerate_polys_zs(H, W, r, c, mode=1, max_l_span=20, max_c2_cells=5)
        if len(set(a for _, a, _ in polys)) < 49:
            continue
        tested += 1

        all_h = set(range(H - 1))
        all_v = set(range(W - 1))
        if smode == "zs2":
            zs_pairs = [(all_h, all_v)]
        elif smode == "1split":
            # Pick 3 interior V-lines as the allowed split line
            v_cands = rng.sample(range(1, W - 2), min(3, max(1, W - 3)))
            zs_pairs = [(all_h, all_v - {sv}) for sv in v_cands]
        else:
            # 2-split: pick 3 pairs of interior V-lines
            zs_pairs = []
            for _ in range(3):
                sv1, sv2 = rng.sample(range(1, W - 2), 2)
                zs_pairs.append((all_h, all_v - {sv1, sv2}))

        for zs_h, zs_v in zs_pairs:
            if time.time() >= t_end:
                break
            st, ch, nodes = solve_algx_euler(
                H, W, polys, all49, target_cuts=target_cuts,
                zs_h_lines=zs_h, zs_v_lines=zs_v, max_nodes=120_000,
            )
            if st == 1:
                grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in ch])
                ver = verify_grid35(grid)
                if ver["ok"] and ver["cuts"] <= 22:
                    tag = f"algx_{H}x{W}_{smode}_w{worker_id}"
                    fpath, _ = save_verified_solution(grid, tag=tag)
                    solved_cnt += 1
                    print(f"!!! ALGX BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) in {nodes:,} nodes -> {fpath}", flush=True)
    return worker_id, tested, solved_cnt


if __name__ == "__main__":
    print("Smoke test algx_sweeper (10s)...", flush=True)
    print(algx_sweep_worker((0, 10.0, 42)), flush=True)
