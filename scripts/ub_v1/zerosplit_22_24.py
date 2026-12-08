import os
import sys
import time
import random
import json
import hashlib
import multiprocessing as mp
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from fast_enum_rl_py import enumerate_pure_rl_fast
from refine_35x35 import verify_grid35, save_grid35_json
from mega_bh import save_to_pool


def solve_tu_zerosplit(args):
    """
    Exact Full-Board MILP with TOTALLY UNIMODULAR PREFIX-SUFFIX ZERO-SPLIT formulation!
      zs_h=True  -> forces EVERY horizontal line to have <= 1 segment (ZERO H-splits! H <= H-1!)
      zs_v=True  -> forces EVERY vertical line to have <= 1 segment (ZERO V-splits! V <= W-1!)
    On any zero-split line, uses exact monotonic prefix/suffix variables:
      top[i] + bot[i] + cut[i] == 1, top[i] <= top[i-1], bot[i] <= bot[i+1]
    which has an exact integral LP polytope and propagates blocked interior edges at presolve!
    """
    tid, name, r, c, zs_h, zs_v, target_cuts, max_other_line, tl, rng_seed, pool_dir = args
    t0 = time.time()
    rng = random.Random(rng_seed)
    H, W = len(r), len(c)
    polys = enumerate_pure_rl_fast(H, W, r, c, max_l_span=7)
    if len({a for _, a in polys}) < 49:
        return (tid, name, None, "miss_area", time.time() - t0)
    n_p = len(polys)

    # Precompute which grid edges are IMPOSSIBLE to erase (not spanned by any poly in pool!)
    n_he = (H - 1) * W
    n_ve = H * (W - 1)
    n_e = n_he + n_ve
    def he_idx(i, j): return i * W + j
    def ve_idx(i, j): return n_he + j * H + i

    edge_has_poly = [False] * n_e
    poly_edges = []
    for cells, area in polys:
        es = []
        if len(cells) > 1:
            cset = set(cells)
            for cl in cells:
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in cset:
                    e = he_idx(i, j); es.append(e); edge_has_poly[e] = True
                if j + 1 < W and (cl + 1) in cset:
                    e = ve_idx(i, j); es.append(e); edge_has_poly[e] = True
        poly_edges.append(es)

    # PRESOLVE PRUNING FOR ZERO-SPLIT LINES!
    # If zs_h is True: on each H-line i, find leftmost & rightmost edge with edge_has_poly == False (forced cut=1).
    # Any edge strictly between two forced cut=1 edges MUST ALSO have cut=1 (so any poly spanning it is DEAD!).
    forced_cut = [not edge_has_poly[e] for e in range(n_e)]
    if zs_h:
        for i in range(H - 1):
            fjs = [j for j in range(W) if forced_cut[he_idx(i, j)]]
            if len(fjs) >= 2:
                for j in range(min(fjs), max(fjs) + 1):
                    forced_cut[he_idx(i, j)] = True
    if zs_v:
        for j in range(W - 1):
            fis = [i for i in range(H) if forced_cut[ve_idx(i, j)]]
            if len(fis) >= 2:
                for i in range(min(fis), max(fis) + 1):
                    forced_cut[ve_idx(i, j)] = True

    # Filter out dead polys that span any forced_cut edge!
    kept = []
    for pk, (cells, area) in enumerate(polys):
        if any(forced_cut[e] for e in poly_edges[pk]):
            continue
        kept.append((cells, area, poly_edges[pk]))
    if len({a for _, a, _ in kept}) < 49:
        return (tid, name, None, "presolve_infeas", time.time() - t0)

    n_p = len(kept)
    # Variable layout:
    # 0 .. n_p-1           : x_p (binary)
    # off_e .. off_e+n_e-1 : cut_e in [0, 1] (continuous, forced integer by x_p)
    # For zero-split lines: pref_e, suff_e in [0, 1]
    # For non-zero-split lines: s_e in [0, 1]
    off_e = n_p
    cur_v = n_p + n_e

    h_pref_off = cur_v if zs_h else -1
    if zs_h: cur_v += n_he
    h_suff_off = cur_v if zs_h else -1
    if zs_h: cur_v += n_he
    h_s_off = cur_v if not zs_h else -1
    if not zs_h: cur_v += n_he

    v_pref_off = cur_v if zs_v else -1
    if zs_v: cur_v += n_ve
    v_suff_off = cur_v if zs_v else -1
    if zs_v: cur_v += n_ve
    v_s_off = cur_v if not zs_v else -1
    if not zs_v: cur_v += n_ve

    n_vars = cur_v
    obj = np.zeros(n_vars, dtype=np.float64)
    for k in range(n_p):
        obj[k] = rng.uniform(-0.002, 0.002)

    e_lb = np.zeros(n_vars, dtype=np.float64)
    e_ub = np.ones(n_vars, dtype=np.float64)
    for e in range(n_e):
        if forced_cut[e]:
            e_lb[off_e + e] = 1.0
            e_ub[off_e + e] = 1.0

    rows, cols, vals, lb, ub = [], [], [], [], []
    rid = 0
    for cl in range(H * W): lb.append(1.0); ub.append(1.0); rid += 1
    for a in range(1, 50): lb.append(1.0); ub.append(1.0); rid += 1
    ebase = rid
    for e in range(n_e):
        rows.append(rid); cols.append(off_e + e); vals.append(1.0)
        lb.append(1.0); ub.append(1.0); rid += 1

    for pk, (cells, area, es) in enumerate(kept):
        for cl in cells: rows.append(cl); cols.append(pk); vals.append(1.0)
        rows.append(H * W + area - 1); cols.append(pk); vals.append(1.0)
        for e in es: rows.append(ebase + e); cols.append(pk); vals.append(1.0)

    # Horizontal line constraints
    if zs_h:
        for i in range(H - 1):
            for j in range(W):
                k = i * W + j
                e = he_idx(i, j)
                # pref + suff + cut == 1
                rows.extend([rid, rid, rid])
                cols.extend([h_pref_off + k, h_suff_off + k, off_e + e])
                vals.extend([1.0, 1.0, 1.0])
                lb.append(1.0); ub.append(1.0); rid += 1
                if j > 0:
                    # pref[j] - pref[j-1] <= 0
                    rows.extend([rid, rid])
                    cols.extend([h_pref_off + k, h_pref_off + k - 1])
                    vals.extend([1.0, -1.0])
                    lb.append(-np.inf); ub.append(0.0); rid += 1
                if j + 1 < W:
                    # suff[j] - suff[j+1] <= 0
                    rows.extend([rid, rid])
                    cols.extend([h_suff_off + k, h_suff_off + k + 1])
                    vals.extend([1.0, -1.0])
                    lb.append(-np.inf); ub.append(0.0); rid += 1
    else:
        for i in range(H - 1):
            for j in range(W):
                k = i * W + j
                e = he_idx(i, j)
                rows.extend([rid, rid]); cols.extend([h_s_off + k, off_e + e]); vals.extend([1.0, -1.0])
                if j > 0: rows.append(rid); cols.append(off_e + he_idx(i, j - 1)); vals.append(1.0)
                lb.append(0.0); ub.append(np.inf); rid += 1
            if max_other_line is not None:
                for j in range(W): rows.append(rid); cols.append(h_s_off + i * W + j); vals.append(1.0)
                lb.append(-np.inf); ub.append(float(max_other_line)); rid += 1

    # Vertical line constraints
    if zs_v:
        for j in range(W - 1):
            for i in range(H):
                k = j * H + i
                e = ve_idx(i, j)
                rows.extend([rid, rid, rid])
                cols.extend([v_pref_off + k, v_suff_off + k, off_e + e])
                vals.extend([1.0, 1.0, 1.0])
                lb.append(1.0); ub.append(1.0); rid += 1
                if i > 0:
                    rows.extend([rid, rid])
                    cols.extend([v_pref_off + k, v_pref_off + k - 1])
                    vals.extend([1.0, -1.0])
                    lb.append(-np.inf); ub.append(0.0); rid += 1
                if i + 1 < H:
                    rows.extend([rid, rid])
                    cols.extend([v_suff_off + k, v_suff_off + k + 1])
                    vals.extend([1.0, -1.0])
                    lb.append(-np.inf); ub.append(0.0); rid += 1
    else:
        for j in range(W - 1):
            for i in range(H):
                k = j * H + i
                e = ve_idx(i, j)
                rows.extend([rid, rid]); cols.extend([v_s_off + k, off_e + e]); vals.extend([1.0, -1.0])
                if i > 0: rows.append(rid); cols.append(off_e + ve_idx(i - 1, j)); vals.append(1.0)
                lb.append(0.0); ub.append(np.inf); rid += 1
            if max_other_line is not None:
                for i in range(H): rows.append(rid); cols.append(v_s_off + j * H + i); vals.append(1.0)
                lb.append(-np.inf); ub.append(float(max_other_line)); rid += 1

    # Total cut cap on non-zero-split side(s)
    if not zs_h and zs_v:
        h_cap = target_cuts - (W - 1)
        for k in range(n_he): rows.append(rid); cols.append(h_s_off + k); vals.append(1.0)
        lb.append(-np.inf); ub.append(float(h_cap)); rid += 1
    elif zs_h and not zs_v:
        v_cap = target_cuts - (H - 1)
        for k in range(n_ve): rows.append(rid); cols.append(v_s_off + k); vals.append(1.0)
        lb.append(-np.inf); ub.append(float(v_cap)); rid += 1
    elif not zs_h and not zs_v:
        for k in range(n_he): rows.append(rid); cols.append(h_s_off + k); vals.append(1.0)
        for k in range(n_ve): rows.append(rid); cols.append(v_s_off + k); vals.append(1.0)
        lb.append(-np.inf); ub.append(float(target_cuts)); rid += 1

    A = csc_matrix((vals, (rows, cols)), shape=(rid, n_vars))
    integ = np.zeros(n_vars, dtype=np.int8); integ[:n_p] = 1
    res = milp(c=obj, integrality=integ, bounds=Bounds(e_lb, e_ub),
               constraints=LinearConstraint(A, lb, ub),
               options={"time_limit": tl, "disp": False})
    dt = time.time() - t0
    if res.x is None:
        return (tid, name, None, f"st={res.status}(np={n_p})", dt)

    ys = [0]
    for v in r: ys.append(ys[-1] + v)
    xs = [0]
    for v in c: xs.append(xs[-1] + v)
    grid = np.zeros((35, 35), dtype=np.int32)
    for k in range(n_p):
        if res.x[k] > 0.5:
            cells, area, _ = kept[k]
            for cl in cells:
                i, j = divmod(cl, W)
                grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = area
    nc, nh, nv, _, _ = verify_grid35(grid)
    saved = save_to_pool(grid, nc, nh, nv, pool_dir)
    print(f"*** [ZS-{tid:3d} {name}] JACKPOT!! cuts={nc} ({nh}H+{nv}V) {H}x{W} (np={n_p}, {dt:.1f}s) -> {os.path.basename(saved or '')}", flush=True)
    return (tid, name, nc, f"HIT({nh}H+{nv}V)", dt)


if __name__ == "__main__":
    pool_dir = os.path.abspath("elite_pool")
    os.makedirs(pool_dir, exist_ok=True)
    rng = random.Random(222324)

    jobs = []
    # PART 1: ONE-SIDE ZERO-SPLIT targeting <= 24 cuts on ALL 4 champion families + compact variants!
    one_side = [
        # Family A: V=9 zero-split, target H<=15 (total <= 24)!
        ("FamA_12x10_zsV", [1,2,3,4,5,7,1,2,1,2,3,4], [3,2,2,7,6,5,4,3,2,1], False, True, 24, 2, 180.0),
        ("FamA_12x10_zsV_f", [1,2,3,4,5,7,1,2,1,2,3,4], [3,2,2,7,6,5,4,3,2,1], False, True, 24, None, 180.0),
        ("FamA_223_zsV",   [1,2,3,4,5,7,1,2,1,2,3,4], [2,2,3,7,6,5,4,3,2,1], False, True, 24, 2, 180.0),
        ("FamA_232_zsV",   [1,2,3,4,5,7,1,2,1,2,3,4], [2,3,2,7,6,5,4,3,2,1], False, True, 24, 2, 180.0),
        ("FamA_11x10_zsV", [1,2,3,4,5,7,1,3,2,3,4],   [3,2,2,7,6,5,4,3,2,1], False, True, 24, 2, 180.0),
        # Family C (DblPeak): H=11 zero-split, target V<=13 (total <= 24)!
        ("DblPk12x10_zsH", [1,2,3,5,6,2,1,2,1,7,4,1], [2,3,5,6,4,7,2,3,2,1], True, False, 24, 2, 180.0),
        ("DblPk12x10_zsHf",[1,2,3,5,6,2,1,2,1,7,4,1], [2,3,5,6,4,7,2,3,2,1], True, False, 24, None, 180.0),
        ("DblPk11x10_zsH", [1,2,3,5,6,3,2,1,7,4,1],   [2,3,5,6,4,7,2,3,2,1], True, False, 24, 2, 180.0),
        ("DblPk11x10_zsV", [1,2,3,5,6,3,2,1,7,4,1],   [2,3,5,6,4,7,2,3,2,1], False, True, 24, 2, 180.0),
        # Family B (9x13, 9x12): H=8 zero-split (ONLY 8 H-cuts!!), target V<=16 (total <= 24)!
        ("FamB_9x13_zsH",  [5,2,7,6,5,4,3,2,1], [1,2,1,2,4,5,7,1,2,1,2,3,4], True, False, 24, 2, 180.0),
        ("FamB_9x12_zsH",  [5,2,7,6,5,4,3,2,1], [1,2,3,4,5,7,1,2,1,2,3,4],   True, False, 24, 2, 180.0),
        ("FamB_10x12_zsH", [3,2,2,7,6,5,4,3,2,1], [1,2,3,4,5,7,1,2,1,2,3,4], True, False, 24, 2, 180.0),
        # Family D (12x9, 11x10): V=8 or H=10 zero-split!
        ("FamD_12x9_zsV",  [1,3,1,1,5,4,1,7,3,6,1,2], [2,3,7,1,6,5,4,5,2],   False, True, 24, 2, 180.0),
        ("FamD_12x9b_zsV", [1,3,1,1,5,4,1,7,3,6,1,2], [2,3,1,7,6,5,4,5,2],   False, True, 24, 2, 180.0),
        ("FamD_11x10_zsH", [1,3,2,5,4,1,7,3,6,1,2],   [2,3,7,1,6,5,4,2,3,2], True, False, 24, 2, 180.0),
        ("FamD_11x10_zsV", [1,3,2,5,4,1,7,3,6,1,2],   [2,3,7,1,6,5,4,2,3,2], False, True, 24, 2, 180.0),
    ]
    for name, r, c, zh, zv, tgt, mpl, tl in one_side:
        jobs.append((len(jobs), name, r, c, zh, zv, tgt, mpl, tl, 10000 + len(jobs) * 97, pool_dir))

    # PART 2: TWO-SIDE ZERO-SPLIT (EXACTLY H+W-2 = 21, 22, 23, 24 CUTS!!) on rich 12x11, 12x12, 13x11, 13x12, 14x11 grids!
    # Put BIG values in the middle and SMALL values (1,2,3) on BOTH borders so prefix/suffix merges work cleanly!
    rich_vecs_11 = [
        [1, 2, 3, 4, 5, 7, 6, 3, 2, 1, 1],
        [1, 2, 2, 4, 6, 7, 5, 3, 2, 2, 1],
        [1, 1, 3, 5, 7, 6, 4, 3, 2, 2, 1],
        [2, 1, 3, 4, 6, 7, 5, 3, 2, 1, 1],
        [1, 2, 3, 5, 7, 6, 4, 2, 2, 2, 1],
        [1, 2, 3, 4, 5, 6, 7, 3, 2, 1, 1],
    ]
    rich_vecs_12 = [
        [1, 1, 2, 3, 5, 7, 6, 4, 2, 2, 1, 1],
        [1, 2, 2, 3, 4, 7, 6, 4, 3, 1, 1, 1],
        [1, 1, 2, 4, 6, 7, 5, 3, 2, 2, 1, 1],
        [1, 2, 1, 3, 5, 7, 6, 4, 2, 2, 1, 1],
        [1, 2, 3, 4, 5, 7, 1, 2, 1, 2, 3, 4],
        [1, 2, 3, 5, 6, 2, 1, 2, 1, 7, 4, 1],
    ]
    rich_vecs_13 = [
        [1, 1, 2, 2, 3, 5, 7, 6, 3, 2, 1, 1, 1],
        [1, 1, 1, 2, 4, 6, 7, 5, 3, 2, 1, 1, 1],
        [1, 2, 1, 2, 3, 5, 7, 6, 3, 2, 1, 1, 1],
        [1, 1, 2, 3, 4, 6, 7, 4, 3, 1, 1, 1, 1],
        [1, 2, 1, 2, 4, 5, 7, 1, 2, 1, 2, 3, 4],
    ]
    two_side_pairs = []
    for r in rich_vecs_12:
        for c in rich_vecs_12[:4]:
            two_side_pairs.append(("2ZS_12x12_22c", r, c))
    for r in rich_vecs_13:
        for c in rich_vecs_12[:4]:
            two_side_pairs.append(("2ZS_13x12_23c", r, c))
    for r in rich_vecs_13:
        for c in rich_vecs_11[:3]:
            two_side_pairs.append(("2ZS_13x11_22c", r, c))
    for r in rich_vecs_13[:4]:
        for c in rich_vecs_13[:4]:
            two_side_pairs.append(("2ZS_13x13_24c", r, c))

    for name, r, c in two_side_pairs:
        jobs.append((len(jobs), name, r, c, True, True, len(r) + len(c) - 2, 1, 20.0, 20000 + len(jobs) * 97, pool_dir))

    print(f"Launching {len(jobs)} TU-ZERO-SPLIT EXACT HiGHS jobs ({len(one_side)} one-side <=24 + {len(two_side_pairs)} two-side 22..24!)...", flush=True)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(28) as pool:
        res = pool.map(solve_tu_zerosplit, jobs, chunksize=1)
    hits = [x for x in res if x[2] is not None]
    print(f"\n=== TU-ZERO-SPLIT DONE ({time.time()-t0:.1f}s): {len(hits)} HITS! ===", flush=True)
    for x in res:
        if x[2] is not None or x[0] < len(one_side):
            print(f"  [{x[0]:3d}] {x[1]:18s} cuts={x[2]} {x[3]} ({x[4]:.1f}s)")
    # Summary of two-side statuses
    from collections import Counter
    print("Two-side status summary:", dict(Counter(x[3].split("(")[0] for x in res[len(one_side):])))
