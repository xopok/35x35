"""Block 7 Engine: Non-Cartesian Horizontal 2-Chamber Decoupled Guillotine (y = Y_g)!
Directly exploits Champion A's y=26 full guillotine without Cartesian coupling across y=26:
  Part A: Surgical Decoupled Band-5 (y=26..35) on Champion A using ONLY free continuing V-lines
          x in {5, 13, 19, 24, 33} (c_bot = [5, 8, 6, 5, 9, 2]) + all r_bot partitions of 9!
  Part B: Coupled Horizontal 2-Chamber Decoupled Guillotine MILP:
          Top chamber (Y_g x 35, grid H1 x W1) + Bottom chamber ((35-Y_g) x 35, grid H2 x W2)
          sharing `a_v` vertical cuts across y = Y_g!
          Total zero-split cuts = 1 + (H1-1) + (H2-1) + (W1-1) + (W2-1) - a_v!
          Example: Family-F Top (8x10, 0H+1V split on x=24) + Decoupled Bottom (4x6 using 5 shared V-lines)
          = 1 + 7 + 3 + 9 + 5 - 5 = 20 base + 1..2 splits = 21..22 CUTS!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import random
import time
import numpy as np
from scipy.sparse import coo_matrix

from fast_enum_zs import enumerate_polys_zs
from highs_direct import DirectHighsModel, solve_grid_milp, INF
from verify_grid import verify_grid35, save_verified_solution, polys_to_grid35

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAMP_13x10 = os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_07173021cb22.json")
CHAMP_12x10 = os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_10564f8f58d8.json")


def solve_horiz_two_chamber(
    Yg, rT, cT, rB, cB,
    mode=1,
    zs_h_T=True, zs_h_B=True,
    zs_v_T_lines=None, zs_v_B_lines=None,
    time_limit=30.0,
    seed=0,
    lp_only=False,
):
    """
    Coupled Horizontal 2-Chamber Decoupled Guillotine MILP:
      Top:    y in [0, Yg],  x in [0, 35], grid (HT x WT) with (rT, cT)
      Bottom: y in [Yg, 35], x in [0, 35], grid (HB x WB) with (rB, cB)
    Shares the 49 exact area-cover constraints!
    """
    HT, WT = len(rT), len(cT)
    HB, WB = len(rB), len(cB)
    assert sum(rT) == Yg and sum(rB) == 35 - Yg and sum(cT) == 35 and sum(cB) == 35

    polys_T = enumerate_polys_zs(HT, WT, rT, cT, mode=mode, max_l_span=20, max_c2_cells=5)
    polys_B = enumerate_polys_zs(HB, WB, rB, cB, mode=mode, max_l_span=20, max_c2_cells=5)
    nT, nB = len(polys_T), len(polys_B)
    if nT == 0 or nB == 0:
        return {"feasible": False, "status": "EMPTY", "elapsed": 0.0}
    if len(set(a for _, a, _ in polys_T) | set(a for _, a, _ in polys_B)) < 49:
        return {"feasible": False, "status": "MISS_AREA", "elapsed": 0.0}

    rows_i, cols_j, vals_v = [], [], []
    row_lb, row_ub = [], []

    def add_row(entries, lb, ub):
        ridx = len(row_lb)
        for cidx, v in entries:
            rows_i.append(ridx); cols_j.append(cidx); vals_v.append(v)
        row_lb.append(lb); row_ub.append(ub)

    col_cost, col_lb, col_ub, integ = [], [], [], []

    def add_vars(count, cost=0.0, lb=0.0, ub=1.0, is_int=0):
        start = len(col_cost)
        col_cost.extend([float(cost)] * count)
        col_lb.extend([float(lb)] * count)
        col_ub.extend([float(ub)] * count)
        integ.extend([int(is_int)] * count)
        return start

    add_vars(nT + nB, 0.0, 0.0, 1.0, 1)

    c_T = [[] for _ in range(HT * WT)]
    c_B = [[] for _ in range(HB * WB)]
    a_all = [[] for _ in range(50)]
    for k, (cells, ar, _) in enumerate(polys_T):
        a_all[ar].append(k)
        for cl in cells: c_T[cl].append(k)
    for k, (cells, ar, _) in enumerate(polys_B):
        a_all[ar].append(nT + k)
        for cl in cells: c_B[cl].append(nT + k)

    for cl in range(HT * WT):
        if not c_T[cl]: return {"feasible": False, "status": "MISS_CELL_T", "elapsed": 0.0}
        add_row([(k, 1.0) for k in c_T[cl]], 1.0, 1.0)
    for cl in range(HB * WB):
        if not c_B[cl]: return {"feasible": False, "status": "MISS_CELL_B", "elapsed": 0.0}
        add_row([(k, 1.0) for k in c_B[cl]], 1.0, 1.0)
    for ar in range(1, 50):
        add_row([(k, 1.0) for k in a_all[ar]], 1.0, 1.0)

    def add_zs(H, W, polys, offset_k, do_h, v_lines):
        he_m = [[] for _ in range((H - 1) * W)]
        ve_m = [[] for _ in range(H * (W - 1))]
        for k, (cells, _, _) in enumerate(polys):
            pset = set(cells)
            for cl in pset:
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in pset: he_m[i * W + j].append(offset_k + k)
                if j + 1 < W and (cl + 1) in pset: ve_m[i * (W - 1) + j].append(offset_k + k)
        if do_h:
            for i in range(H - 1):
                ps = add_vars(W, 0.0, 0.0, 1.0, 0)
                ss = add_vars(W, 0.0, 0.0, 1.0, 0)
                for j in range(W):
                    add_row([(ps + j, 1.0), (ss + j, 1.0)] + [(k, -1.0) for k in he_m[i * W + j]], 0.0, 0.0)
                    if j > 0:
                        add_row([(ps + j, 1.0), (ps + j - 1, -1.0)], -INF, 0.0)
                        add_row([(ss + j - 1, 1.0), (ss + j, -1.0)], -INF, 0.0)
        for j in sorted(v_lines):
            ps = add_vars(H, 0.0, 0.0, 1.0, 0)
            ss = add_vars(H, 0.0, 0.0, 1.0, 0)
            for i in range(H):
                add_row([(ps + i, 1.0), (ss + i, 1.0)] + [(k, -1.0) for k in ve_m[i * (W - 1) + j]], 0.0, 0.0)
                if i > 0:
                    add_row([(ps + i, 1.0), (ps + i - 1, -1.0)], -INF, 0.0)
                    add_row([(ss + i - 1, 1.0), (ss + i, -1.0)], -INF, 0.0)

    vT = set(range(WT - 1)) if zs_v_T_lines is None else set(zs_v_T_lines)
    vB = set(range(WB - 1)) if zs_v_B_lines is None else set(zs_v_B_lines)
    add_zs(HT, WT, polys_T, 0, zs_h_T, vT)
    add_zs(HB, WB, polys_B, nT, zs_h_B, vB)

    n_col, n_row = len(col_cost), len(row_lb)
    A_csc = coo_matrix((vals_v, (rows_i, cols_j)), shape=(n_row, n_col), dtype=np.float64).tocsc()
    model = DirectHighsModel(threads=1, seed=seed, verbose=False)
    model.load_csc(col_cost, col_lb, col_ub, integ, A_csc, row_lb, row_ub)
    res = model.solve(time_limit=time_limit, feasibility_mode=True, lp_only=lp_only, mip_heuristic_effort=0.40)

    if res["feasible"] and not lp_only and res["col_val"] is not None:
        xv = res["col_val"][:nT + nB]
        grid = np.zeros((35, 35), dtype=np.int32)
        ysT = [0] + np.cumsum(rT).tolist()
        xsT = [0] + np.cumsum(cT).tolist()
        for k in range(nT):
            if xv[k] > 0.5:
                cells, ar, _ = polys_T[k]
                for cl in cells:
                    i, j = divmod(cl, WT)
                    grid[ysT[i]:ysT[i + 1], xsT[j]:xsT[j + 1]] = ar
        ysB = [Yg] + [Yg + v for v in np.cumsum(rB).tolist()]
        xsB = [0] + np.cumsum(cB).tolist()
        for k in range(nB):
            if xv[nT + k] > 0.5:
                cells, ar, _ = polys_B[k]
                for cl in cells:
                    i, j = divmod(cl, WB)
                    grid[ysB[i]:ysB[i + 1], xsB[j]:xsB[j + 1]] = ar
        res["grid"] = grid
    return res


def h2cham_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec

    # Family-F inspired Top + Decoupled Bottom templates!
    # In Champion A: Yg=26, rT=[1,3,1,4,7,2,3,5] (8 rows), cT=[2,3,1,6,1,6,5,4,5,2] (10 cols, V-lines: 2,5,6,12,13,19,24,28,33)
    # Free V-lines touching y=26 from above: {5, 13, 19, 24, 33} (plus {2, 28})!
    famF_rT_opts = [
        [1, 3, 1, 4, 7, 2, 3, 5],       # sum 26 (8 rows)
        [1, 3, 1, 4, 7, 2, 3, 2, 3],    # sum 26 (9 rows)
        [1, 3, 1, 4, 7, 2, 4, 4],       # sum 26
        [1, 3, 2, 3, 7, 2, 3, 5],       # sum 26
        [1, 3, 1, 4, 6, 3, 3, 5],       # sum 26
        [1, 3, 1, 4, 7, 3, 2, 5],       # sum 26
        [1, 3, 1, 4, 7, 2, 3, 4],       # sum 25
        [1, 3, 1, 4, 7, 2, 4, 3],       # sum 25
        [1, 3, 1, 4, 7, 2, 3, 3],       # sum 24
    ]
    famF_cT_opts = [
        [2, 3, 1, 6, 1, 6, 5, 4, 5, 2], # V: 2,5,6,12,13,19,24,28,33
        [2, 3, 7, 1, 6, 5, 4, 5, 2],    # V: 2,5,12,13,19,24,28,33 (9 cols!)
        [2, 3, 1, 6, 1, 5, 6, 5, 4, 2],
        [2, 3, 1, 6, 1, 6, 5, 5, 4, 2],
        [2, 3, 6, 2, 6, 5, 4, 5, 2],
    ]

    def rand_part(tot, k, max_p=7):
        for _ in range(40):
            cuts = sorted(rng.sample(range(1, tot), k - 1))
            pts = [0] + cuts + [tot]
            d = [pts[i + 1] - pts[i] for i in range(k)]
            if max(d) <= max_p and d.count(1) <= 2:
                return d
        return None

    tested, lp_ok, found = 0, 0, 0
    while time.time() < t_end:
        if rng.random() < 0.65:
            # Mode 1: Family-F Top + COMPLETELY DECOUPLED Bottom using subset of Top V-lines!
            rT = list(rng.choice(famF_rT_opts))
            cT = list(rng.choice(famF_cT_opts))
            Yg = sum(rT)
            rem_h = 35 - Yg
            # Pick rB (3 or 4 rows summing to rem_h)
            HB = rng.choice([3, 4, 4])
            rB = rand_part(rem_h, HB, max_p=6)
            if rB is None: continue
            # Pick cB using 5..7 of cT's vertical coordinates (0 extra V-lines!) + optionally 1 new V-line
            v_coords_T = np.cumsum(cT)[:-1].tolist()
            k_sh = rng.randint(5, min(7, len(v_coords_T)))
            chosen_v = sorted(rng.sample(v_coords_T, k_sh))
            pts = [0] + chosen_v + [35]
            cB = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
            if max(cB) * max(rB) > 49: continue
            # Allow 1 split V-line in Top (e.g. x=24) while keeping all H-lines and all Bottom lines zero-split!
            vT_zs = set(range(len(cT) - 1))
            if len(cT) == 10 and rng.random() < 0.7:
                vT_zs.discard(rng.choice([6, 4, 2]))  # allow 1 V-split in Top (e.g. x=24)
            vB_zs = set(range(len(cB) - 1))
        else:
            # Mode 2: Fresh Horizontal 2-Chamber Decoupled Guillotine (Yg in 21..26)
            Yg = rng.randint(21, 26)
            HT = rng.choice([7, 8]); HB = rng.choice([3, 4])
            WT = rng.choice([8, 9]); WB = rng.choice([6, 7])
            rT = rand_part(Yg, HT, max_p=7)
            rB = rand_part(35 - Yg, HB, max_p=6)
            cT = rand_part(35, WT, max_p=7)
            if not (rT and rB and cT): continue
            v_T = np.cumsum(cT)[:-1].tolist()
            sh = sorted(rng.sample(v_T, min(WB - 1, len(v_T))))
            pts = [0] + sh + [35]
            cB = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
            if max(rT) * max(cT) > 49 or max(rB) * max(cB) > 49: continue
            vT_zs = set(range(WT - 1))
            vB_zs = set(range(len(cB) - 1))

        tested += 1
        lp = solve_horiz_two_chamber(Yg, rT, cT, rB, cB, mode=1, zs_v_T_lines=vT_zs, zs_v_B_lines=vB_zs,
                                     time_limit=1.0, lp_only=True)
        if not lp["feasible"]:
            continue
        lp_ok += 1
        res = solve_horiz_two_chamber(Yg, rT, cT, rB, cB, mode=1, zs_v_T_lines=vT_zs, zs_v_B_lines=vB_zs,
                                      time_limit=25.0, seed=rng.randint(1, 10**9))
        if res["feasible"] and "grid" in res:
            ver = verify_grid35(res["grid"])
            if ver["ok"] and ver["cuts"] <= 22:
                tag = f"h2cham_c{ver['cuts']}_Y{Yg}_w{wid}"
                fpath, _ = save_verified_solution(res["grid"], tag=tag)
                found += 1
                print(f"!!! H-2CHAMBER CHAMPION [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
            elif ver["ok"] and ver["cuts"] == 23:
                print(f"[H2C w{wid}] hit 23 cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) Yg={Yg}", flush=True)
        if tested % 60 == 0:
            print(f"[H2C w{wid}] tested={tested}, lp_ok={lp_ok}, found={found}", flush=True)
    return wid, tested, lp_ok, found


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 2700.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 17001
    print(f"Launching Block 7 Horizontal 2-Chamber Decoupled Guillotine ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(h2cham_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    print("Block 7 H-2Chamber done.", flush=True)
