"""Track 4 Engine A: Non-Cartesian 2-Chamber Decoupled Guillotine & Asymmetric Staircase Cores.
Mode S1 (2-Chamber Decoupled Guillotine):
  Split 35x35 at vertical guillotine x = A (A in 17..25) into Left (H1 x W1) and Right (H2 x W2)
  with INDEPENDENT row partitions r_L and r_R sharing `a` aligned horizontal coordinates!
  Total zero-split cuts = (W1 - 1) + (W2 - 1) + 1 + (H1 - 1) + (H2 - 1) - a = W1 + W2 + H1 + H2 - 3 - a!
  Example: W1=6, W2=4, H1=9, H2=9, a=4 -> K = 21 cuts, 90 cells, ZERO splits!
  (Also allows 1-split on one chamber for K = 22!)

Mode S2 (Local Non-Cartesian Sub-Band Morph on Champion A across y=26):
  Freeze Top chamber [y=0..26, x=0..35] (or optimize jointly) while giving Bottom chamber
  [y=26..35, x=0..35] its OWN completely decoupled column partition c_bot (zero grid coupling
  with x=6 or x=12 above y=26!), exploiting free continuing V-lines x=5, 13, 19, 24, 33!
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
from highs_direct import DirectHighsModel, INF
from verify_grid import verify_grid35, save_verified_solution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def solve_two_chamber_guillotine(
    A, rL, cL, rR, cR,
    mode=1,
    zs_all=True,
    time_limit=15.0,
    seed=0,
    lp_only=False,
):
    """
    Solve coupled 2-chamber decoupled guillotine (Left: A x 35, Right: (35-A) x 35).
    Left and Right share the 49 exact area-cover constraints; each chamber has its own
    exact cell cover and zero-split TU constraints!
    """
    HL, WL = len(rL), len(cL)
    HR, WR = len(rR), len(cR)
    assert sum(rL) == 35 and sum(rR) == 35 and sum(cL) == A and sum(cR) == 35 - A

    polys_L = enumerate_polys_zs(HL, WL, rL, cL, mode=mode, max_l_span=20, max_c2_cells=5)
    polys_R = enumerate_polys_zs(HR, WR, rR, cR, mode=mode, max_l_span=20, max_c2_cells=5)
    nL, nR = len(polys_L), len(polys_R)
    if nL == 0 or nR == 0:
        return {"feasible": False, "status": "EMPTY", "elapsed": 0.0}

    # Quick check: every area 1..49 must appear in L or R, and every cell in L/R covered
    ar_ok = set(a for _, a, _ in polys_L) | set(a for _, a, _ in polys_R)
    if len(ar_ok) < 49:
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

    add_vars(nL + nR, 0.0, 0.0, 1.0, 1)

    # Cell cover Left & Right
    c_L = [[] for _ in range(HL * WL)]
    c_R = [[] for _ in range(HR * WR)]
    a_all = [[] for _ in range(50)]
    for k, (cells, ar, _) in enumerate(polys_L):
        a_all[ar].append(k)
        for cl in cells: c_L[cl].append(k)
    for k, (cells, ar, _) in enumerate(polys_R):
        a_all[ar].append(nL + k)
        for cl in cells: c_R[cl].append(nL + k)

    for cl in range(HL * WL):
        if not c_L[cl]: return {"feasible": False, "status": "MISS_CELL_L", "elapsed": 0.0}
        add_row([(k, 1.0) for k in c_L[cl]], 1.0, 1.0)
    for cl in range(HR * WR):
        if not c_R[cl]: return {"feasible": False, "status": "MISS_CELL_R", "elapsed": 0.0}
        add_row([(k, 1.0) for k in c_R[cl]], 1.0, 1.0)

    # Shared area cover 1..49
    for ar in range(1, 50):
        add_row([(k, 1.0) for k in a_all[ar]], 1.0, 1.0)

    # Shared aligned H-cuts: if y is in BOTH ry_L and ry_R, merging on the seam side of L or R
    # is fine as long as neither side splits its own segment (Wait: if L has a gap on the right
    # [x_L..A] AND R has a cut on [A..x_R], then y has TWO segments on [0..x_L] and [A..x_R] = 1 split!
    # To prevent that split on shared H-line y, pin suff_L[WL-1]=0 if R starts at A, or simply let
    # exact verify_grid35 check the true cut count!)
    if zs_all:
        def add_chamber_zs(H, W, polys, offset_k):
            he_m = [[] for _ in range((H - 1) * W)]
            ve_m = [[] for _ in range(H * (W - 1))]
            for k, (cells, _, _) in enumerate(polys):
                pset = set(cells)
                for cl in pset:
                    i, j = divmod(cl, W)
                    if i + 1 < H and (cl + W) in pset: he_m[i * W + j].append(offset_k + k)
                    if j + 1 < W and (cl + 1) in pset: ve_m[i * (W - 1) + j].append(offset_k + k)
            for i in range(H - 1):
                ps = add_vars(W, 0.0, 0.0, 1.0, 0)
                ss = add_vars(W, 0.0, 0.0, 1.0, 0)
                for j in range(W):
                    add_row([(ps + j, 1.0), (ss + j, 1.0)] + [(k, -1.0) for k in he_m[i * W + j]], 0.0, 0.0)
                    if j > 0:
                        add_row([(ps + j, 1.0), (ps + j - 1, -1.0)], -INF, 0.0)
                        add_row([(ss + j - 1, 1.0), (ss + j, -1.0)], -INF, 0.0)
            for j in range(W - 1):
                ps = add_vars(H, 0.0, 0.0, 1.0, 0)
                ss = add_vars(H, 0.0, 0.0, 1.0, 0)
                for i in range(H):
                    add_row([(ps + i, 1.0), (ss + i, 1.0)] + [(k, -1.0) for k in ve_m[i * (W - 1) + j]], 0.0, 0.0)
                    if i > 0:
                        add_row([(ps + i, 1.0), (ps + i - 1, -1.0)], -INF, 0.0)
                        add_row([(ss + i - 1, 1.0), (ss + i, -1.0)], -INF, 0.0)

        add_chamber_zs(HL, WL, polys_L, 0)
        add_chamber_zs(HR, WR, polys_R, nL)

    n_col, n_row = len(col_cost), len(row_lb)
    A_csc = coo_matrix((vals_v, (rows_i, cols_j)), shape=(n_row, n_col), dtype=np.float64).tocsc()
    model = DirectHighsModel(threads=1, seed=seed, verbose=False)
    model.load_csc(col_cost, col_lb, col_ub, integ, A_csc, row_lb, row_ub)
    res = model.solve(time_limit=time_limit, feasibility_mode=True, lp_only=lp_only, mip_heuristic_effort=0.35)

    if res["feasible"] and not lp_only and res["col_val"] is not None:
        xv = res["col_val"][:nL + nR]
        grid = np.zeros((35, 35), dtype=np.int32)
        ysL = [0] + np.cumsum(rL).tolist()
        xsL = [0] + np.cumsum(cL).tolist()
        for k in range(nL):
            if xv[k] > 0.5:
                cells, ar, _ = polys_L[k]
                for cl in cells:
                    i, j = divmod(cl, WL)
                    grid[ysL[i]:ysL[i + 1], xsL[j]:xsL[j + 1]] = ar
        ysR = [0] + np.cumsum(rR).tolist()
        xsR = [A] + [A + v for v in np.cumsum(cR).tolist()]
        for k in range(nR):
            if xv[nL + k] > 0.5:
                cells, ar, _ = polys_R[k]
                for cl in cells:
                    i, j = divmod(cl, WR)
                    grid[ysR[i]:ysR[i + 1], xsR[j]:xsR[j + 1]] = ar
        res["grid"] = grid
    return res


def sample_two_chamber_worker(args):
    worker_id, n_trials, tlim, seed = args
    rng = random.Random(seed)
    # Chamber dimension templates targeting K <= 22 with zero splits:
    # K = W1 + W2 + H1 + H2 - 3 - a <= 22
    templates = [
        # (A, H1, W1, H2, W2, n_shared_y) -> K = W1+W2+H1+H2-3-a
        (21, 9, 6, 9, 5, 5),   # 6+5+9+9-3-5 = 21! (99 cells)
        (21, 9, 6, 10, 5, 5),  # 6+5+9+10-3-5 = 22! (104 cells)
        (22, 10, 6, 9, 5, 5),  # 6+5+10+9-3-5 = 22! (105 cells)
        (23, 10, 6, 10, 4, 5), # 6+4+10+10-3-5 = 22! (100 cells)
        (24, 10, 7, 10, 4, 6), # 7+4+10+10-3-6 = 22! (110 cells)
        (20, 10, 6, 10, 5, 6), # 6+5+10+10-3-6 = 22! (110 cells)
        (22, 10, 7, 9, 5, 6),  # 7+5+10+9-3-6 = 22! (115 cells)
    ]

    def rand_part(tot, k, max_p=7, pins=()):
        pins = sorted(set(p for p in pins if 0 < p < tot))
        rem = (k - 1) - len(pins)
        avail = [x for x in range(1, tot) if x not in pins]
        if rem < 0 or rem > len(avail): return None
        for _ in range(40):
            coords = [0] + sorted(pins + rng.sample(avail, rem)) + [tot]
            d = [coords[i + 1] - coords[i] for i in range(k)]
            if max(d) <= max_p and d.count(7) <= 1 and d.count(1) <= 2:
                return d
        return None

    tested = 0
    lp_ok = 0
    found = []
    for _ in range(n_trials):
        A, H1, W1, H2, W2, a_sh = rng.choice(templates)
        # Pick `a_sh` shared y-coordinates
        shared_y = sorted(rng.sample(range(2, 34), a_sh))
        rL = rand_part(35, H1, max_p=7, pins=shared_y)
        rR = rand_part(35, H2, max_p=7, pins=shared_y)
        cL = rand_part(A, W1, max_p=7)
        cR = rand_part(35 - A, W2, max_p=7)
        if not (rL and rR and cL and cR):
            continue
        if max(rL) * max(cL) > 49 or max(rR) * max(cR) > 49:
            continue
        tested += 1
        lp = solve_two_chamber_guillotine(A, rL, cL, rR, cR, mode=1, zs_all=True, time_limit=1.0, lp_only=True)
        if not lp["feasible"]:
            continue
        lp_ok += 1
        res = solve_two_chamber_guillotine(A, rL, cL, rR, cR, mode=1, zs_all=True, time_limit=tlim, seed=rng.randint(1, 10**9))
        if res["feasible"] and "grid" in res:
            ver = verify_grid35(res["grid"])
            if ver["ok"] and ver["cuts"] <= 22:
                tag = f"2cham_A{A}_{H1}x{W1}_{H2}x{W2}"
                fpath, _ = save_verified_solution(res["grid"], tag=tag)
                found.append((ver["cuts"], fpath))
                print(f"!!! 2-CHAMBER BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) -> {fpath}", flush=True)
    return worker_id, tested, lp_ok, found


if __name__ == "__main__":
    # Quick smoke test
    w, t, lp, f = sample_two_chamber_worker((0, 40, 2.0, 42))
    print(f"2-Chamber smoke test: tested={t}, lp_ok={lp}, found={len(f)}")
