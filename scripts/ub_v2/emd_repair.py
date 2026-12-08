"""Track 3 Engine: Hard-Cut (<=22 / <=21) Exact 1D-Wasserstein (EMD) Soft-Area MILP
<--> Topology-Preserving Grid-Width (r, c) Repair Loop.

Stays STRICTLY inside the C <= target_cuts (22 or 21) manifold!
Stage 1: Given (r, c), solve Hard-Cut Pure Euler MILP (C <= target) minimizing exact
         sorted-area L1 error EMD = sum_{k=1}^{49} |a_(k) - k|.
Stage 2: Freeze the 49-face topology F_1..F_49 (keeping cuts <= target 100% INVARIANT!)
         and optimize integer strip widths (r, c) (sum r = 35, sum c = 35) via fast
         simulated annealing / 2-opt + exact alternating MILP to drive EMD -> 0!
Loop:    Feed improved (r', c') back into Stage 1 warm-started with the exact same topology!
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
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_VEC = np.arange(1, 50, dtype=np.int32)


def solve_hardcut_emd(
    H, W, r, c,
    target_cuts=22,
    mode=0,               # 0=Rect+UnboundedL, 1=ZS_Pool
    max_area_val=56,
    max_dup_area=2,
    zs_h_lines=None,
    zs_v_lines=None,
    warm_start_cells=None,  # list of 49 cell-tuples from a previous topology
    time_limit=30.0,
    seed=0,
    mip_heuristic_effort=0.35,
):
    """Stage 1: Hard-Cut (C <= target_cuts) MILP minimizing exact 1D EMD to {1..49}."""
    polys = enumerate_polys_zs(H, W, r, c, free_areas=list(range(1, max_area_val + 1)),
                               mode=mode, max_l_span=20, max_c2_cells=5, max_area_val=max_area_val)
    n_p = len(polys)
    if n_p == 0:
        return {"feasible": False, "emd": 9999, "chosen_cells": [], "elapsed": 0.0}

    n_cells = H * W
    n_v = (H - 1) * (W - 1)
    zs_h_lines = set(zs_h_lines) if zs_h_lines is not None else set()
    zs_v_lines = set(zs_v_lines) if zs_v_lines is not None else set()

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

    # [0 .. n_p-1]: x_p binary
    add_vars(n_p, cost=0.0, lb=0.0, ub=1.0, is_int=1)
    # x_v in [0, 1] for interior vertices
    xv_start = add_vars(n_v, cost=0.0, lb=0.0, ub=1.0, is_int=0)
    # EMD flow variables f_pos[a], f_neg[a] >= 0 for a = 1 .. max_area_val - 1
    n_flow = max_area_val - 1
    fp_start = add_vars(n_flow, cost=1.0, lb=0.0, ub=49.0, is_int=0)
    fn_start = add_vars(n_flow, cost=1.0, lb=0.0, ub=49.0, is_int=0)

    cell_polys = [[] for _ in range(n_cells)]
    area_polys = [[] for _ in range(max_area_val + 1)]
    poly_sets = [set(cells) for cells, _, _ in polys]
    reflex_arr = [rx for _, _, rx in polys]

    for k, (cells, ar, _) in enumerate(polys):
        area_polys[ar].append(k)
        for cl in cells:
            cell_polys[cl].append(k)

    # 1. Exact cell partition
    for cl in range(n_cells):
        add_row([(k, 1.0) for k in cell_polys[cl]], 1.0, 1.0)

    # 2. Exact region count == 49
    add_row([(k, 1.0) for k in range(n_p)], 49.0, 49.0)

    # 3. Exact 1D-Wasserstein (EMD) flow conservation + soft cap n_a <= max_dup_area
    #    f[a] - f[a-1] - n_a == -target_a  (where f[a] = fp[a] - fn[a], f[0] = 0, f[max_area_val] = 0)
    for a in range(1, max_area_val + 1):
        target_a = 1.0 if a <= 49 else 0.0
        entries = [(k, -1.0) for k in area_polys[a]]
        if a <= n_flow:
            entries.append((fp_start + (a - 1), 1.0))
            entries.append((fn_start + (a - 1), -1.0))
        if a > 1:
            entries.append((fp_start + (a - 2), -1.0))
            entries.append((fn_start + (a - 2), 1.0))
        add_row(entries, -target_a, -target_a)
        if max_dup_area is not None and area_polys[a]:
            add_row([(k, 1.0) for k in area_polys[a]], 0.0, float(max_dup_area))

    # 4. Tight 4-corner X-crossing bounds & HARD Euler cut cap:
    #    48 + sum r(p) x_p - sum x_v <= target_cuts
    q_tl = [[] for _ in range(n_v)]
    q_tr = [[] for _ in range(n_v)]
    q_bl = [[] for _ in range(n_v)]
    q_br = [[] for _ in range(n_v)]
    for k, pset in enumerate(poly_sets):
        v_seen = set()
        for cl in pset:
            i, j = divmod(cl, W)
            for vi in (i - 1, i):
                if 0 <= vi < H - 1:
                    for vj in (j - 1, j):
                        if 0 <= vj < W - 1:
                            v_seen.add(vi * (W - 1) + vj)
        for vidx in v_seen:
            vi, vj = divmod(vidx, W - 1)
            c0 = vi * W + vj
            b0 = 1 if c0 in pset else 0
            b1 = 1 if (c0 + 1) in pset else 0
            b2 = 1 if (c0 + W) in pset else 0
            b3 = 1 if (c0 + W + 1) in pset else 0
            if b0 + b1 + b2 + b3 == 1:
                if b0: q_tl[vidx].append(k)
                elif b1: q_tr[vidx].append(k)
                elif b2: q_bl[vidx].append(k)
                else: q_br[vidx].append(k)

    for vidx in range(n_v):
        for q_list in (q_tl[vidx], q_tr[vidx], q_bl[vidx], q_br[vidx]):
            add_row([(xv_start + vidx, 1.0)] + [(k, -1.0) for k in q_list], -INF, 0.0)

    euler_entries = [(k, float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
    euler_entries += [(xv_start + vidx, -1.0) for vidx in range(n_v)]
    add_row(euler_entries, -INF, float(target_cuts - 48))

    # Optional zero-split lines
    if zs_h_lines or zs_v_lines:
        he_merge = [[] for _ in range((H - 1) * W)]
        ve_merge = [[] for _ in range(H * (W - 1))]
        for k, pset in enumerate(poly_sets):
            for cl in pset:
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in pset:
                    he_merge[i * W + j].append(k)
                if j + 1 < W and (cl + 1) in pset:
                    ve_merge[i * (W - 1) + j].append(k)
        for i in sorted(zs_h_lines):
            ps = add_vars(W, 0.0, 0.0, 1.0, 0)
            ss = add_vars(W, 0.0, 0.0, 1.0, 0)
            for j in range(W):
                add_row([(ps + j, 1.0), (ss + j, 1.0)] + [(k, -1.0) for k in he_merge[i * W + j]], 0.0, 0.0)
                if j > 0:
                    add_row([(ps + j, 1.0), (ps + j - 1, -1.0)], -INF, 0.0)
                    add_row([(ss + j - 1, 1.0), (ss + j, -1.0)], -INF, 0.0)
        for j in sorted(zs_v_lines):
            ps = add_vars(H, 0.0, 0.0, 1.0, 0)
            ss = add_vars(H, 0.0, 0.0, 1.0, 0)
            for i in range(H):
                add_row([(ps + i, 1.0), (ss + i, 1.0)] + [(k, -1.0) for k in ve_merge[i * (W - 1) + j]], 0.0, 0.0)
                if i > 0:
                    add_row([(ps + i, 1.0), (ps + i - 1, -1.0)], -INF, 0.0)
                    add_row([(ss + i - 1, 1.0), (ss + i, -1.0)], -INF, 0.0)

    n_col = len(col_cost)
    n_row = len(row_lb)
    A_csc = coo_matrix((vals_v, (rows_i, cols_j)), shape=(n_row, n_col), dtype=np.float64).tocsc()

    model = DirectHighsModel(threads=1, seed=seed, verbose=False)
    model.load_csc(col_cost, col_lb, col_ub, integ, A_csc, row_lb, row_ub, offset=0.0)

    if warm_start_cells is not None:
        cmap = {tuple(sorted(cells)): k for k, (cells, _, _) in enumerate(polys)}
        ws_idx = [cmap[tuple(sorted(cl))] for cl in warm_start_cells if tuple(sorted(cl)) in cmap]
        if len(ws_idx) == 49:
            w_all = np.arange(n_p, dtype=np.int32)
            w_val = np.zeros(n_p, dtype=np.float64)
            for k in ws_idx:
                w_val[k] = 1.0
            model.set_partial_warm_start(w_all, w_val)

    res = model.solve(
        time_limit=time_limit,
        mip_abs_gap=0.99,
        mip_heuristic_effort=mip_heuristic_effort,
        stop_on_bound=0.5,  # stop immediately if EMD == 0!
    )
    chosen_cells = []
    if res["feasible"] and res["col_val"] is not None:
        xv = res["col_val"][:n_p]
        chosen_cells = [polys[k][0] for k in range(n_p) if xv[k] > 0.5]
    return {
        "feasible": res["feasible"] and len(chosen_cells) == 49,
        "status": res["status"],
        "emd": float(res["obj"]) if res["feasible"] else 9999.0,
        "chosen_cells": chosen_cells,
        "elapsed": res["elapsed"],
        "n_p": n_p,
    }


def eval_topology_emd(H, W, r, c, face_rows, face_cols):
    """Fast exact EMD of 49 fixed face-cell topologies under strip widths (r, c)."""
    # areas[f] = sum_{(i,j) in F_f} r[i]*c[j]
    areas = np.empty(49, dtype=np.int32)
    for f in range(49):
        s = 0
        fr = face_rows[f]
        fc = face_cols[f]
        for idx in range(len(fr)):
            s += r[fr[idx]] * c[fc[idx]]
        areas[f] = s
    areas.sort()
    return int(np.abs(areas - TARGET_VEC).sum()), areas


def repair_grid_widths(H, W, r_init, c_init, chosen_cells, n_steps=40000, seed=0):
    """
    Stage 2: Freeze the 49 face-cell sets (cuts <= target 100% INVARIANT!) and optimize
    positive integer strip widths (r, c) (sum r = 35, sum c = 35) to drive EMD -> 0!
    """
    rng = random.Random(seed)
    # Build incidence matrix M[49, H, W] -> precompute per-face (rows, cols) lists
    face_rows = [[cl // W for cl in cells] for cells in chosen_cells]
    face_cols = [[cl % W for cl in cells] for cells in chosen_cells]
    # Also vectorized matrix: cell_to_face[H*W] -> 0..48
    c2f = np.zeros(H * W, dtype=np.int32)
    for f, cells in enumerate(chosen_cells):
        for cl in cells:
            c2f[cl] = f

    # Fast matrix multiply: for each face f, build sparse/dense HxW mask?
    # Even faster: area_vec = np.bincount(c2f, weights=np.outer(r, c).ravel(), minlength=49)
    r = np.array(r_init, dtype=np.int32)
    c = np.array(c_init, dtype=np.int32)

    def fast_emd(rv, cv):
        grid_a = np.outer(rv, cv).ravel()
        ar = np.bincount(c2f, weights=grid_a, minlength=49).astype(np.int32)
        ar.sort()
        return int(np.abs(ar - TARGET_VEC).sum())

    cur_emd = fast_emd(r, c)
    best_emd = cur_emd
    best_r, best_c = r.copy(), c.copy()
    if best_emd == 0:
        return 0, best_r.tolist(), best_c.tolist()

    # Simulated annealing + greedy descent over (r, c) transfer moves (+1/-1 and swaps)
    T0, T1 = 3.0, 0.05
    for step in range(n_steps):
        if best_emd == 0:
            break
        temp = T0 * ((T1 / T0) ** (step / n_steps))
        is_r = (rng.random() < 0.5)
        vec = r if is_r else c
        n = H if is_r else W
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        if rng.random() < 0.75:
            # Transfer 1 unit from i to j (keep >= 1)
            if vec[i] <= 1:
                continue
            vec[i] -= 1; vec[j] += 1
            ne = fast_emd(r, c)
            de = ne - cur_emd
            if de <= 0 or (temp > 1e-6 and rng.random() < np.exp(-de / temp)):
                cur_emd = ne
                if ne < best_emd:
                    best_emd = ne; best_r = r.copy(); best_c = c.copy()
            else:
                vec[i] += 1; vec[j] -= 1
        else:
            # Swap vec[i] and vec[j]
            if vec[i] == vec[j]:
                continue
            vec[i], vec[j] = vec[j], vec[i]
            ne = fast_emd(r, c)
            de = ne - cur_emd
            if de <= 0 or (temp > 1e-6 and rng.random() < np.exp(-de / temp)):
                cur_emd = ne
                if ne < best_emd:
                    best_emd = ne; best_r = r.copy(); best_c = c.copy()
            else:
                vec[i], vec[j] = vec[j], vec[i]

    return best_emd, best_r.tolist(), best_c.tolist()


def emd_repair_worker(args):
    tag, H, W, r0, c0, target_cuts, mode, zs_h, n_rounds, tlim_stage1, seed = args
    rng = random.Random(seed)
    r, c = list(r0), list(c0)
    ws_cells = None
    best_emd_seen = 9999
    for rnd in range(n_rounds):
        s1 = solve_hardcut_emd(
            H, W, r, c, target_cuts=target_cuts, mode=mode,
            zs_h_lines=zs_h, warm_start_cells=ws_cells,
            time_limit=tlim_stage1, seed=rng.randint(1, 10**9),
        )
        if not s1["feasible"]:
            # Perturb grid slightly and retry
            r, c = list(r0), list(c0)
            i = rng.randrange(H); j = rng.randrange(H)
            if i != j and r[i] > 1: r[i] -= 1; r[j] += 1
            ws_cells = None
            continue
        emd1 = int(round(s1["emd"]))
        chosen = s1["chosen_cells"]
        if emd1 < best_emd_seen:
            best_emd_seen = emd1
        print(f"[EMD {tag} r{rnd}] target<={target_cuts} Stage1 EMD={emd1} ({s1['elapsed']:.1f}s)", flush=True)

        # Check if EMD == 0 immediately!
        if emd1 == 0:
            polys_out = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in chosen]
            grid = polys_to_grid35(H, W, r, c, polys_out)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= target_cuts:
                fpath, _ = save_verified_solution(grid, tag=f"emd_{tag}")
                print(f"!!! EMD BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) -> {fpath}", flush=True)
                return fpath

        # Stage 2: Topology-preserving width repair!
        emd2, r_new, c_new = repair_grid_widths(H, W, r, c, chosen, n_steps=35000, seed=rng.randint(1, 10**9))
        if emd2 < best_emd_seen:
            best_emd_seen = emd2
        print(f"[EMD {tag} r{rnd}] Stage2 Width-Repair: EMD {emd1} -> {emd2} r={r_new} c={c_new}", flush=True)
        if emd2 == 0:
            polys_out = [(cl, sum(r_new[x // W] * c_new[x % W] for x in cl)) for cl in chosen]
            grid = polys_to_grid35(H, W, r_new, c_new, polys_out)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= target_cuts:
                fpath, _ = save_verified_solution(grid, tag=f"emd_rep_{tag}")
                print(f"!!! EMD-REPAIR BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) -> {fpath}", flush=True)
                return fpath

        # Update grid and warm-start next Stage 1 round!
        if r_new == r and c_new == c:
            # Escape fixed-grid plateau by mutating 1-2 strip widths!
            r = list(r_new); c = list(c_new)
            for _ in range(rng.choice([1, 2])):
                vec = r if rng.random() < 0.5 else c
                i = rng.randrange(len(vec)); j = rng.randrange(len(vec))
                if i != j and vec[i] > 1 and vec[j] < 7:
                    vec[i] -= 1; vec[j] += 1
            ws_cells = None
        else:
            r, c = r_new, c_new
            ws_cells = chosen
    return None


if __name__ == "__main__":
    # Quick smoke test on Champion A 12x10 targeting <=22 cuts!
    p = os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_10564f8f58d8.json")
    with open(p) as f:
        d = json.load(f)
    emd_repair_worker(("smoke_12x10", d["H"], d["W"], d["r"], d["c"], 22, 0, set(), 2, 15.0, 42))
