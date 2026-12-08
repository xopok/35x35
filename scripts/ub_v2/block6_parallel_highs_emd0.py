"""Block 6 Engine: Portfolio Mode B — 4 x 8-Thread Parallel HiGHS 1.12 Deep Solve!
Gives each top EMD=2 (47/49 exact!) topology (from both Family-F and Block 5's fresh Tier-1 grids)
an uncontested 8-thread parallel HiGHS MIP search (10-15 min/topology, General_Pool mode=2,
warm-started at EMD=2 at node 0, stop_on_bound=0.5)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import json
import multiprocessing as mp
import random
import time
import numpy as np
from scipy.sparse import coo_matrix

from fast_enum_zs import enumerate_polys_zs
from highs_direct import DirectHighsModel, INF
from wave2_deep_emd_and_refine import LOW_EMD_DIR
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution


def solve_hardcut_emd_parallel(
    H, W, r, c, target_cuts=22, mode=2, max_area_val=56,
    warm_start_cells=None, time_limit=600.0, threads=8, seed=0,
):
    """Multi-threaded HiGHS 1.12 Hard-Cut Pure Euler EMD MILP (threads=8, parallel='on')."""
    polys = enumerate_polys_zs(H, W, r, c, free_areas=list(range(1, max_area_val + 1)),
                               mode=mode, max_l_span=20, max_c2_cells=5, max_area_val=max_area_val)
    n_p = len(polys)
    n_cells = H * W
    n_v = (H - 1) * (W - 1)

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

    add_vars(n_p, 0.0, 0.0, 1.0, 1)
    xv_start = add_vars(n_v, 0.0, 0.0, 1.0, 0)
    n_flow = max_area_val - 1
    fp_start = add_vars(n_flow, 1.0, 0.0, 49.0, 0)
    fn_start = add_vars(n_flow, 1.0, 0.0, 49.0, 0)

    cell_polys = [[] for _ in range(n_cells)]
    area_polys = [[] for _ in range(max_area_val + 1)]
    poly_sets = [set(cells) for cells, _, _ in polys]
    reflex_arr = [rx for _, _, rx in polys]
    for k, (cells, ar, _) in enumerate(polys):
        area_polys[ar].append(k)
        for cl in cells:
            cell_polys[cl].append(k)

    for cl in range(n_cells):
        add_row([(k, 1.0) for k in cell_polys[cl]], 1.0, 1.0)
    add_row([(k, 1.0) for k in range(n_p)], 49.0, 49.0)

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
        if area_polys[a]:
            add_row([(k, 1.0) for k in area_polys[a]], 0.0, 2.0)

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

    n_col, n_row = len(col_cost), len(row_lb)
    A_csc = coo_matrix((vals_v, (rows_i, cols_j)), shape=(n_row, n_col), dtype=np.float64).tocsc()

    model = DirectHighsModel(threads=threads, seed=seed, verbose=False)
    model.h.setOptionValue("parallel", "on")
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
        mip_heuristic_effort=0.45,
        stop_on_bound=0.5,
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
    }


def parallel_worker(args):
    wid, file_list, tlim_per_file, threads, seed = args
    for idx, fp in enumerate(file_list):
        with open(fp) as f:
            d = json.load(f)
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        tc = int(d["target_cuts"])
        e0 = int(d["emd"])
        ws = [tuple(cl) for cl in d["chosen_cells"]]
        bname = os.path.basename(fp)
        res = solve_hardcut_emd_parallel(
            H, W, r, c, target_cuts=tc, mode=2,
            warm_start_cells=ws, time_limit=tlim_per_file,
            threads=threads, seed=seed + idx * 17,
        )
        ne = int(round(res["emd"])) if res["feasible"] else 999
        print(f"[Par8 w{wid}] {bname} c<={tc}: EMD {e0} -> {ne} ({res['status']}, {res['elapsed']:.1f}s)", flush=True)
        if res["feasible"] and ne == 0:
            po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in res["chosen_cells"]]
            grid = polys_to_grid35(H, W, r, c, po)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= tc:
                fpath, _ = save_verified_solution(grid, tag=f"par8_c{ver['cuts']}_{H}x{W}_w{wid}")
                print(f"!!! PARALLEL-8 CHAMPION [w{wid} {bname}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)


if __name__ == "__main__":
    import sys
    tlim = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0   # 10 min per topology
    n_procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4     # 4 procs x 8 threads = 32 cores!
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    max_per_proc = int(sys.argv[4]) if len(sys.argv) > 4 else 6

    # Deduplicate by (tuple(r), tuple(c), tc), prioritizing emd2 and fresh ft1 grids!
    all_files = sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd2_*.json"))) + \
                sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd4_c21_*.json"))) + \
                sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd4_*ft1*.json")))
    seen_rc = set()
    uniq = []
    # Put fresh (ft1) grids first!
    all_files.sort(key=lambda p: (0 if "ft1" in p else 1, 0 if "emd2_" in p else 1, p))
    for fp in all_files:
        with open(fp) as f:
            d = json.load(f)
        key = (tuple(d["r"]), tuple(d["c"]), int(d["target_cuts"]))
        if key not in seen_rc:
            seen_rc.add(key)
            uniq.append(fp)

    selected = uniq[:n_procs * max_per_proc]
    print(f"Launching Block 6 Parallel HiGHS ({n_procs} x {threads} threads = {n_procs*threads} cores) on {len(selected)} unique grids ({tlim/60:.1f}m each)...", flush=True)
    buckets = [selected[i::n_procs] for i in range(n_procs)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_procs) as pool:
        pool.map(parallel_worker, [(i, buckets[i], tlim, threads, 16001 + i * 100) for i in range(n_procs)])
    print("Block 6 Parallel HiGHS done.", flush=True)
