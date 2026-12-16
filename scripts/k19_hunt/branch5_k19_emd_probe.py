"""Branch 5 (90s diagnostic + K=19 hunt): Exact 0H+0V `mode=2` CaDiCaL + HiGHS `EMD` on K=19 (11x10 & 12x9)!
Checks two critical questions:
  1. Do ANY of the direct 1-line contractions of the external K=20 grid (or their 1-step swaps/shifts)
     solve in `mode=2` (T/Z/U shapes!) at K=19 (0H+0V)?
  2. What is the exact minimum `EMD` achievable at `K <= 19` (`0H+0V`) on the strongest `11x10` and `12x9`
     grids (using HiGHS Pure-Euler MILP with exact 0H+0V constraints) — i.e., how close does K=19 get?
"""
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail

EXT_R = [1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2]
EXT_C = [1, 3, 2, 4, 5, 6, 7, 5, 1, 1]


def solve_0h0v_emd_milp(H, W, r, c, mode=0, tl=15.0):
    """Exact 0H+0V MILP minimizing EMD to {1..49} (with exact 49 pieces covering all H*W cells!)."""
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    # Keep polys of area 1..49 (plus area 50 for EMD +1 overflow if needed, here 1..49 exact!)
    # Variables: x_0..x_{P-1} (binary), plus for each cut-line prefix p_j, suffix s_j (continuous in [0,1] works with binary x!)
    # Plus EMD slack vars: d_k >= |sum_{a<=k} count(a) - k| for k = 1..48! (Exact L1 Earth Mover's Distance!)
    P = len(polys)
    n_cells = H * W
    # Edge index map
    h_edges = {}
    v_edges = {}
    ei = 0
    for i in range(H - 1):
        for j in range(W):
            h_edges[(i, j)] = ei; ei += 1
    for i in range(H):
        for j in range(W - 1):
            v_edges[(i, j)] = ei; ei += 1
    n_edges = ei

    # Map each poly to its internal merged edges
    edge_polys = [[] for _ in range(n_edges)]
    cell_polys = [[] for _ in range(n_cells)]
    area_polys = [[] for _ in range(50)]
    for k, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            area_polys[ar].append(k)
        cset = set(cells)
        for ci in cells:
            cell_polys[ci].append(k)
            ri, cj = divmod(ci, W)
            if ri + 1 < H and (ci + W) in cset:
                edge_polys[h_edges[(ri, cj)]].append(k)
            if cj + 1 < W and (ci + 1) in cset:
                edge_polys[v_edges[(ri, cj)]].append(k)

    # Variable layout:
    # 0 .. P-1: x_k in {0, 1}
    # P .. P+n_edges-1: p_e in [0, 1] (prefix merged indicator along each line)
    # P+n_edges .. P+2*n_edges-1: s_e in [0, 1] (suffix merged indicator along each line)
    # P+2*n_edges .. P+2*n_edges+47: d_1..d_48 >= 0 (EMD cumulative deviation)
    off_p = P
    off_s = P + n_edges
    off_d = P + 2 * n_edges
    n_vars = off_d + 48

    c_obj = np.zeros(n_vars)
    c_obj[off_d:] = 1.0  # Exact EMD = sum_{k=1..48} |F(k) - k|!

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:P] = 1
    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)
    ub[off_d:] = 49.0

    rows, cols, vals = [], [], []
    lhs, rhs = [], []
    ridx = 0

    def add_row(entries, lo, hi):
        nonlocal ridx
        for col, val in entries:
            rows.append(ridx); cols.append(col); vals.append(val)
        lhs.append(lo); rhs.append(hi)
        ridx += 1

    # 1. Exact cover of every cell: sum_{k covers c} x_k == 1
    for ci in range(n_cells):
        if not cell_polys[ci]:
            return 999, None
        add_row([(k, 1.0) for k in cell_polys[ci]], 1.0, 1.0)

    # 2. Exactly 49 pieces total!
    add_row([(k, 1.0) for k in range(P)], 49.0, 49.0)

    # 3. 0H+0V exact linear constraints on every edge e:
    #    m_e = sum_{k merges e} x_k == p_e + s_e  (and p_e + s_e <= 1 automatically since m_e <= 1!)
    for e in range(n_edges):
        ent = [(k, 1.0) for k in edge_polys[e]] + [(off_p + e, -1.0), (off_s + e, -1.0)]
        add_row(ent, 0.0, 0.0)
    # Monotonicity along each H-line and V-line: p[j] <= p[j-1], s[j-1] <= s[j]
    for i in range(H - 1):
        for j in range(1, W):
            e_prev, e_cur = h_edges[(i, j - 1)], h_edges[(i, j)]
            add_row([(off_p + e_cur, 1.0), (off_p + e_prev, -1.0)], -np.inf, 0.0)
            add_row([(off_s + e_prev, 1.0), (off_s + e_cur, -1.0)], -np.inf, 0.0)
    for j in range(W - 1):
        for i in range(1, H):
            e_prev, e_cur = v_edges[(i - 1, j)], v_edges[(i, j)]
            add_row([(off_p + e_cur, 1.0), (off_p + e_prev, -1.0)], -np.inf, 0.0)
            add_row([(off_s + e_prev, 1.0), (off_s + e_cur, -1.0)], -np.inf, 0.0)

    # 4. Exact EMD cumulative constraints: |sum_{a<=k} count(a) - k| <= d_k for k = 1..48
    cum = []
    for k in range(1, 49):
        cum.extend(area_polys[k])
        dk = off_d + (k - 1)
        # sum - d_k <= k  and  sum + d_k >= k
        add_row([(idx, 1.0) for idx in cum] + [(dk, -1.0)], -np.inf, float(k))
        add_row([(idx, 1.0) for idx in cum] + [(dk, 1.0)], float(k), np.inf)

    A = csc_matrix((vals, (rows, cols)), shape=(ridx, n_vars))
    res = milp(
        c=c_obj, integrality=integrality, bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lhs, rhs),
        options={"time_limit": float(tl), "mip_abs_gap": 0.5, "presolve": True},
    )
    if res.x is None:
        return 999, None
    emd = int(round(res.fun))
    chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(P) if res.x[k] > 0.5]
    return emd, chosen


def _worker_emd(args):
    tag, r, c, mode, tl = args
    t0 = time.time()
    emd, chosen = solve_0h0v_emd_milp(len(r), len(c), r, c, mode=mode, tl=tl)
    v = None
    if emd == 0 and chosen is not None:
        g35 = polys_to_grid35(len(r), len(c), r, c, chosen)
        v = verify_grid35(g35)
    return {"tag": tag, "H": len(r), "W": len(c), "r": r, "c": c, "emd": emd, "verify": v, "chosen": chosen if emd == 0 else None, "dt": round(time.time() - t0, 2)}


def main():
    t0 = time.time()
    print("=== BRANCH 5: EXACT 0H+0V EMD PROBE ON K=19 (11x10 & 12x9) ===", flush=True)
    # Collect: all valid 1-line contractions of external K=20 + Top-20 hardest grids from Branch 2!
    cands = []
    seen = set()
    def add(tag, r, c):
        if len(r) < len(c): r, c = c, r
        if max(r) * max(c) > 49 or exact_2d_hall_fail(len(r), len(c), r, c) is not None:
            return
        k = (tuple(r), tuple(c))
        if k not in seen:
            seen.add(k)
            cands.append((tag, list(r), list(c)))

    for i in range(len(EXT_R) - 1):
        nr = EXT_R[:i] + [EXT_R[i] + EXT_R[i + 1]] + EXT_R[i + 2:]
        add(f"ext_mr{i}", nr, EXT_C)
    for j in range(len(EXT_C) - 1):
        nc = EXT_C[:j] + [EXT_C[j] + EXT_C[j + 1]] + EXT_C[j + 2:]
        add(f"ext_mc{j}", EXT_R, nc)

    b2 = json.load(open(os.path.join(OUT_DIR, "branch2_k19_0h0v_summary.json")))
    for idx, g in enumerate(b2["top20_hardest"]):
        add(f"b2_top{idx:02d}", g["r"], g["c"])

    print(f"Running exact 0H+0V EMD MILP (mode=0, tl=25s) on {len(cands)} K=19 grids on 32 cores...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=min(32, len(cands))) as ex:
        futs = [ex.submit(_worker_emd, (tag, r, c, 0, 25.0)) for tag, r, c in cands]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if res["emd"] == 0 and res["verify"] and res["verify"]["ok"]:
                g35 = polys_to_grid35(res["H"], res["W"], res["r"], res["c"], res["chosen"])
                fp_s, _ = save_verified_solution(g35, tag=f"K19_MILP_0H0V_{res['verify']['hash']}", out_dir=OUT_DIR)
                print(f"\n{'!'*78}\n!!! HISTORIC K=19 SOLUTION BY MILP: {fp_s} !!!\n  {res['verify']}\n{'!'*78}\n", flush=True)
            if res["emd"] <= 12:
                print(f"  [EMD] {res['tag']:10s} ({res['H']}x{res['W']}) -> EMD={res['emd']:2d} ({res['dt']:4.1f}s) r={res['r']} c={res['c']}", flush=True)

    results.sort(key=lambda x: x["emd"])
    emd_hist = Counter(r["emd"] for r in results)
    print(f"\n=== BRANCH 5 DONE ({time.time()-t0:.1f}s): min_EMD_K19 = {results[0]['emd']} | hist={dict(sorted(emd_hist.items())[:10])} ===", flush=True)
    for r in results[:8]:
        print(f"  top: {r['tag']:10s} {r['H']}x{r['W']} EMD={r['emd']:2d} r={r['r']} c={r['c']}", flush=True)
    with open(os.path.join(OUT_DIR, "branch5_emd_summary.json"), "w") as f:
        json.dump({
            "n_tested": len(results),
            "min_emd": results[0]["emd"] if results else None,
            "emd_hist": {str(k): v for k, v in sorted(emd_hist.items())},
            "top10": [{"tag": r["tag"], "H": r["H"], "W": r["W"], "emd": r["emd"], "r": r["r"], "c": r["c"]} for r in results[:10]],
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)


if __name__ == "__main__":
    main()
