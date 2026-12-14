"""Step 1 (v2): TRUE 100% Complete Shape-Pool Audit (`max_cells=49`, `max_reflex=99`, ZERO CAPS)!
  - Part B (20-line 0H+0V): Enumerates 100% of ALL hole-free 0H+0V-compatible polyominoes of
    area 1..49 with NO cell-count cap (max_cells=49) and NO reflex cap (max_reflex=99), verifies
    trunc==False, and runs 2-level Cube-and-Conquer exact CaDiCaL (K <= 20) on ALL 10 hottest
    20-line grids (closing the 4 previously PARTIAL grids too!).
  - Part C (19-line s<=1): Enumerates 100% of ALL hole-free polyominoes (zs_only=0, max_cells=49,
    max_reflex=99, trunc==False!) and runs exact s<=1 CaDiCaL (K <= 20) on the 4 hottest 19-line grids!
"""
import ctypes
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from zs00_sat_solver import encode_exact_0H0V_sat
from s1_sinzfree_sat import encode_exact_1split_sat
from euler_sat_encoder import solve_cadical
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

_lib = ctypes.CDLL(os.path.join(EX_DIR, "libcomplete_enum.so"))
_lib.enumerate_complete_c.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
]
_lib.enumerate_complete_c.restype = ctypes.c_int


def enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=600000):
    r_arr = (ctypes.c_int * H)(*r)
    c_arr = (ctypes.c_int * W)(*c)
    max_cells_buf = max_polys * 16
    out_cells = (ctypes.c_int * max_cells_buf)()
    out_offsets = (ctypes.c_int * (max_polys + 1))()
    out_areas = (ctypes.c_int * max_polys)()
    out_reflex = (ctypes.c_int * max_polys)()
    trunc = ctypes.c_int(0)
    n = _lib.enumerate_complete_c(
        H, W, r_arr, c_arr, 49, max_cells, max_reflex, zs_only,
        out_cells, max_cells_buf, out_offsets, out_areas, out_reflex, max_polys,
        ctypes.byref(trunc),
    )
    polys = []
    for k in range(n):
        s, e = out_offsets[k], out_offsets[k + 1]
        polys.append((tuple(out_cells[s:e]), int(out_areas[k]), int(out_reflex[k])))
    return polys, bool(trunc.value)


def _complete_0h0v_cube_worker(args):
    H, W, r, c, fixed_idxs, tl, seed = args
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1)
    if trunc:
        return "TRUNCATED", None, 0.0, fixed_idxs
    cnf, fp = encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=fixed_idxs)
    if cnf is None:
        return "TRIV_UNSAT", None, 0.0, fixed_idxs
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=tl, seed=seed)
    if st == "SAT":
        full_idxs = list(fixed_idxs) + [fp[i] for i in ch]
        return "SAT", [(polys[k][0], polys[k][1]) for k in full_idxs], dt, fixed_idxs
    return st, None, dt, fixed_idxs


def prove_complete_0H0V_mc49(H, W, r, c, tl1=20.0, tl2=35.0, max_workers=32):
    t0 = time.time()
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1)
    t_enum = time.time() - t0
    if trunc:
        return "TRUNCATED", None, {"n_p": len(polys), "t_enum": round(t_enum, 2), "wall": round(time.time() - t0, 1)}

    by_a = {a: [] for a in range(1, 50)}
    for k, (cells, ar, rx) in enumerate(polys):
        by_a[ar].append(k)
    if any(len(by_a[a]) == 0 for a in range(1, 50)):
        return "PROVEN_UNSAT_COMPLETE_MC49", None, {"n_p": len(polys), "t_enum": round(t_enum, 2), "wall": round(time.time() - t0, 1)}

    # Sort areas by rarity: a0 (rarest) and a1 (2nd rarest) for 2-level Cube-and-Conquer!
    areas_by_rarity = sorted(range(1, 50), key=lambda a: len(by_a[a]))
    a0, a1 = areas_by_rarity[0], areas_by_rarity[1]
    cands0 = by_a[a0]

    tasks1 = [(H, W, r, c, (k0,), tl1, 1000 + i) for i, k0 in enumerate(cands0)]
    unk1 = []
    n_u1 = 0
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks1))) as ex:
        for st, sol, dt, fx in ex.map(_complete_0h0v_cube_worker, tasks1):
            if st == "SAT":
                return "SAT", sol, {"n_p": len(polys), "t_enum": round(t_enum, 2), "wall": round(time.time() - t0, 1)}
            elif st in ("UNSAT", "TRIV_UNSAT"):
                n_u1 += 1
            else:
                unk1.append(fx[0])

    # Stage 2: Split EVERY remaining UNKNOWN cube on 2nd rarest area a1 (and a2 if needed)!
    final_unk = len(unk1)
    n_c2 = 0
    if unk1 and tl2 > 0:
        tasks2 = []
        for k0 in unk1:
            c0_set = set(polys[k0][0])
            for k1 in by_a[a1]:
                if not c0_set.intersection(polys[k1][0]):
                    tasks2.append((H, W, r, c, (k0, k1), tl2, 9000 + len(tasks2)))
        n_c2 = len(tasks2)
        if tasks2:
            unk2 = []
            with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks2))) as ex:
                for st, sol, dt, fx in ex.map(_complete_0h0v_cube_worker, tasks2):
                    if st == "SAT":
                        return "SAT", sol, {"n_p": len(polys), "t_enum": round(t_enum, 2), "wall": round(time.time() - t0, 1)}
                    elif st not in ("UNSAT", "TRIV_UNSAT"):
                        unk2.append(fx)
            final_unk = len(unk2)
        else:
            final_unk = 0

    max_sz = max((len(p[0]) for p in polys), default=0)
    max_rx = max((p[2] for p in polys), default=0)
    status = "PROVEN_UNSAT_COMPLETE_MC49" if final_unk == 0 else f"PARTIAL_MC49(unk={final_unk},c2={n_c2})"
    return status, None, {
        "n_p": len(polys), "max_sz": max_sz, "max_rx": max_rx,
        "a0": a0, "cubes1": len(cands0), "u1": n_u1, "cubes2": n_c2, "final_unk": final_unk,
        "t_enum": round(t_enum, 2), "wall": round(time.time() - t0, 1),
    }


def _complete_s1_worker(args):
    H, W, r, c, split_line, fixed_idxs, tl, seed = args
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=0, max_polys=600000)
    if trunc:
        return "TRUNCATED", None, 0.0, split_line, len(polys)
    cnf, fp = encode_exact_1split_sat(H, W, polys, split_line=split_line, fixed_poly_indices=fixed_idxs)
    if cnf is None:
        return "TRIV_UNSAT", None, 0.0, split_line, len(polys)
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=tl, seed=seed)
    if st == "SAT":
        full_idxs = list(fixed_idxs) + [fp[i] for i in ch]
        return "SAT", [(polys[k][0], polys[k][1]) for k in full_idxs], dt, split_line, len(polys)
    return st, None, dt, split_line, len(polys)


def main():
    print("=== STEP 1 (v2): TRUE 100% COMPLETE SHAPE-POOL AUDIT (max_cells=49, max_reflex=99, ZERO CAPS!) ===", flush=True)
    audit_grids_20 = [
        ("FamN_12x10_1",  [2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 1, 2], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamN_12x10_2",  [2, 3, 1, 1, 6, 7, 1, 5, 4, 2, 1, 2], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamN_12x10_3",  [2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 2, 1], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamN_12x10_4",  [2, 3, 1, 1, 6, 7, 1, 5, 4, 2, 2, 1], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamP_13x9_1",   [2, 1, 3, 1, 3, 5, 7, 1, 2, 4, 3, 1, 2], [1, 1, 5, 7, 6, 5, 4, 5, 1]),
        ("FamP_12x10_1",  [2, 1, 3, 4, 5, 7, 1, 2, 4, 3, 1, 2], [1, 1, 2, 3, 7, 6, 5, 4, 5, 1]),
        ("FamP_12x10_2",  [2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [1, 1, 2, 3, 7, 6, 5, 4, 5, 1]),
        ("PB2_11x11_ov2", [2, 1, 4, 4, 5, 7, 2, 4, 3, 2, 1],    [2, 1, 3, 1, 7, 6, 4, 5, 3, 2, 1]),
        ("PB2_12x10_ov3", [1, 2, 3, 4, 5, 7, 1, 4, 3, 2, 1, 2], [2, 1, 5, 6, 7, 2, 3, 4, 4, 1]),
        ("PB2_13x9_ov3",  [2, 1, 3, 1, 3, 5, 7, 1, 2, 4, 3, 1, 2], [1, 2, 4, 7, 6, 5, 4, 5, 1]),
    ]

    print("\n--- Part B: 20-Line 0H+0V K<=20 with TRUE max_cells=49, max_reflex=99 (2-Level Cube-and-Conquer) ---", flush=True)
    res_20 = []
    for name, r, c in audit_grids_20:
        H, W = len(r), len(c)
        st, sol, info = prove_complete_0H0V_mc49(H, W, r, c, tl1=20.0, tl2=35.0, max_workers=32)
        if st == "SAT" and sol is not None:
            g = polys_to_grid35(H, W, r, c, sol)
            v = verify_grid35(g)
            fp, _ = save_verified_solution(g, tag=f"COMPLETE_MC49_K20_{name}", out_dir=EX_DIR)
            print(f"!!! BREAKTHROUGH AT max_cells=49 ON {name} -> {fp} !!! {v}", flush=True)
            return
        print(f"  [MC49-0H0V] {name:14s} ({H}x{W}) -> {st:28s} n_p={info.get('n_p'):6d} max_sz={info.get('max_sz'):2d} max_rx={info.get('max_rx')} c1={info.get('cubes1')} c2={info.get('cubes2')} wall={info.get('wall')}s", flush=True)
        res_20.append({"name": name, "H": H, "W": W, "status": st, **info})

    print("\n--- Part C: 19-Line s<=1 K<=20 with TRUE max_cells=49, max_reflex=99, zs_only=0 (ALL Hole-Free Shapes!) ---", flush=True)
    audit_grids_19 = [
        ("PB3_12x9_ov3",  [1, 2, 3, 4, 5, 7, 1, 4, 3, 2, 1, 2], [2, 1, 5, 6, 7, 5, 4, 4, 1]),
        ("PB3_11x10_ov4", [2, 1, 3, 4, 5, 7, 1, 6, 3, 1, 2],    [1, 5, 1, 7, 6, 5, 3, 4, 1, 2]),
        ("S0_11x10_Nmg",  [2, 3, 1, 1, 6, 1, 7, 5, 4, 3, 2],    [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("S0_12x9_Pmg",   [2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [1, 1, 5, 7, 6, 5, 4, 5, 1]),
    ]
    res_19 = []
    for name, r, c in audit_grids_19:
        H, W = len(r), len(c)
        t0 = time.time()
        lines = [("H", i) for i in range(H - 1)] + [("V", j) for j in range(W - 1)]
        tasks = [(H, W, r, c, sl, (), 25.0, 4000 + i) for i, sl in enumerate(lines)]
        n_u, n_unk, n_tr, n_p = 0, 0, 0, 0
        with ProcessPoolExecutor(max_workers=19) as ex:
            for st, sol, dt, sl, np_i in ex.map(_complete_s1_worker, tasks):
                n_p = np_i
                if st == "SAT" and sol is not None:
                    g = polys_to_grid35(H, W, r, c, sol)
                    v = verify_grid35(g)
                    fp, _ = save_verified_solution(g, tag=f"COMPLETE_S1_MC49_K20_{name}", out_dir=EX_DIR)
                    print(f"!!! BREAKTHROUGH AT S1 max_cells=49 ON {name} -> {fp} !!! {v}", flush=True)
                    return
                elif st in ("UNSAT", "TRIV_UNSAT"):
                    n_u += 1
                elif st == "TRUNCATED":
                    n_tr += 1
                else:
                    n_unk += 1
        st_str = "PROVEN_UNSAT_COMPLETE_MC49" if (n_unk == 0 and n_tr == 0) else f"PARTIAL_MC49({n_u}/19,tr={n_tr})"
        print(f"  [MC49-S1]   {name:14s} ({H}x{W}) -> {st_str:28s} n_p={n_p:6d} wall={time.time()-t0:.1f}s", flush=True)
        res_19.append({"name": name, "H": H, "W": W, "status": st_str, "n_p": n_p, "wall": round(time.time() - t0, 1)})

    with open(os.path.join(EX_DIR, "step1_audit_mc49_results.json"), "w") as f:
        json.dump({"audit_20_mc49": res_20, "audit_19_mc49": res_19}, f, indent=2)
    print("\n=== STEP 1 (mc=49) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
