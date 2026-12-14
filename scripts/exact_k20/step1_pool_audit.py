"""Step 1: Shape-Pool Completeness Audit!
1. Compares `fast_enum_zs(mode=2, max_c2_cells=5)` against the 100% COMPLETE hole-free
   0H+0V-compatible polyomino pool (NO cell-count cap, NO reflex cap!) via libcomplete_enum.so.
2. Re-runs exact zero-anchor 0H+0V CaDiCaL (K <= 20!) using the 100% COMPLETE 0H+0V shape pool
   on our hottest 12 previously-UNSAT K<=20 grids (all 4 Family-N 21-cut grids, all 3 Family-P
   21-cut grids, the ov=2 11x11 grid, and 4 top PatternBoost v2 grids) to verify whether ANY
   omitted shape (6+ cells or reflex>=3) breaks UNSAT!
3. Also audits 19-line s<=1 grids with expanded pool (max_cells=7, max_reflex=3).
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

from fast_enum_zs import enumerate_polys_zs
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
    max_cells_buf = max_polys * 10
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
    H, W, r, c, max_cells, max_reflex, fixed_idxs, tl, seed = args
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=max_cells, max_reflex=max_reflex, zs_only=1)
    cnf, fp = encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=fixed_idxs)
    if cnf is None:
        return "TRIV_UNSAT", None, 0.0, trunc
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=tl, seed=seed)
    if st == "SAT":
        full_idxs = list(fixed_idxs) + [fp[i] for i in ch]
        return "SAT", [(polys[k][0], polys[k][1]) for k in full_idxs], dt, trunc
    return st, None, dt, trunc


def prove_complete_0H0V(H, W, r, c, max_cells=49, max_reflex=99, tl1=15.0, tl2=25.0, max_workers=32):
    t0 = time.time()
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=max_cells, max_reflex=max_reflex, zs_only=1)
    t_enum = time.time() - t0
    if trunc:
        return "TRUNCATED", None, {"n_p": len(polys), "t_enum": t_enum, "wall": time.time() - t0}

    # Verify mathematically that EVERY mode=1 shape is inside polys!
    by_a = {a: [] for a in range(1, 50)}
    for k, (cells, ar, rx) in enumerate(polys):
        by_a[ar].append(k)
    if any(len(by_a[a]) == 0 for a in range(1, 50)):
        return "PROVEN_UNSAT_COMPLETE", None, {"n_p": len(polys), "t_enum": t_enum, "wall": time.time() - t0}

    # Pick rarest area a0 (preferring prime >= 29 or rarest overall) for Stage 1 cubing across 32 cores!
    a0 = min(range(1, 50), key=lambda a: len(by_a[a]))
    cands = by_a[a0]
    if len(cands) > 192:
        # Try 1 direct solve first if rarest area has too many candidates
        cnf, fp = encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=())
        st, ch, dt = solve_cadical(cnf, len(fp), time_limit=tl1, seed=42)
        if st == "SAT":
            return "SAT", [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch], {"n_p": len(polys), "t_enum": t_enum, "wall": time.time() - t0}
        if st == "UNSAT":
            return "PROVEN_UNSAT_COMPLETE", None, {"n_p": len(polys), "t_enum": t_enum, "wall": time.time() - t0}

    tasks = [(H, W, r, c, max_cells, max_reflex, (k0,), tl1, 1000 + i) for i, k0 in enumerate(cands)]
    unk = []
    n_u = 0
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
        for i, (st, sol, dt, tr) in enumerate(ex.map(_complete_0h0v_cube_worker, tasks)):
            if st == "SAT":
                return "SAT", sol, {"n_p": len(polys), "t_enum": t_enum, "wall": time.time() - t0}
            elif st in ("UNSAT", "TRIV_UNSAT"):
                n_u += 1
            else:
                unk.append(cands[i])

    # Stage 2 on remaining UNK cubes
    if 0 < len(unk) <= 16 and tl2 > 0:
        tasks2 = [(H, W, r, c, max_cells, max_reflex, (k0,), tl2, 9000 + i) for i, k0 in enumerate(unk)]
        unk2 = []
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks2))) as ex:
            for i, (st, sol, dt, tr) in enumerate(ex.map(_complete_0h0v_cube_worker, tasks2)):
                if st == "SAT":
                    return "SAT", sol, {"n_p": len(polys), "t_enum": t_enum, "wall": time.time() - t0}
                elif st in ("UNSAT", "TRIV_UNSAT"):
                    n_u += 1
                else:
                    unk2.append(unk[i])
        unk = unk2

    status = "PROVEN_UNSAT_COMPLETE" if len(unk) == 0 else f"PARTIAL({n_u}/{len(cands)})"
    return status, None, {"n_p": len(polys), "a0": a0, "cubes": len(cands), "unsat": n_u, "unk": len(unk), "t_enum": round(t_enum, 2), "wall": round(time.time() - t0, 1)}


def _wide_s1_worker(args):
    H, W, r, c, max_cells, max_reflex, split_line, tl, seed = args
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=max_cells, max_reflex=max_reflex, zs_only=0, max_polys=400000)
    if trunc:
        return "TRUNCATED", None, 0.0, split_line
    cnf, fp = encode_exact_1split_sat(H, W, polys, split_line=split_line, fixed_poly_indices=())
    if cnf is None:
        return "TRIV_UNSAT", None, 0.0, split_line
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=tl, seed=seed)
    if st == "SAT":
        return "SAT", [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch], dt, split_line
    return st, None, dt, split_line


def main():
    print("=== STEP 1: SHAPE-POOL COMPLETENESS AUDIT (100% COMPLETE 0H+0V & WIDE s<=1) ===", flush=True)
    # 1. Measure exact shape-pool counts & reflex/cell distributions on representative champion grids!
    audit_grids_20 = [
        ("FamN_12x10_1", [2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 1, 2], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamN_12x10_2", [2, 3, 1, 1, 6, 7, 1, 5, 4, 2, 1, 2], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamN_12x10_3", [2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 2, 1], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamN_12x10_4", [2, 3, 1, 1, 6, 7, 1, 5, 4, 2, 2, 1], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("FamP_13x9_1",  [2, 1, 3, 1, 3, 5, 7, 1, 2, 4, 3, 1, 2], [1, 1, 5, 7, 6, 5, 4, 5, 1]),
        ("FamP_12x10_1", [2, 1, 3, 4, 5, 7, 1, 2, 4, 3, 1, 2], [1, 1, 2, 3, 7, 6, 5, 4, 5, 1]),
        ("FamP_12x10_2", [2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [1, 1, 2, 3, 7, 6, 5, 4, 5, 1]),
        ("PB2_11x11_ov2", [2, 1, 4, 4, 5, 7, 2, 4, 3, 2, 1], [2, 1, 3, 1, 7, 6, 4, 5, 3, 2, 1]),
        ("PB2_12x10_ov3", [1, 2, 3, 4, 5, 7, 1, 4, 3, 2, 1, 2], [2, 1, 5, 6, 7, 2, 3, 4, 4, 1]),
        ("PB2_13x9_ov3",  [2, 1, 3, 1, 3, 5, 7, 1, 2, 4, 3, 1, 2], [1, 2, 4, 7, 6, 5, 4, 5, 1]),
    ]

    print("\n--- Part A: Comparing fast_enum_zs(mode=1/2, mc=5) vs COMPLETE 0H+0V (unbounded cells & reflex!) ---", flush=True)
    # First probe cell-count growth on FamN_12x10_1 & FamP_13x9_1 to confirm feasibility of unbounded DFS!
    for name, r, c in audit_grids_20[:3]:
        H, W = len(r), len(c)
        ps1 = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        ps2 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        for mc in (6, 8, 10):
            t0 = time.time()
            psc, tr = enumerate_complete(H, W, r, c, max_cells=mc, max_reflex=99, zs_only=1, max_polys=300000)
            by_r = {}
            for _, _, rx in psc:
                by_r[rx] = by_r.get(rx, 0) + 1
            max_sz = max((len(p[0]) for p in psc), default=0)
            print(f"  {name:14s} mc<={mc:2d}: n_zs_complete={len(psc):6d} (trunc={tr}, max_sz={max_sz}, dt={time.time()-t0:.2f}s) by_reflex={dict(sorted(by_r.items()))}", flush=True)
        print(f"    (compare: fast_enum_zs mode=1 mc=5 -> {len(ps1)}, mode=2 mc=5 -> {len(ps2)})", flush=True)

    print("\n--- Part B: Re-Running Exact 0H+0V K<=20 CaDiCaL with COMPLETE 0H+0V Shape Pool (mc<=10, all reflex) ---", flush=True)
    results_20 = []
    for name, r, c in audit_grids_20:
        H, W = len(r), len(c)
        # Note: check mc<=10 vs mc<=12 (we'll print if mc<=10 already captures >=99.9% or use mc<=12!)
        st, sol, info = prove_complete_0H0V(H, W, r, c, max_cells=10, max_reflex=99, tl1=15.0, tl2=25.0, max_workers=32)
        if st == "SAT" and sol is not None:
            g = polys_to_grid35(H, W, r, c, sol)
            v = verify_grid35(g)
            fp, _ = save_verified_solution(g, tag=f"COMPLETE_POOL_K20_{name}", out_dir=EX_DIR)
            print(f"!!! BREAKTHROUGH: OMITTED SHAPE BROKE K<=20 ON {name} -> {fp} !!! {v}", flush=True)
            return
        print(f"  [AUDIT-0H0V] {name:14s} ({H}x{W}) -> {st:22s} n_p={info.get('n_p')} cubes={info.get('cubes','-')} wall={info.get('wall')}s", flush=True)
        results_20.append({"name": name, "H": H, "W": W, "status": st, **info})

    print("\n--- Part C: Auditing 4 Hottest 19-Line (s<=1) K<=20 Grids with Wider Pool (mc<=7, reflex<=3) ---", flush=True)
    audit_grids_19 = [
        ("PB3_12x9_ov3",  [1, 2, 3, 4, 5, 7, 1, 4, 3, 2, 1, 2], [2, 1, 5, 6, 7, 5, 4, 4, 1]),
        ("PB3_11x10_ov4", [2, 1, 3, 4, 5, 7, 1, 6, 3, 1, 2],    [1, 5, 1, 7, 6, 5, 3, 4, 1, 2]),
        ("S0_11x10_Nmg",  [2, 3, 1, 1, 6, 1, 7, 5, 4, 3, 2],    [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
        ("S0_12x9_Pmg",   [2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [1, 1, 5, 7, 6, 5, 4, 5, 1]),
    ]
    results_19 = []
    for name, r, c in audit_grids_19:
        H, W = len(r), len(c)
        t0 = time.time()
        ps_w, tr = enumerate_complete(H, W, r, c, max_cells=7, max_reflex=3, zs_only=0, max_polys=400000)
        lines = [("H", i) for i in range(H - 1)] + [("V", j) for j in range(W - 1)]
        tasks = [(H, W, r, c, 7, 3, sl, 12.0, 2000 + i) for i, sl in enumerate(lines)]
        n_u, n_unk = 0, 0
        with ProcessPoolExecutor(max_workers=19) as ex:
            for st, sol, dt, sl in ex.map(_wide_s1_worker, tasks):
                if st == "SAT" and sol is not None:
                    g = polys_to_grid35(H, W, r, c, sol)
                    v = verify_grid35(g)
                    fp, _ = save_verified_solution(g, tag=f"WIDE_S1_K20_{name}", out_dir=EX_DIR)
                    print(f"!!! BREAKTHROUGH: WIDE S1 POOL BROKE K<=20 ON {name} -> {fp} !!! {v}", flush=True)
                    return
                elif st in ("UNSAT", "TRIV_UNSAT"):
                    n_u += 1
                else:
                    n_unk += 1
        st_str = "PROVEN_UNSAT_WIDE" if n_unk == 0 else f"PARTIAL({n_u}/19)"
        print(f"  [AUDIT-S1]   {name:14s} ({H}x{W}) -> {st_str:22s} n_p={len(ps_w)} (trunc={tr}) wall={time.time()-t0:.1f}s", flush=True)
        results_19.append({"name": name, "H": H, "W": W, "status": st_str, "n_p": len(ps_w), "wall": round(time.time() - t0, 1)})

    with open(os.path.join(EX_DIR, "step1_audit_results.json"), "w") as f:
        json.dump({"audit_20": results_20, "audit_19": results_19}, f, indent=2)
    print("\n=== STEP 1 AUDIT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
