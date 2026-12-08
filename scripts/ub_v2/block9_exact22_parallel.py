"""Block 9 Engine: Direct Exact-{1..49} Pure-Euler C<=22 Feasibility (ZERO EMD Flow Vars!)
with Expanded 6-Cell General_Pool (max_c2_cells=6) + 4 x 8-Thread Parallel HiGHS!
Takes the top unique EMD=2 (and EMD=4 c<=21) grids from LOW_EMD_DIR & EVO_ARCHIVE_DIR,
removes all 110 EMD flow variables so every area 1..49 is locked to == 1 (maximum presolve
and domain propagation!), expands candidate shapes to max_c2_cells=6, and runs 8-thread
parallel HiGHS Pure-Euler feasibility (C <= 22 or C <= 21) for 8 min per grid!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import json
import multiprocessing as mp
import time

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from wave2_deep_emd_and_refine import LOW_EMD_DIR
from block8_evo_emd_factory import EVO_ARCHIVE_DIR
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution


def exact22_par_worker(args):
    wid, grid_list, tlim, threads, seed = args
    for idx, (emd, tc, H, W, r, c, src) in enumerate(grid_list):
        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_l_span=20, max_c2_cells=6)
        res = solve_grid_milp(
            H, W, polys,
            target_areas=list(range(1, 50)),
            formulation="euler",
            cut_cap=tc,
            feasibility_mode=True,
            stop_on_bound=tc,
            time_limit=tlim,
            threads=threads,
            seed=seed + idx * 31,
            mip_heuristic_effort=0.45,
        )
        print(f"[Exact22 w{wid}] {src} {H}x{W} c<={tc} (np={len(polys)}): {res['status']} ({res['elapsed']:.1f}s)", flush=True)
        if res["feasible"] and len(res["chosen"]) == 49:
            chosen_polys = [(polys[k][0], polys[k][1]) for k in res["chosen"]]
            grid = polys_to_grid35(H, W, r, c, chosen_polys)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= tc:
                fpath, _ = save_verified_solution(grid, tag=f"exact6c_c{ver['cuts']}_{H}x{W}_w{wid}")
                print(f"!!! EXACT-6C CHAMPION [w{wid} {src}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)


if __name__ == "__main__":
    import sys
    tlim = float(sys.argv[1]) if len(sys.argv) > 1 else 480.0   # 8 min per grid
    n_procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4     # 4 x 8 = 32 cores
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    max_per_proc = int(sys.argv[4]) if len(sys.argv) > 4 else 8

    cands = []
    seen = set()
    for dpath in (LOW_EMD_DIR, EVO_ARCHIVE_DIR):
        for fp in glob.glob(os.path.join(dpath, "*.json")):
            try:
                with open(fp) as f:
                    d = json.load(f)
                emd = int(d.get("emd", 99))
                if emd > 4:
                    continue
                H, W, r, c = int(d["H"]), int(d["W"]), list(d["r"]), list(d["c"])
                tc = int(d.get("target_cuts", 22))
                key = (tuple(r), tuple(c), tc)
                if key not in seen:
                    seen.add(key)
                    cands.append((emd, tc, H, W, r, c, os.path.basename(fp)))
            except Exception:
                continue

    # Prioritize EMD=2 first, then novel Evo grids, then c<=21!
    cands.sort(key=lambda x: (x[0], 0 if "evo" in x[6] else 1, x[1], x[2] * x[3]))
    selected = cands[:n_procs * max_per_proc]
    print(f"Launching Block 9 Direct Exact-{{1..49}} (max_c2_cells=6, {n_procs}x{threads}=32 cores) on {len(selected)} unique grids ({tlim/60:.1f}m each)...", flush=True)
    buckets = [selected[i::n_procs] for i in range(n_procs)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_procs) as pool:
        pool.map(exact22_par_worker, [(i, buckets[i], tlim, threads, 19001 + i * 100) for i in range(n_procs)])
    print("Block 9 Direct Exact-22 done.", flush=True)
