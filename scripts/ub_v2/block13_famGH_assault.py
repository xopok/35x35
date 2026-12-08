"""Block 13 Final Push: Dedicated Assault on Brand-New Families G (11x11) & H (13x9, L=7)
(NO jumping back to Family F!), combining:
  - Direct Exact-{1..49} Pure-Euler C<=22 Feasibility (General_Pool mode=2, max_c2_cells=6)
    on Family G, Family H, and their 1-2 strip grid mutants + band merges!
  - Isolated ALNS + Grid-Morph strictly inside Family G & Family H's basins (saving any <=24, <=23, <=22)!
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

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from alns_basin_hop import grid_lns_step, grid_morph_step
from block8_evo_emd_factory import mutate_rc
from verify_grid import polys_to_grid35, grid35_to_induced, verify_grid35, save_verified_solution, V2_DIR, POOL_DIR

NEW_FAM_DIR = os.path.join(V2_DIR, "new_families")


def famGH_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    all49 = list(range(1, 50))

    fpaths = sorted(glob.glob(os.path.join(NEW_FAM_DIR, "sol_*.json")))
    seeds = []
    for fp in fpaths:
        with open(fp) as f:
            d = json.load(f)
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        v = verify_grid35(g)
        seeds.append((v["cuts"], g, v["hash"], os.path.basename(fp)))

    cur_cuts, cur_grid, cur_hash, cur_name = seeds[wid % len(seeds)]
    best_cuts = cur_cuts

    if wid < 16:
        # Workers 0..15: Isolated ALNS + Grid-Morph + Band-Merge strictly inside Family G & H (NEVER jump to Fam F!)
        while time.time() < t_end:
            op = rng.random()
            out = None
            if op < 0.50:
                y0 = rng.randrange(0, 20); y1 = min(35, y0 + rng.randint(14, 24))
                x0 = rng.randrange(0, 20); x1 = min(35, x0 + rng.randint(14, 24))
                fa = sorted(set(int(v) for v in np.unique(cur_grid[y0:y1, x0:x1])))
                if 10 <= len(fa) <= 32:
                    out = grid_lns_step(cur_grid, fa, rng, cut_cap=cur_cuts, mode=2,
                                        forbid_prev=(rng.random() < 0.4), tlim=25.0)
            elif op < 0.85:
                out = grid_morph_step(cur_grid, rng, mode=2, tlim=25.0)
            else:
                y0 = rng.randrange(0, 20); y1 = min(35, y0 + rng.randint(14, 24))
                x0 = rng.randrange(0, 20); x1 = min(35, x0 + rng.randint(14, 24))
                fa = sorted(set(int(v) for v in np.unique(cur_grid[y0:y1, x0:x1])))
                if 12 <= len(fa) <= 30:
                    out = grid_lns_step(cur_grid, fa, rng, cut_cap=cur_cuts + 1, mode=2,
                                        forbid_prev=True, tlim=20.0)
            if out is None:
                continue
            ng, nv = out
            nc = nv["cuts"]
            if nc < best_cuts:
                best_cuts = nc
                tag = f"famGH_c{nc}_w{wid}"
                out_d = POOL_DIR if nc <= 22 else NEW_FAM_DIR
                fpath, _ = save_verified_solution(ng, tag=tag, out_dir=out_d)
                print(f"[FamGH w{wid} {cur_name[:22]}] IMPROVED -> {nc} cuts ({nv['h_cuts']}H+{nv['v_cuts']}V, X={nv['X']}, L={nv['L']}) -> {os.path.basename(fpath)}", flush=True)
                cur_grid, cur_cuts, cur_hash = ng, nc, nv["hash"]
            elif nc < cur_cuts or (nc == cur_cuts and nv["hash"] != cur_hash):
                cur_grid, cur_cuts, cur_hash = ng, nc, nv["hash"]
            elif nc == cur_cuts + 1 and cur_cuts <= 25 and rng.random() < 0.25:
                cur_grid, cur_cuts, cur_hash = ng, nc, nv["hash"]
    else:
        # Workers 16..31: Direct Exact-{1..49} Pure-Euler C<=22 on Family G & H and their 1-2 strip mutants!
        H0, W0, r0, c0, _ = grid35_to_induced(cur_grid)
        seen_rc = set()
        rnd = 0
        while time.time() < t_end:
            rnd += 1
            if rnd == 1:
                r, c = list(r0), list(c0)
            else:
                r, c = list(r0), list(c0)
                for _ in range(rng.randint(1, 2)):
                    r, c = mutate_rc(r, c, rng)
            H, W = len(r), len(c)
            if not (9 <= H <= 13 and 9 <= W <= 12 and H * W <= 126):
                continue
            if max(r) * max(c) > 49:
                continue
            key = (tuple(r), tuple(c))
            if key in seen_rc:
                continue
            seen_rc.add(key)

            polys = enumerate_polys_zs(H, W, r, c, mode=2, max_l_span=20, max_c2_cells=5)
            if len(set(a for _, a, _ in polys)) < 49:
                continue
            r_lp = solve_grid_milp(H, W, polys, target_areas=all49, formulation="euler",
                                   cut_cap=22, lp_only=True, time_limit=2.0, threads=1)
            if not r_lp["feasible"] or r_lp["obj"] > 22.0 + 1e-4:
                continue
            res = solve_grid_milp(
                H, W, polys, target_areas=all49, formulation="euler",
                cut_cap=22, feasibility_mode=True, stop_on_bound=22,
                time_limit=45.0, threads=1, seed=rng.randint(1, 10**9),
                mip_heuristic_effort=0.45,
            )
            if res["feasible"] and len(res["chosen"]) == 49:
                grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in res["chosen"]])
                ver = verify_grid35(grid)
                if ver["ok"] and ver["cuts"] <= 22:
                    fpath, _ = save_verified_solution(grid, tag=f"famGH22_c{ver['cuts']}_{H}x{W}_w{wid}", out_dir=POOL_DIR)
                    print(f"!!! FAM-GH CHAMPION [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 3300.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 23001
    print(f"Launching Block 13 Final Push on Families G (11x11) & H (13x9, L=7) ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(famGH_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    print("Block 13 Final Push done.", flush=True)
