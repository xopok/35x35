"""Block 11 Engine: Brand-New Family Factory + Instant Warm-Started Euler/Morph Descent!
Instead of demanding C <= 22 from scratch (77% timeouts in Block 10), solves UNCONSTRAINED
Pure-Euler minimization (mode=1 ZS_Pool, 30s) on LP-screened (LP <= 21.5) diverse Tier-1
and Low-L Prime-Harvester grids (11x9, 12x9, 11x10, 12x10, 11x11, 13x9).
Every feasible <=25 solution discovered on a brand-new grid is saved to v2/new_families/
and IMMEDIATELY polished with warm-started General_Pool LNS + Grid-Morph + Band-Merge
to smash 25 -> 24 -> 23 -> 22!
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

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from algx_sweeper import sample_profile, score_tier1_profile
from block10_exact22_mass_sweep import sample_low_L_prime_grid
from alns_basin_hop import grid_lns_step, grid_morph_step
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution, V2_DIR, POOL_DIR

NEW_FAM_DIR = os.path.join(V2_DIR, "new_families")
os.makedirs(NEW_FAM_DIR, exist_ok=True)


def quick_polish_family(grid, ver, wid, rng, max_steps=10):
    """Immediately descend a newly discovered feasible family via warm-started LNS & Grid-Morph."""
    cur_g, cur_v = grid, ver
    for st in range(max_steps):
        if rng.random() < 0.5:
            y0 = rng.randrange(0, 20); y1 = min(35, y0 + rng.randint(14, 24))
            x0 = rng.randrange(0, 20); x1 = min(35, x0 + rng.randint(14, 24))
            fa = sorted(set(int(v) for v in np.unique(cur_g[y0:y1, x0:x1])))
            if not (10 <= len(fa) <= 32):
                continue
            out = grid_lns_step(cur_g, fa, rng, cut_cap=cur_v["cuts"], mode=2, forbid_prev=False, tlim=20.0)
        else:
            out = grid_morph_step(cur_g, rng, mode=2, tlim=20.0)
        if out is None:
            continue
        ng, nv = out
        if nv["cuts"] < cur_v["cuts"]:
            cur_g, cur_v = ng, nv
            if cur_v["cuts"] <= 22:
                fpath, _ = save_verified_solution(cur_g, tag=f"newfam_c{cur_v['cuts']}_w{wid}", out_dir=POOL_DIR)
                print(f"!!! NEW-FAMILY CHAMPION [w{wid}]: {cur_v['cuts']} cuts ({cur_v['h_cuts']}H+{cur_v['v_cuts']}V, X={cur_v['X']}, L={cur_v['L']}) -> {fpath}", flush=True)
            elif cur_v["cuts"] <= 24:
                fpath, _ = save_verified_solution(cur_g, tag=f"newfam_c{cur_v['cuts']}_w{wid}", out_dir=NEW_FAM_DIR)
                print(f"[NewFam w{wid}] DESCENDED -> {cur_v['cuts']} cuts ({cur_v['h_cuts']}H+{cur_v['v_cuts']}V, X={cur_v['X']}, L={cur_v['L']}) -> {os.path.basename(fpath)}", flush=True)
        elif nv["cuts"] == cur_v["cuts"] and nv["hash"] != cur_v["hash"]:
            cur_g, cur_v = ng, nv
    return cur_g, cur_v


def family_factory_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    all49 = list(range(1, 50))
    dims = [(12, 9), (11, 10), (12, 10), (11, 11), (13, 9), (11, 9), (12, 11)]
    tested, lp_ok, feas_cnt, best_seen = 0, 0, 0, 99
    seen_rc = set()

    while time.time() < t_end:
        H, W = rng.choice(dims)
        if rng.random() < 0.65:
            best_sc, best_rc = -1, None
            for _ in range(50):
                rt, ct = sample_profile(H, W, rng, dual_w2=True)
                if rt and ct:
                    sc = score_tier1_profile(rt, ct)
                    if sc > best_sc:
                        best_sc, best_rc = sc, (rt, ct)
            if not best_rc or best_sc < 18:
                continue
            r, c = best_rc
        else:
            r, c = sample_low_L_prime_grid(H, W, rng)
            if not (r and c) or score_tier1_profile(r, c) < 12:
                continue

        key = (tuple(r), tuple(c))
        if key in seen_rc:
            continue
        seen_rc.add(key)

        polys = enumerate_polys_zs(H, W, r, c, mode=1, max_l_span=20, max_c2_cells=5)
        if len(set(a for _, a, _ in polys)) < 49:
            continue
        cov = set()
        for cl_t, _, _ in polys:
            cov.update(cl_t)
        if len(cov) < H * W:
            continue

        tested += 1
        # Stage 1: Fast Pure-Euler LP screen (keep only LP <= 21.8!)
        r_lp = solve_grid_milp(H, W, polys, target_areas=all49, formulation="euler",
                               lp_only=True, time_limit=2.0, threads=1)
        if not r_lp["feasible"] or r_lp["obj"] > 21.8:
            continue
        lp_ok += 1

        # Stage 2: Unconstrained Pure-Euler Minimization (35s, stops early if <=22!)
        res = solve_grid_milp(
            H, W, polys, target_areas=all49, formulation="euler",
            feasibility_mode=False, stop_on_bound=22.0,
            time_limit=35.0, threads=1, seed=rng.randint(1, 10**9),
            mip_heuristic_effort=0.40,
        )
        if res["feasible"] and len(res["chosen"]) == 49:
            chosen_polys = [(polys[k][0], polys[k][1]) for k in res["chosen"]]
            grid = polys_to_grid35(H, W, r, c, chosen_polys)
            ver = verify_grid35(grid)
            if ver["ok"]:
                feas_cnt += 1
                nc = ver["cuts"]
                if nc < best_seen:
                    best_seen = nc
                if nc <= 22:
                    fpath, _ = save_verified_solution(grid, tag=f"ff_c{nc}_{H}x{W}_w{wid}", out_dir=POOL_DIR)
                    print(f"!!! DIRECT FACTORY CHAMPION [w{wid}]: {nc} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                elif nc <= 26:
                    fpath, _ = save_verified_solution(grid, tag=f"ff_c{nc}_{H}x{W}_w{wid}", out_dir=NEW_FAM_DIR)
                    print(f"[Factory w{wid}] NEW FAMILY {H}x{W}: {nc} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> polishing...", flush=True)
                    quick_polish_family(grid, ver, wid, rng, max_steps=10)
        if lp_ok % 20 == 0:
            print(f"[Factory w{wid}] tested={tested} lp_ok={lp_ok} feas={feas_cnt} best={best_seen}", flush=True)
    return wid, tested, lp_ok, feas_cnt, best_seen


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 5400.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 21001
    print(f"Launching Block 11 New-Family Factory + Instant Polish ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        res = pool.map(family_factory_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    print(f"Block 11 done: tested={sum(x[1] for x in res)}, lp_ok={sum(x[2] for x in res)}, feas={sum(x[3] for x in res)}, best={min(x[4] for x in res)}", flush=True)
