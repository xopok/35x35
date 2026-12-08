"""Block 5 Engine: Brand-New Non-Family-F Tier-1 Grid Discovery + Hard-Cut (<=22 / <=21) EMD!
Escapes Family F completely by generating fresh high-scoring Tier-1 grids (12x9, 11x10, 12x10, 11x11, 11x9)
ranked by Geometry Analyst's verified laws:
  - Dual width-2+ outer lanes (c[0], c[-1] in {2, 3}), 0 border 1-cols
  - Contiguous band sums hitting {5, 8, 9, 11, 13, 17, 19, 23} (bonus 23 -> 46=2x23 pure rect!)
  - Exact anti-duplication (max(r)*max(c) <= 49, no duplicate forced singletons)
Runs Hard-Cut (C <= 22 / C <= 21) Pure Euler EMD (mode=1 ZS_Pool, 45s) on each fresh grid;
if EMD <= 4, immediately escalates with warm-started mode=2 General_Pool (120s) + semi-local LNS!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import random
import time

from algx_sweeper import sample_profile, score_tier1_profile
from emd_repair import solve_hardcut_emd, repair_grid_widths
from wave2_deep_emd_and_refine import semi_local_exact_on_refined, LOW_EMD_DIR
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution


def fresh_tier1_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    dims_pool = [
        (12, 9, 22), (11, 10, 22), (12, 10, 22), (11, 11, 22),
        (12, 9, 21), (11, 10, 21), (11, 9, 22),
    ]
    rnd = 0
    while time.time() < t_end:
        rnd += 1
        H, W, tc = dims_pool[(wid + rnd) % len(dims_pool)]
        # Sample 120 random profiles and take the top-scoring Tier-1 profile!
        best_sc, best_rc = -1, None
        for _ in range(120):
            r, c = sample_profile(H, W, rng, dual_w2=True)
            if r is None or c is None:
                continue
            sc = score_tier1_profile(r, c)
            if sc > best_sc:
                best_sc, best_rc = sc, (r, c)
        if best_rc is None or best_sc < 18:
            continue
        r, c = best_rc

        s1 = solve_hardcut_emd(H, W, r, c, target_cuts=tc, mode=1,
                               time_limit=45.0, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.40)
        if not s1["feasible"]:
            continue
        e1 = int(round(s1["emd"]))
        chosen = s1["chosen_cells"]

        if e1 == 0:
            po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in chosen]
            grid = polys_to_grid35(H, W, r, c, po)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= tc:
                fpath, _ = save_verified_solution(grid, tag=f"freshT1_c{ver['cuts']}_{H}x{W}_w{wid}")
                print(f"!!! FRESH-TIER1 CHAMPION [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                continue

        if e1 <= 6:
            print(f"[FreshT1 w{wid} r{rnd}] {H}x{W} sc={best_sc} c<={tc}: EMD={e1} r={r} c={c}", flush=True)
            # Save to low_emd if <= 4
            if e1 <= 4:
                fn = os.path.join(LOW_EMD_DIR, f"emd{e1}_c{tc}_{H}x{W}_ft1w{wid}_r{rnd}.json")
                with open(fn, "w") as f:
                    json.dump({"H": H, "W": W, "r": r, "c": c, "emd": e1,
                               "target_cuts": tc, "chosen_cells": [list(cl) for cl in chosen]}, f)
            # Immediate escalation with General_Pool mode=2 (120s) warm-started at EMD=e1!
            s2 = solve_hardcut_emd(H, W, r, c, target_cuts=tc, mode=2,
                                   warm_start_cells=chosen, time_limit=120.0,
                                   seed=rng.randint(1, 10**9), mip_heuristic_effort=0.45)
            if s2["feasible"]:
                e2 = int(round(s2["emd"]))
                if e2 < e1:
                    print(f"[FreshT1-Esc w{wid}] {H}x{W} c<={tc}: EMD {e1} -> {e2} ({s2['elapsed']:.1f}s)!", flush=True)
                if e2 == 0:
                    po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in s2["chosen_cells"]]
                    grid = polys_to_grid35(H, W, r, c, po)
                    ver = verify_grid35(grid)
                    if ver["ok"] and ver["cuts"] <= tc:
                        fpath, _ = save_verified_solution(grid, tag=f"freshT1_esc_c{ver['cuts']}_{H}x{W}_w{wid}")
                        print(f"!!! FRESH-TIER1 ESC CHAMPION [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                        continue
                elif e2 <= 4:
                    fn = os.path.join(LOW_EMD_DIR, f"emd{e2}_c{tc}_{H}x{W}_ft1ew{wid}_r{rnd}.json")
                    with open(fn, "w") as f:
                        json.dump({"H": H, "W": W, "r": r, "c": c, "emd": e2,
                                   "target_cuts": tc, "chosen_cells": [list(cl) for cl in s2["chosen_cells"]]}, f)
                    # Try quick semi-local exact LNS around the dup pair!
                    pol = semi_local_exact_on_refined(H, W, r, c, s2["chosen_cells"], tc, rng, n_free_target=28, tlim=35.0)
                    if pol is not None:
                        grid, ver = pol
                        fpath, _ = save_verified_solution(grid, tag=f"freshT1_lns_c{ver['cuts']}_{H}x{W}_w{wid}")
                        print(f"!!! FRESH-TIER1 LNS CHAMPION [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) -> {fpath}", flush=True)


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 15001
    print(f"Launching Block 5 Fresh Tier-1 Non-Family-F EMD ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(fresh_tier1_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    print("Block 5 Fresh Tier-1 done.", flush=True)
