"""Block 2 Kill-Shot Engine: Drive our 22+ EMD=2 (47/49 exact!) C<=22 topologies to EMD=0!
Runs 3 surgical attacks on every emd2_*.json (and emd4_c21_*.json) topology:
  Attack A: Fixed-Grid Semi-Local Exact-Area LNS (22..34 free faces around the 2 dup faces,
            General_Pool mode=2, C <= target_cuts HARD, 45s).
  Attack B: 1-Unit Surgical Grid Refinement through a dup face (w -> [1, w-1] or [w-1, 1]) +
            Semi-Local Exact-Area LNS (24..34 free faces, General_Pool mode=2, 45s).
  Attack C: Full-Board Warm-Started Deep Hard-Cut EMD (starts HiGHS at primal EMD=2 at node 0!,
            General_Pool mode=2, stop_on_bound=0.5, 180s).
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

from emd_repair import solve_hardcut_emd
from wave2_deep_emd_and_refine import (
    refine_grid_and_lift_topology,
    find_mismatched_rows_cols,
    semi_local_exact_on_refined,
    LOW_EMD_DIR,
)
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution


def killshot_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    rnd = 0

    while time.time() < t_end:
        rnd += 1
        files2 = sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd2_*.json")))
        files4_21 = sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd4_c21_*.json")))
        pool = files2 * 5 + files4_21
        if not pool:
            time.sleep(2.0)
            continue

        # Distribute files cleanly across workers first, then randomize
        fp = files2[(wid + rnd) % len(files2)] if (rnd <= len(files2) and files2) else rng.choice(pool)
        with open(fp) as f:
            d = json.load(f)
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        tc = int(d["target_cuts"])
        chosen = [tuple(cl) for cl in d["chosen_cells"]]
        e0 = int(d["emd"])
        bname = os.path.basename(fp)

        mode_pick = (wid + rnd) % 3
        if mode_pick == 0:
            # Attack A: Direct Semi-Local Exact-Area LNS around the 2 dup faces (General_Pool mode=2!)
            nf = rng.randint(24, 34)
            pol = semi_local_exact_on_refined(H, W, r, c, chosen, tc, rng, n_free_target=nf, tlim=45.0)
            if pol is not None:
                grid, ver = pol
                fpath, _ = save_verified_solution(grid, tag=f"ksA_c{ver['cuts']}_w{wid}")
                print(f"!!! 22-CUT CHAMPION BREAKTHROUGH [Attack A w{wid} {bname}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
        elif mode_pick == 1 and H * W <= 130:
            # Attack B: 1-Unit Surgical Grid Refinement through a dup face + Semi-Local Exact-Area LNS!
            bad_r, bad_c = find_mismatched_rows_cols(H, W, r, c, chosen)
            opts = [(True, i) for i in bad_r] + [(False, j) for j in bad_c]
            if not opts:
                continue
            is_row, idx = rng.choice(opts)
            w = r[idx] if is_row else c[idx]
            split_a = rng.choice([1, w - 1])
            Hn, Wn, rn, cn, lifted = refine_grid_and_lift_topology(H, W, r, c, chosen, is_row, idx, split_a)
            nf = rng.randint(24, 34)
            pol = semi_local_exact_on_refined(Hn, Wn, rn, cn, lifted, tc, rng, n_free_target=nf, tlim=45.0)
            if pol is not None:
                grid, ver = pol
                fpath, _ = save_verified_solution(grid, tag=f"ksB_c{ver['cuts']}_w{wid}")
                print(f"!!! 22-CUT CHAMPION BREAKTHROUGH [Attack B w{wid} {bname}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
            else:
                # Also try warm-started EMD=2->0 on this refined grid (90s, mode=1)!
                s1 = solve_hardcut_emd(Hn, Wn, rn, cn, target_cuts=tc, mode=1,
                                       warm_start_cells=lifted, time_limit=90.0,
                                       seed=rng.randint(1, 10**9), mip_heuristic_effort=0.45)
                if s1["feasible"] and int(round(s1["emd"])) == 0:
                    po = [(cl, sum(rn[x // Wn] * cn[x % Wn] for x in cl)) for cl in s1["chosen_cells"]]
                    grid = polys_to_grid35(Hn, Wn, rn, cn, po)
                    ver = verify_grid35(grid)
                    if ver["ok"] and ver["cuts"] <= tc:
                        fpath, _ = save_verified_solution(grid, tag=f"ksB_emd_c{ver['cuts']}_w{wid}")
                        print(f"!!! 22-CUT CHAMPION BREAKTHROUGH [Attack B-EMD w{wid} {bname}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
        else:
            # Attack C: Full-Board Warm-Started Deep Hard-Cut EMD (primal=2 at node 0!, General_Pool mode=2, 180s)
            s1 = solve_hardcut_emd(H, W, r, c, target_cuts=tc, mode=2,
                                   warm_start_cells=chosen, time_limit=180.0,
                                   seed=rng.randint(1, 10**9), mip_heuristic_effort=0.45)
            if s1["feasible"]:
                ne = int(round(s1["emd"]))
                if ne < e0:
                    print(f"[KillShot C w{wid}] {bname} c<={tc}: EMD {e0} -> {ne} ({s1['elapsed']:.1f}s)!", flush=True)
                if ne == 0:
                    po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in s1["chosen_cells"]]
                    grid = polys_to_grid35(H, W, r, c, po)
                    ver = verify_grid35(grid)
                    if ver["ok"] and ver["cuts"] <= tc:
                        fpath, _ = save_verified_solution(grid, tag=f"ksC_c{ver['cuts']}_w{wid}")
                        print(f"!!! 22-CUT CHAMPION BREAKTHROUGH [Attack C w{wid} {bname}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                elif ne == 2 and e0 > 2:
                    fn = os.path.join(LOW_EMD_DIR, f"emd2_c{tc}_{H}x{W}_ksc{wid}_r{rnd}.json")
                    with open(fn, "w") as f:
                        json.dump({"H": H, "W": W, "r": r, "c": c, "emd": 2,
                                   "target_cuts": tc, "chosen_cells": [list(cl) for cl in s1["chosen_cells"]]}, f)


if __name__ == "__main__":
    dur = float(os.sys.argv[1]) if len(os.sys.argv) > 1 else 2700.0
    n_w = int(os.sys.argv[2]) if len(os.sys.argv) > 2 else 28
    seed0 = int(os.sys.argv[3]) if len(os.sys.argv) > 3 else 12001
    print(f"Launching Block 2 EMD=2->0 Kill-Shot ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(killshot_worker, [(i, dur, seed0 + i) for i in range(n_w)])
