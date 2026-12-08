"""Block 8 Engine: Evolutionary (r, c) Grid Factory Driven Directly by Hard-Cut (<=22) EMD!
Unlike random sampling (Block 5) or polishing a single fixed grid (Block 2/6):
  - Evaluates each candidate grid (r, c) directly by its Hard-Cut (C <= 22) Pure Euler EMD
    in 15-20s (mode=1 ZS_Pool).
  - Maintains a live shared evolutionary elite population (v2/evo_emd_pop.json) of diverse
    (r, c) grids ranked by lowest Hard-Cut EMD (deduplicated by (r, c) + novelty).
  - Breeds new (r, c) grids via:
      * 1-strip and 2-strip +/-1 coordinate shifts
      * Adjacent strip swaps
      * Band merge / band split (moving freely between 11x9, 12x9, 11x10, 12x10, 13x9, 11x11, 13x10!)
      * Crossover: take r from Elite A and c from Elite B!
      * Fresh Tier-1 immigrants (20% rate) to prevent premature convergence!
  - Whenever ANY grid hits EMD <= 2 (or <= 4 on a brand-new lineage), immediately escalates
    with warm-started General_Pool (mode=2, 120s) to snap EMD -> 0!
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

from algx_sweeper import sample_profile, score_tier1_profile
from emd_repair import solve_hardcut_emd
from wave2_deep_emd_and_refine import LOW_EMD_DIR
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution, V2_DIR

EVO_ARCHIVE_DIR = os.path.join(V2_DIR, "evo_emd_archive")
os.makedirs(EVO_ARCHIVE_DIR, exist_ok=True)


def load_evo_parents():
    """Load diverse low-EMD (r, c) parents from LOW_EMD_DIR + EVO_ARCHIVE_DIR."""
    parents = []
    seen = set()
    for dpath in (EVO_ARCHIVE_DIR, LOW_EMD_DIR):
        for fp in glob.glob(os.path.join(dpath, "*.json")):
            try:
                with open(fp) as f:
                    d = json.load(f)
                r, c = list(d["r"]), list(d["c"])
                emd = int(d.get("emd", 8))
                key = (tuple(r), tuple(c))
                if key not in seen and sum(r) == 35 and sum(c) == 35:
                    seen.add(key)
                    parents.append((emd, r, c))
            except Exception:
                continue
    parents.sort(key=lambda x: x[0])
    return parents[:80]


def mutate_rc(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.45:
        # 1 or 2 strip +/-1 shifts
        for _ in range(rng.choice([1, 1, 2])):
            vec = r if rng.random() < 0.5 else c
            i = rng.randrange(len(vec))
            j = rng.randrange(len(vec))
            if i != j and vec[i] > 1 and vec[j] < 7:
                vec[i] -= 1; vec[j] += 1
    elif op < 0.70:
        # Adjacent or near swap
        vec = r if rng.random() < 0.5 else c
        i = rng.randrange(len(vec) - 1)
        vec[i], vec[i + 1] = vec[i + 1], vec[i]
    elif op < 0.85:
        # Merge two adjacent thin strips (if sum <= 7 and len >= 10)
        vec = r if rng.random() < 0.5 else c
        if len(vec) >= 10:
            cands = [i for i in range(len(vec) - 1) if vec[i] + vec[i + 1] <= 7]
            if cands:
                i = rng.choice(cands)
                vec[i:i + 2] = [vec[i] + vec[i + 1]]
    else:
        # Split one strip >= 3 into two strips (if len <= 12)
        vec = r if rng.random() < 0.5 else c
        if len(vec) <= 12:
            cands = [i for i in range(len(vec)) if vec[i] >= 3]
            if cands:
                i = rng.choice(cands)
                w = vec[i]
                a = rng.randint(1, w - 1)
                vec[i:i + 1] = [a, w - a]
    return r, c


def evo_emd_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    tested_local = set()
    rnd = 0

    while time.time() < t_end:
        rnd += 1
        parents = load_evo_parents()

        # Choose candidate (r, c): 55% mutate elite, 25% crossover two elites, 20% fresh Tier-1 immigrant
        rc = None
        for _ in range(30):
            p_op = rng.random()
            if parents and p_op < 0.55:
                # Tournament select from top parents
                cand_p = rng.sample(parents, min(4, len(parents)))
                cand_p.sort(key=lambda x: x[0])
                _, pr, pc = cand_p[0]
                r, c = mutate_rc(pr, pc, rng)
            elif len(parents) >= 2 and p_op < 0.80:
                _, r1, c1 = rng.choice(parents[:30])
                _, r2, c2 = rng.choice(parents[:30])
                r, c = (list(r1), list(c2)) if rng.random() < 0.5 else (list(r2), list(c1))
                if rng.random() < 0.5:
                    r, c = mutate_rc(r, c, rng)
            else:
                H, W = rng.choice([(12, 9), (11, 10), (12, 10), (11, 11), (11, 9), (13, 9)])
                r, c = sample_profile(H, W, rng, dual_w2=True)
                if r is None or c is None:
                    continue

            H, W = len(r), len(c)
            if not (9 <= H <= 13 and 9 <= W <= 12 and 95 <= H * W <= 135):
                continue
            if score_tier1_profile(r, c) < 16:
                continue
            key = (tuple(r), tuple(c))
            if key in tested_local:
                continue
            tested_local.add(key)
            rc = (r, c)
            break

        if rc is None:
            continue
        r, c = rc
        H, W = len(r), len(c)
        tc = 22 if (wid % 5 != 4) else 21

        # Stage 1: Fast 22s Hard-Cut EMD evaluation (mode=1 ZS_Pool)
        s1 = solve_hardcut_emd(H, W, r, c, target_cuts=tc, mode=1,
                               time_limit=22.0, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.40)
        if not s1["feasible"]:
            continue
        e1 = int(round(s1["emd"]))
        chosen = s1["chosen_cells"]

        if e1 == 0:
            po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in chosen]
            grid = polys_to_grid35(H, W, r, c, po)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= tc:
                fpath, _ = save_verified_solution(grid, tag=f"evoEMD_c{ver['cuts']}_{H}x{W}_w{wid}")
                print(f"!!! EVO-EMD CHAMPION [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                continue

        if e1 <= 6:
            # Record in evolutionary archive!
            fn = os.path.join(EVO_ARCHIVE_DIR, f"emd{e1}_c{tc}_{H}x{W}_w{wid}_r{rnd}.json")
            with open(fn, "w") as f:
                json.dump({"H": H, "W": W, "r": r, "c": c, "emd": e1, "target_cuts": tc,
                           "chosen_cells": [list(cl) for cl in chosen]}, f)
            if e1 <= 4:
                print(f"[EvoEMD w{wid} r{rnd}] {H}x{W} c<={tc}: EMD={e1} r={r} c={c}", flush=True)
                # Immediate warm-started escalation with General_Pool mode=2 (90s)!
                s2 = solve_hardcut_emd(H, W, r, c, target_cuts=tc, mode=2,
                                       warm_start_cells=chosen, time_limit=90.0,
                                       seed=rng.randint(1, 10**9), mip_heuristic_effort=0.45)
                if s2["feasible"]:
                    e2 = int(round(s2["emd"]))
                    if e2 < e1:
                        print(f"[EvoEMD-Esc w{wid}] {H}x{W} c<={tc}: EMD {e1} -> {e2} ({s2['elapsed']:.1f}s)!", flush=True)
                    if e2 == 0:
                        po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in s2["chosen_cells"]]
                        grid = polys_to_grid35(H, W, r, c, po)
                        ver = verify_grid35(grid)
                        if ver["ok"] and ver["cuts"] <= tc:
                            fpath, _ = save_verified_solution(grid, tag=f"evoEMD_esc_c{ver['cuts']}_{H}x{W}_w{wid}")
                            print(f"!!! EVO-EMD ESC CHAMPION [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                    elif e2 <= 2:
                        fn2 = os.path.join(LOW_EMD_DIR, f"emd{e2}_c{tc}_{H}x{W}_evow{wid}_r{rnd}.json")
                        with open(fn2, "w") as f:
                            json.dump({"H": H, "W": W, "r": r, "c": c, "emd": e2, "target_cuts": tc,
                                       "chosen_cells": [list(cl) for cl in s2["chosen_cells"]]}, f)


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 18001
    print(f"Launching Block 8 Evolutionary Hard-Cut EMD Factory ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(evo_emd_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    print("Block 8 Evo-EMD Factory done.", flush=True)
