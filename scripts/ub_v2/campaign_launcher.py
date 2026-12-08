"""Master 32-Core Coordinated Campaign Launcher (Wave 1: 4-hour checkpointed block).
Runs 4 complementary UB tracks in parallel with zero thread contention (OMP/OPENBLAS=1, HiGHS threads=1):
  - Track 1 (10 cores): Anti-Stagnation ALNS + Grid-Morph + Band-Merge + Hamming Basin-Hopping (General_Pool)
  - Track 2 ( 8 cores): Non-Cartesian 2-Chamber Decoupled Guillotine (K=21..22, 26% LP pass rate!)
  - Track 3 ( 6 cores): Hard-Cut (<=22 & <=21) Exact 1D-EMD Soft-Area MILP <-> (r,c) Width Repair
  - Track 4 ( 4 cores): C++20 Bitset Algorithm X Tier-1 Dual-Width-2 Bounded-Split Sweeper
Total = 28 cores (leaves 4 cores for LB v8 gate; scales to 32 cores in Wave 2).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import json
import multiprocessing as mp
import sys
import time

V2_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V2_DIR)
sys.path.insert(0, V2_DIR)

from alns_basin_hop import alns_worker, load_all_diverse_seeds
from staircase_decoupled import sample_two_chamber_worker
from emd_repair import emd_repair_worker
from algx_sweeper import algx_sweep_worker
from verify_grid import POOL_DIR, grid35_to_induced


def run_track_wrapper(task):
    ttype = task[0]
    try:
        if ttype == "alns":
            return ("alns", alns_worker(task[1]))
        elif ttype == "2cham":
            # Loop 2-chamber worker until duration ends
            wid, dur, seed = task[1]
            t_end = time.time() + dur
            tot_t, tot_lp, tot_f = 0, 0, []
            rnd = 0
            while time.time() < t_end:
                _, t, lp, f = sample_two_chamber_worker((wid, 50, 8.0, seed + rnd * 997))
                tot_t += t; tot_lp += lp; tot_f.extend(f)
                rnd += 1
                if rnd % 4 == 0:
                    print(f"[2Cham w{wid}] tested={tot_t}, lp_ok={tot_lp}, found={len(tot_f)}", flush=True)
            return ("2cham", (wid, tot_t, tot_lp, len(tot_f)))
        elif ttype == "emd":
            wid, dur, seed, seed_info = task[1]
            t_end = time.time() + dur
            H, W, r0, c0, target_cuts, mode = seed_info
            rnd = 0
            while time.time() < t_end:
                hit = emd_repair_worker((f"w{wid}_r{rnd}", H, W, r0, c0, target_cuts, mode, set(), 4, 25.0, seed + rnd * 101))
                rnd += 1
                if hit:
                    print(f"[EMD w{wid}] HIT {hit}!", flush=True)
            return ("emd", wid)
        elif ttype == "algx":
            return ("algx", algx_sweep_worker(task[1]))
    except Exception as e:
        import traceback
        print(f"[ERR {ttype}] {e}\n{traceback.format_exc()}", flush=True)
        return (ttype, str(e))


def main():
    duration_sec = float(sys.argv[1]) if len(sys.argv) > 1 else 7200.0  # default 2-hour wave
    n_alns = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    n_2cham = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n_emd = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    n_algx = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else int(time.time()) % 100000

    seeds = load_all_diverse_seeds()
    print(f"=== CAMPAIGN WAVE START (dur={duration_sec/3600:.2f}h, cores={n_alns+n_2cham+n_emd+n_algx}, seeds={len(seeds)}) ===", flush=True)

    tasks = []
    # Track 1: ALNS + Grid-Morph + Hamming Basin-Hopping
    for i in range(n_alns):
        tasks.append(("alns", (i, duration_sec, seed_base + 1000 + i)))

    # Track 2: 2-Chamber Decoupled Guillotine (K=21..22)
    for i in range(n_2cham):
        tasks.append(("2cham", (i, duration_sec, seed_base + 2000 + i)))

    # Track 3: Hard-Cut (<=22 & <=21) EMD <-> Width Repair across diverse grids
    emd_configs = []
    for idx in range(n_emd):
        _, g, _, name = seeds[idx % len(seeds)]
        H, W, r, c, _ = grid35_to_induced(g)
        target_c = 22 if (idx % 3 != 2) else 21
        mode = 0 if (idx % 2 == 0) else 1
        emd_configs.append((H, W, r, c, target_c, mode))
    for i in range(n_emd):
        tasks.append(("emd", (i, duration_sec, seed_base + 3000 + i, emd_configs[i])))

    # Track 4: C++20 Bitset Algorithm X Sweeper
    for i in range(n_algx):
        tasks.append(("algx", (i, duration_sec, seed_base + 4000 + i)))

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(tasks)) as pool:
        results = pool.map(run_track_wrapper, tasks)

    pool_files = sorted(glob.glob(os.path.join(POOL_DIR, "sol_*.json")))
    print(f"=== CAMPAIGN WAVE DONE in {(time.time()-t0)/60:.1f}m | v2/pool solutions: {len(pool_files)} ===", flush=True)
    for pf in pool_files[:20]:
        print("  POOL:", os.path.basename(pf), flush=True)


if __name__ == "__main__":
    main()
