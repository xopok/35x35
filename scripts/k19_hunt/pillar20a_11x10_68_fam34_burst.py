"""Pillar 20A (K=19 Goal): Deep Manifold-Aligned Burst on Pillar 19B's 2 Brand-New `11x10 (6, 8)` Families (`Fam 3` & `Fam 4`) + Deep `11x10 (6, 8) #3` Variant!

Runs 5,000 manifold-aligned permutations per seed (15,000 grids total, `mode=0` CaDiCaL 50k confs)
and immediately escalates the top 192 hardest grids (`BUDGET` + `>= 15k` confs) to `2,000,000`-conflict
ZERO-CAP `complete_mc49` CaDiCaL!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, GOAL_DIR)

from pillar17_deep_68_77_lp_ok_burst import _mode0_worker, _mc49_worker, gen_manifold_perms

SEEDS = [
    ("11x10_(6,8)_Fam3_18.71", [2, 4, 3, 4, 2, 5, 6, 3, 4, 1, 1], [3, 1, 7, 2, 8, 1, 5, 3, 2, 3]),
    ("11x10_(6,8)_Fam4_18.78", [3, 2, 3, 4, 6, 5, 2, 5, 1, 3, 1], [2, 2, 1, 8, 1, 5, 7, 4, 3, 2]),
    ("11x10_(6,8)_Fam1_c2",    [2, 2, 3, 4, 5, 6, 2, 5, 3, 1, 2], [3, 4, 1, 8, 5, 3, 7, 1, 1, 2]),
]


def main():
    t0 = time.time()
    rng = random.Random(20261218201)
    n_perms = 5000
    print(f"=== PILLAR 20A: DEEP BURST on 3 new 11x10 (6,8) seeds x {n_perms} perms ===", flush=True)
    ctx = multiprocessing.get_context("fork")
    found = []
    hard_pool = []
    fam_stats = []

    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        for idx, (tag, r0, c0) in enumerate(SEEDS):
            tf = time.time()
            perms = gen_manifold_perms(r0, c0, n_perms, rng)
            tasks = [(idx, r, c, 50000) for r, c in perms]
            res = list(ex.map(_mode0_worker, tasks, chunksize=8))
            st_c = Counter(x["status"] for x in res)
            confs = [x["conf"] for x in res if x["status"] in ("UNSAT", "BUDGET", "SAT")]
            max_c = max(confs, default=0)
            n_ge15k = sum(1 for x in res if x["status"] == "BUDGET" or x["conf"] >= 15000)
            for x in res:
                if x["status"] == "SAT":
                    found.append(x)
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (mode=0): {x['file']} !!!\n", flush=True)
                elif x["status"] == "BUDGET" or x["conf"] >= 15000:
                    hard_pool.append(x)
            fam_stats.append({"tag": tag, "counts": dict(st_c), "max_conf": max_c, "n_ge15k": n_ge15k, "dt": round(time.time() - tf, 1)})
            print(f"  Seed {idx+1}/{len(SEEDS)} {tag:24s} ({time.time()-tf:5.1f}s): {dict(st_c)} | max_conf={max_c:6d} | >=15k:{n_ge15k:3d}", flush=True)
            if found:
                break

        esc_results = []
        if not found and hard_pool:
            hard_pool.sort(key=lambda x: (-int(x["status"] == "BUDGET"), -x["conf"]))
            to_esc = hard_pool[:192]
            print(f"\n=== Phase 2: Escalating {len(to_esc)} hardest grids (out of {len(hard_pool)} >=15k) to 2M-conf ZERO-CAP complete_mc49 ===", flush=True)
            t2 = time.time()
            esc_tasks = [(x["fam"], x["r"], x["c"], 2000000) for x in to_esc]
            esc_results = list(ex.map(_mc49_worker, esc_tasks, chunksize=1))
            esc_c = Counter(x["status"] for x in esc_results)
            esc_max_c = max((x["conf"] for x in esc_results), default=0)
            print(f"  Phase 2 done ({time.time()-t2:.1f}s): {dict(esc_c)} | max_mc49_conf={esc_max_c}", flush=True)
            for x in esc_results:
                if x["status"] == "SAT":
                    found.append(x)
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (complete_mc49): {x['file']} !!!\n", flush=True)

    summary = {
        "found": found,
        "fam_stats": fam_stats,
        "n_hard_ge15k": len(hard_pool),
        "esc_counts": dict(Counter(x["status"] for x in esc_results)) if esc_results else {},
        "esc_max_conf": max((x["conf"] for x in esc_results), default=0) if esc_results else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(GOAL_DIR, "pillar20a_summary.json"), "w"), indent=2)
    print(f"\n=== PILLAR 20A DONE ({summary['elapsed_s']}s) | hard={len(hard_pool)} esc={summary['esc_counts']} max_mc49_conf={summary['esc_max_conf']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
