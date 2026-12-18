"""Pillar 19A (K=19 Goal): Manifold-Aligned CaDiCaL Burst on ALL 6 Brand-New `(6, 8)` `LP_OK` Families (`11x10` & `12x9`) + Top `13x8` Seeds!

Targets the 6 brand-new `(6, 8)` `LP_OK` families discovered in Pillar 18 (#3..#8, including the
354,464-conflict `11x10 (6, 8)` family at `cuts=18.6587`, the `n1=5` `12x9 (6, 8)` families, and
`L=8.00` `c=[3,1,7,5,3,8,1,4,3]` variant) PLUS the top `13x8 (6, 8)` (`cuts=19.1247`) and
`13x8 (7, 7)` (`cuts=19.3746`) seeds:
  - 9 seeds x 3,500 manifold-aligned permutations = 31,500 exact `mode=0` `0H+0V` CaDiCaL checks (50k confs)
  - Immediate `2,000,000`-conflict ZERO-CAP `complete_mc49` CaDiCaL escalation on the top 256 hardest grids!

Stops immediately upon finding & verifying a K <= 19 solution on the full 35x35 grid!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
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
    ("11x10_(6,8)_#3_18.66", [2, 2, 3, 4, 5, 6, 3, 4, 2, 3, 1], [3, 5, 1, 8, 2, 7, 4, 1, 1, 3]),
    ("11x10_(6,8)_#7_18.95", [2, 2, 3, 4, 5, 2, 6, 5, 1, 3, 2], [3, 2, 5, 8, 1, 7, 1, 4, 3, 1]),
    ("12x9_(6,8)_#4_18.85", [2, 3, 1, 4, 3, 6, 5, 4, 3, 1, 1, 2], [3, 4, 1, 8, 2, 7, 5, 2, 3]),
    ("12x9_(6,8)_#5_n1=5",  [2, 1, 4, 1, 6, 2, 5, 4, 3, 2, 3, 2], [1, 4, 5, 1, 5, 8, 3, 7, 1]),
    ("12x9_(6,8)_#6_n1=5",  [2, 2, 2, 1, 4, 5, 6, 3, 4, 1, 4, 1], [3, 1, 7, 8, 3, 5, 1, 4, 3]),
    ("12x9_(6,8)_#8_n1=3",  [2, 1, 2, 3, 4, 3, 6, 5, 2, 2, 3, 2], [3, 1, 7, 8, 5, 3, 1, 4, 3]),
    ("12x9_(6,8)_L8.00",    [2, 2, 2, 1, 4, 3, 6, 5, 4, 2, 3, 1], [3, 1, 7, 5, 3, 8, 1, 4, 3]),
    ("13x8_(6,8)_19.12",    [2, 3, 2, 2, 3, 4, 5, 6, 1, 3, 1, 1, 2], [4, 7, 8, 5, 3, 1, 4, 3]),
    ("13x8_(7,7)_19.37",    [2, 1, 3, 1, 1, 7, 4, 5, 3, 2, 2, 3, 1], [5, 6, 7, 5, 1, 4, 3, 4]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms-per-fam", type=int, default=3500)
    ap.add_argument("--m0-budget", type=int, default=50000)
    ap.add_argument("--mc49-budget", type=int, default=2000000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121819)
    print(f"=== PILLAR 19A: MANIFOLD-ALIGNED BURST across {len(SEEDS)} new (6,8)/13x8 seeds x {args.perms_per_fam} perms ===", flush=True)

    ctx = multiprocessing.get_context("fork")
    found = []
    fam_stats = []
    hard_pool = []

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for idx, (tag, r0, c0) in enumerate(SEEDS):
            tf = time.time()
            perms = gen_manifold_perms(r0, c0, args.perms_per_fam, rng)
            tasks = [(idx, r, c, args.m0_budget) for r, c in perms]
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
            fam_stats.append({
                "idx": idx, "tag": tag, "counts": dict(st_c),
                "max_conf": max_c, "n_ge15k": n_ge15k, "dt": round(time.time() - tf, 1),
            })
            print(f"  Seed {idx+1}/{len(SEEDS)} {tag:22s} ({time.time()-tf:5.1f}s): {dict(st_c)} | max_conf={max_c:6d} | >=15k:{n_ge15k:3d}", flush=True)
            if found:
                break

        esc_results = []
        if not found and hard_pool:
            hard_pool.sort(key=lambda x: (-int(x["status"] == "BUDGET"), -x["conf"]))
            to_esc = hard_pool[:256]
            print(f"\n=== Phase 2: Escalating {len(to_esc)} hardest grids (out of {len(hard_pool)} >=15k) to 2M-conf ZERO-CAP complete_mc49 ===", flush=True)
            t2 = time.time()
            esc_tasks = [(x["fam"], x["r"], x["c"], args.mc49_budget) for x in to_esc]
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
        "top20_hardest_mc49": sorted(esc_results, key=lambda x: -x["conf"])[:20] if esc_results else [],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(GOAL_DIR, "pillar19a_new68_burst_summary.json"), "w"), indent=2)
    print(f"\n=== PILLAR 19A DONE ({summary['elapsed_s']}s) | hard={len(hard_pool)} esc={summary['esc_counts']} max_mc49_conf={summary['esc_max_conf']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
