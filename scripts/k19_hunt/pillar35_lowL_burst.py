"""Pillar 35 (K=19 Goal): Deep 16,000-Perm Manifold Burst on Pillar 34's Record `L_LP = 6.4416` Super-Family,
the Brand-New Five-2s `(6, 8)` Sibling Family (`L_LP = 7.4751`), and Top `11x10 (6, 8)` Low-`L_LP` (`7.5251`)!"""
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


def main():
    t0 = time.time()
    rng = random.Random(2026121835)

    targets = [
        ("P34_minL_6.44_12x9_(6,8)", [1, 2, 2, 3, 2, 4, 5, 6, 3, 4, 1, 2], [3, 1, 7, 5, 3, 8, 1, 4, 3], 8000),
        ("P34_NEW_5twos_12x9_(6,8)", [2, 1, 1, 2, 5, 2, 6, 5, 4, 3, 2, 2], [3, 1, 7, 5, 3, 8, 1, 4, 3], 4000),
        ("P34_top_11x10_(6,8)_7.53", [2, 3, 1, 4, 3, 4, 6, 5, 2, 3, 2], [1, 2, 1, 7, 5, 3, 8, 1, 4, 3], 4000),
    ]

    print(f"=== PILLAR 35: DEEP LOW-L_LP BURST ({sum(x[3] for x in targets)} grids + 256 x 2M complete_mc49) ===", flush=True)
    ctx = multiprocessing.get_context("fork")
    found = []
    hard_pool = []
    fam_stats = []

    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        for idx, (tag, r0, c0, n_perms) in enumerate(targets):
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
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (PILLAR 35 mode=0): {x['file']} !!!\n", flush=True)
                elif x["status"] == "BUDGET" or x["conf"] >= 15000:
                    hard_pool.append(x)
            fam_stats.append({
                "tag": tag, "r0": r0, "c0": c0, "n": len(perms),
                "counts": dict(st_c), "max_conf": max_c, "n_ge15k": n_ge15k, "dt": round(time.time() - tf, 1),
            })
            print(f"  {idx+1}/{len(targets)} {tag:26s} ({time.time()-tf:5.1f}s): {dict(st_c)} | max_conf={max_c:6d} | >=15k:{n_ge15k:4d} ({100*n_ge15k/len(perms):4.1f}%)", flush=True)
            if found:
                break

        esc_results = []
        if not found and hard_pool:
            hard_pool.sort(key=lambda x: (-int(x["status"] == "BUDGET"), -x["conf"]))
            to_esc = hard_pool[:256]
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
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (PILLAR 35 mc49): {x['file']} !!!\n", flush=True)

    summary = {
        "found": found,
        "fam_stats": fam_stats,
        "n_hard_ge15k": len(hard_pool),
        "esc_counts": dict(Counter(x["status"] for x in esc_results)) if esc_results else {},
        "esc_max_conf": max((x["conf"] for x in esc_results), default=0) if esc_results else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(GOAL_DIR, "pillar35_lowL_burst_summary.json"), "w"), indent=2)
    print(f"\n=== PILLAR 35 DONE ({summary['elapsed_s']}s) | hard={len(hard_pool)} esc={summary['esc_counts']} max_mc49_conf={summary['esc_max_conf']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
