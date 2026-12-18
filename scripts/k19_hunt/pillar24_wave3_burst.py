"""Pillar 24 (K=19 Goal): Manifold-Aligned CaDiCaL Burst across ALL 11 Brand-New Wave-3 `LP_OK` Families (`38,500` grids + `2M`-conf ZERO-CAP `complete_mc49`)!

Sweeps 3,500 manifold-aligned permutations for every Wave-3 `LP_OK` family discovered in Pillars 22-23
(strictly disjoint from all 41 Wave-1 & Wave-2 families and their 9 hot `c`-multisets), then immediately
escalates the top 256 hardest grids (`BUDGET` + `>= 15k` confs) to `2,000,000`-conflict ZERO-CAP `complete_mc49`!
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


def main():
    t0 = time.time()
    rng = random.Random(2026121824)
    n_perms = 3500

    fams = {}
    for fn in ("pb_k19_p22_wave3_elastic.jsonl", "pb_k19_p23_wave3_sharp.jsonl"):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            if d.get("status") == "LP_OK":
                sr, sc = tuple(sorted(d["r"])), tuple(sorted(d["c"]))
                k = (sr, sc) if len(sr) >= len(sc) else (sc, sr)
                if k not in fams or d["cuts"] < fams[k]["cuts"]:
                    fams[k] = {
                        "tag": f"W3_{len(d['r'])}x{len(d['c'])}_({max(d['r'])},{max(d['c'])})_{d['cuts']:.2f}",
                        "r": d["r"], "c": d["c"], "cuts": d["cuts"],
                    }

    fam_list = sorted(fams.values(), key=lambda x: x["cuts"])
    print(f"=== PILLAR 24: WAVE-3 MANIFOLD BURST across {len(fam_list)} brand-new Wave-3 families x {n_perms} perms ===", flush=True)

    ctx = multiprocessing.get_context("fork")
    found = []
    hard_pool = []
    fam_stats = []

    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        for idx, info in enumerate(fam_list):
            tf = time.time()
            perms = gen_manifold_perms(info["r"], info["c"], n_perms, rng)
            tasks = [(idx, r, c, 50000) for r, c in perms]
            res = list(ex.map(_mode0_worker, tasks, chunksize=8))
            st_c = Counter(x["status"] for x in res)
            confs = [x["conf"] for x in res if x["status"] in ("UNSAT", "BUDGET", "SAT")]
            max_c = max(confs, default=0)
            n_ge15k = sum(1 for x in res if x["status"] == "BUDGET" or x["conf"] >= 15000)
            for x in res:
                if x["status"] == "SAT":
                    found.append(x)
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (WAVE-3 mode=0): {x['file']} !!!\n", flush=True)
                elif x["status"] == "BUDGET" or x["conf"] >= 15000:
                    hard_pool.append(x)
            fam_stats.append({
                "tag": info["tag"], "r0": info["r"], "c0": info["c"],
                "counts": dict(st_c), "max_conf": max_c, "n_ge15k": n_ge15k, "dt": round(time.time() - tf, 1),
            })
            print(f"  W3 {idx+1:2d}/{len(fam_list)} {info['tag']:24s} ({time.time()-tf:5.1f}s): {dict(st_c)} | max_conf={max_c:6d} | >=15k:{n_ge15k:3d}", flush=True)
            if found:
                break

        esc_results = []
        if not found and hard_pool:
            hard_pool.sort(key=lambda x: (-int(x["status"] == "BUDGET"), -x["conf"]))
            to_esc = hard_pool[:256]
            print(f"\n=== Phase 2: Escalating {len(to_esc)} hardest Wave-3 grids (out of {len(hard_pool)} >=15k) to 2M-conf ZERO-CAP complete_mc49 ===", flush=True)
            t2 = time.time()
            esc_tasks = [(x["fam"], x["r"], x["c"], 2000000) for x in to_esc]
            esc_results = list(ex.map(_mc49_worker, esc_tasks, chunksize=1))
            esc_c = Counter(x["status"] for x in esc_results)
            esc_max_c = max((x["conf"] for x in esc_results), default=0)
            print(f"  Phase 2 done ({time.time()-t2:.1f}s): {dict(esc_c)} | max_mc49_conf={esc_max_c}", flush=True)
            for x in esc_results:
                if x["status"] == "SAT":
                    found.append(x)
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (WAVE-3 mc49): {x['file']} !!!\n", flush=True)

    summary = {
        "found": found,
        "n_fams": len(fam_list),
        "fam_stats": fam_stats,
        "n_hard_ge15k": len(hard_pool),
        "esc_counts": dict(Counter(x["status"] for x in esc_results)) if esc_results else {},
        "esc_max_conf": max((x["conf"] for x in esc_results), default=0) if esc_results else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(GOAL_DIR, "pillar24_wave3_burst_summary.json"), "w"), indent=2)
    print(f"\n=== PILLAR 24 DONE ({summary['elapsed_s']}s) | fams={len(fam_list)} hard={len(hard_pool)} esc={summary['esc_counts']} max_mc49_conf={summary['esc_max_conf']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
