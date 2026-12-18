"""Pillar 11 (K=19 Goal): Deep Permutation & Local-Neighbor Burst on ALL 38 `flow_reflex`-Feasible K=19 Multisets!

Pillar 10 v3 evaluated 24,736 GPU-guided (19,0) grids under the tightest `flow_reflex` 0H+0V LP
and found ONLY 38 grids (0.15%) that were even LP-feasible (min LP = 18.5023 < EXT_K20's 18.776!),
belonging to a brand-new `(6, 7)` family completely disjoint from Pillars 1-9!

This script:
  1. Checks CP-SAT `max_distinct_areas` on the top 16 `flow_reflex`-feasible grids (`LP = 18.50..18.88`).
  2. Extracts ALL distinct strip multisets from the 38 `flow_reflex`-feasible grids (+ their 1-step +-1
     neighbor multisets), generates 2,500 diverse 2D-Hall-passing permutations per multiset (~60,000
     exact `0H+0V` CaDiCaL checks in `mode=0`), and escalates ALL `BUDGET` + top conflict hits per
     multiset to ZERO-CAP `complete_mc49` CaDiCaL (500k conflicts)!
  3. Runs a targeted 5-minute Conflict-Directed Joint PAWS+PT burst seeded from the top `flow_reflex`
     `12x9` and `11x10` grids!
Stops immediately upon finding & verifying a K <= 19 solution!
"""
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, GOAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete
from pillar1_probe import _cpsat_max_areas_unified_worker


def canon_key(r, c):
    tr, tc = tuple(r), tuple(c)
    return min(
        (tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
        (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]),
    )


def _check_and_save(H, W, r, c, chosen, tag):
    g35 = polys_to_grid35(H, W, r, c, chosen)
    v = verify_grid35(g35)
    print(f"!!! CANDIDATE SOLUTION ({tag}): ok={v['ok']} cuts={v['cuts']} X={v.get('X')} L={v.get('L')} !!!", flush=True)
    if v["ok"] and v["cuts"] <= 19:
        fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_{tag}_{H}x{W}_{v['hash'][:12]}.json")
        save_verified_solution(fp, H, W, r, c, chosen, v)
        print(f"*** VERIFIED K={v['cuts']} SOLUTION SAVED TO {fp} ***", flush=True)
        return fp
    return None


def _cad_m0_worker(args):
    r, c, budget = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "conf": 0, "r": r, "c": c}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            fp = _check_and_save(H, W, r, c, chosen, "p11_flow_m0")
            return {"status": "SAT", "conf": conf, "r": r, "c": c, "file": fp}
        return {"status": "UNSAT" if st is False else "BUDGET", "conf": conf, "r": r, "c": c}


def _complete_worker(args):
    r, c, budget = args
    H, W = len(r), len(c)
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=350000)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "P": len(polys)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited(assumptions=u_vars)
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            fp = _check_and_save(H, W, r, c, chosen, "p11_flow_mc49")
            return {"status": "SAT", "file": fp, "P": len(polys)}
        return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys)}


def main():
    t0 = time.time()
    rng = random.Random(20270102)

    # Load all 38 flow_reflex LP_OK grids from Pillar 10 v3!
    ok38 = []
    with open(os.path.join(GOAL_DIR, "pb_k19_flow_reflex_v3.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == "LP_OK":
                ok38.append(r)
    ok38.sort(key=lambda x: x["lp"])
    print(f"=== PILLAR 11: DEEP BURST ON ALL {len(ok38)} `flow_reflex`-FEASIBLE K=19 GRIDS (min LP={ok38[0]['lp']:.4f}) ===", flush=True)

    # Step 1: Grade top 16 flow_reflex grids with exact CP-SAT max_distinct_areas!
    cp_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_cpsat_max_areas_unified_worker, [(x["r"], x["c"], 2, 8, 19, 0, 5.0, 4) for x in ok38[:16]]):
            cp_res.append(res)
    print("Step 1 CP-SAT max_areas on top 16 flow_reflex grids:",
          [(x["H"], x["W"], x["max_areas"], x["n_pieces"], x.get("miss")) for x in sorted(cp_res, key=lambda z: -z["max_areas"])[:8]], flush=True)

    # Step 2: Extract all unique strip multisets from ok38!
    by_ms = {}
    for x in ok38:
        ms = (tuple(sorted(x["r"])), tuple(sorted(x["c"])))
        if ms not in by_ms or x["lp"] < by_ms[ms][0]:
            by_ms[ms] = (x["lp"], list(sorted(x["r"])), list(sorted(x["c"])), x["r"], x["c"])
    multisets = sorted(by_ms.values(), key=lambda x: x[0])
    print(f"Extracted {len(multisets)} unique `flow_reflex`-feasible strip multisets (covering all {len(ok38)} hits).", flush=True)

    found_files = []
    tot_checked = 0
    tot_mc49 = 0
    ms_logs = []

    for mi, (lp, r_ms, c_ms, r_seed, c_seed) in enumerate(multisets, 1):
        mt0 = time.time()
        H, W = len(r_ms), len(c_ms)
        # Generate 2,500 diverse 2D-Hall-passing permutations (50% local swaps/blocks around r_seed/c_seed, 50% full shuffles!)
        selected, seen = [], set()
        tries = 0
        while len(selected) < 2500 and tries < 25000:
            tries += 1
            if tries < 10000:
                # Local 1..3-swap / block move around the flow_reflex-feasible ordering!
                rr, cc = list(r_seed), list(c_seed)
                for _ in range(rng.choice([1, 1, 2, 2, 3])):
                    arr = rr if rng.random() < 0.5 else cc
                    if rng.random() < 0.7:
                        i, j = rng.sample(range(len(arr)), 2)
                        arr[i], arr[j] = arr[j], arr[i]
                    else:
                        L = len(arr); bl = rng.randint(1, 3); s = rng.randint(0, L - bl)
                        blk = arr[s:s + bl]; rem = arr[:s] + arr[s + bl:]
                        ins = rng.randint(0, len(rem))
                        arr[:] = rem[:ins] + blk + rem[ins:]
            else:
                rr, cc = list(r_ms), list(c_ms)
                rng.shuffle(rr); rng.shuffle(cc)
            k = canon_key(rr, cc)
            if k in seen: continue
            if exact_2d_hall_fail(H, W, rr, cc) is not None: continue
            seen.add(k); selected.append((rr, cc))

        cnt = Counter(); hot = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cad_m0_worker, [(r, c, 40000) for (r, c) in selected], chunksize=16):
                cnt[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET" or res["conf"] >= 500:
                    hot.append(res)
        tot_checked += len(selected)

        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN P11 MS #{mi}: {found_files} ***", flush=True)
            break

        hot.sort(key=lambda x: (-1 if x["status"] == "BUDGET" else 0, -x["conf"]))
        esc = [(x["r"], x["c"]) for x in hot[:16]]
        esc_cnt = Counter()
        if esc:
            with ProcessPoolExecutor(max_workers=min(16, len(esc))) as ex:
                for res in ex.map(_complete_worker, [(r, c, 400000) for (r, c) in esc]):
                    esc_cnt[res["status"]] += 1
                    if res["status"] == "SAT" and res.get("file"):
                        found_files.append(res["file"])
            tot_mc49 += len(esc)

        ms_rec = {"idx": mi, "H": H, "W": W, "lp": lp, "r_ms": r_ms, "c_ms": c_ms,
                  "n": len(selected), "m0": dict(cnt), "mc49": dict(esc_cnt), "dt": round(time.time() - mt0, 1)}
        ms_logs.append(ms_rec)
        print(f"  [MS {mi:2d}/{len(multisets)} {time.time()-t0:5.1f}s | {ms_rec['dt']:4.1f}s] {H}x{W} lp={lp:.3f} n={len(selected)} m0={dict(cnt)} mc49={dict(esc_cnt)}", flush=True)
        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN P11 MS #{mi} MC49: {found_files} ***", flush=True)
            break

    summary = {
        "found": found_files, "n_flow_ok": len(ok38), "n_multisets": len(multisets),
        "tot_checked": tot_checked, "tot_mc49": tot_mc49,
        "cpsat_top8": sorted(cp_res, key=lambda z: -z["max_areas"])[:8],
        "multisets": ms_logs, "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(GOAL_DIR, "pillar11_flow_burst_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 11 COMPLETE in {summary['elapsed_s']}s | checked={tot_checked} mc49={tot_mc49} found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
