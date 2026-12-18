"""Deep burst on MS 13: r_ms=[1,2,2,2,3,3,3,4,4,5,6] x c_ms=[1,1,1,2,3,4,5,5,6,7] (EXT_K20 exact c_ms!).
Tests 6,000+ permutations (including EXT_K20 exact c and Family P exact c!) at 80k conf in mode=0,
then escalates up to 32 BUDGET hits to 2,500,000-conflict ZERO-CAP complete_mc49!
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

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete


def work_m0(rc):
    r, c = rc
    polys = enumerate_polys_zs(11, 10, r, c, mode=0, max_c2_cells=5)
    if len({p[1] for p in polys}) < 49:
        return ("MISS", 0, r, c)
    clauses, u_vars, _ = build_assumption_0h0v_cnf(11, 10, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(80000)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            g35 = polys_to_grid35(11, 10, r, c, chosen)
            v = verify_grid35(g35)
            if v["ok"] and v["cuts"] <= 19:
                fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_ms13_m0_{v['hash'][:12]}.json")
                save_verified_solution(fp, 11, 10, r, c, chosen, v)
                return ("SAT", conf, r, c, fp)
        return ("UNSAT" if st is False else "BUDGET", conf, r, c)


def work_mc49_deep(rc):
    r, c = rc
    t0 = time.time()
    polys, tr = enumerate_complete(11, 10, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=350000)
    clauses, u_vars, _ = build_assumption_0h0v_cnf(11, 10, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(2500000)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            g35 = polys_to_grid35(11, 10, r, c, chosen)
            v = verify_grid35(g35)
            if v["ok"] and v["cuts"] <= 19:
                fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_ms13_mc49_{v['hash'][:12]}.json")
                save_verified_solution(fp, 11, 10, r, c, chosen, v)
                return ("SAT", conf, len(polys), round(time.time() - t0, 1), fp)
        return ("UNSAT" if st is False else "BUDGET", conf, len(polys), round(time.time() - t0, 1), r, c)


def main():
    t0 = time.time()
    r_ms_t = (1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6)
    c_ms_t = (1, 1, 1, 2, 3, 4, 5, 5, 6, 7)
    seeds = []
    for line in open(os.path.join(GOAL_DIR, "pb_k19_flow_reflex_v3.jsonl")):
        rec = json.loads(line)
        if rec.get("status") == "LP_OK" and tuple(sorted(rec["r"])) == r_ms_t and tuple(sorted(rec["c"])) == c_ms_t:
            seeds.append(rec)
    print("Found MS 13 flow_reflex seeds:", len(seeds), seeds[:2], flush=True)

    rng = random.Random(20270113)
    c_fixed_list = [
        [1, 3, 2, 4, 5, 6, 7, 5, 1, 1],  # EXT_K20 exact c!
        [1, 1, 2, 3, 7, 6, 5, 4, 5, 1],  # Family P exact c!
    ] + [s["c"] for s in seeds]

    r_base = list(r_ms_t)
    cands, seen = [], set()
    def add(rr, cc):
        tr, tc = tuple(rr), tuple(cc)
        k = min((tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]))
        if k in seen: return
        if exact_2d_hall_fail(11, 10, rr, cc) is not None: return
        seen.add(k); cands.append((list(rr), list(cc)))

    for cf in c_fixed_list:
        for _ in range(1500):
            rr = list(r_base); rng.shuffle(rr)
            add(rr, cf)
    if seeds:
        r0, c0 = seeds[0]["r"], seeds[0]["c"]
        for _ in range(4000):
            rr, cc = list(r0), list(c0)
            for _ in range(rng.choice([1, 1, 2, 2, 3])):
                arr = rr if rng.random() < 0.5 else cc
                i, j = rng.sample(range(len(arr)), 2)
                arr[i], arr[j] = arr[j], arr[i]
            add(rr, cc)

    print(f"Generated {len(cands)} unique MS-13 grids to test...", flush=True)
    cnt = Counter(); budgets = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(work_m0, cands, chunksize=16):
            cnt[res[0]] += 1
            if res[0] == "SAT":
                print("!!! FOUND K=19 IN MS13 M0:", res, flush=True)
                return
            elif res[0] == "BUDGET":
                budgets.append((res[2], res[3]))
    print(f"MS13 m0 (80k conf) done in {time.time()-t0:.1f}s: {dict(cnt)} | budgets={len(budgets)}", flush=True)

    if budgets:
        print(f"Escalating top {min(32, len(budgets))} MS13 BUDGET grids to DEEP 2.5M-conflict complete_mc49...", flush=True)
        ecnt = Counter()
        with ProcessPoolExecutor(max_workers=16) as ex:
            for res in ex.map(work_mc49_deep, budgets[:32]):
                ecnt[res[0]] += 1
                print("  deep_mc49:", res[:4], flush=True)
                if res[0] == "SAT":
                    print("!!! FOUND K=19 IN MS13 DEEP MC49:", res, flush=True)
        print("Deep mc49 summary:", dict(ecnt), flush=True)


if __name__ == "__main__":
    main()
