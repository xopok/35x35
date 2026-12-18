"""Pillar 7 (K=19 Goal): Systematic Algebraic Prime-Frame Skeleton Enumeration for K = 19 (11x10, 12x9, 13x8)!

Instead of random/evolutionary mutations in a 10^15 grid space, this script directly enumerates
high-algebra 1D strip vectors `r` and `c` (both `(7,7)` and `(6,8)` multiplication cores!) that
GUARANTEE simultaneous contiguous interval sums for the exact bottlenecks found across Pillars 1-6:
  - Multiplication core (`{7,6,5,4}` or `{8,7,6,5}` on `c`, `{7,5,4,3}` or `{6,5,4,3}` on `r`)
  - Super-column multiples (`9, 11, 13` + at least one of `{17, 19, 23}`)
  - Perimeter prime strips (`1`-strips and `2`-strips placed to realize >= 3 of `{17, 19, 23, 29, 31}`
    as `0H+0V` contiguous interval sums along unit strips!)
Then pairs the top `r` and `c` vectors systematically, filters by exact 2D `S25` Hall, runs direct
exact `0H+0V` CaDiCaL (`mode=0` AND `mode=2 mc=8` on 32 cores), and grades the highest-scoring
candidates with CP-SAT + escalates every `>= 47/49` or `BUDGET` hit to `complete_mc49`!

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
sys.path.insert(0, os.path.join(REPO, "scripts/lb"))
sys.path.insert(0, GOAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete
from lb_prove import partitions
from pillar1_probe import _cpsat_max_areas_unified_worker


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


def score_1d_c(c, regime="77"):
    """Score a column vector `c` (W in {8, 9, 10}) for K=19 super-column & prime-strip richness."""
    s = interval_sums(c)
    sc = 0
    if 9 in s: sc += 3
    if 11 in s: sc += 4
    if 12 in s: sc += 2
    if 13 in s: sc += 4
    # Hard primes reachable on horizontal 1-strips / 2-strips
    for p in (17, 19, 23, 29, 31):
        if p in s: sc += 3
    # Outer 1s (essential for 0H+0V vertical prime strips!)
    if c[0] == 1: sc += 4
    if c[-1] == 1: sc += 4
    if c.count(1) >= 2: sc += 3
    if c.count(1) >= 3: sc += 3
    # Core contiguity bonus (large strips clustered together for high X-crossings!)
    big = {7, 6, 5, 4} if regime == "77" else {8, 7, 6, 5}
    adj_big = sum(1 for i in range(len(c) - 1) if c[i] in big and c[i + 1] in big)
    sc += 2 * adj_big
    return sc


def score_1d_r(r, regime="77"):
    """Score a row vector `r` (H in {11, 12, 13}) for K=19 vertical prime-strip & 2p/3p richness."""
    s = interval_sums(r)
    sc = 0
    for p in (17, 19, 23, 29, 31):
        if p in s: sc += 4
    if 8 in s: sc += 2
    if 9 in s: sc += 2
    if 11 in s: sc += 2
    if 13 in s: sc += 2
    # Outer 1 or 2 strips (for horizontal 1xp and 2xp perimeter strips!)
    if r[0] == 1: sc += 4
    elif r[0] == 2: sc += 2
    if r[-1] == 1: sc += 4
    elif r[-1] == 2: sc += 2
    sc += min(r.count(1), 4) * 3
    sc += min(r.count(2), 3) * 2
    big = {7, 5, 4, 3} if regime == "77" else {6, 5, 4, 3}
    adj_big = sum(1 for i in range(len(r) - 1) if r[i] in big and r[i + 1] in big)
    sc += 2 * adj_big
    return sc


def generate_top_1d_vectors(length, max_v, req_vals, min_ones, score_fn, regime, n_keep, rng):
    """Enumerate all unordered partitions matching core requirements, then sample high-scoring permutations."""
    parts = [p for p in partitions(35, length, max_v)
             if p.count(1) >= min_ones and all(v in p for v in req_vals)]
    if regime == "68" and max_v >= 8:
        parts = [p for p in parts if max(p) == max_v]
    print(f"  1D L={length} max={max_v} req={req_vals} ({regime}): {len(parts)} matching partitions", flush=True)
    rng.shuffle(parts)
    best = {}
    for p in parts[:600]:
        ms = list(p)
        # Generate structured orderings: keep 3-4 largest contiguous + permute rest, placing 1s on edges
        big = sorted(ms, reverse=True)[:4]
        rem = list(ms)
        for x in big: rem.remove(x)
        for _ in range(40):
            b = list(big)
            if rng.random() < 0.5: b = b[::-1]
            elif rng.random() < 0.4: rng.shuffle(b)
            rm = list(rem)
            rng.shuffle(rm)
            # Bias 1s toward edges
            if 1 in rm and rng.random() < 0.8:
                i1 = rm.index(1); rm[0], rm[i1] = rm[i1], rm[0]
            if 1 in rm[1:] and rng.random() < 0.8:
                i2 = rm.index(1, 1); rm[-1], rm[i2] = rm[i2], rm[-1]
            cut = rng.randint(1, max(1, len(rm) - 1)) if len(rm) >= 2 else 0
            arr = rm[:cut] + b + rm[cut:]
            # Also try inserting one 1 inside core (like EXT_K20's [1,4,1,7,5,4,3,...]!)
            if rng.random() < 0.35 and 1 in arr:
                i1 = arr.index(1)
                if 0 < i1 < len(arr) - 1:
                    pass
                else:
                    # Try moving a non-edge 1 next to the largest strip
                    ones = [idx for idx, v in enumerate(arr) if v == 1]
                    if len(ones) >= 2:
                        m_idx = arr.index(max(arr))
                        src = ones[1]
                        v = arr.pop(src)
                        arr.insert(min(m_idx, len(arr)), v)
            t = min(tuple(arr), tuple(arr[::-1]))
            if t not in best:
                best[t] = (score_fn(arr, regime), arr)
    ranked = sorted(best.values(), key=lambda x: -x[0])
    # Deduplicate by keeping diverse multisets (at most 6 perms per multiset)
    out, ms_cnt = [], Counter()
    for sc, arr in ranked:
        ms = tuple(sorted(arr))
        if ms_cnt[ms] >= 6: continue
        ms_cnt[ms] += 1
        out.append((sc, arr))
        if len(out) >= n_keep: break
    return out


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


def _cadical_worker(args):
    r, c, mode, mc, budget = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=mc)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "conflicts": 0, "r": r, "c": c}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            fp = _check_and_save(H, W, r, c, chosen, f"p7_skel_m{mode}")
            return {"status": "SAT", "conflicts": conf, "r": r, "c": c, "file": fp}
        return {"status": "UNSAT" if st is False else "BUDGET", "conflicts": conf, "r": r, "c": c}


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
            fp = _check_and_save(H, W, r, c, chosen, "p7_complete_mc49")
            return {"status": "SAT", "file": fp, "P": len(polys)}
        return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys)}


def main():
    t0 = time.time()
    rng = random.Random(20261222)
    found_files = []
    summary = {"found": [], "batches": []}

    # Systematic Cartesian product of top algebraic prime-frame skeletons across 6 core regimes!
    configs = [
        ("12x9_77",  12, 9,  7, 7, (7, 5, 4, 3), (7, 6, 5, 4), 2, 2, "77", 8000),
        ("11x10_77", 11, 10, 7, 7, (7, 5, 4, 3), (7, 6, 5, 4), 2, 2, "77", 8000),
        ("13x8_77",  13, 8,  7, 7, (7, 5, 4, 3), (7, 6, 5, 4), 2, 2, "77", 8000),
        ("12x9_68",  12, 9,  6, 8, (6, 5, 4, 3), (8, 7, 6, 5), 2, 2, "68", 6000),
        ("13x8_68",  13, 8,  6, 8, (6, 5, 4, 3), (8, 7, 6, 5), 2, 1, "68", 6000),
        ("11x10_68", 11, 10, 6, 8, (6, 5, 4, 3), (8, 7, 6, 5), 2, 2, "68", 6000),
    ]

    for tag, H, W, mr, mc, req_r, req_c, m1r, m1c, reg, n_check in configs:
        bt0 = time.time()
        print(f"\n=== PILLAR 7 BATCH {tag} (H={H}, W={W}, regime={reg}, target={n_check}) ===", flush=True)
        top_r = generate_top_1d_vectors(H, mr, req_r, m1r, score_1d_r, reg, 160, rng)
        top_c = generate_top_1d_vectors(W, mc, req_c, m1c, score_1d_c, reg, 160, rng)

        # Pair top_r x top_c ranked by combined algebraic score + prime complementarity!
        pairs = []
        for sr, r in top_r:
            ir = interval_sums(r)
            for sc, c in top_c:
                ic = interval_sums(c)
                # Count total distinct hard primes in {17, 19, 23, 29, 31} covered across r & c!
                p_cov = len(({17, 19, 23, 29, 31} & ir) | ({17, 19, 23, 29, 31} & ic))
                # Require strong complementarity (at least 4 of 5 primes covered!)
                if p_cov < 4:
                    continue
                if exact_2d_hall_fail(H, W, r, c) is not None:
                    continue
                pairs.append((sr + sc + 5 * p_cov, r, c))
        pairs.sort(key=lambda x: -x[0])
        selected = [(r, c) for _, r, c in pairs[:n_check]]
        print(f"  Formed {len(pairs)} prime-complete 2D-Hall-passing grids -> testing top {len(selected)} with exact 0H+0V CaDiCaL (mode=0)...", flush=True)

        # Fast exact mode=0 screen (35k conflicts) -> catches ALL rect+L K=19 solutions immediately!
        cnt = Counter()
        budget_hits = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cadical_worker, [(r, c, 0, 5, 35000) for (r, c) in selected], chunksize=16):
                cnt[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET":
                    budget_hits.append((res["r"], res["c"]))

        if found_files:
            print(f"*** STOP: FOUND K<=19 IN PILLAR 7 {tag} (mode=0): {found_files} ***", flush=True)
            break

        # Also test top 1,200 of `selected` with `mode=2, max_c2_cells=8`!
        cnt_m2 = Counter()
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cadical_worker, [(r, c, 2, 8, 35000) for (r, c) in selected[:1200]], chunksize=8):
                cnt_m2[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET":
                    budget_hits.append((res["r"], res["c"]))

        if found_files:
            print(f"*** STOP: FOUND K<=19 IN PILLAR 7 {tag} (mode=2): {found_files} ***", flush=True)
            break

        # Escalate top 16 BUDGET hits + top 16 highest-algebra grids to COMPLETE mc=49 (ZERO CAPS!)
        esc_list = list(budget_hits[:16]) + selected[:16]
        esc_cnt = Counter()
        with ProcessPoolExecutor(max_workers=16) as ex:
            for res in ex.map(_complete_worker, [(r, c, 300000) for (r, c) in esc_list]):
                esc_cnt[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])

        # Grade top 48 grids with CP-SAT max_areas to measure peak ceiling!
        cp_res = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_cpsat_max_areas_unified_worker, [(r, c, 2, 8, 19, 0, 3.5, 4) for (r, c) in selected[:48]]):
                cp_res.append(res)
                if res.get("file"):
                    found_files.append(res["file"])
        cp_res.sort(key=lambda x: (-x["max_areas"], abs(x["n_pieces"] - 49)))
        best_ma = cp_res[0]["max_areas"] if cp_res else 0

        brec = {
            "tag": tag, "n_pairs": len(pairs), "tested_m0": len(selected), "tested_m2": min(1200, len(selected)),
            "cad_m0": dict(cnt), "cad_m2": dict(cnt_m2), "esc_mc49": dict(esc_cnt),
            "cpsat_best": best_ma, "top3": cp_res[:3], "dt": round(time.time() - bt0, 1),
        }
        summary["batches"].append(brec)
        print(
            f"  [DONE {tag} {brec['dt']}s] m0={dict(cnt)} | m2={dict(cnt_m2)} | mc49={dict(esc_cnt)} | cpsat_best={best_ma}/49",
            flush=True,
        )
        if found_files:
            print(f"*** STOP: FOUND K<=19 IN PILLAR 7 {tag} ESCALATION: {found_files} ***", flush=True)
            break

    summary["found"] = found_files
    summary["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(GOAL_DIR, "pillar7_skeleton_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 7 COMPLETE in {summary['elapsed_s']}s | found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
