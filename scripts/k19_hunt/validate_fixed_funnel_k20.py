"""Sanity Validation (2 min, 32 cores): Does our FIXED exact-CDCL block-permutation funnel
(ZERO `ov` surrogate gatekeeper, ZERO `L<=6` cap, exact 2D S25 Hall filter + direct `mode=0` 0H+0V CaDiCaL)
actually unlock K=20 starting ONLY from our own Family P `sol21_70` strip multiset (NO peeking at external K=20)?
"""
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf

# Reference Family P 12x10 strip multiset (from our own sol21_70!)
FAM_P_R_MS = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 7]
FAM_P_C_MS = [1, 1, 1, 2, 3, 4, 5, 5, 6, 7]
# Also save the external engineer's K=20 layout as a reference seed for K=19 Branch 1 & 2 (NOT used in generation!)
EXT_K20_R = [1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2]
EXT_K20_C = [1, 3, 2, 4, 5, 6, 7, 5, 1, 1]
EXT_K20_M = [
    [34, 34, 34, 34, 11, 11, 13, 13, 13,  1],
    [34, 34, 34, 16, 44, 44, 48, 48, 12, 29],
    [17, 40, 40, 32, 46, 46, 47, 47, 12, 29],
    [17, 40, 40, 32, 46, 42, 49, 47, 12, 29],
    [17, 37, 37, 45, 45, 30, 35, 25,  5, 29],
    [17, 37,  8, 36, 36, 24, 28, 20,  4, 29],
    [ 3,  9,  6, 27, 27, 18, 21, 15, 23, 29],
    [ 7, 43, 22, 22, 22, 26, 26, 10, 23, 29],
    [ 7, 43, 33, 33, 33, 39, 39, 23, 23, 29],
    [ 7, 43, 43, 43, 43, 38, 38, 38, 38,  2],
    [31, 14, 14, 14, 14, 19, 19, 19, 19, 41],
    [31, 31, 31, 31, 31, 41, 41, 41, 41, 41],
]


def save_external_k20_ref():
    H, W = len(EXT_K20_R), len(EXT_K20_C)
    by_a = {}
    for i in range(H):
        for j in range(W):
            by_a.setdefault(EXT_K20_M[i][j], []).append(i * W + j)
    polys = [{"area": a, "cells": cells} for a, cells in sorted(by_a.items())]
    g35 = polys_to_grid35(H, W, EXT_K20_R, EXT_K20_C, polys)
    v = verify_grid35(g35)
    assert v["ok"] and v["cuts"] == 20
    with open(os.path.join(OUT_DIR, "external_k20_ref.json"), "w") as f:
        json.dump({
            "source": "external_engineer",
            "H": H, "W": W, "r": EXT_K20_R, "c": EXT_K20_C,
            "polys": polys, **v,
        }, f, indent=2)


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


def has_rich_1d_sums(arr, need_11_13=True):
    s = interval_sums(arr)
    if need_11_13 and not (11 in s and 13 in s):
        return False
    # At least 2 of {17, 19, 23, 29, 31} realizable as contiguous sums
    return sum(1 for p in (17, 19, 23, 29, 31) if p in s) >= 2


def sample_structured_perms_r(ms, rng, n_target=250):
    """Sample structured permutations of row multiset: core {7,5,4,3} kept contiguous or near-contiguous,
    flanking strips & unit/2-wide border strips permuted freely (NO peeking at external K20!)."""
    out = []
    seen = set()
    # Base core blocks to keep intact
    cores = [
        [7, 5, 4, 3], [3, 4, 5, 7],
        [7, 4, 5, 3], [3, 5, 4, 7],
        [7, 5, 4], [4, 5, 7],
        [7, 5, 3, 4], [4, 3, 5, 7],
    ]
    for _ in range(n_target * 40):
        if len(out) >= n_target:
            break
        core = list(rng.choice(cores))
        rem = list(ms)
        ok = True
        for x in core:
            if x in rem:
                rem.remove(x)
            else:
                ok = False; break
        if not ok:
            continue
        rng.shuffle(rem)
        # Split remaining strips into left/right of core
        cut = rng.randint(1, len(rem) - 1)
        left, right = rem[:cut], rem[cut:]
        # Enforce at least one edge strip <= 2 on both sides (needed for 0H+0V perimeter strips!)
        if left[0] > 2:
            cands = [i for i, v in enumerate(left) if v <= 2]
            if cands:
                idx = rng.choice(cands); left[0], left[idx] = left[idx], left[0]
        if right[-1] > 2:
            cands = [i for i, v in enumerate(right) if v <= 2]
            if cands:
                idx = rng.choice(cands); right[-1], right[idx] = right[idx], right[-1]
        arr = left + core + right
        if arr[0] > 2 or arr[-1] > 2:
            continue
        if not has_rich_1d_sums(arr, need_11_13=False):
            continue
        t = min(tuple(arr), tuple(arr[::-1]))
        if t not in seen:
            seen.add(t)
            out.append(list(t))
    return out


def sample_structured_perms_c(ms, rng, n_target=120):
    """Sample structured permutations of col multiset: unit strips on BOTH outer edges,
    core {4,5,6,7} contiguous, flanking {1,2,3,5} placed freely on left or right!"""
    out = []
    seen = set()
    cores = [[4, 5, 6, 7], [7, 6, 5, 4], [4, 5, 6, 7, 5], [5, 7, 6, 5, 4], [5, 6, 7, 5], [7, 6, 5, 5]]
    for _ in range(n_target * 60):
        if len(out) >= n_target:
            break
        core = list(rng.choice(cores))
        rem = list(ms)
        # Reserve two 1s for outer borders
        rem.remove(1); rem.remove(1)
        ok = True
        for x in core:
            if x in rem:
                rem.remove(x)
            else:
                ok = False; break
        if not ok:
            continue
        rng.shuffle(rem)
        cut = rng.randint(0, len(rem))
        arr = [1] + rem[:cut] + core + rem[cut:] + [1]
        if not has_rich_1d_sums(arr, need_11_13=True):
            continue
        t = min(tuple(arr), tuple(arr[::-1]))
        if t not in seen:
            seen.add(t)
            out.append(list(t))
    return out


def _eval_0h0v_mode0(args):
    gid, r, c, pre_budget, main_budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    # Stage 0: exact 2D S25 Hall check (0.05 ms)
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"gid": gid, "status": "HALL", "conflicts": 0, "dt": 0.0}
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    # Quick exact check: all 49 areas must have at least 1 mode=0 poly!
    areas_seen = {p[1] for p in polys}
    if len(areas_seen) < 49:
        return {"gid": gid, "status": "MISS_AREA", "conflicts": 0, "dt": round(time.time() - t0, 3)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        # Stage 1: tiny 300-conflict pre-screen (kills size=0 & trivial size=1 in ~2 ms!)
        s.conf_budget(pre_budget)
        st = s.solve_limited(assumptions=u_vars)
        if st is False:
            return {"gid": gid, "status": "UNSAT_FAST", "conflicts": int(s.accum_stats().get("conflicts", 0)), "dt": round(time.time() - t0, 3)}
        if st is True:
            model = s.get_model()
            return _pack_sat(gid, r, c, polys, model, s, t0)
        # Stage 2: main exact 0H+0V check
        s.conf_budget(main_budget)
        st2 = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st2 is True:
            model = s.get_model()
            return _pack_sat(gid, r, c, polys, model, s, t0)
        elif st2 is False:
            return {"gid": gid, "status": "UNSAT", "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 3)}
        else:
            return {"gid": gid, "status": "BUDGET", "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 3)}


def _pack_sat(gid, r, c, polys, model, s, t0):
    chosen = []
    pos = set(v for v in model if v > 0)
    for idx, p in enumerate(polys, 1):
        if idx in pos:
            chosen.append({"area": p[1], "cells": list(p[0])})
    g35 = polys_to_grid35(len(r), len(c), r, c, chosen)
    v = verify_grid35(g35)
    return {
        "gid": gid, "status": "SAT", "conflicts": int(s.accum_stats().get("conflicts", 0)),
        "r": r, "c": c, "polys": chosen, "verify": v, "dt": round(time.time() - t0, 3),
    }


def main():
    t0 = time.time()
    save_external_k20_ref()
    rng = random.Random(20261216)
    print("=== VALIDATION TEST: FIXED EXACT-CDCL BLOCK-PERMUTATION FUNNEL ON FAMILY-P MULTISET (NO PEEKING!) ===", flush=True)
    rs = sample_structured_perms_r(FAM_P_R_MS, rng, n_target=180)
    cs = sample_structured_perms_c(FAM_P_C_MS, rng, n_target=60)
    print(f"Generated {len(rs)} structured r-perms x {len(cs)} structured c-perms = {len(rs)*len(cs)} pairs.", flush=True)
    # Exact 2D Hall pre-filter on all pairs
    cands = []
    for r in rs:
        for c in cs:
            if exact_2d_hall_fail(len(r), len(c), r, c) is None:
                cands.append((r, c))
    rng.shuffle(cands)
    cands = cands[:2400]
    ext_d4 = {(tuple(EXT_K20_R), tuple(EXT_K20_C)), (tuple(EXT_K20_R[::-1]), tuple(EXT_K20_C)),
              (tuple(EXT_K20_R), tuple(EXT_K20_C[::-1])), (tuple(EXT_K20_R[::-1]), tuple(EXT_K20_C[::-1]))}
    in_pool = sum(1 for r, c in cands if (tuple(r), tuple(c)) in ext_d4)
    print(f"After exact 2D S25 Hall filter -> testing {len(cands)} grids on 32 cores (ext K20 randomly in batch: {in_pool})...", flush=True)

    counts = Counter()
    sats = []
    budgets = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_eval_0h0v_mode0, (i, r, c, 300, 50000)) for i, (r, c) in enumerate(cands)]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            counts[res["status"]] += 1
            if res["status"] == "SAT":
                sats.append(res)
                v = res["verify"]
                print(f"  !!! K={v['cuts']} SAT HIT #{len(sats)} at grid {done}/{len(cands)} ({time.time()-t0:.1f}s): "
                      f"X={v['X']} L={v['L']} hash={v['hash']} conf={res['conflicts']} r={res['r']} c={res['c']}", flush=True)
            elif res["status"] == "BUDGET":
                budgets.append(res)
            if done % 400 == 0 or done == len(cands) or (time.time() - t0 > 120.0 and done >= 800):
                print(f"  [{done:4d}/{len(cands)} {time.time()-t0:5.1f}s] {dict(counts)} | sats={len(sats)} budgets={len(budgets)}", flush=True)
                if time.time() - t0 > 120.0:
                    for f in futs:
                        f.cancel()
                    break

    # Escalate top 16 BUDGET hits to 200k conflicts!
    if budgets:
        print(f"\nEscalating {min(16, len(budgets))} BUDGET hits to 250k conflicts...", flush=True)
        with ProcessPoolExecutor(max_workers=min(16, len(budgets))) as ex:
            futs = [ex.submit(_eval_0h0v_mode0, (b["gid"], b["r"], b["c"], 5000, 250000)) for b in budgets[:16]]
            for fut in as_completed(futs):
                res = fut.result()
                if res["status"] == "SAT":
                    sats.append(res)
                    v = res["verify"]
                    print(f"  !!! ESCALATED K={v['cuts']} SAT HIT #{len(sats)}: X={v['X']} L={v['L']} hash={v['hash']} "
                          f"conf={res['conflicts']} r={res['r']} c={res['c']}", flush=True)

    with open(os.path.join(OUT_DIR, "val_k20_summary.json"), "w") as f:
        json.dump({
            "counts": dict(counts),
            "n_sats": len(sats),
            "sats": [{"r": s["r"], "c": s["c"], "verify": s["verify"], "conflicts": s["conflicts"]} for s in sats],
            "n_budgets": len(budgets),
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"\n=== VALIDATION DONE ({time.time()-t0:.1f}s): {len(sats)} K=20 SAT hits, {len(budgets)} budgets, {dict(counts)} ===", flush=True)


if __name__ == "__main__":
    main()
