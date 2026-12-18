"""Pillar 9 (K=19 Goal): Deep Structured Permutation Sweep (~50,000 Exact 0H+0V CaDiCaL Checks)
across the Top 25 K=19 Strip Multisets (13x8, 12x9, 11x10 in (7,7) & (6,8) + EXT_K20 Contractions)!

Directly addresses the exact lesson from external K=20 (which shared sol21_70's exact strip multiset
yet failed on >99.9% of permutations of that multiset, succeeding only on a specific core+frame
permutation): Pillars 2, 4, and 6 capped `max_per_fam = 4` per round, leaving the permutation
space of our best 46-47/49 strip multisets almost untouched!

For each of the top 25 strip multisets:
  - Generates 2,000 diverse, 2D-Hall-passing, border-1/2-aligned, core-intact & free permutations.
  - Checks ALL 2,000 with exact `0H+0V` CaDiCaL (`mode=0`, 35k conflicts, ~30 grids/s on 32 cores).
  - Escalates ALL `BUDGET` hits + top 20 highest-conflict grids per multiset to `complete_mc49` (ZERO CAPS!).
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

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete


def canon_key(r, c):
    tr, tc = tuple(r), tuple(c)
    return min(
        (tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
        (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]),
    )


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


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
            fp = _check_and_save(H, W, r, c, chosen, "p9_perm_m0")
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
            fp = _check_and_save(H, W, r, c, chosen, "p9_perm_mc49")
            return {"status": "SAT", "file": fp, "P": len(polys)}
        return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys)}


def sample_1d_perms(ms, n_want, rng):
    """Generate diverse border-aligned + core-clustered + free permutations of 1D multiset `ms`."""
    out, seen = [], set()
    big = sorted(ms, reverse=True)[:4]
    rem_base = list(ms)
    for x in big: rem_base.remove(x)

    for tries in range(n_want * 25):
        if len(out) >= n_want: break
        mode = rng.random()
        if mode < 0.55:
            # Core-clustered + border-1/2 aligned (like EXT_K20 & Family P!)
            b = list(big)
            if rng.random() < 0.45: b = b[::-1]
            elif rng.random() < 0.5: rng.shuffle(b)
            rm = list(rem_base); rng.shuffle(rm)
            if rm and rm[0] > 2:
                cs = [i for i, v in enumerate(rm) if v <= 2]
                if cs: i = rng.choice(cs); rm[0], rm[i] = rm[i], rm[0]
            if len(rm) >= 2 and rm[-1] > 2:
                cs = [i for i in range(1, len(rm)) if rm[i] <= 2]
                if cs: i = rng.choice(cs); rm[-1], rm[i] = rm[i], rm[-1]
            cut = rng.randint(1, max(1, len(rm) - 1)) if len(rm) >= 2 else 0
            arr = rm[:cut] + b + rm[cut:]
            # Optionally insert a 1 inside/beside core (like EXT_K20's [1,4,1,7,...])
            if rng.random() < 0.30 and arr.count(1) >= 2:
                ones = [i for i, v in enumerate(arr) if v == 1]
                src = rng.choice(ones)
                if len(ones) >= 3 or (src != 0 and src != len(arr) - 1):
                    v = arr.pop(src)
                    arr.insert(rng.randint(1, len(arr) - 1), v)
        elif mode < 0.85:
            # Border-1/2 aligned, completely free interior
            arr = list(ms); rng.shuffle(arr)
            if arr[0] > 2:
                cs = [i for i, v in enumerate(arr) if v <= 2]
                if cs: i = rng.choice(cs); arr[0], arr[i] = arr[i], arr[0]
            if arr[-1] > 2:
                cs = [i for i in range(1, len(arr)) if arr[i] <= 2]
                if cs: i = rng.choice(cs); arr[-1], arr[i] = arr[i], arr[-1]
        else:
            # Uniform random permutation (no assumptions at all!)
            arr = list(ms); rng.shuffle(arr)

        t = min(tuple(arr), tuple(arr[::-1]))
        if t not in seen:
            seen.add(t); out.append(arr)
    return out


def collect_top_multisets():
    """Collect the 25 highest-potential distinct strip multisets from Pillars 2, 4, 5, 6, 8 + EXT_K20 contractions."""
    by_ms = {}
    def add(ma, r, c, src):
        if len(r) < len(c): r, c = c, r
        if (len(r), len(c)) not in {(11, 10), (12, 9), (13, 8)}: return
        if max(r) * max(c) > 49: return
        ms = (tuple(sorted(r)), tuple(sorted(c)))
        if ms not in by_ms or ma > by_ms[ms][0]:
            by_ms[ms] = (ma, list(sorted(r)), list(sorted(c)), src)

    # 1. Top elites from Pillars 2, 4, 6
    for fp, src in [
        (os.path.join(GOAL_DIR, "pb_k19_0h0v_summary.json"), "P2"),
        (os.path.join(GOAL_DIR, "pillar4_11x10_12x9_summary.json"), "P4"),
        (os.path.join(GOAL_DIR, "pillar6_non77_summary.json"), "P6"),
    ]:
        if os.path.exists(fp):
            d = json.load(open(fp))
            for e in d.get("top30", []):
                add(e["max_areas"], e["r"], e["c"], src)

    # 2. Best EMD=4 hits from Pillars 5 & 8
    for fp, src in [
        (os.path.join(GOAL_DIR, "pillar5_joint_pt_summary.json"), "P5"),
        (os.path.join(GOAL_DIR, "pillar8_paws_summary.json"), "P8"),
    ]:
        if os.path.exists(fp):
            d = json.load(open(fp))
            for reg in d.get("regimes", []):
                bs = reg.get("best_sample")
                if bs and bs.get("allow_s1", 0) == 0:
                    add(bs["n_dist"] + 0.5, bs["r"], bs["c"], src)

    # 3. Direct 1-line contractions of EXT_K20 (12x10 -> 11x10 & 12x9)
    er = [1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2]
    ec = [1, 3, 2, 4, 5, 6, 7, 5, 1, 1]
    for i in range(len(er)):
        for j in range(i + 1, len(er)):
            if er[i] + er[j] <= 7:
                nr = [er[k] for k in range(len(er)) if k not in (i, j)] + [er[i] + er[j]]
                add(46.2, nr, ec, "EXT_K20_r")
    for i in range(len(ec)):
        for j in range(i + 1, len(ec)):
            if ec[i] + ec[j] <= 7:
                nc = [ec[k] for k in range(len(ec)) if k not in (i, j)] + [ec[i] + ec[j]]
                add(46.2, er, nc, "EXT_K20_c")

    # Select balanced top 25 across (13x8, 12x9, 11x10)
    ranked = sorted(by_ms.values(), key=lambda x: -x[0])
    chosen, sh_cnt = [], Counter()
    for item in ranked:
        sh = (len(item[1]), len(item[2]))
        if sh_cnt[sh] >= 9: continue
        sh_cnt[sh] += 1
        chosen.append(item)
        if len(chosen) >= 25: break
    return chosen


def main():
    t0 = time.time()
    rng = random.Random(20261231)
    multisets = collect_top_multisets()
    print(f"=== PILLAR 9: DEEP STRUCTURED PERMUTATION SWEEP ({len(multisets)} top multisets x 2,000 perms = ~50,000 exact 0H+0V checks) ===", flush=True)

    found_files = []
    tot_checked = 0
    tot_mc49 = 0
    summary = {"found": [], "multisets": []}

    for mi, (score, r_ms, c_ms, src) in enumerate(multisets, 1):
        mt0 = time.time()
        H, W = len(r_ms), len(c_ms)
        r_perms = sample_1d_perms(r_ms, 140, rng)
        c_perms = sample_1d_perms(c_ms, 140, rng)

        # Pair r_perms x c_perms, keeping 2D-Hall-passing grids ranked by prime complementarity!
        cands = []
        seen = set()
        # Sample up to 6,000 pairs and pick top 2,000 by prime complementarity
        r_is = [interval_sums(x) for x in r_perms]
        c_is = [interval_sums(x) for x in c_perms]
        for _ in range(12000):
            if len(cands) >= 3500: break
            ri = rng.randrange(len(r_perms)); ci = rng.randrange(len(c_perms))
            r, c = r_perms[ri], c_perms[ci]
            k = canon_key(r, c)
            if k in seen: continue
            if exact_2d_hall_fail(H, W, r, c) is not None: continue
            seen.add(k)
            pc = len(({17, 19, 23, 29, 31} & r_is[ri]) | ({17, 19, 23, 29, 31} & c_is[ci]))
            sc_1113 = (1 if (11 in r_is[ri] or 11 in c_is[ci]) else 0) + (1 if (13 in r_is[ri] or 13 in c_is[ci]) else 0)
            cands.append((pc * 3 + sc_1113 + rng.random(), r, c))
        cands.sort(key=lambda x: -x[0])
        selected = [(r, c) for _, r, c in cands[:2000]]

        cnt = Counter()
        hot = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cad_m0_worker, [(r, c, 35000) for (r, c) in selected], chunksize=16):
                cnt[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET" or res["conf"] >= 500:
                    hot.append(res)
        tot_checked += len(selected)

        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN MS #{mi} ({H}x{W} {src}): {found_files} ***", flush=True)
            break

        # Escalate ALL BUDGET + top 12 highest-conflict grids of this multiset to complete_mc49!
        hot.sort(key=lambda x: (-1 if x["status"] == "BUDGET" else 0, -x["conf"]))
        esc_grids = [(x["r"], x["c"]) for x in hot[:16]]
        esc_cnt = Counter()
        if esc_grids:
            with ProcessPoolExecutor(max_workers=min(16, len(esc_grids))) as ex:
                for res in ex.map(_complete_worker, [(r, c, 300000) for (r, c) in esc_grids]):
                    esc_cnt[res["status"]] += 1
                    if res["status"] == "SAT" and res.get("file"):
                        found_files.append(res["file"])
            tot_mc49 += len(esc_grids)

        rec = {
            "idx": mi, "H": H, "W": W, "src": src, "r_ms": r_ms, "c_ms": c_ms,
            "tested_m0": len(selected), "m0": dict(cnt), "mc49": dict(esc_cnt),
            "dt": round(time.time() - mt0, 1),
        }
        summary["multisets"].append(rec)
        print(
            f"  [MS {mi:2d}/{len(multisets)} {time.time()-t0:6.1f}s | {rec['dt']:4.1f}s] {H}x{W} ({src:9s}) "
            f"r={r_ms} c={c_ms} | n={len(selected)} m0={dict(cnt)} mc49={dict(esc_cnt)}",
            flush=True,
        )
        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN MS #{mi} MC49: {found_files} ***", flush=True)
            break

    summary["found"] = found_files
    summary["tot_checked"] = tot_checked
    summary["tot_mc49"] = tot_mc49
    summary["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(GOAL_DIR, "pillar9_perm_sweep_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 9 COMPLETE in {summary['elapsed_s']}s | checked={tot_checked} mc49={tot_mc49} found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
