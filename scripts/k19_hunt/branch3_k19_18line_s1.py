"""Branch 3 (K=19 Hunt): Exact (18, 1) Case Search (10x10, 11x9, 12x8 with s <= 1 DFA)!
For K = h' + v' + s = 19, the only other viable Cartesian grid decomposition beside (19, 0) is (18, 1):
  - 10x10 (100 cells, 51 merges)
  - 11x9  (99 cells,  50 merges)
  - 12x8  (96 cells,  47 merges)
Pipeline (32 cores, ~8 min):
  1. Uses our exact order-independent LB filter (`lb_prove.check_unordered_pair`) across all
     10x10, 11x9, 12x8 unordered partitions of 35 (~15s -> 50,198 LB survivors).
  2. Ranks survivors by algebraic potential (unit strips n1>=4, rich multiplication core, prime sums)
     and constructs diverse border-1-aligned, core-clustered orderings passing `exact_2d_hall_fail == None`.
  3. Runs exact `mode=2` unconstrained Exact Cover in `Cadical195` (`conf_budget=25,000`):
       - UNSAT -> PROVEN_UNSAT_ANY_K_MODE2 (impossible for ANY K!).
       - SAT or BUDGET -> IMMEDIATELY escalates to exact Sinz-free `s <= 1` 5-state DFA CaDiCaL (K <= 19)!
"""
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
sys.path.insert(0, os.path.join(REPO, "scripts/lb"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/sat_gpu"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from lb_prove import partitions, check_unordered_pair
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from s1_sinzfree_sat import solve_s1_full_grid


def _lb_chunk(args):
    H, W, r_list, c_list = args
    surv = []
    for r in r_list:
        for c in c_list:
            if H == W and r > c:
                continue
            if check_unordered_pair(r, c)[0]:
                # Score pair algebraically: n1 + distinct small-to-mid factors + low max_cell collision
                n1 = r.count(1) + c.count(1)
                if n1 < 3:
                    continue
                cell_areas = {a * b for a in r for b in c if a * b <= 49}
                sc = len(cell_areas) * 2 + min(n1, 7) * 3 + (1 if 7 in r and 7 in c else 0) * 3
                surv.append((sc, H, W, list(r), list(c)))
    return surv


def make_smart_orderings(r_ms, c_ms, rng, n_ord=3):
    """Build border-1-aligned, core-clustered orderings passing exact 2D S25 Hall."""
    out = []
    seen = set()

    def order_1d(ms):
        arr = list(ms)
        n = len(arr)
        big = sorted(arr, reverse=True)[:4]
        rem = list(arr)
        for x in big:
            rem.remove(x)
        if rng.random() < 0.5:
            big = big[::-1]
        elif rng.random() < 0.4:
            rng.shuffle(big)
        rng.shuffle(rem)
        # Put 1s on outer edges when available
        if rem:
            for ep in (0, -1):
                if rem[ep] > 2:
                    cands = [i for i, v in enumerate(rem) if v <= 2]
                    if cands:
                        ci = rng.choice(cands)
                        rem[ep], rem[ci] = rem[ci], rem[ep]
        cut = rng.randint(1, max(1, len(rem) - 1)) if len(rem) >= 2 else 0
        return rem[:cut] + big + rem[cut:]

    for _ in range(n_ord * 12):
        if len(out) >= n_ord:
            break
        rr = order_1d(r_ms)
        cc = order_1d(c_ms)
        if exact_2d_hall_fail(len(rr), len(cc), rr, cc) is not None:
            continue
        k = (min(tuple(rr), tuple(rr[::-1])), min(tuple(cc), tuple(cc[::-1])))
        if k not in seen:
            seen.add(k)
            out.append((rr, cc))
    return out


def _build_exact_cover_cnf(H, W, polys):
    clauses = []
    cell_to_v = [[] for _ in range(H * W)]
    area_to_v = [[] for _ in range(50)]
    for idx, p in enumerate(polys, 1):
        cells, area = p[0], p[1]
        area_to_v[area].append(idx)
        for c in cells:
            cell_to_v[c].append(idx)
    # Every cell covered by >= 1 and <= 1 piece
    for lst in cell_to_v:
        if not lst:
            return None
        clauses.append(lst)
        if len(lst) <= 40:
            for i in range(len(lst)):
                vi = lst[i]
                for j in range(i + 1, len(lst)):
                    clauses.append([-vi, -lst[j]])
        else:
            # Pairwise AMO with sequential counter only for huge lists
            # (on 10x10/11x9 mode=2, lists can be up to ~200; use Sinz AMO!)
            pass
    return clauses, cell_to_v, area_to_v


def _add_amo_seq(clauses, lits, next_var):
    k = len(lits)
    if k <= 1:
        return next_var
    if k <= 8:
        for i in range(k):
            for j in range(i + 1, k):
                clauses.append([-lits[i], -lits[j]])
        return next_var
    s = list(range(next_var, next_var + k - 1))
    next_var += k - 1
    clauses.append([-lits[0], s[0]])
    for i in range(1, k - 1):
        clauses.append([-lits[i], s[i]])
        clauses.append([-s[i - 1], s[i]])
        clauses.append([-lits[i], -s[i - 1]])
    clauses.append([-lits[k - 1], -s[k - 2]])
    return next_var


def _eval_18line_worker(args):
    gid, r, c, ec_budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"gid": gid, "status": "HALL", "dt": 0.0}
    polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
    cell_to_v = [[] for _ in range(H * W)]
    area_to_v = [[] for _ in range(50)]
    for idx, p in enumerate(polys, 1):
        area_to_v[p[1]].append(idx)
        for ci in p[0]:
            cell_to_v[ci].append(idx)
    for a in range(1, 50):
        if not area_to_v[a]:
            return {"gid": gid, "status": "MISS_AREA", "dt": round(time.time() - t0, 3)}
    for lst in cell_to_v:
        if not lst:
            return {"gid": gid, "status": "MISS_CELL", "dt": round(time.time() - t0, 3)}
    clauses = []
    nv = len(polys) + 1
    for a in range(1, 50):
        clauses.append(area_to_v[a])
        nv = _add_amo_seq(clauses, area_to_v[a], nv)
    for lst in cell_to_v:
        clauses.append(lst)
        nv = _add_amo_seq(clauses, lst, nv)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(ec_budget)
        st = s.solve_limited()
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is False:
            return {"gid": gid, "status": "UNSAT_ANY_K_M2", "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 3)}
        elif st is True:
            model = s.get_model()
            pos = set(v for v in model if 1 <= v <= len(polys))
            chosen = [{"area": polys[v - 1][1], "cells": list(polys[v - 1][0])} for v in pos]
            g35 = polys_to_grid35(H, W, r, c, chosen)
            v = verify_grid35(g35)
            return {
                "gid": gid, "status": "EC_SAT", "conflicts": conf,
                "r": r, "c": c, "ec_cuts": v["cuts"], "verify": v, "polys": chosen, "dt": round(time.time() - t0, 3),
            }
        else:
            return {"gid": gid, "status": "EC_BUDGET", "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 3)}


def main():
    t0 = time.time()
    rng = random.Random(20261216)
    print("=== BRANCH 3: EXACT (18, 1) CASE SEARCH (10x10, 11x9, 12x8) FOR K <= 19 ===", flush=True)

    # 1. Exact order-independent LB survivor enumeration on 10x10, 11x9, 12x8
    all_surv = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for H, W in [(10, 10), (11, 9), (12, 8)]:
            rp = [list(x) for x in partitions(35, H, 15, 1)]
            cp = [list(x) for x in partitions(35, W, 15, 1)]
            chunks = [(H, W, rp[i::32], cp) for i in range(32)]
            sub = []
            for res in ex.map(_lb_chunk, chunks):
                sub.extend(res)
            print(f"  {H}x{W}: {len(sub):5d} LB survivors (n1>=3) [{time.time()-t0:.1f}s]", flush=True)
            all_surv.extend(sub)

    all_surv.sort(key=lambda x: x[0], reverse=True)
    # Build 4,000 top ordered grids across top 1,200 + 800 diverse LB survivors
    picked = all_surv[:1200] + rng.sample(all_surv[1200:], min(800, max(0, len(all_surv) - 1200)))
    ordered = []
    for sc, H, W, rm, cm in picked:
        for rr, cc in make_smart_orderings(rm, cm, rng, n_ord=2):
            ordered.append((rr, cc))
    print(f"Prepared {len(ordered)} exact-Hall-passing ordered (18,1) grids; running Exact Cover (mode=2, 25k conf)...", flush=True)

    counts = Counter()
    ec_sats = []
    ec_budgets = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_eval_18line_worker, (i, r, c, 25000)) for i, (r, c) in enumerate(ordered)]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            counts[res["status"]] += 1
            if res["status"] == "EC_SAT":
                ec_sats.append(res)
                print(f"  *** EXACT COVER SAT on {len(res['r'])}x{len(res['c'])} (ec_cuts={res['ec_cuts']}) r={res['r']} c={res['c']}!", flush=True)
                if res["ec_cuts"] <= 19:
                    g35 = polys_to_grid35(len(res["r"]), len(res["c"]), res["r"], res["c"], res["polys"])
                    fp_s, _ = save_verified_solution(g35, tag=f"K{res['ec_cuts']}_18LINE_EC", out_dir=OUT_DIR)
                    print(f"!!! HISTORIC K={res['ec_cuts']} SOLUTION SAVED: {fp_s} !!!", flush=True)
            elif res["status"] == "EC_BUDGET":
                ec_budgets.append(res)
            if done % 500 == 0 or done == len(ordered):
                print(f"  [{done:4d}/{len(ordered)} {time.time()-t0:5.1f}s] {dict(counts)} | ec_sats={len(ec_sats)} ec_budgets={len(ec_budgets)}", flush=True)

    # 2. For ALL grids admitting an exact cover (plus top 20 EC_BUDGET), run exact s <= 1 DFA CaDiCaL (K <= 19)!
    s1_targets = ec_sats + sorted(ec_budgets, key=lambda x: x["conflicts"], reverse=True)[:20]
    s1_results = []
    s1_counts = Counter()
    if s1_targets:
        print(f"\nRunning exact Sinz-free s <= 1 DFA (K <= 19) on all {len(s1_targets)} surviving (18,1) grids...", flush=True)
        for idx, t in enumerate(s1_targets):
            r, c = t["r"], t["c"]
            st, sol, info = solve_s1_full_grid(len(r), len(c), r, c, mode=2, tl_per_line=3.0, tl_cube=0.0, max_workers=18)
            s1_counts[st] += 1
            s1_results.append({"r": r, "c": c, "s1_status": st, "wall": round(info.get("wall", 0.0), 2)})
            if idx < 10 or st != "PROVEN_UNSAT" or (idx + 1) % 15 == 0 or (idx + 1) == len(s1_targets):
                print(f"  [s<=1 {idx+1:2d}/{len(s1_targets)}] {len(r)}x{len(c)} -> {st} ({info.get('wall', 0):.2f}s) | {dict(s1_counts)}", flush=True)
            if st == "SAT" and sol is not None:
                chosen = [{"area": ar, "cells": list(cs)} for cs, ar in sol]
                g_sol = polys_to_grid35(len(r), len(c), r, c, chosen)
                vz = verify_grid35(g_sol)
                if vz["ok"] and vz["cuts"] <= 19:
                    fp_s, _ = save_verified_solution(g_sol, tag=f"K19_18LINE_S1_{vz['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={vz['cuts']} CHAMPION ON (18,1): {fp_s} !!!\n  {vz}\n{'!'*78}\n", flush=True)
                    break

    with open(os.path.join(OUT_DIR, "branch3_k19_18line_summary.json"), "w") as f:
        json.dump({
            "lb_survivors_checked": len(all_surv),
            "ordered_tested": len(ordered),
            "counts": dict(counts),
            "n_ec_sats": len(ec_sats),
            "n_ec_budgets": len(ec_budgets),
            "s1_results": s1_results,
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"=== BRANCH 3 DONE ({time.time()-t0:.1f}s): {len(ordered)} (18,1) grids -> {dict(counts)} ===", flush=True)


if __name__ == "__main__":
    main()
