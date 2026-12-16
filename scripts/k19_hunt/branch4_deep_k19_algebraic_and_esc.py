"""Branch 4 (K=19 Deep Finale):
1. Deep 1,000,000-conflict escalation (`mode=0` and `mode=2`) on the Top-20 hardest 19-line 0H+0V
   grids from Branch 2 (resolving the 300k-conflict Round-16 survivor cleanly!).
2. Targeted Algebraic-Template K=19 (11x10 & 12x9) Sweep WITHOUT conflict-maximization drift:
   - Explicitly locks the exact algebraic architecture that unlocked K=20:
     * Outer unit strips (`c[0]=1, c[-1]=1`) for 0H+0V perimeter prime rectangles,
     * Guillotine bottom strip `[1, 2]` (35x3 = 105) paired with a vertical spine `x | 35-x`
       (killing 2 primes as L-shapes + 2 rectangles in 1 extra cut!),
     * Contiguous 4-factor multiplication core (`{7,6,5,4}` or `{8,6,5,4}` or `{7,5,4,3}`),
     * Dual `{11, 13}` super-columns + >= 2 large primes in `{17, 19, 23, 29, 31}` as 1D sums,
     * Exact 2D S25 Hall filter + direct exact `mode=0` 0H+0V CaDiCaL (`100k` conflicts)!
   - Plus exhaustive 1-line contractions + 1-step algebraic rebalancings of the external K=20 grid.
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

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf

EXT_R = [1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2]
EXT_C = [1, 3, 2, 4, 5, 6, 7, 5, 1, 1]


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


def canon_key(r, c):
    tr, tc = tuple(r), tuple(c)
    return min(
        (tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
        (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]),
    )


def _solve_0h0v(args):
    tag, r, c, mode, conf_budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"tag": tag, "status": "HALL", "conflicts": 0, "dt": 0.0}
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    if len({p[1] for p in polys}) < 49:
        return {"tag": tag, "status": "MISS_AREA", "conflicts": 0, "dt": round(time.time() - t0, 3)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(conf_budget)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = s.get_model()
            pos = set(v for v in model if 1 <= v <= len(polys))
            chosen = [{"area": polys[v - 1][1], "cells": list(polys[v - 1][0])} for v in pos]
            g35 = polys_to_grid35(H, W, r, c, chosen)
            v = verify_grid35(g35)
            return {
                "tag": tag, "status": "SAT", "conflicts": conf, "r": r, "c": c,
                "mode": mode, "n_p": len(polys), "polys": chosen, "verify": v, "dt": round(time.time() - t0, 2),
            }
        elif st is False:
            return {
                "tag": tag, "status": "UNSAT", "conflicts": conf, "r": r, "c": c,
                "mode": mode, "n_p": len(polys), "dt": round(time.time() - t0, 2),
            }
        else:
            return {
                "tag": tag, "status": "BUDGET", "conflicts": conf, "r": r, "c": c,
                "mode": mode, "n_p": len(polys), "dt": round(time.time() - t0, 2),
            }


def generate_targeted_algebraic_k19(rng, target_n=1200):
    """Build strictly algebra-aligned 11x10 & 12x9 K=19 grids:
      - Part A: ALL 1-line contractions + 1-step rebalancings of external K=20 grid,
      - Part B: Guillotine [1, 2] bottom strip + vertical spine x | (35-x) + outer 1s +
                4-factor multiplication core ({7,6,5,4} / {8,6,5,4} / {7,5,4,3}) + {11, 13} sums!
    """
    out = []
    seen = set()

    def add(tag, r, c):
        if len(r) < len(c):
            r, c = c, r
        H, W = len(r), len(c)
        if (H, W) not in ((11, 10), (12, 9)):
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) * max(c) > 49:
            return
        if exact_2d_hall_fail(H, W, r, c) is not None:
            return
        k = canon_key(r, c)
        if k not in seen:
            seen.add(k)
            out.append((tag, list(r), list(c)))

    # Part A: External K=20 contractions + single-step shifts/swaps preserving the core!
    base_contr = []
    for i in range(len(EXT_R) - 1):
        nr = EXT_R[:i] + [EXT_R[i] + EXT_R[i + 1]] + EXT_R[i + 2:]
        base_contr.append((nr, list(EXT_C)))
        add("ext_c_r", nr, EXT_C)
    for j in range(len(EXT_C) - 1):
        nc = EXT_C[:j] + [EXT_C[j] + EXT_C[j + 1]] + EXT_C[j + 2:]
        base_contr.append((list(EXT_R), nc))
        add("ext_c_c", EXT_R, nc)
    # 1-step +-1 shifts and swaps around every contraction
    for br, bc in base_contr:
        for i in range(len(br)):
            for j in range(len(br)):
                if i != j and br[i] > 1 and br[j] < 8:
                    nr = list(br); nr[i] -= 1; nr[j] += 1
                    add("ext_sh_r", nr, bc)
        for i in range(len(bc)):
            for j in range(len(bc)):
                if i != j and bc[i] > 1 and bc[j] < 8:
                    nc = list(bc); nc[i] -= 1; nc[j] += 1
                    add("ext_sh_c", br, nc)

    # Part B: High-precision Guillotine [1, 2] + Spine + Multiplication Core templates!
    # Curated core column templates (width 10 or 9, outer 1s, rich {4,5,6,7} or {3,4,5,6,8}, dual {11,13})
    c_templates_10 = [
        [1, 3, 2, 4, 5, 6, 7, 5, 1, 1],  # K=20 exact col vector!
        [1, 1, 5, 7, 6, 5, 4, 3, 2, 1],
        [1, 2, 3, 4, 5, 6, 7, 5, 1, 1],
        [1, 4, 2, 3, 5, 6, 7, 5, 1, 1],
        [1, 3, 4, 2, 5, 6, 7, 5, 1, 1],
        [1, 2, 4, 5, 6, 7, 5, 3, 1, 1],
        [1, 3, 5, 4, 6, 7, 5, 2, 1, 1],
        [1, 1, 4, 5, 6, 7, 5, 3, 2, 1],
        [1, 2, 3, 5, 6, 8, 5, 3, 1, 1],  # max=8 regime (with r max<=6)
        [1, 3, 2, 5, 6, 8, 4, 4, 1, 1],
        [1, 2, 4, 5, 6, 8, 4, 3, 1, 1],
        [1, 1, 5, 6, 8, 5, 4, 3, 1, 1],
    ]
    c_templates_9 = [
        [1, 5, 4, 5, 6, 7, 5, 1, 1],  # sum=35! (1+5+4+5=15 | 6+7+5+1+1=20 spine!)
        [1, 4, 5, 5, 6, 7, 5, 1, 1],
        [1, 3, 6, 5, 6, 7, 5, 1, 1],
        [1, 2, 5, 4, 6, 7, 5, 4, 1],
        [1, 5, 3, 6, 7, 5, 4, 3, 1],
        [1, 4, 5, 6, 7, 5, 4, 2, 1],
        [1, 3, 5, 6, 7, 5, 4, 3, 1],
        [1, 5, 4, 6, 7, 5, 4, 2, 1],
        [1, 4, 5, 6, 8, 5, 4, 1, 1],  # max=8 regime!
        [1, 3, 6, 5, 8, 6, 4, 1, 1],
        [1, 5, 5, 6, 8, 4, 4, 1, 1],
    ]
    assert all(sum(x) == 35 and len(x) == 10 for x in c_templates_10)
    assert all(sum(x) == 35 and len(x) == 9 for x in c_templates_9)

    def make_r_guillotine(H, max_r):
        # Construct r ending in [1, 2] (or [2, 1] or [1, 1]) with a contiguous mult core and prime sums!
        tail = rng.choice([[1, 2], [1, 2], [2, 1], [1, 1]])
        rem_h = H - len(tail)
        rem_s = 35 - sum(tail)
        cores = ([7, 5, 4, 3], [7, 4, 5, 3], [5, 4, 3, 2], [6, 5, 4, 3]) if max_r >= 7 else ([6, 5, 4, 3], [6, 4, 5, 3], [5, 4, 3, 2])
        core = list(rng.choice(cores))
        if rng.random() < 0.5:
            core = core[::-1]
        k_rest = rem_h - len(core)
        s_rest = rem_s - sum(core)
        if k_rest <= 0 or s_rest < k_rest or s_rest > k_rest * max_r:
            return None
        rest = [1] * k_rest
        rem = s_rest - k_rest
        # Keep index 0 often at 1 (top unit border strip!)
        act = list(range(1, k_rest)) if (k_rest >= 2 and rng.random() < 0.65) else list(range(k_rest))
        if rem > len(act) * (max_r - 1):
            act = list(range(k_rest))
        if rem > len(act) * (max_r - 1):
            return None
        while rem > 0:
            idx = rng.choice(act)
            if rest[idx] < max_r:
                step = min(rem, max_r - rest[idx], rng.choice([1, 1, 2]))
                rest[idx] += step; rem -= step
        cut = rng.randint(1, max(1, k_rest - 1)) if k_rest >= 2 else 0
        rr = rest[:cut] + core + rest[cut:] + tail
        sr = interval_sums(rr)
        if sum(1 for p in (17, 19, 23, 29, 31) if p in sr) < 3:
            return None
        return rr

    for _ in range(15000):
        if len(out) >= target_n:
            break
        if rng.random() < 0.55:
            cc = list(rng.choice(c_templates_10))
            max_r = 6 if max(cc) >= 8 else 7
            rr = make_r_guillotine(11, max_r)
            if rr is not None:
                add("alg_11x10", rr, cc)
        else:
            cc = list(rng.choice(c_templates_9))
            max_r = 6 if max(cc) >= 8 else 7
            rr = make_r_guillotine(12, max_r)
            if rr is not None:
                add("alg_12x9", rr, cc)

    rng.shuffle(out)
    return out[:target_n]


def main():
    t0 = time.time()
    rng = random.Random(20261216)
    print("=== BRANCH 4: 1M-CONFLICT DEEP ESCALATION + ALGEBRAIC-TEMPLATE K=19 SWEEP ===", flush=True)

    # 1. Deep 1,000,000-conflict escalation of Top-20 Branch 2 hardest 19-line grids!
    b2 = json.load(open(os.path.join(OUT_DIR, "branch2_k19_0h0v_summary.json")))
    top20 = b2["top20_hardest"]
    print(f"Part 1: Escalating all {len(top20)} Branch-2 hardest 19-line grids to 1,000,000 conflicts (mode=0 & mode=2)...", flush=True)
    esc_tasks = []
    for idx, g in enumerate(top20):
        esc_tasks.append((f"b2_top{idx:02d}_m0", g["r"], g["c"], 0, 1000000))
        esc_tasks.append((f"b2_top{idx:02d}_m2", g["r"], g["c"], 2, 1000000))
    esc_cnt = Counter()
    sats = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_solve_0h0v, t) for t in esc_tasks]
        for fut in as_completed(futs):
            res = fut.result()
            esc_cnt[res["status"]] += 1
            if res["status"] == "SAT":
                sats.append(res)
                v = res["verify"]
                g35 = polys_to_grid35(len(res["r"]), len(res["c"]), res["r"], res["c"], res["polys"])
                fp_s, _ = save_verified_solution(g35, tag=f"K19_DEEP_ESC_{v['hash']}", out_dir=OUT_DIR)
                print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} FOUND IN 1M ESCALATION: {fp_s} !!!\n  {v}\n{'!'*78}\n", flush=True)
            elif res["status"] == "BUDGET" or res["conflicts"] > 200000:
                print(f"  [ESC] {res['tag']:12s} {res['status']:6s} conf={res['conflicts']:7d} n_p={res.get('n_p')} dt={res['dt']}s", flush=True)
    print(f"Part 1 complete ({time.time()-t0:.1f}s): {dict(esc_cnt)} | SAT={len(sats)}", flush=True)

    # 2. Targeted Algebraic-Template K=19 Sweep (1,200 grids, mode=0 @ 80k conflicts!)
    cands = generate_targeted_algebraic_k19(rng, target_n=1200)
    print(f"\nPart 2: Testing {len(cands)} targeted algebraic-template K=19 (11x10 & 12x9) grids (mode=0, 80k conf)...", flush=True)
    p2_cnt = Counter()
    p2_budgets = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_solve_0h0v, (tag, r, c, 0, 80000)) for tag, r, c in cands]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            p2_cnt[res["status"]] += 1
            if res["status"] == "SAT":
                sats.append(res)
                v = res["verify"]
                g35 = polys_to_grid35(len(res["r"]), len(res["c"]), res["r"], res["c"], res["polys"])
                fp_s, _ = save_verified_solution(g35, tag=f"K19_ALG_TPL_{v['hash']}", out_dir=OUT_DIR)
                print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} FOUND IN ALGEBRAIC SWEEP: {fp_s} !!!\n  {v}\n  r={res['r']} c={res['c']}\n{'!'*78}\n", flush=True)
            elif res["status"] == "BUDGET":
                p2_budgets.append(res)
            if done % 300 == 0 or done == len(cands):
                print(f"  [{done:4d}/{len(cands)} {time.time()-t0:5.1f}s] {dict(p2_cnt)} | budgets={len(p2_budgets)} SAT={len(sats)}", flush=True)

    if p2_budgets and not sats:
        print(f"  Escalating {min(16, len(p2_budgets))} algebraic BUDGET hits to 500k conflicts (mode=0 & mode=2)...", flush=True)
        with ProcessPoolExecutor(max_workers=32) as ex:
            efuts = []
            for b in p2_budgets[:16]:
                efuts.append(ex.submit(_solve_0h0v, (b["tag"] + "_m0", b["r"], b["c"], 0, 500000)))
                efuts.append(ex.submit(_solve_0h0v, (b["tag"] + "_m2", b["r"], b["c"], 2, 500000)))
            ec2 = Counter()
            for ef in as_completed(efuts):
                er = ef.result()
                ec2[er["status"]] += 1
                if er["status"] == "SAT":
                    sats.append(er)
                    v = er["verify"]
                    g35 = polys_to_grid35(len(er["r"]), len(er["c"]), er["r"], er["c"], er["polys"])
                    fp_s, _ = save_verified_solution(g35, tag=f"K19_ALG_ESC_{v['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} FOUND IN ALGEBRAIC ESC: {fp_s} !!!\n  {v}\n{'!'*78}\n", flush=True)
            print(f"  Algebraic escalation: {dict(ec2)}", flush=True)

    with open(os.path.join(OUT_DIR, "branch4_deep_summary.json"), "w") as f:
        json.dump({
            "part1_esc_1M": dict(esc_cnt),
            "part2_alg_tested": len(cands),
            "part2_counts": dict(p2_cnt),
            "part2_budgets": len(p2_budgets),
            "n_sats": len(sats),
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"=== BRANCH 4 DONE ({time.time()-t0:.1f}s): SAT={len(sats)} ===", flush=True)


if __name__ == "__main__":
    main()
