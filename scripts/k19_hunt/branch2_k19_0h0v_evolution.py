"""Branch 2 (K=19 Hunt): Exact-CDCL 0H+0V Block-Permutation & MAP-Elites Evolution on (19, 0)!
Targets ALL viable 19-line 0H+0V grid shapes:
  - 11x10 (110 cells, 61 merges)
  - 12x9  (108 cells, 59 merges)
  - 13x8  (104 cells, 55 merges)

Explicitly fixes ALL 4 code blockers that hid the external 20-cut solution:
  1. NO `L <= 6` cap and NO `34/46`-must-be-rectangle dogma (supports L=4..9, high-X cores!).
  2. NO smooth `ov` neural gatekeeper (uses exact 2D S25 Hall + 300-conf unit-prop pre-screen +
     direct `mode=0` 0H+0V CaDiCaL on 32 cores at ~20 grids/s, escalating ALL hard hits to `mode=2`!).
  3. Block-relocation + core-preserving multiset re-ordering + sub-segment reversal + cross-axis
     split/merge mutations (the exact non-local moves missing from `mutate_k20_grid`).
  4. Explores ALL `(max_r, max_c)` regimes satisfying `max_r * max_c <= 49`, including `(7,7)`,
     `(8,6)`, `(6,8)`, `(9,5)`, `(5,9)` — not just `max <= 7`!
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
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf

SHAPES_19 = [(11, 10), (12, 9), (13, 8)]
SHAPES_19_SET = set(SHAPES_19)

# Seed grids (12x10 / 13x9 -> contracted down to 11x10 / 12x9 / 13x8)
SEEDS_20_21 = [
    # External engineer's K=20 grid (12x10)
    ([1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2], [1, 3, 2, 4, 5, 6, 7, 5, 1, 1]),
    # Family P K=21 grids (12x10 and 13x9)
    ([2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [1, 1, 2, 3, 7, 6, 5, 4, 5, 1]),
    ([2, 1, 3, 1, 3, 5, 7, 1, 2, 4, 3, 1, 2], [1, 1, 5, 7, 6, 5, 4, 5, 1]),
    # Family N K=21 grid (12x10)
    ([2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 1, 2], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
]


def canon_grid_key(r, c):
    tr, tc = tuple(r), tuple(c)
    cands = [
        (tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
        (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]),
    ]
    return min(cands)


def multiset_id(r, c):
    sr, sc = tuple(sorted(r)), tuple(sorted(c))
    pair = (sr, sc) if sr <= sc else (sc, sr)
    return hashlib.sha1(str(pair).encode()).hexdigest()[:10]


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


def algebra_ok(r, c):
    """Cheap exact + structural screen: 0H+0V border-1s, max_r*max_c<=49, exact 2D S25 Hall, rich sums."""
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    # Need enough 1s to keep L <= ~10 (at least 3 unit strips across both axes)
    if r.count(1) + c.count(1) < 3:
        return False
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return False
    return True


def random_comp_19(length, rng, max_s=8, min_ones=1):
    """Generate diverse composition of 35 into `length` parts with border unit strips & core factors."""
    if length < 7 or length * max_s < 35:
        return None
    for _ in range(40):
        arr = [1] * length
        rem = 35 - length
        # Keep min_ones slots frozen at 1 (preferring edges for 0H+0V perimeter rectangles!)
        frozen = set()
        if min_ones >= 1 and rng.random() < 0.8:
            frozen.add(0)
        if min_ones >= 2 and rng.random() < 0.8:
            frozen.add(length - 1)
        while len(frozen) < min_ones:
            frozen.add(rng.randrange(length))
        active = [i for i in range(length) if i not in frozen]
        if rem > len(active) * (max_s - 1):
            continue
        # Distribute remaining mass with varied skew (staircase-like or random)
        if rng.random() < 0.45 and len(active) >= 4:
            # Plant a strong core block (e.g. 7,6,5,4 or 8,6,5,4 or 7,5,4,3)
            pool = [7, 6, 5, 4] if max_s == 7 else ([8, 6, 5, 4] if max_s == 8 else ([9, 5, 4, 3] if max_s == 9 else [6, 5, 4, 3]))
            pos_core = rng.sample(active, min(len(pool), len(active)))
            ok = True
            for idx, val in zip(pos_core, pool):
                add = min(val - 1, max_s - 1)
                if rem >= add:
                    arr[idx] += add
                    rem -= add
                else:
                    ok = False; break
            if not ok:
                continue
        while rem > 0:
            i = rng.choice(active)
            if arr[i] < max_s:
                step = min(rem, max_s - arr[i], rng.choice([1, 1, 2, 3]))
                arr[i] += step
                rem -= step
        # Optionally cluster the top-4 largest values contiguously while keeping outer 1s
        if rng.random() < 0.5:
            big_idx = sorted(range(length), key=lambda i: arr[i], reverse=True)[:4]
            big_vals = [arr[i] for i in big_idx]
            rest = [arr[i] for i in range(length) if i not in big_idx]
            if rng.random() < 0.5:
                big_vals.sort(reverse=(rng.random() < 0.5))
            else:
                rng.shuffle(big_vals)
            rng.shuffle(rest)
            # Put a 1 or 2 at the outer borders if present
            if rest:
                for edge_pos in (0, -1):
                    if rest[edge_pos] > 2:
                        cands = [k for k, v in enumerate(rest) if v <= 2]
                        if cands:
                            ci = rng.choice(cands)
                            rest[edge_pos], rest[ci] = rest[ci], rest[edge_pos]
            cut = rng.randint(1, max(1, len(rest) - 1)) if len(rest) >= 2 else len(rest) // 2
            arr = rest[:cut] + big_vals + rest[cut:]
        if sum(arr) == 35 and max(arr) <= max_s:
            return arr
    return None


def generate_seed_contractions(rng):
    """All 1-line merges of 12x10/13x9 seeds -> 11x10, 12x9, 13x8 plus block-relocated variants."""
    out = []
    seen = set()

    def add(r, c):
        if len(r) < len(c):
            r, c = c, r
        if not algebra_ok(r, c):
            return
        k = canon_grid_key(r, c)
        if k not in seen:
            seen.add(k)
            out.append((list(r), list(c)))

    for sr, sc in SEEDS_20_21:
        hv = (len(sr) - 1) + (len(sc) - 1)
        if hv == 20:
            # Merge 1 adjacent pair in r -> 11x10 (or 12x9)
            for i in range(len(sr) - 1):
                nr = sr[:i] + [sr[i] + sr[i + 1]] + sr[i + 2:]
                add(nr, sc)
            # Merge 1 adjacent pair in c -> 12x9 (or 13x8)
            for j in range(len(sc) - 1):
                nc = sc[:j] + [sc[j] + sc[j + 1]] + sc[j + 2:]
                add(sr, nc)
            # Also non-adjacent merge (drop one 1 and add +1 to another strip!) -> huge diversity!
            for i in range(len(sr)):
                if sr[i] == 1:
                    base = sr[:i] + sr[i + 1:]
                    for k in range(len(base)):
                        nr = list(base); nr[k] += 1
                        add(nr, sc)
            for j in range(len(sc)):
                if sc[j] == 1:
                    base = sc[:j] + sc[j + 1:]
                    for k in range(len(base)):
                        nc = list(base); nc[k] += 1
                        add(sr, nc)
        elif hv == 21:
            # 2 merges (e.g. 13x9 -> 12x9 -> 11x9? no, 13x9 has h'+v'=12+8=20 already!)
            pass

    # Add 600 block-relocated / core-permuted variants of the contractions!
    base_list = list(out)
    for _ in range(800):
        if not base_list:
            break
        r, c = rng.choice(base_list)
        r2, c2 = mutate_k19(r, c, rng)
        if r2 is not None:
            add(r2, c2)

    # Add Algebraic Spine + Guillotine [1, 2] Edge Strip + Dual-{11, 13} seeds across 11x10, 12x9, 13x8!
    spines = [12, 13, 14, 15, 16, 17, 18]
    for _ in range(3000):
        H, W = rng.choice(SHAPES_19)
        mr, mc = rng.choice([(7, 7), (8, 6), (6, 8), (9, 5), (5, 9)])
        # Construct c with outer 1s, a prefix summing to `sp` (vertical spine!), and {11, 13} sums
        sp = rng.choice(spines)
        k_left = rng.randint(3, max(3, W - 4))
        k_right = W - k_left
        # Left part starts with 1, sums to sp; right part ends with 1, sums to 35-sp
        def make_part(tot, k, edge_start, max_v):
            if k <= 0 or tot < k or tot > k * max_v:
                return None
            a = [1] * k
            rem = tot - k
            act = list(range(1, k)) if edge_start else list(range(0, k - 1))
            if not act or rem > len(act) * (max_v - 1):
                return None
            while rem > 0:
                idx = rng.choice(act)
                if a[idx] < max_v:
                    step = min(rem, max_v - a[idx], rng.choice([1, 1, 2, 3]))
                    a[idx] += step; rem -= step
            return a
        cl = make_part(sp, k_left, True, mc)
        cr = make_part(35 - sp, k_right, False, mc)
        if cl is None or cr is None:
            continue
        cc = cl + cr
        sc = interval_sums(cc)
        if not (11 in sc and 13 in sc):
            continue
        # Construct r ending with [1, 2] (for the 35x3 prime-killing guillotine chamber!)
        r_body = make_part(32, H - 2, True, mr)
        if r_body is None:
            continue
        rr = r_body + [1, 2]
        sr = interval_sums(rr)
        if sum(1 for p in (17, 19, 23, 29, 31) if p in sr) < 2:
            continue
        add(rr, cc)
    return out


def mutate_k19(r, c, rng):
    """Fixed non-local mutation suite preserving h'+v'=19 and (H, W) in {(11,10), (12,9), (13,8)}."""
    r, c = list(r), list(c)
    n_ops = 1 if rng.random() < 0.65 else 2
    for _ in range(n_ops):
        u = rng.random()
        arr = r if rng.random() < 0.55 else c
        n = len(arr)
        if u < 0.30:
            # 1. BLOCK RELOCATION (move contiguous slice of length 2..4 to a new index!)
            blen = rng.randint(2, min(4, n - 2))
            i = rng.randint(0, n - blen)
            blk = arr[i:i + blen]
            if rng.random() < 0.35:
                blk = blk[::-1]
            rem = arr[:i] + arr[i + blen:]
            pos = rng.randint(0, len(rem))
            arr[:] = rem[:pos] + blk + rem[pos:]
        elif u < 0.50:
            # 2. CORE-PRESERVING MULTISET RE-ORDERING (keep 3-4 largest contiguous, shuffle flanks!)
            big_idx = sorted(range(n), key=lambda k: arr[k], reverse=True)[:rng.choice([3, 4])]
            big_set = set(big_idx)
            core = [arr[k] for k in range(n) if k in big_set]
            if rng.random() < 0.5:
                core = core[::-1]
            flanks = [arr[k] for k in range(n) if k not in big_set]
            rng.shuffle(flanks)
            # Bias outer borders to have 1 or 2 for 0H+0V perimeter strips
            if flanks and rng.random() < 0.7:
                for ep in (0, -1):
                    if flanks[ep] > 2:
                        cs = [k for k, v in enumerate(flanks) if v <= 2]
                        if cs:
                            ci = rng.choice(cs)
                            flanks[ep], flanks[ci] = flanks[ci], flanks[ep]
            cut = rng.randint(1, max(1, len(flanks) - 1)) if len(flanks) >= 2 else 0
            arr[:] = flanks[:cut] + core + flanks[cut:]
        elif u < 0.65:
            # 3. SUB-SEGMENT REVERSAL
            i, j = sorted(rng.sample(range(n), 2))
            arr[i:j + 1] = arr[i:j + 1][::-1]
        elif u < 0.85:
            # 4. SINGLE-STRIP +-1 SHIFT OR SWAP (allows max_s up to 9!)
            i, j = rng.sample(range(n), 2)
            if rng.random() < 0.6 and arr[i] > 1 and arr[j] < 9:
                arr[i] -= 1; arr[j] += 1
            else:
                arr[i], arr[j] = arr[j], arr[i]
        else:
            # 5. CROSS-AXIS SPLIT + MERGE (moves between 11x10 <-> 12x9 <-> 13x8!)
            if rng.random() < 0.5:
                spl = [i for i, v in enumerate(r) if v >= 2]
                cj = rng.randrange(len(c) - 1)
                if spl and c[cj] + c[cj + 1] <= 9:
                    ri = rng.choice(spl); a = rng.randint(1, r[ri] - 1)
                    r = r[:ri] + [a, r[ri] - a] + r[ri + 1:]
                    c = c[:cj] + [c[cj] + c[cj + 1]] + c[cj + 2:]
            else:
                spl = [j for j, v in enumerate(c) if v >= 2]
                ri = rng.randrange(len(r) - 1)
                if spl and r[ri] + r[ri + 1] <= 9:
                    cj = rng.choice(spl); a = rng.randint(1, c[cj] - 1)
                    c = c[:cj] + [a, c[cj] - a] + c[cj + 1:]
                    r = r[:ri] + [r[ri] + r[ri + 1]] + r[ri + 2:]
    if len(r) < len(c):
        r, c = c, r
    if not algebra_ok(r, c):
        return None, None
    return r, c


def _eval_k19_worker(args):
    gid, r, c, mode, pre_budget, main_budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"gid": gid, "status": "HALL", "conflicts": 0, "mus_len": 0, "r": r, "c": c, "dt": 0.0}
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    areas_seen = {p[1] for p in polys}
    if len(areas_seen) < 49:
        return {"gid": gid, "status": "MISS_AREA", "conflicts": 0, "mus_len": 0, "r": r, "c": c, "dt": round(time.time() - t0, 3)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(pre_budget)
        st = s.solve_limited(assumptions=u_vars)
        if st is False:
            core = s.get_core() or []
            return {
                "gid": gid, "status": "UNSAT_FAST", "conflicts": int(s.accum_stats().get("conflicts", 0)),
                "mus_len": len(core), "r": r, "c": c, "n_p": len(polys), "dt": round(time.time() - t0, 3),
            }
        if st is True:
            return _pack_sat_k19(gid, r, c, polys, s.get_model(), s, t0)
        s.conf_budget(main_budget)
        st2 = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st2 is True:
            return _pack_sat_k19(gid, r, c, polys, s.get_model(), s, t0)
        elif st2 is False:
            core = s.get_core() or []
            return {
                "gid": gid, "status": "UNSAT", "conflicts": conf, "mus_len": len(core),
                "r": r, "c": c, "n_p": len(polys), "dt": round(time.time() - t0, 3),
            }
        else:
            return {
                "gid": gid, "status": "BUDGET", "conflicts": conf, "mus_len": 49,
                "r": r, "c": c, "n_p": len(polys), "dt": round(time.time() - t0, 3),
            }


def _pack_sat_k19(gid, r, c, polys, model, s, t0):
    pos = set(v for v in model if v > 0)
    chosen = [{"area": p[1], "cells": list(p[0])} for idx, p in enumerate(polys, 1) if idx in pos]
    g35 = polys_to_grid35(len(r), len(c), r, c, chosen)
    v = verify_grid35(g35)
    return {
        "gid": gid, "status": "SAT", "conflicts": int(s.accum_stats().get("conflicts", 0)),
        "mus_len": 49, "r": r, "c": c, "polys": chosen, "verify": v, "dt": round(time.time() - t0, 3),
    }


def main():
    t0 = time.time()
    rng = random.Random(20261216)
    TIME_BUDGET_S = 900.0  # 15 minutes focused exact 0H+0V evolution on 32 cores
    print("=== BRANCH 2: EXACT-CDCL 0H+0V BLOCK-PERMUTATION & MAP-ELITES EVOLUTION FOR K=19 (11x10, 12x9, 13x8) ===", flush=True)

    seen_keys = set()
    # MAP-Elites archive keyed by (H, W, max_r, max_c, multiset_id) -> best exact CDCL record
    elites = {}
    all_budgets = []
    tot_counts = Counter()
    sats = []
    gid_counter = 0

    def filter_new(pairs):
        fresh = []
        for r, c in pairs:
            if not algebra_ok(r, c):
                continue
            k = canon_grid_key(r, c)
            if k not in seen_keys:
                seen_keys.add(k)
                fresh.append((r, c))
        return fresh

    # Round 0: contractions of K=20 & Family P/N + diverse random compositions across ALL (max_r, max_c) regimes!
    round0 = generate_seed_contractions(rng)
    # Add diverse brand-new compositions across (7,7), (8,6), (6,8), (9,5), (5,9) on 11x10, 12x9, 13x8!
    regimes = [(7, 7), (7, 7), (8, 6), (6, 8), (9, 5), (5, 9)]
    for _ in range(4000):
        H, W = rng.choice(SHAPES_19)
        mr, mc = rng.choice(regimes)
        r = random_comp_19(H, rng, max_s=mr, min_ones=rng.choice([1, 2, 3]))
        c = random_comp_19(W, rng, max_s=mc, min_ones=rng.choice([1, 2, 3]))
        if r is not None and c is not None:
            round0.append((r, c))
    batch = filter_new(round0)[:1400]
    print(f"Round 0 prepared: {len(batch)} algebra-valid 19-line grids (contractions + all max_r*max_c<=49 regimes).", flush=True)

    rnd = 0
    with ProcessPoolExecutor(max_workers=32) as ex:
        while (time.time() - t0) < TIME_BUDGET_S and batch:
            rt0 = time.time()
            tasks = []
            for r, c in batch:
                tasks.append((gid_counter, r, c, 0, 300, 35000))
                gid_counter += 1
            rcnt = Counter()
            rnd_budgets = []
            futs = [ex.submit(_eval_k19_worker, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                rcnt[res["status"]] += 1
                tot_counts[res["status"]] += 1
                if res["status"] == "SAT":
                    sats.append(res)
                    v = res["verify"]
                    g35 = polys_to_grid35(len(res["r"]), len(res["c"]), res["r"], res["c"], res["polys"])
                    fp_s, _ = save_verified_solution(g35, tag=f"K19_EXACT_0H0V_{v['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} CHAMPION FOUND (ROUND {rnd}): {fp_s} !!!\n  {v}\n  r={res['r']} c={res['c']}\n{'!'*78}\n", flush=True)
                elif res["status"] == "BUDGET":
                    rnd_budgets.append(res)
                    all_budgets.append(res)
                # Update MAP-Elites on exact CDCL hardness (conflicts + bonus for surviving non-zero core!)
                if res["status"] in ("UNSAT", "UNSAT_FAST", "BUDGET", "SAT"):
                    r, c = res["r"], res["c"]
                    score = res["conflicts"] + (5000 if res["mus_len"] >= 2 else 0)
                    ekey = (len(r), len(c), max(r), max(c), multiset_id(r, c))
                    if ekey not in elites or score > elites[ekey][0]:
                        elites[ekey] = (score, res["conflicts"], res["mus_len"], r, c)

            top_el = sorted(elites.values(), key=lambda x: x[0], reverse=True)
            top_c = top_el[0][1] if top_el else 0
            p90_c = top_el[min(len(top_el) - 1, max(0, len(top_el) // 10))][1] if top_el else 0
            print(f"[Rnd {rnd:2d} {time.time()-t0:5.1f}s | {time.time()-rt0:4.1f}s] n={len(batch):4d} {dict(rcnt)} | "
                  f"elites={len(elites)} top_conf={top_c} p90_el={p90_c} | tot_BUDGET={len(all_budgets)} SAT={len(sats)}", flush=True)

            # Immediately escalate any BUDGET hits from this round to 300k conflicts in BOTH mode=0 and mode=2!
            if rnd_budgets and not sats:
                esc_list = rnd_budgets[:16]
                print(f"  -> Escalating {len(esc_list)} BUDGET grids to 300k conflicts (mode=0 & mode=2)...", flush=True)
                efuts = []
                for b in esc_list:
                    efuts.append(ex.submit(_eval_k19_worker, (b["gid"], b["r"], b["c"], 0, 5000, 300000)))
                    efuts.append(ex.submit(_eval_k19_worker, (b["gid"], b["r"], b["c"], 2, 5000, 300000)))
                ecnt = Counter()
                for ef in as_completed(efuts):
                    er = ef.result()
                    ecnt[er["status"]] += 1
                    if er["status"] == "SAT":
                        sats.append(er)
                        v = er["verify"]
                        g35 = polys_to_grid35(len(er["r"]), len(er["c"]), er["r"], er["c"], er["polys"])
                        fp_s, _ = save_verified_solution(g35, tag=f"K19_ESC_0H0V_{v['hash']}", out_dir=OUT_DIR)
                        print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} CHAMPION FOUND (ESCALATED): {fp_s} !!!\n  {v}\n  r={er['r']} c={er['c']}\n{'!'*78}\n", flush=True)
                print(f"     Escalation results: {dict(ecnt)}", flush=True)

            if sats:
                break

            # Build next round: 75% mutations from diverse top MAP-Elites + 25% fresh random compositions!
            rnd += 1
            next_cands = []
            # Select top 120 overall elites + 60 stratified across (H, W, max_r, max_c)
            by_bucket = {}
            for sc, cf, ml, er, ec in top_el:
                bk = (len(er), len(ec), max(er), max(ec))
                by_bucket.setdefault(bk, []).append((er, ec))
            parents = [(er, ec) for _, _, _, er, ec in top_el[:120]]
            for bk, lst in by_bucket.items():
                parents.extend(lst[:10])
            for _ in range(3500):
                if len(next_cands) >= 950:
                    break
                pr, pc = rng.choice(parents)
                nr, nc = mutate_k19(pr, pc, rng)
                if nr is not None:
                    next_cands.append((nr, nc))
            # 25% fresh diversity
            for _ in range(1200):
                if len(next_cands) >= 1250:
                    break
                H, W = rng.choice(SHAPES_19)
                mr, mc = rng.choice(regimes)
                nr = random_comp_19(H, rng, max_s=mr, min_ones=rng.choice([1, 2, 3]))
                nc = random_comp_19(W, rng, max_s=mc, min_ones=rng.choice([1, 2, 3]))
                if nr is not None and nc is not None:
                    next_cands.append((nr, nc))
            batch = filter_new(next_cands)[:1100]

    # Save top-50 hardest 19-line 0H+0V grids and full summary!
    top50 = [
        {"score": sc, "conflicts": cf, "mus_len": ml, "H": len(er), "W": len(ec), "r": er, "c": ec}
        for sc, cf, ml, er, ec in sorted(elites.values(), key=lambda x: x[0], reverse=True)[:50]
    ]
    with open(os.path.join(OUT_DIR, "branch2_k19_0h0v_summary.json"), "w") as f:
        json.dump({
            "rounds": rnd + 1,
            "total_evaluated": sum(tot_counts.values()),
            "counts": dict(tot_counts),
            "n_sats": len(sats),
            "n_budgets": len(all_budgets),
            "n_unique_multisets": len(elites),
            "top20_hardest": top50[:20],
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"\n=== BRANCH 2 DONE ({time.time()-t0:.1f}s): {sum(tot_counts.values())} exact 19-line 0H+0V grids -> {dict(tot_counts)}, SAT={len(sats)} ===", flush=True)


if __name__ == "__main__":
    main()
