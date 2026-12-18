"""Pillar 6 (K=19 Goal): Brand-New Non-(7,7) Multiplication-Core GPU PatternBoost
(max >= 8: (6,8), (5,9), (4,10..12) across 11x10, 12x9, 13x8, 14x7)
+ Complete (17, 2) Probe across all 380 surviving LB pairs (9x10 & 8x11 with s <= 2)!

In Pillar 2's 5,105-grid audit, 94% of graded grids were trapped in the (7,7)/(6,7) basin inherited
from K=20/K=21 seeds, leaving the ENTIRE (6,8), (5,9), and (4,10..12) regimes virtually untouched!
Yet vectors like `c = [1, 8, 7, 6, 5, 4, 2, 1, 1]` (W=9) and `c = [1, 8, 7, 6, 5, 4, 3, 1]` (W=8)
realize {48, 40, 32, 42, 35, 28, 36, 30, 24, 25, 20, 18, 16, 15, 14, 12} as single cells AND pack
rich contiguous prime sums {11, 13, 17, 19, 23, 29, 31} alongside 3-4 unit strips!

Stops immediately upon finding & verifying a K <= 19 solution.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
SSEP_PY = "/opt/agy_home/ssep/.venv/bin/python3"
GPU_SCRIPT = os.path.join(GOAL_DIR, "gpu_axial_k19.py")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, GOAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete
from pillar1_probe import _cpsat_max_areas_unified_worker

SHAPES_19 = [(11, 10), (12, 9), (13, 8), (14, 7)]
SHAPES_19_SET = set(SHAPES_19)


def canon_key(r, c):
    tr, tc = tuple(r), tuple(c)
    return min(
        (tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
        (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]),
    )


def orient_shape(r, c):
    return (r, c) if len(r) >= len(c) else (c, r)


def multiset_fam(r, c):
    sr, sc = tuple(sorted(r)), tuple(sorted(c))
    pair = (sr, sc) if sr <= sc else (sc, sr)
    return hashlib.sha1(str(pair).encode()).hexdigest()[:10]


def grid_valid_non77(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    mr, mc = max(r), max(c)
    if mr * mc > 49:
        return False
    # Enforce strictly non-(7,7) regime: at least one axis has strip >= 8!
    if max(mr, mc) < 8:
        return False
    if r.count(1) + c.count(1) < 3:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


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
            fp = _check_and_save(H, W, r, c, chosen, f"p6_non77_m{mode}")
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
            fp = _check_and_save(H, W, r, c, chosen, "p6_complete_mc49")
            return {"status": "SAT", "file": fp, "P": len(polys)}
        return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys)}


def _ec_17_2_worker(args):
    """Exact unconstrained Exact Cover check on (17, 2) 9x10 & 8x11 grids (mode=2 mc=8)."""
    r, c, budget = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=8)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "r": r, "c": c}
    clauses = []
    cell_v = [[] for _ in range(H * W)]
    area_v = [[] for _ in range(50)]
    for idx, p in enumerate(polys, 1):
        area_v[p[1]].append(idx)
        for ci in p[0]:
            cell_v[ci].append(idx)
    if any(not lst for lst in cell_v) or any(not area_v[a] for a in range(1, 50)):
        return {"status": "MISS_COVER", "r": r, "c": c}
    nv = len(polys)
    def add_amo(lits):
        nonlocal nv
        if len(lits) <= 1: return
        if len(lits) <= 12:
            for i in range(len(lits)):
                for j in range(i + 1, len(lits)):
                    clauses.append([-lits[i], -lits[j]])
        else:
            s = [nv + i + 1 for i in range(len(lits) - 1)]
            nv += len(lits) - 1
            clauses.append([-lits[0], s[0]])
            for i in range(1, len(lits) - 1):
                clauses.append([-lits[i], s[i]])
                clauses.append([-s[i - 1], s[i]])
                clauses.append([-lits[i], -s[i - 1]])
            clauses.append([-lits[-1], -s[-1]])
    for lst in cell_v:
        clauses.append(lst); add_amo(lst)
    for a in range(1, 50):
        clauses.append(area_v[a]); add_amo(area_v[a])
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited()
        if st is False:
            return {"status": "UNSAT_ANY_K", "r": r, "c": c}
        return {"status": "EC_SAT" if st is True else "EC_BUDGET", "r": r, "c": c}


def probe_17_2_frontier(rng):
    """Part A: Probe (17, 2) across ALL 380 surviving LB pairs (87 8x11 + 293 9x10) with Unified K<=19 CP-SAT!"""
    t0 = time.time()
    p380 = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_380.json")))
    grids, seen = [], set()
    for H, W, rp, wp in p380:
        for _ in range(5):
            rr, cc = list(rp), list(wp)
            rng.shuffle(rr); rng.shuffle(cc)
            for arr in (rr, cc):
                if 1 in arr and rng.random() < 0.7:
                    i1 = arr.index(1); arr[0], arr[i1] = arr[i1], arr[0]
                if 1 in arr[1:] and rng.random() < 0.7:
                    i2 = arr.index(1, 1); arr[-1], arr[i2] = arr[i2], arr[-1]
            if exact_2d_hall_fail(H, W, rr, cc) is not None:
                continue
            k = canon_key(rr, cc)
            if k not in seen:
                seen.add(k); grids.append((rr, cc))
    ec_cnt = Counter()
    ec_surv = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_ec_17_2_worker, [(r, c, 25000) for (r, c) in grids], chunksize=4):
            ec_cnt[res["status"]] += 1
            if res["status"] in ("EC_SAT", "EC_BUDGET"):
                ec_surv.append((res["r"], res["c"]))
    # Grade top 64 (preferring EC survivors!) with Unified Exact K<=19 (`sum(start)<=19`, allows s<=2!) CP-SAT
    sample = ec_surv[:48] + rng.sample(grids, min(64 - min(48, len(ec_surv)), len(grids)))
    cp_res = []
    found = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_cpsat_max_areas_unified_worker, [(r, c, 2, 8, 19, 2, 4.0, 4) for (r, c) in sample]):
            cp_res.append(res)
            if res.get("file"):
                found.append(res["file"])
    cp_res.sort(key=lambda x: (-x["max_areas"], abs(x["n_pieces"] - 49)))
    best_ma = cp_res[0]["max_areas"] if cp_res else 0
    print(
        f"Part A (17, 2) across all 380 LB pairs -> {len(grids)} grids ({time.time()-t0:.1f}s): "
        f"EC={dict(ec_cnt)} | Unified K<=19 CP-SAT best={best_ma}/49 | found={len(found)}",
        flush=True,
    )
    if cp_res[:3]:
        print("  Top 3 (17, 2):", [(x["H"], x["W"], x["max_areas"], x["n_pieces"], x["r"], x["c"]) for x in cp_res[:3]], flush=True)
    return found, {"n_grids": len(grids), "ec_counts": dict(ec_cnt), "best_ma": best_ma, "top5": cp_res[:5]}


def random_non77_grid(shape, rng):
    H, W = shape
    # Pick which axis carries the >=8 heavy strip (usually the shorter axis W so sum=35 fits comfortably!)
    # Regimes: (6, 8), (5, 9), (4, 10), (4, 11), (4, 12), and transposed (8, 6), (9, 5)
    regimes = [
        (6, 8), (6, 8), (6, 8), (6, 8),
        (5, 9), (5, 9), (5, 9),
        (4, 10), (4, 11), (4, 12),
        (8, 6), (9, 5),
    ]
    mr, mc = rng.choice(regimes)
    def mk(L, mx, force_mx, min1):
        if L * mx < 35: return None
        for _ in range(25):
            arr = [1] * L
            rem = 35 - L
            fr = set()
            if min1 >= 1 and rng.random() < 0.85: fr.add(0)
            if min1 >= 2 and rng.random() < 0.85: fr.add(L - 1)
            while len(fr) < min1:
                fr.add(rng.randrange(L))
            act = [i for i in range(L) if i not in fr]
            if not act or rem > len(act) * (mx - 1): continue
            if force_mx:
                # Plant staircase core starting from mx
                core = [v for v in range(mx, max(mx - 4, 2), -1)]
                if len(act) >= len(core) and rng.random() < 0.65:
                    c0 = rng.randint(0, len(act) - len(core))
                    ok = True
                    for off, val in enumerate(core):
                        if rem >= val - 1:
                            arr[act[c0 + off]] += val - 1; rem -= val - 1
                        else:
                            ok = False; break
                    if not ok: continue
                else:
                    i0 = rng.choice(act)
                    if rem < mx - 1: continue
                    arr[i0] += mx - 1; rem -= mx - 1
            while rem > 0:
                i = rng.choice(act)
                if arr[i] < mx:
                    st = min(rem, mx - arr[i], rng.choice([1, 1, 2, 3]))
                    arr[i] += st; rem -= st
            if force_mx and max(arr) < 8:
                continue
            return arr
        return None

    r = mk(H, mr, mr >= 8, rng.choice([2, 3, 4]))
    c = mk(W, mc, mc >= 8, rng.choice([1, 2, 3]))
    if r is None or c is None: return None
    return r, c


def mutate_non77(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.28:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.54:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        d = 1 if rng.random() < 0.85 else 2
        if arr[i] > d and arr[j] + d <= 12:
            arr[i] -= d; arr[j] += d
        else: return None
    elif op < 0.76:
        arr = r if rng.random() < 0.5 else c
        L = len(arr)
        blen = rng.randint(1, min(4, L - 2))
        s = rng.randint(0, L - blen)
        blk = arr[s:s + blen]
        if rng.random() < 0.4: blk = blk[::-1]
        rem = arr[:s] + arr[s + blen:]
        ins = rng.randint(0, len(rem))
        arr[:] = rem[:ins] + blk + rem[ins:]
    elif op < 0.88:
        arr = r if rng.random() < 0.5 else c
        i, j = sorted(rng.sample(range(len(arr)), 2))
        arr[i:j + 1] = arr[i:j + 1][::-1]
    else:
        src, dst = (r, c) if rng.random() < 0.5 else (c, r)
        spl = [i for i, v in enumerate(src) if v >= 2]
        mrg = [j for j in range(len(dst) - 1) if dst[j] + dst[j + 1] <= 12]
        if not spl or not mrg or len(dst) < 8: return None
        si = rng.choice(spl); a = rng.randint(1, src[si] - 1)
        nsrc = src[:si] + [a, src[si] - a] + src[si + 1:]
        mj = rng.choice(mrg)
        ndst = dst[:mj] + [dst[mj] + dst[mj + 1]] + dst[mj + 2:]
        r, c = orient_shape(nsrc, ndst)
    r, c = orient_shape(r, c)
    if not grid_valid_non77(r, c): return None
    return r, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--time-budget", type=float, default=4200.0)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--screen-per-round", type=int, default=1400)
    ap.add_argument("--grade-per-round", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    # ---- PART A: Complete (17, 2) frontier check across ALL 380 LB survivors ----
    found_17, p17_meta = probe_17_2_frontier(rng)
    if found_17:
        print(f"*** STOP: FOUND K<=19 ON (17, 2): {found_17} ***", flush=True)
        return

    # ---- PART B: Brand-New Non-(7, 7) Multiplication-Core GPU PatternBoost ----
    ds_path = os.path.join(GOAL_DIR, "pb_k19_non77_dataset.jsonl")
    weights_path = os.path.join(GOAL_DIR, "axial_pb_k19_non77.pt")

    graded = {}
    elites_by_bucket = {}
    if os.path.exists(ds_path):
        with open(ds_path) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                rec = json.loads(line)
                k = canon_key(rec["r"], rec["c"])
                if k not in graded or rec["max_areas"] > graded[k]["max_areas"]:
                    graded[k] = rec
                b = (rec["H"], rec["W"], multiset_fam(rec["r"], rec["c"]))
                if b not in elites_by_bucket or rec["max_areas"] > elites_by_bucket[b]["max_areas"]:
                    elites_by_bucket[b] = rec

    # Hand-crafted high-algebra non-(7,7) staircase seeds
    hand_c = {
        7: [[1, 9, 8, 7, 5, 4, 1], [1, 8, 7, 6, 5, 7, 1], [1, 10, 8, 6, 5, 4, 1], [1, 11, 8, 6, 5, 3, 1], [1, 12, 7, 6, 5, 3, 1]],
        8: [[1, 8, 7, 6, 5, 4, 3, 1], [1, 9, 7, 6, 5, 4, 2, 1], [1, 8, 7, 6, 5, 3, 4, 1], [1, 10, 7, 6, 5, 3, 2, 1]],
        9: [[1, 8, 7, 6, 5, 4, 2, 1, 1], [1, 8, 7, 6, 5, 3, 3, 1, 1], [1, 9, 7, 6, 5, 3, 2, 1, 1]],
        10: [[1, 8, 7, 6, 5, 3, 2, 1, 1, 1], [1, 8, 7, 6, 4, 4, 2, 1, 1, 1], [1, 9, 7, 5, 5, 3, 2, 1, 1, 1]],
    }
    hand_seeds = []
    for H, W in SHAPES_19:
        for c_base in hand_c[W]:
            max_r = 49 // max(c_base)
            for _ in range(15):
                # Build r with max_r
                arr = [1] * H
                rem = 35 - H
                fr = {0, H - 1}
                act = [i for i in range(H) if i not in fr]
                if rem > len(act) * (max_r - 1): continue
                while rem > 0:
                    i = rng.choice(act)
                    if arr[i] < max_r:
                        st = min(rem, max_r - arr[i], rng.choice([1, 2]))
                        arr[i] += st; rem -= st
                if grid_valid_non77(arr, c_base):
                    hand_seeds.append((arr, list(c_base)))

    seen_screened = set(graded.keys())
    found_files = []
    print(f"\n=== PILLAR 6 PART B: NON-(7,7) MULTIPLICATION-CORE GPU PATTERNBOOST | hand_seeds={len(hand_seeds)} ===", flush=True)

    for rd in range(1, args.rounds + 1):
        if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
            print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
            break

        rt0 = time.time()
        all_elites = sorted(elites_by_bucket.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))
        top_elites = all_elites[:max(20, min(100, len(all_elites)))]

        use_neural = len(graded) >= 150
        train_info = {}
        if use_neural:
            init_w = weights_path if os.path.exists(weights_path) else ""
            cmd = [
                SSEP_PY, GPU_SCRIPT, "--mode", "train",
                "--data", ds_path, "--weights", weights_path,
                "--init-weights", init_w, "--epochs", "24" if rd <= 2 else "16",
                "--lr", "5e-4" if rd <= 2 else "3e-4", "--seed", str(args.seed + rd),
            ]
            train_info = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])

        cands, cand_seen = [], set(seen_screened)
        target_cands = args.cands_per_round if use_neural else args.screen_per_round * 2

        if rd == 1:
            for r, c in hand_seeds:
                k = canon_key(r, c)
                if k not in cand_seen: cand_seen.add(k); cands.append((r, c))

        n_mut = int(target_cands * 0.55)
        tries = 0
        while len(cands) < n_mut and top_elites and tries < n_mut * 15:
            tries += 1
            par = top_elites[int((rng.random() ** 1.7) * len(top_elites))]
            res = mutate_non77(par["r"], par["c"], rng)
            if res is None: continue
            nr, nc = res
            if rng.random() < 0.35:
                res2 = mutate_non77(nr, nc, rng)
                if res2 is not None: nr, nc = res2
            k = canon_key(nr, nc)
            if k not in cand_seen: cand_seen.add(k); cands.append((nr, nc))

        tries = 0
        while len(cands) < target_cands and tries < target_cands * 18:
            tries += 1
            sh = rng.choice(SHAPES_19)
            res = random_non77_grid(sh, rng)
            if res is None: continue
            nr, nc = orient_shape(*res)
            if not grid_valid_non77(nr, nc): continue
            k = canon_key(nr, nc)
            if k not in cand_seen: cand_seen.add(k); cands.append((nr, nc))

        if use_neural and cands:
            in_fp = os.path.join(GOAL_DIR, "_tmp_p6_cands.json")
            out_fp = os.path.join(GOAL_DIR, "_tmp_p6_scores.json")
            with open(in_fp, "w") as f: json.dump(cands, f)
            subprocess.check_output([SSEP_PY, GPU_SCRIPT, "--mode", "score", "--weights", weights_path, "--in-file", in_fp, "--out-file", out_fp], text=True)
            scores = json.load(open(out_fp))["scores"]
            order = sorted(range(len(cands)), key=lambda i: -scores[i])
        else:
            order = list(range(len(cands)))
            rng.shuffle(order)

        # Balanced across all 4 shapes (max 35% per shape)
        selected, fam_cnt, shape_cnt = [], Counter(), Counter()
        cap_sh = int(args.screen_per_round * 0.35)
        n_exp = int(args.screen_per_round * 0.80)
        for idx in order:
            if len(selected) >= n_exp: break
            r, c = cands[idx]; sh = (len(r), len(c)); fm = multiset_fam(r, c)
            if fam_cnt[fm] >= 4 or shape_cnt[sh] >= cap_sh: continue
            fam_cnt[fm] += 1; shape_cnt[sh] += 1; selected.append((r, c))
        rem = list(order[n_exp:])
        rng.shuffle(rem)
        for idx in rem:
            if len(selected) >= args.screen_per_round: break
            r, c = cands[idx]; fm = multiset_fam(r, c)
            if fam_cnt[fm] >= 4: continue
            fam_cnt[fm] += 1; shape_cnt[(len(r), len(c))] += 1; selected.append((r, c))

        for r, c in selected:
            seen_screened.add(canon_key(r, c))

        cad_counts = Counter(); cad_surv = []; budget_hits = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cadical_worker, [(r, c, 2, 8, 35000) for (r, c) in selected], chunksize=8):
                cad_counts[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET":
                    budget_hits.append(res); cad_surv.append(res)
                elif res["status"] == "UNSAT":
                    cad_surv.append(res)

        if found_files:
            print(f"*** STOP: FOUND K<=19 NON-(7,7) IN RD {rd} STAGE C: {found_files} ***", flush=True)
            break

        # Equal per-shape CP-SAT grading (up to 35% per shape) at 3.5s
        to_grade, g_seen, g_sh = [], set(), Counter()
        cap_g = int(args.grade_per_round * 0.35)
        for item in cad_surv:
            sh = (len(item["r"]), len(item["c"]))
            if g_sh[sh] >= cap_g: continue
            k = canon_key(item["r"], item["c"])
            if k not in g_seen:
                g_seen.add(k); g_sh[sh] += 1; to_grade.append(item)
            if len(to_grade) >= int(args.grade_per_round * 0.85): break
        rem_g = [x for x in cad_surv if canon_key(x["r"], x["c"]) not in g_seen]
        rng.shuffle(rem_g)
        for item in rem_g:
            if len(to_grade) >= args.grade_per_round: break
            g_seen.add(canon_key(item["r"], item["c"])); to_grade.append(item)

        rd_results, esc_cands = [], []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_cpsat_max_areas_unified_worker, [(x["r"], x["c"], 2, 8, 19, 0, 3.5, 4) for x in to_grade]):
                res["conflicts"] = 0
                rd_results.append(res)
                if res.get("file"): found_files.append(res["file"])
                if res["max_areas"] >= 46: esc_cands.append((res["r"], res["c"]))

        with open(ds_path, "a") as f:
            for res in rd_results:
                if res["max_areas"] > 0:
                    f.write(json.dumps(res) + "\n")
                    k = canon_key(res["r"], res["c"])
                    if k not in graded or res["max_areas"] > graded[k]["max_areas"]:
                        graded[k] = res
                    b = (res["H"], res["W"], multiset_fam(res["r"], res["c"]))
                    if b not in elites_by_bucket or res["max_areas"] > elites_by_bucket[b]["max_areas"]:
                        elites_by_bucket[b] = res

        if found_files:
            print(f"*** STOP: FOUND K<=19 NON-(7,7) IN RD {rd} STAGE D: {found_files} ***", flush=True)
            break

        for b in budget_hits[:10]: esc_cands.append((b["r"], b["c"]))
        esc_uniq, ek = [], set()
        for r, c in esc_cands:
            k = canon_key(r, c)
            if k not in ek: ek.add(k); esc_uniq.append((r, c))
        if esc_uniq:
            with ProcessPoolExecutor(max_workers=min(16, len(esc_uniq))) as ex:
                for res in ex.map(_complete_worker, [(r, c, 400000) for (r, c) in esc_uniq[:16]]):
                    if res["status"] == "SAT" and res.get("file"):
                        found_files.append(res["file"])

        rd_best = max((x["max_areas"] for x in rd_results), default=0)
        glob_best = max((x["max_areas"] for x in graded.values()), default=0)
        print(
            f"[P6 Rd {rd:2d}/{args.rounds} {time.time()-t0:6.1f}s | rd={time.time()-rt0:5.1f}s] "
            f"rho={train_info.get('best_val_rho', '-')} cad={dict(cad_counts)} | "
            f"rd_best={rd_best} (>=44:{sum(x['max_areas']>=44 for x in rd_results)} >=46:{sum(x['max_areas']>=46 for x in rd_results)}) "
            f"| GLOB_BEST={glob_best} DB={len(graded)}",
            flush=True,
        )
        if found_files:
            print(f"*** STOP: FOUND K<=19 NON-(7,7) IN RD {rd} STAGE E: {found_files} ***", flush=True)
            break

    top30 = sorted(graded.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))[:30]
    summary = {
        "found": found_files,
        "part_a_17_2": p17_meta,
        "total_graded": len(graded),
        "total_screened": len(seen_screened),
        "best_max_areas": top30[0]["max_areas"] if top30 else 0,
        "top30": top30,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(GOAL_DIR, "pillar6_non77_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 6 COMPLETE in {summary['elapsed_s']}s | non77_best={summary['best_max_areas']}/49 | found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
