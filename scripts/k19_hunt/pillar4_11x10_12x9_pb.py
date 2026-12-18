"""Pillar 4 (K=19 Goal): Dedicated 11x10 & 12x9 Prime-Frame GPU PatternBoost (`mode=0` + `complete_mc49`)
+ Complete 15x6 (382 LB pairs) & (17, 2) Probe!

Fixes the exact discovery from Pillar 2's 5,105-grid audit:
  - In Pillar 2, 13x8 took 87% of CP-SAT gradings (4,447 vs 125 for 11x10 and 383 for 12x9) because
    `mode=2 mc=8` at 2.8s converged on 13x8 (P~3,000) but timed out early on 11x10/12x9 (P~5,500).
  - Yet 11x10 (110 cells, 90 crossings) and 12x9 (108 cells, 88 crossings) can carry THREE 1-strips
    on BOTH axes (n1 >= 5..7, just like external K=20's n1=6!) to resolve the exact top-12 missing
    areas `{17, 19, 23, 29, 31, 34, 37, 38, 41, 43, 46, 47}`!
  - Switching to `mode=0` (rects + L-shapes, same as external K=20!) cuts P in half (~2,500-3,200),
    paired with 4.5s CP-SAT and strict 50/50 shape quotas for 11x10 and 12x9, plus immediate
    `complete_mc49` (ZERO CAPS!) escalation on every `>= 46/49` or `BUDGET` hit!

Stops immediately upon finding & verifying a K <= 19 solution.
"""
import argparse
import glob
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
INIT_WEIGHTS = os.path.join(GOAL_DIR, "axial_pb_k19_0h0v.pt")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/lb"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete
from lb_prove import partitions, check_unordered_pair

TARGET_SHAPES = [(11, 10), (12, 9)]
TARGET_SET = set(TARGET_SHAPES)
KEY_PRIMES = {11, 13, 17, 19, 23, 29, 31}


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


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


def prime_frame_score(r, c):
    """Count how many key primes {11,13,17,19,23,29,31} are realizable along 1-strips or 2-strips."""
    sr = interval_sums(r)
    sc = interval_sums(c)
    score = 0
    if 1 in r: score += len(sc & KEY_PRIMES)
    if 1 in c: score += len(sr & KEY_PRIMES)
    if r[0] == 1 or r[-1] == 1: score += 2
    if c[0] == 1 or c[-1] == 1: score += 2
    return score


def grid_valid(r, c):
    H, W = len(r), len(c)
    if (H, W) not in TARGET_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) + c.count(1) < 4:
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


def _cadical_m0_worker(args):
    r, c, budget = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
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
            fp = _check_and_save(H, W, r, c, chosen, "p4_cadical_m0")
            return {"status": "SAT", "conflicts": conf, "r": r, "c": c, "file": fp}
        return {"status": "UNSAT" if st is False else "BUDGET", "conflicts": conf, "r": r, "c": c}


def _complete_mc49_worker(args):
    r, c, budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=350000)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "P": len(polys), "trunc": trunc, "conflicts": 0, "r": r, "c": c, "dt": round(time.time() - t0, 2)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            fp = _check_and_save(H, W, r, c, chosen, "p4_complete_mc49")
            return {"status": "SAT", "P": len(polys), "trunc": trunc, "conflicts": conf, "r": r, "c": c, "file": fp, "dt": round(time.time() - t0, 2)}
        return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys), "trunc": trunc, "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 2)}


def _cpsat_m0_grade_worker(args):
    r, c, conflicts, tl, workers = args
    H, W = len(r), len(c)
    t0 = time.time()
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    P = len(polys)
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{k}") for k in range(P)]
    h_e = {(i, j): i * W + j for i in range(H - 1) for j in range(W)}
    base_v = (H - 1) * W
    v_e = {(i, j): base_v + i * (W - 1) + j for i in range(H) for j in range(W - 1)}
    ne = base_v + H * (W - 1)
    edge_p = [[] for _ in range(ne)]
    cell_p = [[] for _ in range(H * W)]
    area_p = [[] for _ in range(50)]
    for k, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49: area_p[ar].append(k)
        cs = set(cells)
        for ci in cells:
            cell_p[ci].append(k)
            ri, cj = divmod(ci, W)
            if ri + 1 < H and (ci + W) in cs: edge_p[h_e[(ri, cj)]].append(k)
            if cj + 1 < W and (ci + 1) in cs: edge_p[v_e[(ri, cj)]].append(k)
    for ci in range(H * W):
        if not cell_p[ci]:
            return {"r": r, "c": c, "H": H, "W": W, "max_areas": 0, "n_pieces": 0, "conflicts": conflicts, "miss": []}
        m.AddExactlyOne([x[k] for k in cell_p[ci]])
    tot_x = sum(x)
    m.Add(tot_x >= 46); m.Add(tot_x <= 52)
    dev = m.NewIntVar(0, 6, "dev49")
    m.Add(dev >= tot_x - 49); m.Add(dev >= 49 - tot_x)

    p_v = [m.NewBoolVar(f"p{e}") for e in range(ne)]
    s_v = [m.NewBoolVar(f"s{e}") for e in range(ne)]
    for e in range(ne):
        if edge_p[e]: m.Add(sum(x[k] for k in edge_p[e]) == p_v[e] + s_v[e])
        else: m.Add(p_v[e] == 0); m.Add(s_v[e] == 0)
    for i in range(H - 1):
        for j in range(1, W):
            m.AddImplication(p_v[h_e[(i, j)]], p_v[h_e[(i, j - 1)]])
            m.AddImplication(s_v[h_e[(i, j - 1)]], s_v[h_e[(i, j)]])
    for j in range(W - 1):
        for i in range(1, H):
            m.AddImplication(p_v[v_e[(i, j)]], p_v[v_e[(i - 1, j)]])
            m.AddImplication(s_v[v_e[(i - 1, j)]], s_v[v_e[(i, j)]])

    ys = []
    for a in range(1, 50):
        if area_p[a]:
            ya = m.NewBoolVar(f"y{a}")
            m.Add(ya <= sum(x[k] for k in area_p[a]))
            ys.append((a, ya))
    m.Maximize(100 * sum(y for _, y in ys) - dev)

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(tl)
    s.parameters.num_search_workers = int(workers)
    st = s.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        n_dist = sum(int(s.Value(y)) for _, y in ys)
        chosen_idx = [k for k in range(P) if s.Value(x[k]) > 0]
        n_pcs = len(chosen_idx)
        miss = [a for a, y in ys if s.Value(y) == 0]
        fp = None
        if n_dist == 49 and n_pcs == 49:
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in chosen_idx]
            fp = _check_and_save(H, W, r, c, chosen, "p4_cpsat_m0")
        return {
            "r": r, "c": c, "H": H, "W": W, "max_areas": n_dist, "n_pieces": n_pcs,
            "conflicts": conflicts, "miss": miss, "file": fp, "dt": round(time.time() - t0, 2),
        }
    return {"r": r, "c": c, "H": H, "W": W, "max_areas": 0, "n_pieces": 0, "conflicts": conflicts, "miss": []}


def random_prime_frame_grid(shape, rng):
    H, W = shape
    regimes = [(7, 7), (7, 7), (7, 7), (8, 6), (6, 8), (7, 6), (6, 7)]
    mr, mc = rng.choice(regimes)
    def mk(L, mx, min1):
        for _ in range(20):
            arr = [1] * L
            rem = 35 - L
            fr = set()
            if min1 >= 1 and rng.random() < 0.85: fr.add(0)
            if min1 >= 2 and rng.random() < 0.85: fr.add(L - 1)
            while len(fr) < min1:
                fr.add(rng.randrange(L))
            act = [i for i in range(L) if i not in fr]
            if rem > len(act) * (mx - 1): continue
            if rng.random() < 0.55 and len(act) >= 4:
                core = [7, 6, 5, 4] if mx == 7 else ([8, 6, 5, 4] if mx == 8 else [6, 5, 4, 3])
                # Place core contiguously in middle
                c0 = rng.randint(0, len(act) - 4)
                ok = True
                for off, val in enumerate(core):
                    add = val - 1
                    if rem >= add:
                        arr[act[c0 + off]] += add; rem -= add
                    else:
                        ok = False; break
                if not ok: continue
            while rem > 0:
                i = rng.choice(act)
                if arr[i] < mx:
                    st = min(rem, mx - arr[i], rng.choice([1, 1, 2, 3]))
                    arr[i] += st; rem -= st
            return arr
        return None
    r = mk(H, mr, rng.choice([2, 3, 3, 4]))
    c = mk(W, mc, rng.choice([2, 2, 3, 3]))
    if r is None or c is None: return None
    return r, c


def mutate_target(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.25:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.50:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        d = 1 if rng.random() < 0.85 else 2
        if arr[i] > d and arr[j] + d <= 8:
            arr[i] -= d; arr[j] += d
        else: return None
    elif op < 0.72:
        arr = r if rng.random() < 0.5 else c
        L = len(arr)
        blen = rng.randint(1, min(4, L - 2))
        s = rng.randint(0, L - blen)
        blk = arr[s:s + blen]
        if rng.random() < 0.4: blk = blk[::-1]
        rem = arr[:s] + arr[s + blen:]
        ins = rng.randint(0, len(rem))
        arr[:] = rem[:ins] + blk + rem[ins:]
    elif op < 0.86:
        arr = r if rng.random() < 0.5 else c
        i, j = sorted(rng.sample(range(len(arr)), 2))
        arr[i:j + 1] = arr[i:j + 1][::-1]
    else:
        # Cross-axis toggle between 11x10 and 12x9
        if len(r) == 11:
            src, dst = r, c
        else:
            src, dst = c, r
        splittable = [i for i, v in enumerate(src) if v >= 2]
        merg = [j for j in range(len(dst) - 1) if dst[j] + dst[j + 1] <= 8]
        if not splittable or not merg: return None
        si = rng.choice(splittable); a = rng.randint(1, src[si] - 1)
        nsrc = src[:si] + [a, src[si] - a] + src[si + 1:]
        mj = rng.choice(merg)
        ndst = dst[:mj] + [dst[mj] + dst[mj + 1]] + dst[mj + 2:]
        r, c = orient_shape(nsrc, ndst)
    r, c = orient_shape(r, c)
    if not grid_valid(r, c): return None
    return r, c


def load_20_21_contractions(rng):
    """Contract ALL 74 K=21 champions + external K=20 down by 1 line to 11x10 and 12x9!"""
    bases = [([1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2], [1, 3, 2, 4, 5, 6, 7, 5, 1, 1])]
    for fp in sorted(glob.glob(os.path.join(REPO, "solutions/21_cuts/*.json"))):
        d = json.load(open(fp))
        bases.append((d["r"], d["c"]))
    out, seen = [], set()
    for r0, c0 in bases:
        # Try EVERY single adjacent merge on r0 (12x10->11x10, 13x9->12x9) and on c0 (12x10->12x9)
        for j in range(len(r0) - 1):
            if r0[j] + r0[j + 1] <= 8:
                nr = r0[:j] + [r0[j] + r0[j + 1]] + r0[j + 2:]
                rr, cc = orient_shape(nr, list(c0))
                if grid_valid(rr, cc):
                    k = canon_key(rr, cc)
                    if k not in seen: seen.add(k); out.append((rr, cc))
        for j in range(len(c0) - 1):
            if c0[j] + c0[j + 1] <= 8:
                nc = c0[:j] + [c0[j] + c0[j + 1]] + c0[j + 2:]
                rr, cc = orient_shape(list(r0), nc)
                if grid_valid(rr, cc):
                    k = canon_key(rr, cc)
                    if k not in seen: seen.add(k); out.append((rr, cc))
    return out


def probe_15x6_all_382(rng):
    """Test orderings from ALL 382 LB-surviving 15x6 unordered pairs (0H+0V mode=2 mc=8)."""
    rp = list(partitions(35, 15, 15))
    wp = list(partitions(35, 6, 15))
    pairs = []
    for r in rp:
        mr = max(r)
        for c in wp:
            if mr * max(c) <= 49 and check_unordered_pair(r, c)[0]:
                pairs.append((list(r), list(c)))
    grids, seen = [], set()
    for r_ms, c_ms in pairs:
        for _ in range(4):
            rr, cc = list(r_ms), list(c_ms)
            rng.shuffle(rr); rng.shuffle(cc)
            for arr in (rr, cc):
                if 1 in arr:
                    i1 = arr.index(1); arr[0], arr[i1] = arr[i1], arr[0]
            if exact_2d_hall_fail(15, 6, rr, cc) is None:
                k = canon_key(rr, cc)
                if k not in seen: seen.add(k); grids.append((rr, cc))
    cnt = Counter()
    found = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_cadical_m0_worker, [(r, c, 30000) for (r, c) in grids], chunksize=8):
            cnt[res["status"]] += 1
            if res["status"] == "SAT" and res.get("file"):
                found.append(res["file"])
    print(f"Part 0 (15x6 all {len(pairs)} LB pairs -> {len(grids)} grids): {dict(cnt)} found={len(found)}", flush=True)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--time-budget", type=float, default=6000.0)
    ap.add_argument("--cands-per-round", type=int, default=24000)
    ap.add_argument("--screen-per-round", type=int, default=1600)
    ap.add_argument("--grade-per-round", type=int, default=220)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    found_files = probe_15x6_all_382(rng)
    if found_files:
        print(f"*** STOP: FOUND K<=19 ON 15x6: {found_files} ***", flush=True)
        return

    ds_path = os.path.join(GOAL_DIR, "pb_k19_11x10_12x9_dataset.jsonl")
    weights_path = os.path.join(GOAL_DIR, "axial_pb_k19_11x10_12x9.pt")

    # Seed from Pillar 2's 11x10 and 12x9 records if starting fresh
    if not os.path.exists(ds_path):
        p2_ds = os.path.join(GOAL_DIR, "pb_k19_0h0v_dataset.jsonl")
        if os.path.exists(p2_ds):
            with open(p2_ds) as fin, open(ds_path, "w") as fout:
                for line in fin:
                    rec = json.loads(line)
                    if (rec["H"], rec["W"]) in TARGET_SET:
                        fout.write(line)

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

    contr_seeds = load_20_21_contractions(rng)
    seen_screened = set(graded.keys())
    print(f"=== PILLAR 4: 11x10 & 12x9 PRIME-FRAME GPU PATTERNBOOST (mode=0 + complete_mc49) | init={len(graded)} | contr={len(contr_seeds)} ===", flush=True)

    for rd in range(1, args.rounds + 1):
        if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
            print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
            break

        rt0 = time.time()
        all_elites = sorted(elites_by_bucket.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))
        el_11 = [e for e in all_elites if (e["H"], e["W"]) == (11, 10)][:60]
        el_12 = [e for e in all_elites if (e["H"], e["W"]) == (12, 9)][:60]
        top_elites = el_11 + el_12

        use_neural = len(graded) >= 150
        train_info = {}
        if use_neural:
            init_w = weights_path if os.path.exists(weights_path) else (INIT_WEIGHTS if os.path.exists(INIT_WEIGHTS) else "")
            cmd = [
                SSEP_PY, GPU_SCRIPT, "--mode", "train",
                "--data", ds_path, "--weights", weights_path,
                "--init-weights", init_w, "--epochs", "24" if rd == 1 else "16",
                "--lr", "5e-4" if rd == 1 else "3e-4", "--seed", str(args.seed + rd),
            ]
            train_info = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])

        cands = []
        cand_seen = set(seen_screened)
        target_cands = args.cands_per_round if use_neural else args.screen_per_round * 2

        if rd == 1:
            for r, c in contr_seeds:
                k = canon_key(r, c)
                if k not in cand_seen:
                    cand_seen.add(k); cands.append((r, c))

        n_mut = int(target_cands * 0.55)
        tries = 0
        while len(cands) < n_mut and top_elites and tries < n_mut * 12:
            tries += 1
            pool_e = el_11 if (rng.random() < 0.5 and el_11) else (el_12 if el_12 else top_elites)
            par = pool_e[int((rng.random() ** 1.7) * len(pool_e))]
            res = mutate_target(par["r"], par["c"], rng)
            if res is None: continue
            nr, nc = res
            if rng.random() < 0.35:
                res2 = mutate_target(nr, nc, rng)
                if res2 is not None: nr, nc = res2
            if rng.random() < 0.5 and prime_frame_score(nr, nc) < 6:
                continue
            k = canon_key(nr, nc)
            if k not in cand_seen:
                cand_seen.add(k); cands.append((nr, nc))

        tries = 0
        while len(cands) < target_cands and tries < target_cands * 15:
            tries += 1
            sh = (11, 10) if len(cands) % 2 == 0 else (12, 9)
            res = random_prime_frame_grid(sh, rng)
            if res is None: continue
            nr, nc = orient_shape(*res)
            if not grid_valid(nr, nc): continue
            if prime_frame_score(nr, nc) < 6: continue
            k = canon_key(nr, nc)
            if k not in cand_seen:
                cand_seen.add(k); cands.append((nr, nc))

        if use_neural and cands:
            in_fp = os.path.join(GOAL_DIR, "_tmp_p4_cands.json")
            out_fp = os.path.join(GOAL_DIR, "_tmp_p4_scores.json")
            with open(in_fp, "w") as f: json.dump(cands, f)
            subprocess.check_output([SSEP_PY, GPU_SCRIPT, "--mode", "score", "--weights", weights_path, "--in-file", in_fp, "--out-file", out_fp], text=True)
            scores = json.load(open(out_fp))["scores"]
            order = sorted(range(len(cands)), key=lambda i: -scores[i])
        else:
            order = sorted(range(len(cands)), key=lambda i: -prime_frame_score(*cands[i]))

        # STRICT 50/50 quota between 11x10 and 12x9!
        selected = []
        fam_cnt = Counter(); shape_cnt = Counter()
        half_cap = args.screen_per_round // 2
        n_exploit = int(args.screen_per_round * 0.80)
        for idx in order:
            if len(selected) >= n_exploit: break
            r, c = cands[idx]; sh = (len(r), len(c)); fm = multiset_fam(r, c)
            if fam_cnt[fm] >= 4 or shape_cnt[sh] >= half_cap: continue
            fam_cnt[fm] += 1; shape_cnt[sh] += 1; selected.append((r, c))
        rem = list(order[n_exploit:])
        rng.shuffle(rem)
        for idx in rem:
            if len(selected) >= args.screen_per_round: break
            r, c = cands[idx]; sh = (len(r), len(c)); fm = multiset_fam(r, c)
            if fam_cnt[fm] >= 4 or shape_cnt[sh] >= half_cap + 20: continue
            fam_cnt[fm] += 1; shape_cnt[sh] += 1; selected.append((r, c))

        for r, c in selected:
            seen_screened.add(canon_key(r, c))

        cad_counts = Counter(); cad_surv = []; budget_hits = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cadical_m0_worker, [(r, c, 50000) for (r, c) in selected], chunksize=8):
                cad_counts[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET":
                    budget_hits.append(res); cad_surv.append(res)
                elif res["status"] == "UNSAT":
                    cad_surv.append(res)

        if found_files:
            print(f"*** STOP: FOUND K<=19 IN PILLAR 4 RD {rd} STAGE C: {found_files} ***", flush=True)
            break

        # STRICT 50/50 grading between 11x10 and 12x9 at 4.5s CP-SAT (mode=0 -> fast convergence!)
        to_grade, g_seen = [], set()
        g_sh = Counter()
        half_g = args.grade_per_round // 2
        for item in cad_surv:
            sh = (len(item["r"]), len(item["c"]))
            if g_sh[sh] >= int(half_g * 0.85): continue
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
            for res in ex.map(_cpsat_m0_grade_worker, [(x["r"], x["c"], x["conflicts"], 4.5, 4) for x in to_grade]):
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
            print(f"*** STOP: FOUND K<=19 IN PILLAR 4 RD {rd} STAGE D: {found_files} ***", flush=True)
            break

        for b in budget_hits[:10]: esc_cands.append((b["r"], b["c"]))
        esc_uniq, ek = [], set()
        for r, c in esc_cands:
            k = canon_key(r, c)
            if k not in ek: ek.add(k); esc_uniq.append((r, c))
        if esc_uniq:
            with ProcessPoolExecutor(max_workers=min(16, len(esc_uniq))) as ex:
                for res in ex.map(_complete_mc49_worker, [(r, c, 400000) for (r, c) in esc_uniq[:16]]):
                    if res["status"] == "SAT" and res.get("file"):
                        found_files.append(res["file"])

        b11 = max((x["max_areas"] for x in rd_results if x["H"] == 11), default=0)
        b12 = max((x["max_areas"] for x in rd_results if x["H"] == 12), default=0)
        g11 = max((x["max_areas"] for x in graded.values() if x["H"] == 11), default=0)
        g12 = max((x["max_areas"] for x in graded.values() if x["H"] == 12), default=0)
        print(
            f"[P4 Rd {rd:2d}/{args.rounds} {time.time()-t0:6.1f}s | rd={time.time()-rt0:5.1f}s] "
            f"rho={train_info.get('best_val_rho', '-')} cad={dict(cad_counts)} | "
            f"11x10 best={b11}(glob={g11}) 12x9 best={b12}(glob={g12}) | >=46:{sum(x['max_areas']>=46 for x in rd_results)} DB={len(graded)}",
            flush=True,
        )
        for x in [z for z in rd_results if z["max_areas"] >= 47]:
            print(f"    *** >=47/49 HIT: {x['H']}x{x['W']} ma={x['max_areas']} np={x['n_pieces']} miss={x['miss']} r={x['r']} c={x['c']}", flush=True)
        if found_files:
            print(f"*** STOP: FOUND K<=19 IN PILLAR 4 RD {rd} STAGE E: {found_files} ***", flush=True)
            break

    top30 = sorted(graded.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))[:30]
    summary = {
        "found": found_files, "total_graded": len(graded), "total_screened": len(seen_screened),
        "best_11x10": max((x["max_areas"] for x in graded.values() if x["H"] == 11), default=0),
        "best_12x9": max((x["max_areas"] for x in graded.values() if x["H"] == 12), default=0),
        "top30": top30, "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(GOAL_DIR, "pillar4_11x10_12x9_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 4 COMPLETE in {summary['elapsed_s']}s | 11x10={summary['best_11x10']}/49 12x9={summary['best_12x9']}/49 | found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
