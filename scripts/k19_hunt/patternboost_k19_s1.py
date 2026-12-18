"""Pillar 3 (K=19 Goal): GPU PatternBoost-K19 on ALL (18, 1) Geometries (10x10, 11x9, 12x8, 13x7, 14x6).

All 74 of our K=21 champions were (20, 1) with s=1 split (NOT (21, 0)). This engine brings the
full GPU Axial Transformer PatternBoost + Exact Unified `sum(start) <= 19` CP-SAT + Sinz-free
5-state DFA CaDiCaL (`s <= 1`) pipeline to the (18, 1) K=19 frontier:
  - Seeds from contractions of external K=20, Family N/P K=21 champions, top 46-47/49 (19,0) elites,
    AND fresh LB-surviving unordered pairs (`check_unordered_pair`).
  - Strictly enforces BOTH exact LB (`check_unordered_pair`) AND exact 2D `S25` Hall filter.
  - Stage A: AMD Radeon 8060S GPU Axial Transformer trained on exact Unified K<=19 CP-SAT `max_areas`.
  - Stage B: 20,000+ diverse `(18, 1)` mutations + fresh LB pairs scored on GPU.
  - Stage C: Exact unconstrained Exact Cover -> exact 5-state DFA CaDiCaL (`s <= 1`, `K <= 19`).
  - Stage D: Exact Unified `sum(start) <= 19` CP-SAT `max_distinct_areas` grading (200 grids/round).
  - Stage E: Escalate every `>= 46/49` or `PARTIAL` grid to wide `mode=2 mc=10` & `complete_mc49` s<=1 DFA!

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
INIT_WEIGHTS = os.path.join(GOAL_DIR, "axial_pb_k19_0h0v.pt")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/lb"))
sys.path.insert(0, "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu")

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step1_pool_audit import enumerate_complete
from s1_sinzfree_sat import encode_exact_1split_sat
from lb_prove import partitions, check_unordered_pair

SHAPES_18 = [(10, 10), (11, 9), (12, 8), (13, 7), (14, 6)]
SHAPES_18_SET = set(SHAPES_18)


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


def grid_valid_18(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_18_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) + c.count(1) < 3:
        return False
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return False
    return check_unordered_pair(sorted(r), sorted(c))[0]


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


def _s1_dfa_worker(args):
    r, c, mode, mc, budget = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=mc)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "conflicts": 0, "r": r, "c": c}
    clauses = []
    cell_v = [[] for _ in range(H * W)]
    area_v = [[] for _ in range(50)]
    for idx, p in enumerate(polys, 1):
        area_v[p[1]].append(idx)
        for ci in p[0]:
            cell_v[ci].append(idx)
    if any(not lst for lst in cell_v) or any(not area_v[a] for a in range(1, 50)):
        return {"status": "MISS_COVER", "conflicts": 0, "r": r, "c": c}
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
        s.conf_budget(25000)
        st = s.solve_limited()
        ec_conf = int(s.accum_stats().get("conflicts", 0))
        if st is False:
            return {"status": "UNSAT_ANY_K", "conflicts": ec_conf, "r": r, "c": c}

    # Passed unconstrained Exact Cover! Check ALL 18 split lines with exact 5-state DFA!
    tot_conf = ec_conf
    n_unk = 0
    for sl in range((H - 1) + (W - 1)):
        split_spec = ("H", sl) if sl < H - 1 else ("V", sl - (H - 1))
        cnf, fp_idx = encode_exact_1split_sat(H, W, polys, split_line=split_spec)
        if cnf is None: continue
        with Cadical195(bootstrap_with=[list(cl) for cl in cnf.clauses]) as s:
            s.conf_budget(budget)
            st = s.solve_limited()
            tot_conf += int(s.accum_stats().get("conflicts", 0))
            if st is True:
                model = set(s.get_model())
                chosen = [{"area": polys[fp_idx[i]][1], "cells": list(polys[fp_idx[i]][0])} for i in range(len(fp_idx)) if (i + 1) in model]
                fp = _check_and_save(H, W, r, c, chosen, f"pb_s1_dfa_m{mode}")
                return {"status": "SAT", "conflicts": tot_conf, "r": r, "c": c, "file": fp, "split": split_spec}
            elif st is None:
                n_unk += 1
    return {"status": "UNSAT_K19" if n_unk == 0 else f"PARTIAL_{n_unk}", "conflicts": tot_conf, "r": r, "c": c}


def _s1_complete_worker(args):
    """Escalate hot (18, 1) grids to COMPLETE mc=49, reflex=99, zs_only=0 exact s<=1 DFA SAT."""
    r, c, budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=0, max_polys=350000)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "P": len(polys), "trunc": trunc, "r": r, "c": c, "dt": round(time.time() - t0, 2)}
    n_unk = 0
    for sl in range((H - 1) + (W - 1)):
        split_spec = ("H", sl) if sl < H - 1 else ("V", sl - (H - 1))
        cnf, fp_idx = encode_exact_1split_sat(H, W, polys, split_line=split_spec)
        if cnf is None: continue
        with Cadical195(bootstrap_with=[list(cl) for cl in cnf.clauses]) as s:
            s.conf_budget(budget)
            st = s.solve_limited()
            if st is True:
                model = set(s.get_model())
                chosen = [{"area": polys[fp_idx[i]][1], "cells": list(polys[fp_idx[i]][0])} for i in range(len(fp_idx)) if (i + 1) in model]
                fp = _check_and_save(H, W, r, c, chosen, "pb_s1_complete")
                return {"status": "SAT", "P": len(polys), "trunc": trunc, "r": r, "c": c, "file": fp, "dt": round(time.time() - t0, 2)}
            elif st is None:
                n_unk += 1
    return {"status": "UNSAT_COMPLETE" if n_unk == 0 else f"PARTIAL_{n_unk}", "P": len(polys), "trunc": trunc, "r": r, "c": c, "dt": round(time.time() - t0, 2)}


def _cpsat_s1_grade_worker(args):
    """Exact Unified `sum(start) <= 19` CP-SAT `max_distinct_areas` on (18, 1) grids."""
    r, c, conflicts, mode, mc, tl, workers = args
    H, W = len(r), len(c)
    t0 = time.time()
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=mc)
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

    cut = [m.NewBoolVar(f"c{e}") for e in range(ne)]
    for e in range(ne):
        if edge_p[e]: m.Add(cut[e] + sum(x[k] for k in edge_p[e]) == 1)
        else: m.Add(cut[e] == 1)
    starts = []
    for i in range(H - 1):
        starts.append(cut[h_e[(i, 0)]])
        for j in range(1, W):
            st = m.NewBoolVar(f"sh_{i}_{j}")
            m.Add(st >= cut[h_e[(i, j)]] - cut[h_e[(i, j - 1)]])
            starts.append(st)
    for j in range(W - 1):
        starts.append(cut[v_e[(0, j)]])
        for i in range(1, H):
            st = m.NewBoolVar(f"sv_{i}_{j}")
            m.Add(st >= cut[v_e[(i, j)]] - cut[v_e[(i - 1, j)]])
            starts.append(st)
    m.Add(sum(starts) <= 19)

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
            fp = _check_and_save(H, W, r, c, chosen, f"pb_s1_cpsat_m{mode}")
        return {
            "r": r, "c": c, "H": H, "W": W, "max_areas": n_dist, "n_pieces": n_pcs,
            "conflicts": conflicts, "miss": miss, "file": fp, "dt": round(time.time() - t0, 2),
        }
    return {"r": r, "c": c, "H": H, "W": W, "max_areas": 0, "n_pieces": 0, "conflicts": conflicts, "miss": []}


def mutate_18(r, c, rng):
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
        if arr[i] > d and arr[j] + d <= 9:
            arr[i] -= d; arr[j] += d
        else:
            return None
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
    elif op < 0.85:
        arr = r if rng.random() < 0.5 else c
        i, j = sorted(rng.sample(range(len(arr)), 2))
        arr[i:j + 1] = arr[i:j + 1][::-1]
    else:
        src, dst = (r, c) if rng.random() < 0.5 else (c, r)
        splittable = [i for i, v in enumerate(src) if v >= 2]
        if not splittable or len(dst) < 7: return None
        si = rng.choice(splittable)
        a = rng.randint(1, src[si] - 1)
        nsrc = src[:si] + [a, src[si] - a] + src[si + 1:]
        merg = [j for j in range(len(dst) - 1) if dst[j] + dst[j + 1] <= 9]
        if not merg: return None
        mj = rng.choice(merg)
        ndst = dst[:mj] + [dst[mj] + dst[mj + 1]] + dst[mj + 2:]
        r, c = orient_shape(nsrc, ndst)

    r, c = orient_shape(r, c)
    if not grid_valid_18(r, c):
        return None
    return r, c


def build_lb_pair_pool(rng):
    """Build a rich pool of LB-surviving unordered pairs across 10x10..14x6."""
    pool = []
    for H, W in [(10, 10), (11, 9), (12, 8), (13, 7), (14, 6)]:
        rp_all = list(partitions(35, H, 10))
        wp_all = list(partitions(35, W, 10))
        rng.shuffle(rp_all); rng.shuffle(wp_all)
        got = 0
        cap = 1500 if (H, W) != (14, 6) else 50
        for r in rp_all:
            for c in wp_all:
                if H == W and r > c: continue
                if r.count(1) + c.count(1) < 3: continue
                if check_unordered_pair(r, c)[0]:
                    pool.append((list(r), list(c)))
                    got += 1
                    if got >= cap: break
            if got >= cap: break
    return pool


def make_contraction_seeds(rng):
    """Contract K=20, K=21 champions, and top (19,0) elites down to H+W=20 (18, 1) seeds."""
    bases = [
        ([1, 4, 1, 7, 5, 4, 3, 2, 3, 2, 1, 2], [1, 3, 2, 4, 5, 6, 7, 5, 1, 1]),
        ([2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [1, 1, 2, 3, 7, 6, 5, 4, 5, 1]),
        ([2, 1, 2, 2, 3, 5, 7, 1, 2, 4, 3, 1, 2], [1, 6, 7, 6, 5, 4, 5, 1]),
        ([2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2], [2, 2, 3, 7, 6, 5, 4, 5, 1]),
        ([2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 1, 2], [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]),
    ]
    # Also load top 15 from Pillar 2 if available!
    pb0_fp = os.path.join(GOAL_DIR, "pb_k19_0h0v_summary.json")
    if os.path.exists(pb0_fp):
        d = json.load(open(pb0_fp))
        for e in d.get("top30", [])[:15]:
            bases.append((e["r"], e["c"]))

    out, seen = [], set()
    for r0, c0 in bases:
        for _ in range(120):
            r, c = list(r0), list(c0)
            while len(r) + len(c) > 20:
                arr = r if (len(r) >= len(c) and rng.random() < 0.7) else c
                merg = [j for j in range(len(arr) - 1) if arr[j] + arr[j + 1] <= 9]
                if not merg: break
                j = rng.choice(merg)
                arr[j:j + 2] = [arr[j] + arr[j + 1]]
            r, c = orient_shape(r, c)
            if grid_valid_18(r, c):
                k = canon_key(r, c)
                if k not in seen:
                    seen.add(k); out.append((r, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--time-budget", type=float, default=7200.0)
    ap.add_argument("--cands-per-round", type=int, default=16000)
    ap.add_argument("--screen-per-round", type=int, default=1000)
    ap.add_argument("--grade-per-round", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    os.makedirs(GOAL_DIR, exist_ok=True)
    t0 = time.time()
    rng = random.Random(args.seed)

    ds_path = os.path.join(GOAL_DIR, "pb_k19_s1_dataset.jsonl")
    weights_path = os.path.join(GOAL_DIR, "axial_pb_k19_s1.pt")

    # Seed dataset from pillar1_part4 if starting fresh
    if not os.path.exists(ds_path):
        p4 = os.path.join(GOAL_DIR, "pillar1_part4_18_1.json")
        if os.path.exists(p4):
            d = json.load(open(p4))
            with open(ds_path, "w") as f:
                for e in d.get("top20", []):
                    if e.get("max_areas", 0) > 0:
                        f.write(json.dumps(e) + "\n")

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

    lb_pool = build_lb_pair_pool(rng)
    contr_seeds = make_contraction_seeds(rng)
    print(f"=== PILLAR 3: GPU PATTERNBOOST-K19 (18, 1) | init_graded={len(graded)} | lb_pool={len(lb_pool)} | contr_seeds={len(contr_seeds)} ===", flush=True)

    seen_screened = set(graded.keys())
    found_files = []

    for rd in range(1, args.rounds + 1):
        if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
            print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
            break

        rt0 = time.time()
        all_elites = sorted(elites_by_bucket.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))
        top_elites = all_elites[:max(20, min(100, len(all_elites)))]

        use_neural = len(graded) >= 120
        train_info = {}
        if use_neural:
            init_w = weights_path if os.path.exists(weights_path) else (INIT_WEIGHTS if os.path.exists(INIT_WEIGHTS) else "")
            cmd = [
                SSEP_PY, GPU_SCRIPT, "--mode", "train",
                "--data", ds_path, "--weights", weights_path,
                "--init-weights", init_w, "--epochs", "24" if rd <= 2 else "16",
                "--lr", "5e-4" if rd <= 2 else "3e-4", "--seed", str(args.seed + rd),
            ]
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            train_info = json.loads(out)

        cands = []
        cand_seen = set(seen_screened)
        target_cands = args.cands_per_round if use_neural else args.screen_per_round * 2

        if rd == 1:
            for r, c in contr_seeds:
                k = canon_key(r, c)
                if k not in cand_seen:
                    cand_seen.add(k); cands.append((r, c))

        # 55% elite mutations
        n_mut = int(target_cands * 0.55)
        tries = 0
        while len(cands) < n_mut and top_elites and tries < n_mut * 15:
            tries += 1
            par = top_elites[int((rng.random() ** 1.8) * len(top_elites))]
            res = mutate_18(par["r"], par["c"], rng)
            if res is None: continue
            nr, nc = res
            if rng.random() < 0.35:
                res2 = mutate_18(nr, nc, rng)
                if res2 is not None: nr, nc = res2
            k = canon_key(nr, nc)
            if k not in cand_seen:
                cand_seen.add(k); cands.append((nr, nc))

        # 45% fresh orderings from LB pair pool
        tries = 0
        while len(cands) < target_cands and tries < target_cands * 12:
            tries += 1
            r_ms, c_ms = rng.choice(lb_pool)
            rr, cc = list(r_ms), list(c_ms)
            rng.shuffle(rr); rng.shuffle(cc)
            for arr in (rr, cc):
                if 1 in arr and rng.random() < 0.7:
                    i1 = arr.index(1); arr[0], arr[i1] = arr[i1], arr[0]
                if 1 in arr[1:] and rng.random() < 0.7:
                    i2 = arr.index(1, 1); arr[-1], arr[i2] = arr[i2], arr[-1]
            rr, cc = orient_shape(rr, cc)
            if exact_2d_hall_fail(len(rr), len(cc), rr, cc) is not None:
                continue
            k = canon_key(rr, cc)
            if k not in cand_seen:
                cand_seen.add(k); cands.append((rr, cc))

        if use_neural and cands:
            in_fp = os.path.join(GOAL_DIR, "_tmp_s1_cands.json")
            out_fp = os.path.join(GOAL_DIR, "_tmp_s1_scores.json")
            with open(in_fp, "w") as f: json.dump(cands, f)
            subprocess.check_output([SSEP_PY, GPU_SCRIPT, "--mode", "score", "--weights", weights_path, "--in-file", in_fp, "--out-file", out_fp], text=True)
            scores = json.load(open(out_fp))["scores"]
            order = sorted(range(len(cands)), key=lambda i: -scores[i])
        else:
            order = list(range(len(cands)))
            rng.shuffle(order)

        selected = []
        fam_cnt = Counter(); shape_cnt = Counter()
        n_exploit = int(args.screen_per_round * 0.80)
        for idx in order:
            if len(selected) >= n_exploit: break
            r, c = cands[idx]
            sh = (len(r), len(c)); fm = multiset_fam(r, c)
            if fam_cnt[fm] >= 4 or shape_cnt[sh] >= int(args.screen_per_round * 0.42): continue
            fam_cnt[fm] += 1; shape_cnt[sh] += 1
            selected.append((r, c))
        rem = list(order[n_exploit:])
        rng.shuffle(rem)
        for idx in rem:
            if len(selected) >= args.screen_per_round: break
            r, c = cands[idx]
            fm = multiset_fam(r, c)
            if fam_cnt[fm] >= 4: continue
            fam_cnt[fm] += 1; shape_cnt[(len(r), len(c))] += 1
            selected.append((r, c))

        for r, c in selected:
            seen_screened.add(canon_key(r, c))

        # Stage C: Exact unconstrained EC -> exact s<=1 5-state DFA CaDiCaL
        dfa_counts = Counter()
        dfa_surv = []
        partial_hits = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_s1_dfa_worker, [(r, c, 2, 6, 40000) for (r, c) in selected], chunksize=4):
                dfa_counts[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"].startswith("PARTIAL"):
                    partial_hits.append((res["r"], res["c"]))
                    dfa_surv.append(res)
                elif res["status"] in ("UNSAT_K19", "UNSAT_ANY_K"):
                    dfa_surv.append(res)

        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 (18,1) SOLUTION IN ROUND {rd} STAGE C: {found_files} ***", flush=True)
            break

        # Stage D: Exact Unified `sum(start)<=19` CP-SAT grading (strictly GPU-ranked order + 15% random)
        # Prioritize grids that passed unconstrained Exact Cover (`UNSAT_K19` or `PARTIAL`), then top GPU order
        n_grade = 240 if rd == 1 else args.grade_per_round
        to_grade, g_seen = [], set()
        def add_g(item):
            k = canon_key(item["r"], item["c"])
            if k not in g_seen:
                g_seen.add(k); to_grade.append(item)
        for item in dfa_surv:
            if len(to_grade) >= int(n_grade * 0.50): break
            if item["status"] != "UNSAT_ANY_K": add_g(item)
        for item in dfa_surv:
            if len(to_grade) >= int(n_grade * 0.85): break
            add_g(item)
        rem_g = [x for x in dfa_surv if canon_key(x["r"], x["c"]) not in g_seen]
        rng.shuffle(rem_g)
        for item in rem_g:
            if len(to_grade) >= n_grade: break
            add_g(item)

        rd_results = []
        esc_cands = list(partial_hits[:8])
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_cpsat_s1_grade_worker, [(x["r"], x["c"], x["conflicts"], 2, 6, 3.2, 4) for x in to_grade]):
                rd_results.append(res)
                if res.get("file"):
                    found_files.append(res["file"])
                if res["max_areas"] >= 46:
                    esc_cands.append((res["r"], res["c"]))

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
            print(f"*** STOP: FOUND VERIFIED K<=19 (18,1) SOLUTION IN ROUND {rd} STAGE D: {found_files} ***", flush=True)
            break

        # Stage E: Complete mc=49 s<=1 DFA escalation on >=46/49 or PARTIAL
        if esc_cands:
            esc_uniq, ek = [], set()
            for r, c in esc_cands:
                k = canon_key(r, c)
                if k not in ek: ek.add(k); esc_uniq.append((r, c))
            with ProcessPoolExecutor(max_workers=min(8, len(esc_uniq))) as ex:
                for res in ex.map(_s1_complete_worker, [(r, c, 200000) for (r, c) in esc_uniq[:8]]):
                    if res["status"] == "SAT" and res.get("file"):
                        found_files.append(res["file"])

        rd_ma = [x["max_areas"] for x in rd_results if x["max_areas"] > 0]
        rd_best = max(rd_ma) if rd_ma else 0
        global_best = max(x["max_areas"] for x in graded.values()) if graded else 0
        print(
            f"[S1 Rd {rd:2d}/{args.rounds} {time.time()-t0:6.1f}s | rd={time.time()-rt0:5.1f}s] "
            f"rho={train_info.get('best_val_rho', '-')} dfa={dict(dfa_counts)} | "
            f"graded={len(rd_ma)} best={rd_best} (>=44:{sum(v>=44 for v in rd_ma)} >=46:{sum(v>=46 for v in rd_ma)}) | "
            f"GLOB_BEST={global_best} DB={len(graded)}",
            flush=True,
        )
        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 (18,1) SOLUTION IN ROUND {rd} STAGE E: {found_files} ***", flush=True)
            break

    top30 = sorted(graded.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))[:30]
    summary = {
        "found": found_files,
        "total_graded": len(graded),
        "total_screened": len(seen_screened),
        "best_max_areas": top30[0]["max_areas"] if top30 else 0,
        "top30": top30,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(GOAL_DIR, "pb_k19_s1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 3 COMPLETE in {summary['elapsed_s']}s | best={summary['best_max_areas']}/49 | found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
