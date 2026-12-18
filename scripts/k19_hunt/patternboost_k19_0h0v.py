"""Pillar 2 (K=19 Goal): GPU PatternBoost-K19 on ALL (19, 0) Geometries (11x10, 12x9, 13x8, 14x7).

Closed-loop neuro-exact search combining:
  - AMD Radeon 8060S GPU Row/Column Axial Transformer trained on EXACT CP-SAT `max_distinct_areas`
    (ZERO heuristic `ov` bias, strict D4 augmentation, family-grouped validation).
  - Targeted missing-area repair mutations (explicitly boosting contiguous interval sums for
    the exact missing primes/semiprimes of 46-47/49 elites) + MAP-Elites block/cross-axis mutations
    + fresh global exploration across ALL `max_r * max_c <= 49` regimes.
  - Direct exact `0H+0V` CaDiCaL screen (`mode=2, max_c2_cells=8`) on 1,600 GPU-ranked grids/round.
  - Exact CP-SAT `max_distinct_areas` grading (280 grids/round) feeding the GPU model next round.
  - Immediate `complete_mc49` (`max_cells=49, max_reflex=99`, ZERO CAPS!) CaDiCaL escalation on
    every `>= 47/49` or `BUDGET` elite!

Durable JSONL checkpointing & auto-resume. Stops immediately upon finding & verifying K <= 19.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
SSEP_PY = "/opt/agy_home/ssep/.venv/bin/python3"
GPU_SCRIPT = os.path.join(GOAL_DIR, "gpu_axial_k19.py")
INIT_WEIGHTS = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20/step5_cores_graded/axial_graded_0h0v.pt"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/k19_hunt"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete

SHAPES_19 = [(11, 10), (12, 9), (13, 8), (14, 7)]
SHAPES_19_SET = set(SHAPES_19)


def canon_key(r, c):
    tr, tc = tuple(r), tuple(c)
    return min(
        (tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
        (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]),
    )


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


def grid_valid(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET and (W, H) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) + c.count(1) < 3:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def orient_shape(r, c):
    return (r, c) if len(r) >= len(c) else (c, r)


def random_comp(length, max_s, min_ones, rng):
    if length * max_s < 35:
        return None
    for _ in range(25):
        arr = [1] * length
        rem = 35 - length
        frozen = set()
        if min_ones >= 1 and rng.random() < 0.8: frozen.add(0)
        if min_ones >= 2 and rng.random() < 0.8: frozen.add(length - 1)
        while len(frozen) < min_ones:
            frozen.add(rng.randrange(length))
        act = [i for i in range(length) if i not in frozen]
        if rem > len(act) * (max_s - 1):
            continue
        if rng.random() < 0.45 and len(act) >= 4:
            core = [7, 6, 5, 4] if max_s == 7 else ([8, 6, 5, 4] if max_s == 8 else ([9, 5, 4, 3] if max_s == 9 else [6, 5, 4, 3]))
            pos = rng.sample(act, min(len(core), len(act)))
            ok = True
            for idx, val in zip(pos, core):
                add = min(val - 1, max_s - 1)
                if rem >= add:
                    arr[idx] += add; rem -= add
                else:
                    ok = False; break
            if not ok:
                continue
        while rem > 0:
            i = rng.choice(act)
            if arr[i] < max_s:
                step = min(rem, max_s - arr[i], rng.choice([1, 1, 2, 3]))
                arr[i] += step; rem -= step
        return arr
    return None


def random_grid_19(shape, rng):
    H, W = shape
    regimes = [(7, 7), (7, 7), (7, 7), (8, 6), (6, 8), (9, 5), (5, 9), (6, 7), (7, 6)]
    if H == 14:
        regimes = [(6, 8), (7, 7), (5, 9), (6, 7), (7, 7)]
    mr, mc = rng.choice(regimes)
    r = random_comp(H, mr, rng.choice([1, 2, 3, 4]), rng)
    c = random_comp(W, mc, rng.choice([1, 2, 3]), rng)
    if r is None or c is None:
        return None
    return r, c


def mutate_grid(r, c, rng, miss_areas=None):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.24:
        # Swap two strips on one axis
        arr = r if rng.random() < 0.55 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.48:
        # +-1 (or +-2) transfer between two strips
        arr = r if rng.random() < 0.55 else c
        i, j = rng.sample(range(len(arr)), 2)
        d = 1 if rng.random() < 0.85 else 2
        if arr[i] > d and arr[j] + d <= 9:
            arr[i] -= d; arr[j] += d
        else:
            return None
    elif op < 0.68:
        # Block relocation (move contiguous slice of length 1..4 to another position)
        arr = r if rng.random() < 0.55 else c
        L = len(arr)
        blen = rng.randint(1, min(4, L - 2))
        s = rng.randint(0, L - blen)
        blk = arr[s:s + blen]
        if rng.random() < 0.4:
            blk = blk[::-1]
        rem = arr[:s] + arr[s + blen:]
        ins = rng.randint(0, len(rem))
        arr[:] = rem[:ins] + blk + rem[ins:]
    elif op < 0.80:
        # Sub-segment reversal
        arr = r if rng.random() < 0.55 else c
        i, j = sorted(rng.sample(range(len(arr)), 2))
        arr[i:j + 1] = arr[i:j + 1][::-1]
    elif op < 0.90:
        # Edge-1 migration + interior shuffle
        arr = r if rng.random() < 0.5 else c
        ones = [i for i, v in enumerate(arr) if v == 1]
        if ones:
            idx = rng.choice(ones)
            target = 0 if rng.random() < 0.5 else len(arr) - 1
            arr[idx], arr[target] = arr[target], arr[idx]
        else:
            return None
    else:
        # Cross-axis split/merge keeping H+W = 21 (e.g. 12x9 <-> 13x8 <-> 14x7 <-> 11x10)
        if rng.random() < 0.5:
            src, dst = r, c
        else:
            src, dst = c, r
        # Split one strip >= 2 in src, merge two adjacent in dst
        splittable = [i for i, v in enumerate(src) if v >= 2]
        if not splittable or len(dst) < 8:
            return None
        si = rng.choice(splittable)
        a = rng.randint(1, src[si] - 1)
        b = src[si] - a
        nsrc = src[:si] + [a, b] + src[si + 1:]
        # Merge two adjacent in dst with sum <= 9
        merg = [j for j in range(len(dst) - 1) if dst[j] + dst[j + 1] <= 9]
        if not merg:
            return None
        mj = rng.choice(merg)
        ndst = dst[:mj] + [dst[mj] + dst[mj + 1]] + dst[mj + 2:]
        r, c = orient_shape(nsrc, ndst)

    r, c = orient_shape(r, c)
    if not grid_valid(r, c):
        return None
    return r, c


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
            fp = _check_and_save(H, W, r, c, chosen, f"pb_cadical_m{mode}")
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
            fp = _check_and_save(H, W, r, c, chosen, "pb_complete_mc49")
            return {"status": "SAT", "P": len(polys), "trunc": trunc, "conflicts": conf, "r": r, "c": c, "file": fp, "dt": round(time.time() - t0, 2)}
        return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys), "trunc": trunc, "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 2)}


def _cpsat_grade_worker(args):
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
            fp = _check_and_save(H, W, r, c, chosen, f"pb_cpsat_m{mode}")
        return {
            "r": r, "c": c, "H": H, "W": W, "max_areas": n_dist, "n_pieces": n_pcs,
            "conflicts": conflicts, "miss": miss, "file": fp, "dt": round(time.time() - t0, 2),
        }
    return {"r": r, "c": c, "H": H, "W": W, "max_areas": 0, "n_pieces": 0, "conflicts": conflicts, "miss": []}


def bootstrap_dataset(ds_path):
    """Import all existing exact-graded K=19 (19, 0) records if dataset doesn't exist yet."""
    if os.path.exists(ds_path) and os.path.getsize(ds_path) > 100:
        return
    seeds = []
    seen = set()
    def add_rec(r, c, ma, npcs=49, conf=0, miss=None):
        r, c = orient_shape(list(r), list(c))
        k = canon_key(r, c)
        if k in seen: return
        seen.add(k)
        seeds.append({"r": r, "c": c, "H": len(r), "W": len(c), "max_areas": int(ma),
                      "n_pieces": int(npcs), "conflicts": int(conf), "miss": miss or []})

    for fp in [
        "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/dir3_m2_summary.json",
        "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/dir2_m0_summary.json",
    ]:
        if os.path.exists(fp):
            d = json.load(open(fp))
            for e in d.get("top30_max_areas", []):
                add_rec(e["r"], e["c"], e["max_areas"], 49, e.get("conflicts", 0))
    p1 = os.path.join(GOAL_DIR, "pillar1_summary.json")
    if os.path.exists(p1):
        d = json.load(open(p1))
        for sec in ("part2_neighbors", "part3_14x7"):
            for e in d.get(sec, {}).get("top10", []):
                add_rec(e["r"], e["c"], e["max_areas"], e.get("n_pieces", 49), 0, e.get("miss", []))
    with open(ds_path, "w") as f:
        for s in seeds:
            f.write(json.dumps(s) + "\n")
    print(f"Bootstrapped {len(seeds)} seed exact records into {ds_path}.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--time-budget", type=float, default=9000.0)
    ap.add_argument("--cands-per-round", type=int, default=24000)
    ap.add_argument("--screen-per-round", type=int, default=1400)
    ap.add_argument("--grade-per-round", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    os.makedirs(GOAL_DIR, exist_ok=True)
    t0 = time.time()
    rng = random.Random(args.seed)

    ds_path = os.path.join(GOAL_DIR, "pb_k19_0h0v_dataset.jsonl")
    weights_path = os.path.join(GOAL_DIR, "axial_pb_k19_0h0v.pt")
    bootstrap_dataset(ds_path)

    # Load all already-graded grids & build MAP-Elites archive
    graded = {}
    elites_by_bucket = {}  # (H, W, fam) -> best rec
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

    seen_screened = set(graded.keys())
    found_files = []

    print(f"=== PILLAR 2: GPU PATTERNBOOST-K19 (0H+0V) | init_graded={len(graded)} | rounds={args.rounds} ===", flush=True)

    for rd in range(1, args.rounds + 1):
        if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
            print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
            break

        rt0 = time.time()
        all_elites = sorted(elites_by_bucket.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))
        top_elites = all_elites[:max(20, min(120, len(all_elites)))]
        best_ma = top_elites[0]["max_areas"] if top_elites else 0

        # ---- Stage A: Train Axial Transformer on AMD Radeon 8060S GPU ----
        use_neural = len(graded) >= 120
        train_info = {}
        if use_neural:
            init_w = weights_path if os.path.exists(weights_path) else INIT_WEIGHTS
            cmd = [
                SSEP_PY, GPU_SCRIPT, "--mode", "train",
                "--data", ds_path, "--weights", weights_path,
                "--init-weights", init_w, "--epochs", "28" if rd == 1 else "18",
                "--lr", "5e-4" if rd == 1 else "3e-4", "--seed", str(args.seed + rd),
            ]
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            train_info = json.loads(out)

        # ---- Stage B: Propose massive diverse candidate pool + GPU score ----
        cands = []
        cand_seen = set(seen_screened)
        target_cands = args.cands_per_round if use_neural else args.screen_per_round * 2

        # 55% elite mutations (including targeted missing-area check)
        n_mut_target = int(target_cands * 0.55)
        tries = 0
        while len(cands) < n_mut_target and tries < n_mut_target * 12:
            tries += 1
            # Weighted pick favoring top elites while preserving diversity
            par = top_elites[int((rng.random() ** 1.8) * len(top_elites))] if top_elites else None
            if par is None:
                break
            res = mutate_grid(par["r"], par["c"], rng, par.get("miss"))
            if res is None: continue
            nr, nc = res
            if rng.random() < 0.35:
                res2 = mutate_grid(nr, nc, rng, par.get("miss"))
                if res2 is not None: nr, nc = res2
            # If parent missed specific primes/semiprimes, give a slight preference to grids realizing them
            miss = par.get("miss") or []
            if miss and rng.random() < 0.4:
                sr_i = interval_sums(nr)
                sc_i = interval_sums(nc)
                # Check if at least one missing prime/half-even appears in interval sums
                targets_1d = set()
                for ma_m in miss:
                    targets_1d.add(ma_m)
                    if ma_m % 2 == 0: targets_1d.add(ma_m // 2)
                if not ((sr_i & targets_1d) or (sc_i & targets_1d)):
                    continue
            k = canon_key(nr, nc)
            if k not in cand_seen:
                cand_seen.add(k); cands.append((nr, nc))

        # 45% global fresh exploration across ALL 4 shapes (11x10, 12x9, 13x8, 14x7)
        tries = 0
        while len(cands) < target_cands and tries < target_cands * 15:
            tries += 1
            sh = rng.choice(SHAPES_19)
            res = random_grid_19(sh, rng)
            if res is None: continue
            nr, nc = orient_shape(*res)
            if not grid_valid(nr, nc): continue
            k = canon_key(nr, nc)
            if k not in cand_seen:
                cand_seen.add(k); cands.append((nr, nc))

        # Score with GPU Axial Transformer if trained
        if use_neural and cands:
            in_fp = os.path.join(GOAL_DIR, "_tmp_cands.json")
            out_fp = os.path.join(GOAL_DIR, "_tmp_scores.json")
            with open(in_fp, "w") as f:
                json.dump(cands, f)
            cmd = [SSEP_PY, GPU_SCRIPT, "--mode", "score", "--weights", weights_path, "--in-file", in_fp, "--out-file", out_fp]
            score_meta = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])
            sc_data = json.load(open(out_fp))
            scores = sc_data["scores"]
            order = sorted(range(len(cands)), key=lambda i: -scores[i])
        else:
            score_meta = {"scored": 0}
            order = list(range(len(cands)))
            rng.shuffle(order)

        # Select `screen_per_round` with strict diversity quotas per family AND per shape!
        selected = []
        fam_cnt = Counter()
        shape_cnt = Counter()
        max_per_fam = 4
        max_per_shape = int(args.screen_per_round * 0.42)
        # First 80%: top GPU-ranked subject to diversity caps
        n_exploit = int(args.screen_per_round * 0.80)
        for idx in order:
            if len(selected) >= n_exploit: break
            r, c = cands[idx]
            sh = (len(r), len(c))
            fm = multiset_fam(r, c)
            if fam_cnt[fm] >= max_per_fam or shape_cnt[sh] >= max_per_shape:
                continue
            fam_cnt[fm] += 1; shape_cnt[sh] += 1
            selected.append((r, c))
        # Last 20%: uniform random exploration from remaining candidates
        rem_idxs = [i for i in order[n_exploit:] if (cands[i][0], cands[i][1])]
        rng.shuffle(rem_idxs)
        for idx in rem_idxs:
            if len(selected) >= args.screen_per_round: break
            r, c = cands[idx]
            fm = multiset_fam(r, c)
            if fam_cnt[fm] >= max_per_fam: continue
            fam_cnt[fm] += 1; shape_cnt[(len(r), len(c))] += 1
            selected.append((r, c))

        for r, c in selected:
            seen_screened.add(canon_key(r, c))

        # ---- Stage C: Exact 0H+0V CaDiCaL screen (`mode=2, mc=8`, 32 cores) ----
        cad_counts = Counter()
        cad_surv = []
        budget_hits = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_cadical_worker, [(r, c, 2, 8, 35000) for (r, c) in selected], chunksize=8):
                cad_counts[res["status"]] += 1
                if res["status"] == "SAT" and res.get("file"):
                    found_files.append(res["file"])
                elif res["status"] == "BUDGET":
                    budget_hits.append(res)
                    cad_surv.append(res)
                elif res["status"] == "UNSAT":
                    cad_surv.append(res)

        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN ROUND {rd} STAGE C: {found_files} ***", flush=True)
            break

        # ---- Stage D: Exact CP-SAT `max_distinct_areas` grading (8 parallel x 4 workers = 32 cores) ----
        # CRITICAL LESSON FROM PILLAR 1: Do NOT bias toward high CDCL conflicts (13x8_47 had only 285
        # conflicts while 35k-conflict BUDGET grids scored 41-45!). Grade 85% strictly in GPU-rank
        # order (Stage B order) + 15% uniform random calibration across all screened grids!
        n_grade = 320 if rd == 1 else args.grade_per_round
        to_grade = []
        g_seen = set()
        def add_g(item):
            k = canon_key(item["r"], item["c"])
            if k not in g_seen:
                g_seen.add(k); to_grade.append(item)
        # Preserve exact Stage-B GPU-ranked order for top 85%
        for item in cad_surv:
            if len(to_grade) >= int(n_grade * 0.85): break
            add_g(item)
        rem_surv = [x for x in cad_surv if canon_key(x["r"], x["c"]) not in g_seen]
        rng.shuffle(rem_surv)
        for item in rem_surv:
            if len(to_grade) >= n_grade: break
            add_g(item)

        cp_jobs = [(x["r"], x["c"], x["conflicts"], 2, 8, 2.8, 4) for x in to_grade]
        rd_results = []
        esc_cands = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_cpsat_grade_worker, cp_jobs):
                rd_results.append(res)
                if res.get("file"):
                    found_files.append(res["file"])
                if res["max_areas"] >= 47:
                    esc_cands.append((res["r"], res["c"]))

        # Append all new exact labels to durable JSONL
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
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN ROUND {rd} STAGE D: {found_files} ***", flush=True)
            break

        # ---- Stage E: Immediate `complete_mc49` (ZERO CAPS!) escalation on >=47/49 & BUDGET ----
        for b in budget_hits[:12]:
            esc_cands.append((b["r"], b["c"]))
        esc_uniq = []
        ek = set()
        for r, c in esc_cands:
            k = canon_key(r, c)
            if k not in ek:
                ek.add(k); esc_uniq.append((r, c))
        esc_res = []
        if esc_uniq:
            with ProcessPoolExecutor(max_workers=min(16, len(esc_uniq))) as ex:
                for res in ex.map(_complete_mc49_worker, [(r, c, 400000) for (r, c) in esc_uniq[:16]]):
                    esc_res.append(res)
                    if res["status"] == "SAT" and res.get("file"):
                        found_files.append(res["file"])

        rd_ma = [x["max_areas"] for x in rd_results if x["max_areas"] > 0]
        rd_best = max(rd_ma) if rd_ma else 0
        rd_ge45 = sum(1 for v in rd_ma if v >= 45)
        rd_ge46 = sum(1 for v in rd_ma if v >= 46)
        rd_ge47 = sum(1 for v in rd_ma if v >= 47)
        global_best = max(x["max_areas"] for x in graded.values())
        print(
            f"[Rd {rd:2d}/{args.rounds} {time.time()-t0:6.1f}s | rd={time.time()-rt0:5.1f}s] "
            f"rho={train_info.get('best_val_rho', '-')} cands={len(cands)} sel={dict(shape_cnt)} | "
            f"cad={dict(cad_counts)} | graded={len(rd_ma)} best={rd_best} (>=45:{rd_ge45} >=46:{rd_ge46} >=47:{rd_ge47}) "
            f"esc={len(esc_res)} | GLOB_BEST={global_best} DB={len(graded)}",
            flush=True,
        )
        if rd_ge47 > 0:
            for x in sorted([z for z in rd_results if z["max_areas"] >= 47], key=lambda z: (-z["max_areas"], abs(z["n_pieces"] - 49)))[:5]:
                print(f"    *** >=47/49 HIT: {x['H']}x{x['W']} ma={x['max_areas']} np={x['n_pieces']} miss={x['miss']} r={x['r']} c={x['c']}", flush=True)

        if found_files:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN ROUND {rd} STAGE E: {found_files} ***", flush=True)
            break

    # Save summary snapshot
    top30 = sorted(graded.values(), key=lambda x: (-x["max_areas"], abs(x.get("n_pieces", 49) - 49)))[:30]
    summary = {
        "found": found_files,
        "total_graded": len(graded),
        "total_screened": len(seen_screened),
        "best_max_areas": top30[0]["max_areas"] if top30 else 0,
        "count_ge46": sum(1 for x in graded.values() if x["max_areas"] >= 46),
        "count_ge47": sum(1 for x in graded.values() if x["max_areas"] >= 47),
        "count_ge48": sum(1 for x in graded.values() if x["max_areas"] >= 48),
        "top30": top30,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(GOAL_DIR, "pb_k19_0h0v_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 2 COMPLETE in {summary['elapsed_s']}s | best={summary['best_max_areas']}/49 | found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
