"""Pillar 1 (K=19 Goal): High-Signal Multi-Front Probe (~8-10 min, 32 cores).
Tests 4 untapped frontiers before launching GPU PatternBoost:
  1. Complete `mc=49` (zero caps) check on top 15 elites from dir2_m0 + dir3_m2 (including 13x8_47!).
  2. Dense 1-move & 2-move neighborhood burst (~3,000 grids) around 13x8_47, 12x9_46, 11x10_45
     (exact 0H+0V CaDiCaL mode=0 & mode=2 mc=8 + CP-SAT max_distinct_areas).
  3. Brand-new `14x7` (0H+0V, 19 lines, max_c in {6,7,8,9}) calibration (1,500 grids + CP-SAT).
  4. `(18, 1)` (10x10, 11x9, 12x8, 13x7, and all 14 `14x6` LB pairs) calibration with:
       - Unconstrained Exact Cover -> exact `s <= 1` 5-state DFA CaDiCaL (`K <= 19`)
       - Brand-new Unified Exact `K <= 19` (`sum(start) <= 19`) CP-SAT `max_distinct_areas`!
"""
import ctypes
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/k19_hunt"))
sys.path.insert(0, os.path.join(REPO, "scripts/lb"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete
from s1_sinzfree_sat import encode_exact_1split_sat
from lb_prove import partitions, check_unordered_pair
from branch2_k19_0h0v_evolution import canon_grid_key, mutate_k19


def _check_and_save_solution(H, W, r, c, chosen_polys, tag):
    g35 = polys_to_grid35(H, W, r, c, chosen_polys)
    v = verify_grid35(g35)
    print(f"!!! CANDIDATE SOLUTION ({tag}): ok={v['ok']} cuts={v['cuts']} X={v.get('X')} L={v.get('L')} !!!", flush=True)
    if v["ok"] and v["cuts"] <= 19:
        out_fp = os.path.join(OUT_DIR, f"FOUND_K{v['cuts']}_{tag}_{H}x{W}_{v['hash'][:12]}.json")
        save_verified_solution(out_fp, H, W, r, c, chosen_polys, v)
        print(f"*** SAVED VERIFIED K={v['cuts']} SOLUTION TO {out_fp} ***", flush=True)
        return out_fp
    return None


def _complete_worker(args):
    name, r, c, budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=350000)
    if len({p[1] for p in polys}) < 49:
        return {"name": name, "status": "MISS_AREA", "P": len(polys), "trunc": trunc, "dt": round(time.time() - t0, 2)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            fp = _check_and_save_solution(H, W, r, c, chosen, f"complete_{name}")
            return {"name": name, "status": "SAT", "P": len(polys), "trunc": trunc, "conf": conf, "file": fp, "dt": round(time.time() - t0, 2)}
        return {"name": name, "status": "UNSAT" if st is False else "BUDGET", "P": len(polys), "trunc": trunc, "conf": conf, "dt": round(time.time() - t0, 2)}


def _cadical_0h0v_worker(args):
    r, c, mode, mc, budget = args
    H, W = len(r), len(c)
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"status": "HALL", "conf": 0, "r": r, "c": c}
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=mc)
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
            fp = _check_and_save_solution(H, W, r, c, chosen, f"0h0v_m{mode}")
            return {"status": "SAT", "conf": conf, "r": r, "c": c, "file": fp}
        return {"status": "UNSAT" if st is False else "BUDGET", "conf": conf, "r": r, "c": c}


def _cpsat_max_areas_unified_worker(args):
    """Exact CP-SAT maximizing distinct areas in {1..49} under EITHER:
      - allow_splits == 0: strict 0H+0V prefix/suffix
      - allow_splits >= 1: exact `sum(cut_starts) <= max_cuts` across ALL grid lines simultaneously!
    Also breaks ties gently toward exact `n_pieces == 49`.
    """
    r, c, mode, mc, max_cuts, allow_splits, tl, workers = args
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
        if 1 <= ar <= 49:
            area_p[ar].append(k)
        cs = set(cells)
        for ci in cells:
            cell_p[ci].append(k)
            ri, cj = divmod(ci, W)
            if ri + 1 < H and (ci + W) in cs:
                edge_p[h_e[(ri, cj)]].append(k)
            if cj + 1 < W and (ci + 1) in cs:
                edge_p[v_e[(ri, cj)]].append(k)
    for ci in range(H * W):
        if not cell_p[ci]:
            return {"r": r, "c": c, "H": H, "W": W, "max_areas": 0, "n_pieces": 0, "dt": round(time.time() - t0, 2)}
        m.AddExactlyOne([x[k] for k in cell_p[ci]])

    tot_x = sum(x)
    m.Add(tot_x >= 46)
    m.Add(tot_x <= 52)
    dev = m.NewIntVar(0, 6, "dev49")
    m.Add(dev >= tot_x - 49)
    m.Add(dev >= 49 - tot_x)

    if allow_splits == 0:
        p_v = [m.NewBoolVar(f"p{e}") for e in range(ne)]
        s_v = [m.NewBoolVar(f"s{e}") for e in range(ne)]
        for e in range(ne):
            if edge_p[e]:
                m.Add(sum(x[k] for k in edge_p[e]) == p_v[e] + s_v[e])
            else:
                m.Add(p_v[e] == 0)
                m.Add(s_v[e] == 0)
        for i in range(H - 1):
            for j in range(1, W):
                m.AddImplication(p_v[h_e[(i, j)]], p_v[h_e[(i, j - 1)]])
                m.AddImplication(s_v[h_e[(i, j - 1)]], s_v[h_e[(i, j)]])
        for j in range(W - 1):
            for i in range(1, H):
                m.AddImplication(p_v[v_e[(i, j)]], p_v[v_e[(i - 1, j)]])
                m.AddImplication(s_v[v_e[(i - 1, j)]], s_v[v_e[(i, j)]])
    else:
        # Exact cut-segment counting: cut[e] = 1 - merged[e]; start[l, j] >= cut[l, j] - cut[l, j-1]
        cut = [m.NewBoolVar(f"c{e}") for e in range(ne)]
        for e in range(ne):
            if edge_p[e]:
                m.Add(cut[e] + sum(x[k] for k in edge_p[e]) == 1)
            else:
                m.Add(cut[e] == 1)
        starts = []
        # Horizontal lines
        for i in range(H - 1):
            starts.append(cut[h_e[(i, 0)]])
            for j in range(1, W):
                st = m.NewBoolVar(f"sh_{i}_{j}")
                m.Add(st >= cut[h_e[(i, j)]] - cut[h_e[(i, j - 1)]])
                starts.append(st)
        # Vertical lines
        for j in range(W - 1):
            starts.append(cut[v_e[(0, j)]])
            for i in range(1, H):
                st = m.NewBoolVar(f"sv_{i}_{j}")
                m.Add(st >= cut[v_e[(i, j)]] - cut[v_e[(i - 1, j)]])
                starts.append(st)
        m.Add(sum(starts) <= max_cuts)

    ys = []
    for a in range(1, 50):
        if area_p[a]:
            ya = m.NewBoolVar(f"y{a}")
            m.Add(ya <= sum(x[k] for k in area_p[a]))
            ys.append((a, ya))
    # Strongly prioritize distinct areas; gently break ties toward n_pieces==49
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
            fp = _check_and_save_solution(H, W, r, c, chosen, f"cpsat_s{allow_splits}_m{mode}")
        return {
            "r": r, "c": c, "H": H, "W": W, "max_areas": n_dist, "n_pieces": n_pcs,
            "miss": miss, "file": fp, "dt": round(time.time() - t0, 2),
        }
    return {"r": r, "c": c, "H": H, "W": W, "max_areas": 0, "n_pieces": 0, "dt": round(time.time() - t0, 2)}


def _s1_dfa_worker(args):
    """Exact unconstrained EC screen -> exact s<=1 5-state DFA CaDiCaL (K<=19) across all H+W-2 split lines."""
    r, c, mode, mc, budget = args
    H, W = len(r), len(c)
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"status": "HALL", "r": r, "c": c}
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=mc)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "r": r, "c": c}
    # Step 1: fast unconstrained Exact Cover check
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
            # Ladder / Sinz AMO
            s = [nv + i + 1 for i in range(len(lits) - 1)]
            nv += len(lits) - 1
            clauses.append([-lits[0], s[0]])
            for i in range(1, len(lits) - 1):
                clauses.append([-lits[i], s[i]])
                clauses.append([-s[i - 1], s[i]])
                clauses.append([-lits[i], -s[i - 1]])
            clauses.append([-lits[-1], -s[-1]])
    for lst in cell_v:
        clauses.append(lst)
        add_amo(lst)
    for a in range(1, 50):
        clauses.append(area_v[a])
        add_amo(area_v[a])
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(25000)
        st = s.solve_limited()
        if st is False:
            return {"status": "UNSAT_ANY_K", "r": r, "c": c}
    # Step 2: Survived unconstrained EC! Test ALL H+W-2 split lines with exact 5-state DFA!
    n_lines = (H - 1) + (W - 1)
    n_unk = 0
    for sl in range(n_lines):
        split_spec = ("H", sl) if sl < H - 1 else ("V", sl - (H - 1))
        cnf, fp_idx = encode_exact_1split_sat(H, W, polys, split_line=split_spec)
        if cnf is None:
            continue
        with Cadical195(bootstrap_with=[list(cl) for cl in cnf.clauses]) as s:
            s.conf_budget(budget)
            st = s.solve_limited()
            if st is True:
                model = set(s.get_model())
                chosen = [{"area": polys[fp_idx[i]][1], "cells": list(polys[fp_idx[i]][0])} for i in range(len(fp_idx)) if (i + 1) in model]
                fp = _check_and_save_solution(H, W, r, c, chosen, f"s1_dfa_m{mode}")
                return {"status": "SAT", "r": r, "c": c, "file": fp, "split": split_spec}
            elif st is None:
                n_unk += 1
    return {"status": "UNSAT_K19" if n_unk == 0 else f"PARTIAL_{n_unk}", "r": r, "c": c}


def generate_14x7_grids(n_target, rng):
    out, seen = [], set()
    for _ in range(n_target * 30):
        if len(out) >= n_target:
            break
        max_c = rng.choice([7, 7, 8, 8, 9, 6])
        max_r = min(49 // max_c, 7)
        # Build c of length 7 summing to 35
        c = [1] * 7
        rem_c = 35 - 7
        frozen_c = {0, 6} if rng.random() < 0.7 else ({0} if rng.random() < 0.8 else set())
        act_c = [i for i in range(7) if i not in frozen_c]
        if rem_c > len(act_c) * (max_c - 1):
            continue
        while rem_c > 0:
            i = rng.choice(act_c)
            if c[i] < max_c:
                step = min(rem_c, max_c - c[i], rng.choice([1, 2, 3]))
                c[i] += step; rem_c -= step
        # Build r of length 14 summing to 35
        r = [1] * 14
        rem_r = 35 - 14
        frozen_r = set()
        if rng.random() < 0.75: frozen_r.add(0)
        if rng.random() < 0.75: frozen_r.add(13)
        while len(frozen_r) < rng.choice([2, 3, 4]):
            frozen_r.add(rng.randrange(14))
        act_r = [i for i in range(14) if i not in frozen_r]
        if rem_r > len(act_r) * (max_r - 1):
            continue
        while rem_r > 0:
            i = rng.choice(act_r)
            if r[i] < max_r:
                step = min(rem_r, max_r - r[i], rng.choice([1, 1, 2]))
                r[i] += step; rem_r -= step
        if max(r) * max(c) > 49:
            continue
        if exact_2d_hall_fail(14, 7, r, c) is not None:
            continue
        k = canon_grid_key(r, c)
        if k not in seen:
            seen.add(k)
            out.append((r, c))
    return out


def generate_neighbors(seeds, n_target, rng):
    out, seen = [], set()
    for r, c in seeds:
        seen.add(canon_grid_key(r, c))
    # First: systematic 1-swap and +-1 transfers around the very top 6 seeds
    for r, c in seeds[:6]:
        H, W = len(r), len(c)
        for arr_idx in (0, 1):
            arr = list(r if arr_idx == 0 else c)
            other = list(c if arr_idx == 0 else r)
            L = len(arr)
            for i in range(L):
                for j in range(i + 1, L):
                    # Swap
                    if arr[i] != arr[j]:
                        na = list(arr); na[i], na[j] = na[j], na[i]
                        nr, nc = (na, other) if arr_idx == 0 else (other, na)
                        if max(nr) * max(nc) <= 49 and exact_2d_hall_fail(H, W, nr, nc) is None:
                            k = canon_grid_key(nr, nc)
                            if k not in seen:
                                seen.add(k); out.append((nr, nc))
                    # +-1 transfer
                    for di, dj in ((1, -1), (-1, 1)):
                        if arr[i] + di >= 1 and arr[j] + dj >= 1:
                            na = list(arr); na[i] += di; na[j] += dj
                            nr, nc = (na, other) if arr_idx == 0 else (other, na)
                            if max(nr) * max(nc) <= 49 and nr.count(1) + nc.count(1) >= 3 and exact_2d_hall_fail(H, W, nr, nc) is None:
                                k = canon_grid_key(nr, nc)
                                if k not in seen:
                                    seen.add(k); out.append((nr, nc))
    # Fill remainder with multi-step mutations (block relocations, core shuffles, etc.)
    tries = 0
    while len(out) < n_target and tries < n_target * 20:
        tries += 1
        r, c = rng.choice(seeds)
        res1 = mutate_k19(r, c, rng)
        if res1 is None or res1[0] is None:
            continue
        nr, nc = res1
        if rng.random() < 0.4:
            res2 = mutate_k19(nr, nc, rng)
            if res2 is not None and res2[0] is not None:
                nr, nc = res2
        H, W = len(nr), len(nc)
        if max(nr) * max(nc) <= 49 and nr.count(1) + nc.count(1) >= 3 and exact_2d_hall_fail(H, W, nr, nc) is None:
            k = canon_grid_key(nr, nc)
            if k not in seen:
                seen.add(k); out.append((nr, nc))
    return out[:n_target]


def main():
    t0 = time.time()
    rng = random.Random(20261217)
    summary = {"found": []}

    # Load top elites from dir2_m0 and dir3_m2
    d2 = json.load(open("/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/dir2_m0_summary.json"))
    d3 = json.load(open("/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/dir3_m2_summary.json"))
    elites = []
    seen_e = set()
    for e in d3["top30_max_areas"] + d2["top30_max_areas"]:
        k = canon_grid_key(e["r"], e["c"])
        if k not in seen_e:
            seen_e.add(k)
            elites.append((e["max_areas"], e["r"], e["c"]))
    elites.sort(key=lambda x: -x[0])

    # ---- PART 1: Complete mc=49 (ZERO CAPS!) on top 16 elites ----
    print(f"=== PART 1: Complete mc=49 (zero caps) on top 16 elites ({time.time()-t0:.1f}s) ===", flush=True)
    p1_jobs = [(f"e{i:02d}_{len(r)}x{len(c)}_ma{ma}", r, c, 200000) for i, (ma, r, c) in enumerate(elites[:16])]
    p1_res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_complete_worker, p1_jobs):
            p1_res.append(res)
            print(f"  {res}", flush=True)
            if res["status"] == "SAT":
                summary["found"].append(res)
    summary["part1_complete_mc49"] = p1_res

    # ---- PART 2: Neighborhood burst around top 25 elites (mode=2 mc=8 CaDiCaL + CP-SAT) ----
    print(f"\n=== PART 2: Neighborhood burst around 47/49 & top elites ({time.time()-t0:.1f}s) ===", flush=True)
    nb_grids = generate_neighbors([(r, c) for _, r, c in elites[:25]], 2400, rng)
    print(f"Generated {len(nb_grids)} unique 2D-Hall-passing neighbors.", flush=True)
    nb_jobs = [(r, c, 2, 8, 35000) for (r, c) in nb_grids]
    nb_counts = Counter()
    nb_hot = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_cadical_0h0v_worker, nb_jobs, chunksize=8):
            nb_counts[res["status"]] += 1
            if res["status"] == "SAT":
                summary["found"].append(res)
                print(f"!!! FOUND K=19 IN PART 2: {res} !!!", flush=True)
            elif res["status"] in ("UNSAT", "BUDGET") and res["conf"] >= 200:
                nb_hot.append(res)
    nb_hot.sort(key=lambda x: (-1 if x["status"] == "BUDGET" else 0, -x["conf"]))
    print(f"Part 2 CaDiCaL: {dict(nb_counts)} | hot={len(nb_hot)} ({time.time()-t0:.1f}s)", flush=True)

    # CP-SAT grade top 64 neighbors (8 parallel x 4 workers = 32 cores, 3.0s each -> ~25s!)
    nb_cp_jobs = [(x["r"], x["c"], 2, 8, 19, 0, 3.0, 4) for x in nb_hot[:64]]
    nb_cp_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_cpsat_max_areas_unified_worker, nb_cp_jobs):
            nb_cp_res.append(res)
            if res.get("file"):
                summary["found"].append(res)
    nb_cp_res.sort(key=lambda x: (-x["max_areas"], abs(x["n_pieces"] - 49)))
    print(f"Part 2 CP-SAT top 5:", [(x["H"], x["W"], x["max_areas"], x["n_pieces"], x.get("miss")) for x in nb_cp_res[:5]], flush=True)
    summary["part2_neighbors"] = {"cadical": dict(nb_counts), "top10": nb_cp_res[:10]}

    # ---- PART 3: Brand-new 14x7 (0H+0V) calibration ----
    print(f"\n=== PART 3: Brand-new 14x7 (0H+0V) calibration ({time.time()-t0:.1f}s) ===", flush=True)
    g14 = generate_14x7_grids(1600, rng)
    print(f"Generated {len(g14)} unique 2D-Hall-passing 14x7 grids.", flush=True)
    g14_counts = Counter()
    g14_hot = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_cadical_0h0v_worker, [(r, c, 2, 8, 35000) for (r, c) in g14], chunksize=8):
            g14_counts[res["status"]] += 1
            if res["status"] == "SAT":
                summary["found"].append(res)
                print(f"!!! FOUND K=19 ON 14x7: {res} !!!", flush=True)
            elif res["status"] in ("UNSAT", "BUDGET") and res["conf"] >= 50:
                g14_hot.append(res)
    g14_hot.sort(key=lambda x: (-1 if x["status"] == "BUDGET" else 0, -x["conf"]))
    print(f"Part 3 14x7 CaDiCaL: {dict(g14_counts)} | hot={len(g14_hot)} ({time.time()-t0:.1f}s)", flush=True)
    cp14_jobs = [(x["r"], x["c"], 2, 8, 19, 0, 3.0, 4) for x in g14_hot[:48]]
    cp14_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_cpsat_max_areas_unified_worker, cp14_jobs):
            cp14_res.append(res)
            if res.get("file"):
                summary["found"].append(res)
    cp14_res.sort(key=lambda x: (-x["max_areas"], abs(x["n_pieces"] - 49)))
    print(f"Part 3 14x7 CP-SAT top 5:", [(x["max_areas"], x["n_pieces"], x["r"], x["c"]) for x in cp14_res[:5]], flush=True)
    summary["part3_14x7"] = {"cadical": dict(g14_counts), "top10": cp14_res[:10]}

    # ---- PART 4: (18, 1) calibration (10x10, 11x9, 12x8, 13x7, and ALL 14 14x6 LB pairs!) ----
    print(f"\n=== PART 4: (18, 1) Unified K<=19 CP-SAT + s<=1 DFA SAT ({time.time()-t0:.1f}s) ===", flush=True)
    # Build diverse (18, 1) grids from LB-surviving pairs across 10x10, 11x9, 12x8, 13x7, 14x6
    s18_grids = []
    seen18 = set()
    for H, W in [(14, 6), (13, 7), (12, 8), (11, 9), (10, 10)]:
        rp_all = list(partitions(35, H))
        wp_all = list(partitions(35, W))
        rng.shuffle(rp_all); rng.shuffle(wp_all)
        target_for_shape = 200 if (H, W) != (14, 6) else 150
        found_sh = 0
        # Quick scan of pairs passing LB + n1>=3
        pairs_ok = []
        for r in rp_all:
            if r.count(1) == 0 and H >= 11: continue
            for c in wp_all:
                if H == W and r > c: continue
                if r.count(1) + c.count(1) < 3: continue
                if check_unordered_pair(r, c)[0]:
                    pairs_ok.append((list(r), list(c)))
                    if (H, W) != (14, 6) and len(pairs_ok) >= 400:
                        break
            if (H, W) != (14, 6) and len(pairs_ok) >= 400:
                break
        print(f"  Shape {H}x{W}: sampled {len(pairs_ok)} LB-surviving unordered pairs", flush=True)
        for r_ms, c_ms in pairs_ok:
            n_try = 25 if (H, W) == (14, 6) else 4
            for _ in range(n_try):
                if found_sh >= target_for_shape:
                    break
                rr, cc = list(r_ms), list(c_ms)
                rng.shuffle(rr); rng.shuffle(cc)
                # Prefer border 1s on outer edges
                for arr in (rr, cc):
                    if 1 in arr and rng.random() < 0.7:
                        i1 = arr.index(1); arr[0], arr[i1] = arr[i1], arr[0]
                    if 1 in arr[1:] and rng.random() < 0.7:
                        i2 = arr.index(1, 1); arr[-1], arr[i2] = arr[i2], arr[-1]
                if exact_2d_hall_fail(H, W, rr, cc) is not None:
                    continue
                k = canon_grid_key(rr, cc)
                if k not in seen18:
                    seen18.add(k)
                    s18_grids.append((rr, cc))
                    found_sh += 1
            if found_sh >= target_for_shape:
                break
    print(f"Generated {len(s18_grids)} diverse (18, 1) grids across 14x6..10x10.", flush=True)

    # 4a: Exact unconstrained EC -> exact s<=1 DFA CaDiCaL
    s18_counts = Counter()
    s18_surv_ec = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_s1_dfa_worker, [(r, c, 2, 6, 40000) for (r, c) in s18_grids], chunksize=4):
            s18_counts[res["status"]] += 1
            if res["status"] == "SAT":
                summary["found"].append(res)
                print(f"!!! FOUND K=19 IN (18, 1) DFA: {res} !!!", flush=True)
            elif res["status"] != "UNSAT_ANY_K" and res["status"] not in ("HALL", "MISS_AREA", "MISS_COVER"):
                s18_surv_ec.append((res["r"], res["c"]))
    print(f"Part 4a (18, 1) DFA: {dict(s18_counts)} ({time.time()-t0:.1f}s)", flush=True)

    # 4b: Benchmark Unified Exact K<=19 (`sum(start) <= 19`) CP-SAT on 64 diverse (18, 1) grids
    sample_18 = s18_surv_ec[:32] + rng.sample(s18_grids, min(64 - min(32, len(s18_surv_ec)), len(s18_grids)))
    cp18_jobs = [(r, c, 2, 6, 19, 1, 3.5, 4) for (r, c) in sample_18]
    cp18_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_cpsat_max_areas_unified_worker, cp18_jobs):
            cp18_res.append(res)
            if res.get("file"):
                summary["found"].append(res)
    cp18_res.sort(key=lambda x: (-x["max_areas"], abs(x["n_pieces"] - 49)))
    print(f"Part 4b (18, 1) Unified K<=19 CP-SAT top 8:",
          [(x["H"], x["W"], x["max_areas"], x["n_pieces"], x["dt"]) for x in cp18_res[:8]], flush=True)
    summary["part4_18_1"] = {"dfa_counts": dict(s18_counts), "top10": cp18_res[:10]}
    summary["elapsed_s"] = round(time.time() - t0, 1)

    with open(os.path.join(OUT_DIR, "pillar1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 1 COMPLETE in {summary['elapsed_s']}s (found={len(summary['found'])}) ===", flush=True)


if __name__ == "__main__":
    main()
