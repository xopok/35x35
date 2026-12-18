"""Pillar 14 (K=19 Goal): Diversity-Driven Exact-Active `min-L_LP` (19, 0) Manifold Expansion + 1M-conf `complete_mc49`!

Breakthrough motivation discovered between Pillars 12 and 13:
  - In Pillar 12, minimizing `old_LP = sum(sH + sV)` rewarded `n1 = 3` (few 1-strips, LP = 18.40)
    whose exact-active (`sum s == 1` on all 19 lines, `X - L == 29`) minimum fractional reflex count
    was `L_LP = 8.33..9.23`!
  - By contrast, the external engineer's verified K=20 solution (`12x10`, `n1 = 6`) has
    `exact-active min-L_LP = 4.8106` (integer L = 8)!
  - Across all 228 Pillar 12 `LP_OK` grids, the lowest `L_LP` was `7.1716` on `12x9` (`n1 = 5`, (7,7) core),
    and Pillar 12 had only explored 18 unique multisets because 85% of mutations clustered locally.

Pillar 14 directly optimizes the single-solve EXACT-ACTIVE 19-line `0H+0V` `min-L_LP`:
  - Constraints: exact cell cover, exact area 1..49 cover, exact `0H+0V` flow (`sum_j sH[i,j] == 1`
    and `sum_i sV[j,i] == 1` on ALL 19 lines), exact reflex start/end valid inequalities, and
    exact Euler coupling `X - L == 29` (`48 + L - X == 19`).
  - Objective: MINIMIZE `L_LP = sum r(p) x_p` (fractional reflex corners!).
  - Any valid K=19 `0H+0V` integer solution MUST be feasible in this LP with `L_LP <= L_int`.
  - GPU Axial Transformer (Radeon 8060S) jointly maximizes `P(LP_OK)` and `(-L_LP)` with strong
    multiset-novelty bonuses + per-multiset caps (`<= 8/round`) to blow past 18 families into 100+
    diverse `LP_OK` families across 11x10, 12x9, 13x8 (`n1 = 2..7`, `(7,7)/(6,7)/(6,8)`).
  - Immediately escalates EVERY newly discovered `LP_OK` grid (prioritizing lowest `L_LP`!) to
    EXACT ZERO-CAP `complete_mc49` (`max_cells=49, max_reflex=99, zs_only=1`) CaDiCaL (`1,000,000` conf)!

Stops immediately upon finding & verifying a K <= 19 solution on the full 35x35 grid!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import multiprocessing
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
CPSAT_PY = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/.venv_cpsat/bin/python"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/neural_grid"))

from fast_enum_zs import enumerate_polys_zs
from highs_direct import DirectHighsModel, INF
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from axial_transformer import AxialGridValueNet, featurize_grid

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


def grid_valid_19(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) < 1 or c.count(1) < 1:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def _eval_exact_active_minL_worker(args):
    r, c = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    n_p = len(polys)
    if n_p > 22000:
        return {"r": r, "c": c, "H": H, "W": W, "l_lp": 99.0, "status": "TOO_MANY_P", "P": n_p}
    if len({p[1] for p in polys}) < 49:
        return {"r": r, "c": c, "H": H, "W": W, "l_lp": 99.0, "status": "MISS_AREA", "P": n_p}

    poly_sets = [set(cells) for cells, _, _ in polys]
    reflex_arr = np.array([rx for _, _, rx in polys], dtype=np.float64)
    n_v = (H - 1) * (W - 1)
    n_he = (H - 1) * W
    n_ve = H * (W - 1)

    rows_i, cols_j, vals_v, row_lb, row_ub = [], [], [], [], []
    def add_row(entries, lb, ub):
        ridx = len(row_lb)
        for cidx, v in entries:
            rows_i.append(ridx); cols_j.append(cidx); vals_v.append(v)
        row_lb.append(lb); row_ub.append(ub)

    col_cost, col_lb, col_ub, integ = [], [], [], []
    def add_vars(count, cost=0.0, lb=0.0, ub=1.0):
        st = len(col_cost)
        col_cost.extend([cost] * count if np.ndim(cost) == 0 else cost)
        col_lb.extend([lb] * count); col_ub.extend([ub] * count); integ.extend([0] * count)
        return st

    add_vars(n_p, cost=reflex_arr, lb=0.0, ub=1.0)
    cell_p = [[] for _ in range(H * W)]
    area_p = [[] for _ in range(50)]
    he_m = [[] for _ in range(n_he)]
    ve_m = [[] for _ in range(n_ve)]
    for k, (cells, ar, _) in enumerate(polys):
        pset = poly_sets[k]
        if 1 <= ar <= 49:
            area_p[ar].append(k)
        for cl in cells:
            cell_p[cl].append(k)
            i, j = divmod(cl, W)
            if i + 1 < H and (cl + W) in pset:
                he_m[i * W + j].append(k)
            if j + 1 < W and (cl + 1) in pset:
                ve_m[i * (W - 1) + j].append(k)

    for cl in range(H * W):
        add_row([(k, 1.0) for k in cell_p[cl]], 1.0, 1.0)
    for a in range(1, 50):
        add_row([(k, 1.0) for k in area_p[a]], 1.0, 1.0)

    xv_start = add_vars(n_v, 0.0, 0.0, 1.0)
    q = [[[] for _ in range(n_v)] for _ in range(4)]
    w3 = [[[] for _ in range(n_v)] for _ in range(4)]
    for k, pset in enumerate(poly_sets):
        vs = set()
        for cl in pset:
            i, j = divmod(cl, W)
            for vi in (i - 1, i):
                if 0 <= vi < H - 1:
                    for vj in (j - 1, j):
                        if 0 <= vj < W - 1:
                            vs.add(vi * (W - 1) + vj)
        for vidx in vs:
            vi, vj = divmod(vidx, W - 1)
            c0 = vi * W + vj
            bs = (c0 in pset, (c0 + 1) in pset, (c0 + W) in pset, (c0 + W + 1) in pset)
            s = sum(bs)
            if s == 1:
                q[bs.index(True)][vidx].append(k)
            elif s == 3:
                w3[bs.index(False)][vidx].append(k)

    for vidx in range(n_v):
        for t in range(4):
            add_row([(xv_start + vidx, 1.0)] + [(k, -1.0) for k in q[t][vidx]], -INF, 0.0)

    sH = add_vars((H - 1) * (W + 1), 0.0, 0.0, 1.0)
    tH = add_vars((H - 1) * (W + 1), 0.0, 0.0, 1.0)
    sV = add_vars((W - 1) * (H + 1), 0.0, 0.0, 1.0)
    tV = add_vars((W - 1) * (H + 1), 0.0, 0.0, 1.0)

    for i in range(H - 1):
        for j in range(W + 1):
            agg = {sH + i * (W + 1) + j: 1.0, tH + i * (W + 1) + j: -1.0}
            rhs = 0.0
            if j < W:
                rhs += 1.0
                for k in he_m[i * W + j]:
                    agg[k] = agg.get(k, 0.0) + 1.0
            if j > 0:
                rhs -= 1.0
                for k in he_m[i * W + j - 1]:
                    agg[k] = agg.get(k, 0.0) - 1.0
            add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)
        add_row([(sH + i * (W + 1) + j, 1.0) for j in range(W + 1)], 1.0, 1.0)

    for j in range(W - 1):
        for i in range(H + 1):
            agg = {sV + j * (H + 1) + i: 1.0, tV + j * (H + 1) + i: -1.0}
            rhs = 0.0
            if i < H:
                rhs += 1.0
                for k in ve_m[i * (W - 1) + j]:
                    agg[k] = agg.get(k, 0.0) + 1.0
            if i > 0:
                rhs -= 1.0
                for k in ve_m[(i - 1) * (W - 1) + j]:
                    agg[k] = agg.get(k, 0.0) - 1.0
            add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)
        add_row([(sV + j * (H + 1) + i, 1.0) for i in range(H + 1)], 1.0, 1.0)

    for vidx in range(n_v):
        vi, vj = divmod(vidx, W - 1)
        sh = sH + vi * (W + 1) + vj + 1; th = tH + vi * (W + 1) + vj + 1
        sv = sV + vj * (H + 1) + vi + 1; tv = tV + vj * (H + 1) + vi + 1
        if w3[1][vidx] or w3[3][vidx]:
            add_row([(sh, 1.0)] + [(k, -1.0) for k in w3[1][vidx] + w3[3][vidx]], 0.0, INF)
        if w3[0][vidx] or w3[2][vidx]:
            add_row([(th, 1.0)] + [(k, -1.0) for k in w3[0][vidx] + w3[2][vidx]], 0.0, INF)
        if w3[2][vidx] or w3[3][vidx]:
            add_row([(sv, 1.0)] + [(k, -1.0) for k in w3[2][vidx] + w3[3][vidx]], 0.0, INF)
        if w3[0][vidx] or w3[1][vidx]:
            add_row([(tv, 1.0)] + [(k, -1.0) for k in w3[0][vidx] + w3[1][vidx]], 0.0, INF)

    # Exact Euler coupling for 19-line 0H+0V: 48 + L - X == 19 <=> X - L == 29
    entries = [(xv_start + vidx, 1.0) for vidx in range(n_v)] + [(k, -float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
    add_row(entries, 29.0, 29.0)

    A = coo_matrix((vals_v, (rows_i, cols_j)), shape=(len(row_lb), len(col_cost)), dtype=np.float64).tocsc()
    m = DirectHighsModel(threads=1, seed=0, verbose=False)
    m.load_csc(col_cost, col_lb, col_ub, integ, A, row_lb, row_ub, offset=0.0)
    res = m.solve(time_limit=4.5, lp_only=True)
    st = str(res.get("status", ""))
    if res["feasible"] and "kOptimal" in st:
        return {"r": r, "c": c, "H": H, "W": W, "l_lp": round(float(res["obj"]), 4), "status": "LP_OK", "P": n_p}
    if "kTimeLimit" in st:
        return {"r": r, "c": c, "H": H, "W": W, "l_lp": 99.0, "status": "LP_TIMEOUT", "P": n_p}
    return {"r": r, "c": c, "H": H, "W": W, "l_lp": 22.0, "status": "LP_INFEAS", "P": n_p}


def _feat_chunk_worker(chunk):
    B = len(chunk)
    cfs = np.empty((B, 14, 14, 34), dtype=np.float32)
    vms = np.empty((B, 14, 14), dtype=bool)
    gfs = np.empty((B, 22), dtype=np.float32)
    for j, (r, c) in enumerate(chunk):
        L_min = max(4, 9 - (r.count(1) + c.count(1)))
        cfs[j], vms[j], gfs[j] = featurize_grid(r, c, L_min=L_min, n_p=3000, pmask=0)
    return cfs, vms, gfs


def parallel_featurize(grids, ex):
    if not grids:
        return np.zeros((0, 14, 14, 34), np.float32), np.zeros((0, 14, 14), bool), np.zeros((0, 22), np.float32)
    csz = max(64, len(grids) // 32 + 1)
    chunks = [grids[i:i + csz] for i in range(0, len(grids), csz)]
    parts = list(ex.map(_feat_chunk_worker, chunks))
    return (
        np.concatenate([p[0] for p in parts], axis=0),
        np.concatenate([p[1] for p in parts], axis=0),
        np.concatenate([p[2] for p in parts], axis=0),
    )


def escalate_exact_cadical_batch(grids, budget=1000000):
    if not grids:
        return []
    in_fp = os.path.join(GOAL_DIR, "_tmp_p14_esc.json")
    out_fp = os.path.join(GOAL_DIR, "_tmp_p14_esc_out.json")
    with open(in_fp, "w") as f:
        json.dump(grids, f)
    code = f"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pysat.solvers import Cadical195
sys.path.insert(0, "{REPO}/src")
sys.path.insert(0, "{REPO}/scripts/exact_k20")
from step1_pool_audit import enumerate_complete
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

def work(rc):
    r, c = rc
    H, W = len(r), len(c)
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=350000)
    if len({{p[1] for p in polys}}) < 49:
        return {{"status": "MISS_AREA", "r": r, "c": c}}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget({budget})
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{{"area": polys[k][1], "cells": list(polys[k][0])}} for k in range(len(polys)) if (k + 1) in model]
            g35 = polys_to_grid35(H, W, r, c, chosen)
            v = verify_grid35(g35)
            if v["ok"] and v["cuts"] <= 19:
                fp = os.path.join("{GOAL_DIR}", f"FOUND_K{{v['cuts']}}_p14_minL_{{H}}x{{W}}_{{v['hash'][:12]}}.json")
                save_verified_solution(fp, H, W, r, c, chosen, v)
                return {{"status": "SAT", "file": fp, "conf": conf, "r": r, "c": c}}
        return {{"status": "UNSAT" if st is False else "BUDGET", "conf": conf, "r": r, "c": c}}

grids = json.load(open("{in_fp}"))
with ProcessPoolExecutor(max_workers=min(32, max(1, len(grids)))) as ex:
    out = list(ex.map(work, grids))
json.dump(out, open("{out_fp}", "w"))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([CPSAT_PY, "-c", code], check=True, env=env)
    return json.load(open(out_fp))


def mutate_diverse_19(r, c, rng):
    """Rich multiset-changing + order-changing mutations designed to jump to NEW flow_reflex families!"""
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.22:
        # Single transfer -> NEW multiset!
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < 8:
            arr[i] -= 1; arr[j] += 1
    elif op < 0.42:
        # Double transfer (or both-axis transfer!) -> jump 2 steps in multiset space!
        for _ in range(2):
            arr = r if rng.random() < 0.5 else c
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < 8:
                arr[i] -= 1; arr[j] += 1
    elif op < 0.58:
        # Inject an extra 1-strip (lower L_LP!) by transferring 2->1 and k->k+1
        arr = r if rng.random() < 0.5 else c
        twos = [i for i, x in enumerate(arr) if x == 2]
        inc = [i for i, x in enumerate(arr) if 2 <= x <= 6]
        if twos and inc:
            i = rng.choice(twos)
            j = rng.choice(inc)
            if i != j:
                arr[i] -= 1; arr[j] += 1
    elif op < 0.72:
        # Local swap or 2-3 swaps
        arr = r if rng.random() < 0.5 else c
        for _ in range(rng.randint(1, 3)):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.86:
        # Move a 1-strip to boundary or swap across both axes
        for arr in (r, c):
            if rng.random() < 0.5:
                i, j = rng.sample(range(len(arr)), 2)
                arr[i], arr[j] = arr[j], arr[i]
            else:
                ones = [i for i, x in enumerate(arr) if x == 1]
                if ones:
                    idx = rng.choice(ones)
                    tgt = rng.choice([0, len(arr) - 1, 1, len(arr) - 2])
                    arr[idx], arr[tgt] = arr[tgt], arr[idx]
    else:
        # Shape hop: 11x10 <-> 12x9 <-> 13x8
        if rng.random() < 0.5 and len(r) < 13 and len(c) > 8:
            cands_i = [i for i, v in enumerate(r) if v >= 2]
            if cands_i:
                i = rng.choice(cands_i)
                a = rng.randint(1, r[i] - 1)
                r = r[:i] + [a, r[i] - a] + r[i + 1:]
                j = rng.randrange(len(c) - 1)
                c = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
        elif len(c) < 10 and len(r) > 11:
            cands_j = [j for j, v in enumerate(c) if v >= 2]
            if cands_j:
                j = rng.choice(cands_j)
                a = rng.randint(1, c[j] - 1)
                c = c[:j] + [a, c[j] - a] + c[j + 1:]
                i = rng.randrange(len(r) - 1)
                r = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
    r, c = orient_shape(r, c)
    return (r, c) if grid_valid_19(r, c) else (None, None)


def random_lowL_19(rng):
    """Structured low-L_LP seeds (n1 = 4..7, (7,7)/(6,7)/(6,8) cores, boundary 1-strips) across 11x10, 12x9, 13x8."""
    H, W = rng.choices([(11, 10), (12, 9), (13, 8)], weights=[40, 42, 18])[0]
    mx_r, mx_c = rng.choice([(7, 7), (6, 7), (7, 6), (6, 8), (7, 7), (7, 7)])
    def build_vec(k, mx, min_ones):
        core = [1] * min_ones + list(range(2, min(mx, 7) + 1))
        if mx >= 8:
            core.append(mx)
        while len(core) > k or sum(core) + (k - len(core)) > 35:
            if len(core) <= min_ones + 1:
                return None
            core.pop(rng.randrange(min_ones, len(core)))
        v = list(core) + [1] * (k - len(core))
        rem = 35 - sum(v)
        if rem < 0:
            return None
        for _ in range(rem):
            idxs = [i for i, x in enumerate(v) if x < mx and (i >= min_ones or rng.random() < 0.1)]
            if not idxs:
                idxs = [i for i, x in enumerate(v) if x < mx]
            if not idxs:
                return None
            v[rng.choice(idxs)] += 1
        rng.shuffle(v)
        # With 50% prob place 1s on outer boundaries like EXT_K20
        if rng.random() < 0.5:
            ones = [i for i, x in enumerate(v) if x == 1]
            if len(ones) >= 1:
                v[0], v[ones[0]] = v[ones[0]], v[0]
            if len(ones) >= 2:
                o2 = [i for i, x in enumerate(v) if x == 1 and i != 0]
                if o2:
                    v[-1], v[o2[0]] = v[o2[0]], v[-1]
        return v
    n1_r = rng.choices([1, 2, 3, 4], weights=[15, 35, 35, 15])[0]
    n1_c = rng.choices([1, 2, 3], weights=[25, 45, 30])[0]
    r = build_vec(H, mx_r, n1_r)
    c = build_vec(W, mx_c, n1_c)
    if r and c:
        r, c = orient_shape(r, c)
        if grid_valid_19(r, c):
            return r, c
    return None, None


def train_axial_minL(model, ok_pool, neg_pool, ex, device, epochs=12, lr=4e-4):
    """Stratified balanced GPU training maximizing P(LP_OK) AND (-L_LP) (low fractional reflex corners!)."""
    rng = random.Random(len(ok_pool) * 37 + len(neg_pool))
    # Weight lowest-L_LP positives even higher!
    ok_sorted = sorted(ok_pool, key=lambda d: d["l_lp"])
    med_L = ok_sorted[len(ok_sorted) // 2]["l_lp"] if ok_sorted else 8.5
    p20_L = ok_sorted[max(0, len(ok_sorted) // 5)]["l_lp"] if ok_sorted else 7.6

    pos_rows = []
    # Deduplicate over-represented multisets when oversampling so GPU learns ALL families!
    by_ms = {}
    for d in ok_pool:
        by_ms.setdefault(multiset_fam(d["r"], d["c"]), []).append(d)
    for mf, lst in by_ms.items():
        lst_s = sorted(lst, key=lambda d: d["l_lp"])
        # Cap each multiset at 40 copies while giving rare low-L_LP multisets extra weight
        rep = max(1, min(14, 30 // max(1, len(lst_s))))
        for d in lst_s[:40]:
            pos_rows.extend([d] * rep)
            if d["l_lp"] <= p20_L:
                pos_rows.extend([d] * 3)
    if len(pos_rows) > 6500:
        rng.shuffle(pos_rows)
        pos_rows = pos_rows[:6500]

    neg_sample = list(neg_pool)
    rng.shuffle(neg_sample)
    neg_sample = neg_sample[:min(len(neg_sample), max(4500, len(pos_rows)))]
    train_rows = pos_rows + neg_sample
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    # Head 0: continuous low-L_LP quality = max(0, 12.0 - l_lp) / 6.0 for LP_OK else 0.0
    # Head 1: is_LP_OK
    # Head 2: LP_OK and l_lp <= med_L
    # Head 3: LP_OK and l_lp <= p20_L (elite low-L_LP manifold!)
    y_reg = np.array([max(0.0, 12.0 - d["l_lp"]) / 6.0 if d["status"] == "LP_OK" else 0.0 for d in train_rows], dtype=np.float32)
    y_ok = np.array([1.0 if d["status"] == "LP_OK" else 0.0 for d in train_rows], dtype=np.float32)
    y_med = np.array([1.0 if (d["status"] == "LP_OK" and d["l_lp"] <= med_L) else 0.0 for d in train_rows], dtype=np.float32)
    y_top = np.array([1.0 if (d["status"] == "LP_OK" and d["l_lp"] <= p20_L) else 0.0 for d in train_rows], dtype=np.float32)

    n = len(train_rows)
    n_val = max(128, n // 10)
    idx = np.arange(n)
    rng_np = np.random.default_rng(len(ok_pool) + len(neg_pool))
    rng_np.shuffle(idx)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 256
    model.train()
    for _ in range(epochs):
        perm = rng_np.permutation(tr_idx)
        for st in range(0, len(perm), bs):
            b = perm[st:st + bs]
            cf = torch.from_numpy(cfs[b]).to(device)
            vm = torch.from_numpy(vms[b]).to(device)
            gf = torch.from_numpy(gfs[b]).to(device)
            if rng.random() < 0.5:
                cf = torch.flip(cf, dims=[1]); vm = torch.flip(vm, dims=[1])
            if rng.random() < 0.5:
                cf = torch.flip(cf, dims=[2]); vm = torch.flip(vm, dims=[2])
            if rng.random() < 0.5:
                cf = cf.transpose(1, 2); vm = vm.transpose(1, 2)
            out = model(cf, vm, gf)
            loss = (
                2.0 * F.smooth_l1_loss(out[:, 0], torch.from_numpy(y_reg[b]).to(device))
                + 2.0 * F.binary_cross_entropy_with_logits(out[:, 1], torch.from_numpy(y_ok[b]).to(device))
                + 1.5 * F.binary_cross_entropy_with_logits(out[:, 2], torch.from_numpy(y_med[b]).to(device))
                + 2.0 * F.binary_cross_entropy_with_logits(out[:, 3], torch.from_numpy(y_top[b]).to(device))
            )
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        cf = torch.from_numpy(cfs[val_idx]).to(device)
        vm = torch.from_numpy(vms[val_idx]).to(device)
        gf = torch.from_numpy(gfs[val_idx]).to(device)
        out = model(cf, vm, gf).cpu().numpy()
        p_ok = 1.0 / (1.0 + np.exp(-out[:, 1]))
        p_top = 1.0 / (1.0 + np.exp(-out[:, 3]))
        sc = 1.2 * p_ok + 0.8 * p_top + 0.5 * out[:, 0]
        rho = float(spearmanr(sc, y_reg[val_idx]).statistic)
        # Compute ROC-AUC for is_LP_OK
        pos_s = p_ok[y_ok[val_idx] > 0.5]
        neg_s = p_ok[y_ok[val_idx] < 0.5]
        auc = float(np.mean(pos_s[:, None] > neg_s[None, :])) if len(pos_s) and len(neg_s) else 0.5
    return auc, rho, med_L, p20_L


def score_candidates_gpu(model, cands, ex, device):
    cfs, vms, gfs = parallel_featurize(cands, ex)
    model.eval()
    scores = np.empty(len(cands), dtype=np.float32)
    bs = 512
    with torch.no_grad():
        for st in range(0, len(cands), bs):
            cf = torch.from_numpy(cfs[st:st + bs]).to(device)
            vm = torch.from_numpy(vms[st:st + bs]).to(device)
            gf = torch.from_numpy(gfs[st:st + bs]).to(device)
            out = model(cf, vm, gf)
            sc = 1.2 * torch.sigmoid(out[:, 1]) + 0.8 * torch.sigmoid(out[:, 3]) + 0.5 * out[:, 0]
            scores[st:st + bs] = sc.cpu().numpy()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--evals-per-round", type=int, default=1400)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121814)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p14_minL.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p14_minL.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar14_minL_summary.json")

    model = AxialGridValueNet().to(device)
    init_w = os.path.join(GOAL_DIR, "axial_pb_k19_p12.pt")
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))
    elif os.path.exists(init_w):
        model.load_state_dict(torch.load(init_w, map_location=device, weights_only=True))

    seen = set()
    ok_pool = []
    neg_pool = []
    ms_ok_counts = Counter()
    ms_all_counts = Counter()
    escalated_keys = set()

    # Load existing Pillar 14 checkpoint if resuming
    if os.path.exists(ds_path):
        for l in open(ds_path):
            d = json.loads(l)
            k = canon_key(d["r"], d["c"])
            if k not in seen:
                seen.add(k)
                mf = multiset_fam(d["r"], d["c"])
                ms_all_counts[mf] += 1
                if d["status"] == "LP_OK":
                    ok_pool.append(d); ms_ok_counts[mf] += 1; escalated_keys.add(k)
                elif d["status"] == "LP_INFEAS":
                    neg_pool.append(d)

    # Also load ALL Pillar 10 v3 & Pillar 12 LP_INFEAS negatives (already proven infeasible!) + re-score all 228 P12 LP_OK with exact min-L_LP!
    p12_ok_to_score = []
    for fn in ("pb_k19_flow_reflex_v3.jsonl", "pb_k19_p12_manifold.jsonl"):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            k = canon_key(d["r"], d["c"])
            if k in seen:
                continue
            if d["status"] == "LP_OK":
                seen.add(k)
                escalated_keys.add(k)  # already escalated in P10/P12
                p12_ok_to_score.append((d["r"], d["c"]))
            elif d["status"] in ("LP_INFEAS", "LP_UNR_ONLY"):
                seen.add(k)
                neg_pool.append({"r": d["r"], "c": d["c"], "H": d["H"], "W": d["W"], "l_lp": 22.0, "status": "LP_INFEAS"})
                ms_all_counts[multiset_fam(d["r"], d["c"])] += 1

    ctx = multiprocessing.get_context("fork")
    found = []
    tot_new_ok = 0
    tot_esc = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        if p12_ok_to_score:
            scored = list(ex.map(_eval_exact_active_minL_worker, p12_ok_to_score, chunksize=4))
            with open(ds_path, "a") as f:
                for d in scored:
                    f.write(json.dumps(d) + "\n")
                    mf = multiset_fam(d["r"], d["c"])
                    ms_all_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_pool.append(d); ms_ok_counts[mf] += 1

        # Add 1,600 fresh low-L_LP (n1=4..7, (7,7), 12x9/11x10/13x8) seed wave if starting fresh!
        if len(ok_pool) <= 230 and len(ms_ok_counts) <= 20:
            fresh = []
            tries = 0
            while len(fresh) < 1600 and tries < 20000:
                tries += 1
                r, c = random_lowL_19(rng)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); fresh.append((r, c))
            fres = list(ex.map(_eval_exact_active_minL_worker, fresh, chunksize=8))
            with open(ds_path, "a") as f:
                for d in fres:
                    f.write(json.dumps(d) + "\n")
                    mf = multiset_fam(d["r"], d["c"])
                    ms_all_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_pool.append(d); ms_ok_counts[mf] += 1; tot_new_ok += 1
                    elif d["status"] == "LP_INFEAS":
                        neg_pool.append(d)

        min_L_init = min((d["l_lp"] for d in ok_pool), default=99.0)
        print(f"=== PILLAR 14: DIVERSITY-DRIVEN EXACT-ACTIVE `min-L_LP` (19,0) MANIFOLD | ok={len(ok_pool)} ({len(ms_ok_counts)} fams) neg={len(neg_pool)} min_L={min_L_init:.4f} | device={device} ===", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            auc, rho, med_L, p20_L = train_axial_minL(model, ok_pool, neg_pool, ex, device, epochs=12, lr=4e-4)
            torch.save(model.state_dict(), wt_path)

            # Build DIVERSE parent pool prioritizing LOWEST-L_LP families AND under-explored families!
            by_ms = {}
            for d in ok_pool:
                by_ms.setdefault(multiset_fam(d["r"], d["c"]), []).append(d)
            parents = []
            # Pick up to 6 lowest-L_LP grids from EVERY known LP_OK family!
            for mf, lst in sorted(by_ms.items(), key=lambda kv: min(x["l_lp"] for x in kv[1])):
                lst.sort(key=lambda x: x["l_lp"])
                parents.extend([(x["r"], x["c"]) for x in lst[:6]])

            cands = []
            cand_seen = set()
            # 60% diverse multiset-jumping mutations from LP_OK families, 40% fresh low-L_LP seeds!
            n_mut = int(args.cands_per_round * 0.60)
            tries = 0
            while len(cands) < n_mut and tries < n_mut * 8:
                tries += 1
                pr, pc = rng.choice(parents)
                nr, nc = mutate_diverse_19(pr, pc, rng)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in cand_seen:
                        cand_seen.add(k); cands.append((nr, nc))
            tries = 0
            while len(cands) < args.cands_per_round and tries < args.cands_per_round * 6:
                tries += 1
                nr, nc = random_lowL_19(rng)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in cand_seen:
                        cand_seen.add(k); cands.append((nr, nc))

            scores = score_candidates_gpu(model, cands, ex, device)

            # Strong multiset novelty bonus! Unseen multisets get +0.30 boost over over-mined ones!
            adj = []
            for idx, (r, c) in enumerate(cands):
                mf = multiset_fam(r, c)
                nov = 0.30 / (1.0 + 0.5 * ms_ok_counts[mf] + 0.03 * ms_all_counts[mf])
                # Slight extra bonus for n1 >= 4 (low-L_LP territory like EXT_K20!) and 12x9/13x8
                n1 = r.count(1) + c.count(1)
                n1_b = 0.08 if n1 >= 4 else 0.0
                adj.append((float(scores[idx]) + nov + n1_b, idx, mf))
            adj.sort(reverse=True)

            # Strict per-multiset cap = 8 per round (forces discovering NEW LP_OK families!)
            selected = []
            sel_ms = Counter()
            for sc, idx, mf in adj:
                r, c = cands[idx]
                if sel_ms[mf] >= 8:
                    continue
                selected.append((r, c))
                sel_ms[mf] += 1
                seen.add(canon_key(r, c))
                if len(selected) >= args.evals_per_round:
                    break

            rd_res = list(ex.map(_eval_exact_active_minL_worker, selected, chunksize=8))
            rd_ok = []
            new_fams_rd = 0
            with open(ds_path, "a") as f:
                for d in rd_res:
                    f.write(json.dumps(d) + "\n")
                    mf = multiset_fam(d["r"], d["c"])
                    ms_all_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        if ms_ok_counts[mf] == 0:
                            new_fams_rd += 1
                        ok_pool.append(d); ms_ok_counts[mf] += 1
                        rd_ok.append(d); tot_new_ok += 1
                    elif d["status"] == "LP_INFEAS":
                        neg_pool.append(d)

            rd_ok.sort(key=lambda d: d["l_lp"])
            # Escalate EVERY newly discovered LP_OK grid (up to 64/round, lowest L_LP first!) to 1M-conf complete_mc49!
            to_esc = []
            for d in rd_ok:
                k = canon_key(d["r"], d["c"])
                if k not in escalated_keys and len(to_esc) < 64:
                    to_esc.append((d["r"], d["c"]))
                    escalated_keys.add(k)

            esc_msg = ""
            if to_esc:
                esc_out = escalate_exact_cadical_batch(to_esc, budget=1000000)
                tot_esc += len(esc_out)
                st_c = Counter(x["status"] for x in esc_out)
                max_conf = max((x.get("conf", 0) for x in esc_out), default=0)
                esc_msg = f" | ESC_mc49({len(esc_out)}): {dict(st_c)} max_conf={max_conf}"
                for x in esc_out:
                    if x["status"] == "SAT":
                        found.append(x)
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION: {x['file']} !!!\n", flush=True)

            glob_best = min(ok_pool, key=lambda d: d["l_lp"])
            rd_min = rd_ok[0]["l_lp"] if rd_ok else 99.0
            sh_ok = dict(Counter(f"{d['H']}x{d['W']}" for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) AUC={auc:.4f} rho={rho:.4f} (p20_L={p20_L:.2f}) | "
                f"new_OK={len(rd_ok):3d}/{len(rd_res)} (+{new_fams_rd:2d} NEW fams -> {len(ms_ok_counts):3d} tot) | "
                f"rd_minL={rd_min:.4f} glob_minL={glob_best['l_lp']:.4f} ({glob_best['H']}x{glob_best['W']}, n1={glob_best['r'].count(1)+glob_best['c'].count(1)}) "
                f"sh={sh_ok}{esc_msg}",
                flush=True,
            )
            if rd_ok and rd_ok[0]["l_lp"] <= glob_best["l_lp"] + 1e-6:
                print(f"    *** NEW LOWEST L_LP={glob_best['l_lp']:.4f} ({glob_best['H']}x{glob_best['W']}, P={glob_best['P']}, n1={glob_best['r'].count(1)+glob_best['c'].count(1)}) r={glob_best['r']} c={glob_best['c']}", flush=True)
            if found:
                break

    ok_sorted = sorted(ok_pool, key=lambda d: d["l_lp"])
    summary = {
        "found": found,
        "total_ok": len(ok_pool),
        "new_ok": tot_new_ok,
        "unique_ok_fams": len(ms_ok_counts),
        "tot_escalated_mc49": tot_esc,
        "min_l_lp": ok_sorted[0]["l_lp"] if ok_sorted else None,
        "top40": ok_sorted[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 14 DONE ({summary['elapsed_s']}s) | ok={len(ok_pool)} (+{tot_new_ok} new) fams={len(ms_ok_counts)} "
          f"min_L_LP={summary['min_l_lp']} esc={tot_esc} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
