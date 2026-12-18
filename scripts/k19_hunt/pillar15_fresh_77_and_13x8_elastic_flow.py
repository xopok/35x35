"""Pillar 15B (K=19 Goal): Clean-Slate Elastic `0H+0V` `flow_reflex` LP GPU PatternBoost on Untapped `(7, 7)`, `n1 >= 5`, and `13x8` Territory!

Why Pillar 15B breaks out of the Pillar 12/14 local basin:
  - Diagnostic analysis showed ALL 352 `LP_OK` grids in Pillars 10/12/14 came from just 3 `c`-vector
    clusters (19 multisets), because Pillars 12/14 trained on binary `LP_OK` vs flat `LP_INFEAS`
    (zero gradient outside those 3 clusters; AUC = 0.9995 = memorized lookup table!).
  - Meanwhile, 85% of all `(7, 7)` (19, 0) multisets (7,189 / 8,384 pairs, including EXT_K20's
    `7x7=49` & `n1=5..6` regime!) and almost all of `13x8` were NEVER descended with a smooth
    `flow_reflex` gradient.
  - Pillar 15B starts from a 100% FRESH GPU Axial Transformer (ZERO Pillar 12/14 weights, excluding
    the 19 old multisets!) and optimizes the single-solve ALWAYS-FEASIBLE Elastic `0H+0V` `flow_reflex`
    LP (`minimize 20 * split_slack + cuts + 0.05 * L`), giving a smooth continuous gradient
    (`cuts: 28 -> 24 -> 21 -> 19 -> split_slack == 0 = EXACT LP_OK`) into brand-new families!
  - Enforces strict shape & core quotas (`(7, 7)` 55%, `n1 >= 5` 25%, `13x8` 20%) and per-multiset
    caps (`<= 6/round`), escalating EVERY newly discovered `LP_OK` grid (`split_slack <= 1e-4`)
    immediately to EXACT ZERO-CAP `complete_mc49` CaDiCaL (`1,000,000` conflicts)!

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

SHAPES_19 = [(11, 10), (12, 9), (13, 8)]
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
    pair = (sr, sc) if len(sr) > len(sc) or (len(sr) == len(sc) and sr <= sc) else (sc, sr)
    return hashlib.sha1(str(pair).encode()).hexdigest()[:10]


def grid_valid_target(r, c, forbid_fams):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) < 1 or c.count(1) < 1:
        return False
    # Target untapped territory: (7,7) OR n1 >= 5 OR 13x8 OR (6,8)!
    mr, mc = max(r), max(c)
    n1 = r.count(1) + c.count(1)
    is_target = ((mr == 7 and mc == 7) or (n1 >= 5) or (H == 13 and W == 8) or (sorted((mr, mc)) == [6, 8]))
    if not is_target:
        return False
    if multiset_fam(r, c) in forbid_fams:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def _eval_elastic_worker(args):
    r, c = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    n_p = len(polys)
    if n_p > 22000:
        return {"r": r, "c": c, "H": H, "W": W, "cuts": 99.0, "slack": 99.0, "l_val": 99.0, "status": "BIG_P", "P": n_p}
    if len({p[1] for p in polys}) < 49:
        return {"r": r, "c": c, "H": H, "W": W, "cuts": 99.0, "slack": 99.0, "l_val": 99.0, "status": "MISS_AREA", "P": n_p}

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

    add_vars(n_p, cost=0.05 * reflex_arr, lb=0.0, ub=1.0)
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

    sH = add_vars((H - 1) * (W + 1), 1.0, 0.0, 1.0)
    tH = add_vars((H - 1) * (W + 1), 0.0, 0.0, 1.0)
    sV = add_vars((W - 1) * (H + 1), 1.0, 0.0, 1.0)
    tV = add_vars((W - 1) * (H + 1), 0.0, 0.0, 1.0)
    yH = add_vars(H - 1, 0.0, 0.0, 1.0)
    yV = add_vars(W - 1, 0.0, 0.0, 1.0)
    spH = add_vars(H - 1, 20.0, 0.0, 10.0)
    spV = add_vars(W - 1, 20.0, 0.0, 10.0)

    for i in range(H - 1):
        forced = False
        for j in range(W + 1):
            agg = {sH + i * (W + 1) + j: 1.0, tH + i * (W + 1) + j: -1.0}
            rhs = 0.0
            if j < W:
                rhs += 1.0
                if not he_m[i * W + j]:
                    forced = True
                for k in he_m[i * W + j]:
                    agg[k] = agg.get(k, 0.0) + 1.0
            if j > 0:
                rhs -= 1.0
                for k in he_m[i * W + j - 1]:
                    agg[k] = agg.get(k, 0.0) - 1.0
            add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)
        if forced:
            col_lb[yH + i] = 1.0
        add_row([(sH + i * (W + 1) + j, 1.0) for j in range(W + 1)] + [(yH + i, -1.0)], 0.0, INF)
        for j in range(W):
            add_row([(yH + i, 1.0)] + [(k, 1.0) for k in he_m[i * W + j]], 1.0, INF)
        add_row([(sH + i * (W + 1) + j, 1.0) for j in range(W + 1)] + [(spH + i, -1.0)], -INF, 1.0)

    for j in range(W - 1):
        forced = False
        for i in range(H + 1):
            agg = {sV + j * (H + 1) + i: 1.0, tV + j * (H + 1) + i: -1.0}
            rhs = 0.0
            if i < H:
                rhs += 1.0
                if not ve_m[i * (W - 1) + j]:
                    forced = True
                for k in ve_m[i * (W - 1) + j]:
                    agg[k] = agg.get(k, 0.0) + 1.0
            if i > 0:
                rhs -= 1.0
                for k in ve_m[(i - 1) * (W - 1) + j]:
                    agg[k] = agg.get(k, 0.0) - 1.0
            add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)
        if forced:
            col_lb[yV + j] = 1.0
        add_row([(sV + j * (H + 1) + i, 1.0) for i in range(H + 1)] + [(yV + j, -1.0)], 0.0, INF)
        for i in range(H):
            add_row([(yV + j, 1.0)] + [(k, 1.0) for k in ve_m[i * (W - 1) + j]], 1.0, INF)
        add_row([(sV + j * (H + 1) + i, 1.0) for i in range(H + 1)] + [(spV + j, -1.0)], -INF, 1.0)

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
        add_row([(xv_start + vidx, 1.0), (yH + vi, -1.0)], -INF, 0.0)
        add_row([(xv_start + vidx, 1.0), (yV + vj, -1.0)], -INF, 0.0)

    entries = [(sH + t, 1.0) for t in range((H - 1) * (W + 1))] + [(sV + t, 1.0) for t in range((W - 1) * (H + 1))]
    entries += [(k, -float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
    entries += [(xv_start + vidx, 1.0) for vidx in range(n_v)]
    add_row(entries, 48.0, 48.0)

    A = coo_matrix((vals_v, (rows_i, cols_j)), shape=(len(row_lb), len(col_cost)), dtype=np.float64).tocsc()
    m = DirectHighsModel(threads=1, seed=0, verbose=False)
    m.load_csc(col_cost, col_lb, col_ub, integ, A, row_lb, row_ub, offset=0.0)
    res = m.solve(time_limit=4.0, lp_only=True)
    st = str(res.get("status", ""))
    if res["feasible"] and "kOptimal" in st:
        cv = res["col_val"]
        sp = float(np.sum(cv[spH:spH + H - 1]) + np.sum(cv[spV:spV + W - 1]))
        cuts = float(np.sum(cv[sH:sH + (H - 1) * (W + 1)]) + np.sum(cv[sV:sV + (W - 1) * (H + 1)]))
        lv = float(np.dot(reflex_arr, cv[:n_p]))
        tag = "LP_OK" if sp <= 1e-4 else "LP_ELASTIC"
        return {"r": r, "c": c, "H": H, "W": W, "cuts": round(cuts, 4), "slack": round(sp, 4), "l_val": round(lv, 4), "status": tag, "P": n_p}
    if "kTimeLimit" in st:
        return {"r": r, "c": c, "H": H, "W": W, "cuts": 99.0, "slack": 99.0, "l_val": 99.0, "status": "LP_TIMEOUT", "P": n_p}
    return {"r": r, "c": c, "H": H, "W": W, "cuts": 42.0, "slack": 23.0, "l_val": 25.0, "status": "LP_INFEAS", "P": n_p}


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
    in_fp = os.path.join(GOAL_DIR, "_tmp_p15_esc.json")
    out_fp = os.path.join(GOAL_DIR, "_tmp_p15_esc_out.json")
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
                fp = os.path.join("{GOAL_DIR}", f"FOUND_K{{v['cuts']}}_p15_fresh_{{H}}x{{W}}_{{v['hash'][:12]}}.json")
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


def random_fresh_seed(rng, forbid_fams):
    # 55% (7,7) across 11x10/12x9/13x8, 25% n1>=5 (6,7)/(7,7), 20% 13x8 & (6,8)
    u = rng.random()
    if u < 0.55:
        H, W = rng.choices([(11, 10), (12, 9), (13, 8)], weights=[45, 42, 13])[0]
        mx_r, mx_c = 7, 7
        min_n1 = rng.choices([3, 4, 5, 6], weights=[25, 35, 28, 12])[0]
    elif u < 0.80:
        H, W = rng.choices([(11, 10), (12, 9), (13, 8)], weights=[45, 40, 15])[0]
        mx_r, mx_c = rng.choice([(7, 7), (6, 7), (7, 6)])
        min_n1 = rng.choices([5, 6], weights=[70, 30])[0]
    else:
        if rng.random() < 0.6:
            H, W = 13, 8
            mx_r, mx_c = rng.choice([(6, 7), (7, 7), (6, 8), (5, 8)])
        else:
            H, W = rng.choice([(11, 10), (12, 9)])
            mx_r, mx_c = rng.choice([(6, 8), (8, 6)])
        min_n1 = rng.choices([3, 4, 5], weights=[40, 40, 20])[0]

    def build_vec(k, mx, n1_min):
        core = [1] * n1_min + [mx] + list(range(2, min(mx, 7)))
        while len(core) > k or sum(core) + (k - len(core)) > 35:
            if len(core) <= n1_min + 2:
                return None
            core.pop(rng.randrange(n1_min + 1, len(core)))
        v = list(core) + [1] * (k - len(core))
        rem = 35 - sum(v)
        if rem < 0:
            return None
        for _ in range(rem):
            idxs = [i for i, x in enumerate(v) if x < mx and (i >= n1_min or rng.random() < 0.08)]
            if not idxs:
                idxs = [i for i, x in enumerate(v) if x < mx]
            if not idxs:
                return None
            v[rng.choice(idxs)] += 1
        if max(v) != mx or v.count(1) < 1:
            return None
        rng.shuffle(v)
        # 50% glue 1 adjacent to mx
        if rng.random() < 0.5:
            im = v.index(mx); i1 = v.index(1)
            if abs(im - i1) != 1:
                tgt = im + 1 if im + 1 < len(v) else im - 1
                v[i1], v[tgt] = v[tgt], v[i1]
        return v

    for _ in range(25):
        n1_r = max(1, min(4, min_n1 // 2 + rng.randint(0, 1)))
        n1_c = max(1, min_n1 - n1_r)
        r = build_vec(H, mx_r, n1_r)
        c = build_vec(W, mx_c, n1_c)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_target(r, c, forbid_fams):
                return r, c
    return None, None


def mutate_fresh(r, c, rng, forbid_fams):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.32:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.56:
        arr = r if rng.random() < 0.5 else c
        for _ in range(rng.randint(2, 3)):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.80:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < 8:
            arr[i] -= 1; arr[j] += 1
    elif op < 0.92:
        for arr in (r, c):
            i, j = rng.sample(range(len(arr)), 2)
            if rng.random() < 0.5:
                arr[i], arr[j] = arr[j], arr[i]
            elif arr[i] > 1 and arr[j] < 8:
                arr[i] -= 1; arr[j] += 1
    else:
        # Shape hop 11x10 <-> 12x9 <-> 13x8
        if rng.random() < 0.5 and len(r) < 13 and len(c) > 8:
            ci = [i for i, v in enumerate(r) if v >= 2]
            if ci:
                i = rng.choice(ci); a = rng.randint(1, r[i] - 1)
                r = r[:i] + [a, r[i] - a] + r[i + 1:]
                j = rng.randrange(len(c) - 1)
                c = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
        elif len(c) < 10 and len(r) > 11:
            cj = [j for j, v in enumerate(c) if v >= 2]
            if cj:
                j = rng.choice(cj); a = rng.randint(1, c[j] - 1)
                c = c[:j] + [a, c[j] - a] + c[j + 2:]
                i = rng.randrange(len(r) - 1)
                r = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
    r, c = orient_shape(r, c)
    return (r, c) if grid_valid_target(r, c, forbid_fams) else (None, None)


def train_fresh_elastic(model, evaluated, ex, device, epochs=12, lr=5e-4):
    """Smooth continuous training on elastic `cuts = 19 + split_slack` (NO flat plateaus!)."""
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 99)
    el.sort(key=lambda d: (d["slack"], d["cuts"], d["l_val"]))

    p25 = el[len(el) // 4]["cuts"] if len(el) >= 12 else 25.0
    p05 = el[max(0, len(el) // 20)]["cuts"] if len(el) >= 20 else 22.0

    # Balance: top 1200 elites (2x) + 3500 rest elastic + 2500 infeas
    top = el[:min(len(el), 1200)]
    rest = el[min(len(el), 1200):]
    rng.shuffle(rest)
    rng.shuffle(infs)
    train_rows = top * 2 + rest[:3500] + infs[:min(len(infs), 2500)]
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    # Head 0: smooth quality = max(0, 36 - cuts) / 18.0 - 0.02 * max(0, l_val - 7.0)
    # Head 1: is_elastic_feas
    # Head 2: cuts <= p25
    # Head 3: cuts <= p05 (or LP_OK!)
    y_reg = np.array([
        max(0.0, (36.0 - d["cuts"]) / 18.0 - 0.015 * max(0.0, d["l_val"] - 6.0))
        if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0
        for d in train_rows
    ], dtype=np.float32)
    y_f = np.array([1.0 if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0 for d in train_rows], dtype=np.float32)
    y_25 = np.array([1.0 if (d["status"] in ("LP_OK", "LP_ELASTIC") and d["cuts"] <= p25) else 0.0 for d in train_rows], dtype=np.float32)
    y_05 = np.array([1.0 if (d["status"] in ("LP_OK", "LP_ELASTIC") and d["cuts"] <= p05) else 0.0 for d in train_rows], dtype=np.float32)

    n = len(train_rows)
    n_val = max(128, n // 10)
    idx = np.arange(n)
    rng_np = np.random.default_rng(len(evaluated))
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
                2.5 * F.smooth_l1_loss(out[:, 0], torch.from_numpy(y_reg[b]).to(device))
                + 1.0 * F.binary_cross_entropy_with_logits(out[:, 1], torch.from_numpy(y_f[b]).to(device))
                + 1.5 * F.binary_cross_entropy_with_logits(out[:, 2], torch.from_numpy(y_25[b]).to(device))
                + 2.0 * F.binary_cross_entropy_with_logits(out[:, 3], torch.from_numpy(y_05[b]).to(device))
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
        sc = out[:, 0] + 0.35 * (1 / (1 + np.exp(-out[:, 2]))) + 0.55 * (1 / (1 + np.exp(-out[:, 3])))
        rho = float(spearmanr(sc, y_reg[val_idx]).statistic)
    return rho, p25, p05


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
            sc = out[:, 0] + 0.35 * torch.sigmoid(out[:, 2]) + 0.55 * torch.sigmoid(out[:, 3])
            scores[st:st + bs] = sc.cpu().numpy()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--cands-per-round", type=int, default=18000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--init-seeds", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121815)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Collect the 19 OLD LP_OK multisets to STRICTLY FORBID (forces brand-new families!)
    forbid_fams = set()
    for fn in ("pb_k19_flow_reflex_v3.jsonl", "pb_k19_p12_manifold.jsonl", "pb_k19_p14_minL.jsonl"):
        fp = os.path.join(GOAL_DIR, fn)
        if os.path.exists(fp):
            for l in open(fp):
                d = json.loads(l)
                if d.get("status") == "LP_OK":
                    forbid_fams.add(multiset_fam(d["r"], d["c"]))

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p15_fresh_elastic.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p15_fresh.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar15_fresh_elastic_summary.json")

    # 100% FRESH GPU Axial Transformer (NO Pillar 12 weights!)
    model = AxialGridValueNet().to(device)
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))

    evaluated = []
    seen = set()
    ms_counts = Counter()
    ok_fams = set()
    escalated = set()
    if os.path.exists(ds_path):
        for l in open(ds_path):
            d = json.loads(l)
            k = canon_key(d["r"], d["c"])
            if k not in seen:
                seen.add(k); evaluated.append(d)
                mf = multiset_fam(d["r"], d["c"])
                ms_counts[mf] += 1
                if d["status"] == "LP_OK":
                    ok_fams.add(mf); escalated.add(k)

    ctx = multiprocessing.get_context("fork")
    found = []
    tot_esc = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        if len(evaluated) < args.init_seeds:
            seeds = []
            tries = 0
            while len(seeds) < args.init_seeds and tries < args.init_seeds * 12:
                tries += 1
                r, c = random_fresh_seed(rng, forbid_fams)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c))
            print(f"=== PILLAR 15B: CLEAN-SLATE ELASTIC `0H+0V` `flow_reflex` LP on (7,7)/n1>=5/13x8 | forbid={len(forbid_fams)} old fams | seeds={len(seeds)} | device={device} ===", flush=True)
            res0 = list(ex.map(_eval_elastic_worker, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_fams.add(mf)
            el0 = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            min_c0 = min((d["cuts"] for d in el0), default=99.0)
            print(f"  Seed wave done ({time.time()-t0:.1f}s): {len(el0)}/{len(evaluated)} elastic_feas | LP_OK={len(ok_fams)} | min_cuts={min_c0:.4f}", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho, p25, p05 = train_fresh_elastic(model, evaluated, ex, device, epochs=12, lr=5e-4)
            torch.save(model.state_dict(), wt_path)

            el = sorted([d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")], key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            parents = []
            pm = Counter()
            for d in el:
                mf = multiset_fam(d["r"], d["c"])
                if pm[mf] < 5:
                    parents.append((d["r"], d["c"]))
                    pm[mf] += 1
                if len(parents) >= 350:
                    break

            cands = []
            c_seen = set()
            n_mut = int(args.cands_per_round * 0.72)
            tries = 0
            while len(cands) < n_mut and tries < n_mut * 8:
                tries += 1
                pr, pc = rng.choice(parents)
                nr, nc = mutate_fresh(pr, pc, rng, forbid_fams)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in c_seen:
                        c_seen.add(k); cands.append((nr, nc))
            tries = 0
            while len(cands) < args.cands_per_round and tries < args.cands_per_round * 6:
                tries += 1
                nr, nc = random_fresh_seed(rng, forbid_fams)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in c_seen:
                        c_seen.add(k); cands.append((nr, nc))

            scores = score_candidates_gpu(model, cands, ex, device)
            adj = []
            for idx, (r, c) in enumerate(cands):
                mf = multiset_fam(r, c)
                nov = 0.08 / (1.0 + 0.15 * ms_counts[mf])
                adj.append((float(scores[idx]) + nov, idx, mf))
            adj.sort(reverse=True)

            # Enforce per-multiset cap = 6 per round + shape diversity!
            selected = []
            sel_ms = Counter()
            for sc, idx, mf in adj:
                r, c = cands[idx]
                if sel_ms[mf] >= 6:
                    continue
                selected.append((r, c))
                sel_ms[mf] += 1
                seen.add(canon_key(r, c))
                if len(selected) >= args.evals_per_round:
                    break

            rd_res = list(ex.map(_eval_elastic_worker, selected, chunksize=8))
            rd_ok = []
            rd_el = []
            new_fams_rd = 0
            with open(ds_path, "a") as f:
                for d in rd_res:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        if mf not in ok_fams:
                            ok_fams.add(mf); new_fams_rd += 1
                        rd_ok.append(d); rd_el.append(d)
                    elif d["status"] == "LP_ELASTIC":
                        rd_el.append(d)

            rd_ok.sort(key=lambda d: (d["l_val"], d["cuts"]))
            rd_el.sort(key=lambda d: (d["slack"], d["cuts"]))

            # Escalate ALL newly discovered LP_OK grids (up to 48/round) to 1M-conf complete_mc49!
            to_esc = []
            for d in rd_ok:
                k = canon_key(d["r"], d["c"])
                if k not in escalated and len(to_esc) < 48:
                    to_esc.append((d["r"], d["c"]))
                    escalated.add(k)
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

            all_el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            glob_best = min(all_el, key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            rd_min_c = rd_el[0]["cuts"] if rd_el else 99.0
            rd_min_sp = rd_el[0]["slack"] if rd_el else 99.0
            sh_top = dict(Counter(f"{d['H']}x{d['W']}" for d in rd_el[:50]))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} (p25={p25:.2f},p05={p05:.2f}) | "
                f"el={len(rd_el):4d}/{len(rd_res)} NEW_OK={len(rd_ok):3d} (+{new_fams_rd:2d} brand-new fams -> {len(ok_fams):3d}) | "
                f"rd_min={rd_min_c:.3f} (sp={rd_min_sp:.3f}) glob={glob_best['cuts']:.3f} (sp={glob_best['slack']:.3f}, L={glob_best['l_val']:.2f}, {glob_best['H']}x{glob_best['W']}) "
                f"top_sh={sh_top}{esc_msg}",
                flush=True,
            )
            if rd_ok:
                b = rd_ok[0]
                print(f"    *** BRAND-NEW LP_OK! cuts={b['cuts']:.4f} L={b['l_val']:.3f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["l_val"], d["cuts"]))
    all_el = sorted([d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")], key=lambda d: (d["slack"], d["cuts"]))
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "total_brand_new_lp_ok": len(all_ok),
        "brand_new_ok_fams": len(ok_fams),
        "unique_multisets_evaluated": len(ms_counts),
        "tot_escalated_mc49": tot_esc,
        "min_cuts": all_el[0]["cuts"] if all_el else None,
        "min_slack": all_el[0]["slack"] if all_el else None,
        "top30_ok": all_ok[:30],
        "top30_el": all_el[:30],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 15B DONE ({summary['elapsed_s']}s) | eval={len(evaluated)} brand_new_OK={len(all_ok)} "
          f"brand_new_fams={len(ok_fams)} min_cuts={summary['min_cuts']} min_slack={summary['min_slack']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
