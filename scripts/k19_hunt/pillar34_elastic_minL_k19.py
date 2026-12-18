"""Pillar 34 (K=19 Goal): Direct Elastic Exact-Active `min-L_LP` GPU PatternBoost!

Why Pillar 34 tests our #1 remaining mathematical hypothesis for K = 19:
  - The external engineer's K = 20 solution (`EXT_K20`) has exact-active `L_LP = 4.8106` (integer `L = 8`).
  - Across all 59 K = 19 `LP_OK` families discovered so far, exact-active `L_LP` never dropped below `7.1297`.
  - Why? Pillar 14 tried to minimize `L_LP` with a binary `LP_OK / LP_INFEAS` oracle (zero gradient outside 3
    families), while Pillars 15-31 minimized `cuts` (`+1.0*cuts + 0.05*L`), which pushes `cuts` down to `18.4`
    at the cost of HIGH `L_LP` (`8.5..9.8`)!
  - Pillar 34 combines the best of both: an ALWAYS-FEASIBLE exact-active Elastic `0H+0V` `flow_reflex` LP with:
      * Exact-active constraint on every line: `1.0 <= sum s_line <= 1.0 + sp_line` (no fake fractional empty lines!)
      * Exact Euler identity: `cuts_total = 48 - X + L` (so when `sum sp == 0`, `X - L == 29` exactly!)
      * Pure `min-L` objective: `minimize 50.0 * sum(sp) + 1.0 * L_reflex` (ZERO reward for pushing cuts < 19!)
  - Seeds from ALL 59 prior `LP_OK` families (especially the lowest-`L_LP` `7.13..8.2` ones, `b3` frame, `W4`
    dual-boundary, `(6, 8)`, and `EXT_K20` contractions) with NO artificial family bans, across `11x10` & `12x9`,
    `n1 in {3, 4, 5, 6}`, `max <= 8`.
  - Immediately escalates EVERY `LP_OK` (`sp == 0`) grid with `L_LP < 7.80` (or new record/family) to
    `1,000,000`-conflict ZERO-CAP `complete_mc49` CaDiCaL!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.stats import spearmanr

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, GOAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from pillar15_fresh_77_and_13x8_elastic_flow import (
    AxialGridValueNet,
    canon_key,
    escalate_exact_cadical_batch,
    exact_2d_hall_fail,
    multiset_fam,
    orient_shape,
    parallel_featurize,
)

INF = 1e30
SHAPES_OK = {(11, 10), (12, 9)}


def _eval_elastic_minL_worker(args):
    r, c = args
    H, W = len(r), len(c)
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"r": r, "c": c, "H": H, "W": W, "score": 999.0, "slack": 99.0, "l_val": 99.0, "status": "HALL", "P": 0}

    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    n_p = len(polys)
    if n_p > 24000:
        return {"r": r, "c": c, "H": H, "W": W, "score": 999.0, "slack": 99.0, "l_val": 99.0, "status": "BIG_P", "P": n_p}
    if len({p[1] for p in polys}) < 49:
        return {"r": r, "c": c, "H": H, "W": W, "score": 999.0, "slack": 99.0, "l_val": 99.0, "status": "MISS_AREA", "P": n_p}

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

    col_cost, col_lb, col_ub = [], [], []
    def add_vars(count, cost=0.0, lb=0.0, ub=1.0):
        st = len(col_cost)
        col_cost.extend([cost] * count if np.ndim(cost) == 0 else cost)
        col_lb.extend([lb] * count); col_ub.extend([ub] * count)
        return st

    # Pure L_reflex cost = 1.0 on polyominoes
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

    # Zero cost on sH/sV; 50.0 elastic penalty on spH/spV!
    sH = add_vars((H - 1) * (W + 1), 0.0, 0.0, 1.0)
    tH = add_vars((H - 1) * (W + 1), 0.0, 0.0, 1.0)
    sV = add_vars((W - 1) * (H + 1), 0.0, 0.0, 1.0)
    tV = add_vars((W - 1) * (H + 1), 0.0, 0.0, 1.0)
    spH = add_vars(H - 1, 50.0, 0.0, 10.0)
    spV = add_vars(W - 1, 50.0, 0.0, 10.0)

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
        # Exact-active: sum sH >= 1.0 AND sum sH - spH <= 1.0
        add_row([(sH + i * (W + 1) + j, 1.0) for j in range(W + 1)], 1.0, INF)
        add_row([(sH + i * (W + 1) + j, 1.0) for j in range(W + 1)] + [(spH + i, -1.0)], -INF, 1.0)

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
        add_row([(sV + j * (H + 1) + i, 1.0) for i in range(H + 1)], 1.0, INF)
        add_row([(sV + j * (H + 1) + i, 1.0) for i in range(H + 1)] + [(spV + j, -1.0)], -INF, 1.0)

    # Exact w3 reflex-to-cut-endpoint flow coupling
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

    # Exact Euler identity: sum sH + sum sV + sum X - sum L == 48
    euler_entries = (
        [(sH + idx, 1.0) for idx in range((H - 1) * (W + 1))]
        + [(sV + idx, 1.0) for idx in range((W - 1) * (H + 1))]
        + [(xv_start + vidx, 1.0) for vidx in range(n_v)]
        + [(k, -float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
    )
    add_row(euler_entries, 48.0, 48.0)

    n_cols = len(col_cost)
    A = csc_matrix((vals_v, (rows_i, cols_j)), shape=(len(row_lb), n_cols))
    res = milp(
        c=np.array(col_cost, dtype=np.float64),
        integrality=np.zeros(n_cols, dtype=np.int8),
        bounds=Bounds(np.array(col_lb, dtype=np.float64), np.array(col_ub, dtype=np.float64)),
        constraints=LinearConstraint(A, np.array(row_lb, dtype=np.float64), np.array(row_ub, dtype=np.float64)),
        options={"time_limit": 2.5},
    )
    if not res.success or res.x is None:
        return {"r": r, "c": c, "H": H, "W": W, "score": 999.0, "slack": 99.0, "l_val": 99.0, "status": "LP_INFEAS", "P": n_p}
    x = res.x
    l_val = float(np.dot(x[:n_p], reflex_arr))
    slack = float(np.sum(x[spH:spH + (H - 1)]) + np.sum(x[spV:spV + (W - 1)]))
    cuts = float(np.sum(x[sH:sH + (H - 1) * (W + 1)]) + np.sum(x[sV:sV + (W - 1) * (H + 1)]))
    # Smooth scalar target: 50*slack + l_val (equals exact min L_LP whenever slack == 0!)
    score = 50.0 * slack + l_val
    st = "LP_OK" if slack <= 1e-4 else "LP_ELASTIC"
    return {
        "r": r, "c": c, "H": H, "W": W,
        "score": round(score, 4), "slack": round(slack, 4),
        "l_val": round(l_val, 4), "cuts": round(cuts, 4),
        "status": st, "P": n_p,
    }


def grid_valid_p34(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_OK:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) > 8 or max(c) > 8 or max(r) * max(c) > 49:
        return False
    n1 = r.count(1) + c.count(1)
    if n1 < 3 or n1 > 6:
        return False
    if r.count(1) < 1 or c.count(1) < 1:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def mutate_grid(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.30:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.65:
        arr = r if rng.random() < 0.5 else c
        dec = [i for i, v in enumerate(arr) if v > 1]
        inc = [i for i, v in enumerate(arr) if v < 8]
        if dec and inc:
            i = rng.choice(dec); j = rng.choice(inc)
            if i != j:
                arr[i] -= 1; arr[j] += 1
    elif op < 0.85:
        for arr in (r, c):
            if rng.random() < 0.7:
                i, j = rng.sample(range(len(arr)), 2)
                arr[i], arr[j] = arr[j], arr[i]
        arr = r if rng.random() < 0.5 else c
        dec = [i for i, v in enumerate(arr) if v > 1]
        inc = [i for i, v in enumerate(arr) if v < 8]
        if dec and inc:
            i = rng.choice(dec); j = rng.choice(inc)
            if i != j:
                arr[i] -= 1; arr[j] += 1
    else:
        # Cross-shape flip 11x10 <-> 12x9!
        if len(r) == 11:
            # split a strip in r (>=2), merge two adjacent in c (sum <=8)
            sp = [i for i, v in enumerate(r) if v >= 2]
            mg = [j for j in range(len(c) - 1) if c[j] + c[j + 1] <= 8]
            if sp and mg:
                i = rng.choice(sp); a = rng.randint(1, r[i] - 1)
                r = r[:i] + [a, r[i] - a] + r[i + 1:]
                j = rng.choice(mg)
                c = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
        else:
            sp = [j for j, v in enumerate(c) if v >= 2]
            mg = [i for i in range(len(r) - 1) if r[i] + r[i + 1] <= 8]
            if sp and mg:
                j = rng.choice(sp); a = rng.randint(1, c[j] - 1)
                c = c[:j] + [a, c[j] - a] + c[j + 1:]
                i = rng.choice(mg)
                r = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
    return orient_shape(r, c)


def load_seeds():
    seeds = []
    seen = set()
    for fn in (
        "pb_k19_flow_reflex_v3.jsonl", "pb_k19_p12_manifold.jsonl", "pb_k19_p14_minL.jsonl",
        "pb_k19_p15_fresh_elastic.jsonl", "pb_k19_p16_68_77_breakthrough.jsonl",
        "pb_k19_p18_68_59_13x8.jsonl", "pb_k19_p19b_13x8_59_11x10_68.jsonl",
        "pb_k19_p22_wave3_elastic.jsonl", "pb_k19_p23_wave3_sharp.jsonl",
        "pb_k19_p25_wave4_lowL.jsonl", "pb_k19_p26_wave4_sharp.jsonl",
        "pb_k19_p28_34frame_elastic.jsonl", "pb_k19_p31_wave5_extk20.jsonl",
    ):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            if d.get("status") != "LP_OK":
                continue
            r, c = orient_shape(d["r"], d["c"])
            if grid_valid_p34(r, c):
                k = canon_key(r, c)
                if k not in seen:
                    seen.add(k)
                    seeds.append((r, c))
    # Also add EXT_K20 1-merge contractions!
    ext = json.load(open("/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/external_k20_ref.json"))
    r0, c0 = ext["r"], ext["c"]
    for i in range(len(r0) - 1):
        rn = r0[:i] + [r0[i] + r0[i + 1]] + r0[i + 2:]
        r, c = orient_shape(rn, list(c0))
        if grid_valid_p34(r, c):
            k = canon_key(r, c)
            if k not in seen:
                seen.add(k); seeds.append((r, c))
    for j in range(len(c0) - 1):
        cn = c0[:j] + [c0[j] + c0[j + 1]] + c0[j + 2:]
        r, c = orient_shape(list(r0), cn)
        if grid_valid_p34(r, c):
            k = canon_key(r, c)
            if k not in seen:
                seen.add(k); seeds.append((r, c))
    return seeds


def train_surrogate(model, evaluated, device, ex, rng, epochs=16, lr=1.5e-3):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] not in ("LP_OK", "LP_ELASTIC")]
    if len(el) < 100:
        return 0.0
    el.sort(key=lambda d: (d["score"], d["l_val"]))
    ok_rows = [d for d in el if d["status"] == "LP_OK"]
    ok_rows.sort(key=lambda d: d["l_val"])
    p10_L = ok_rows[max(0, len(ok_rows) // 10)]["l_val"] if len(ok_rows) >= 10 else 8.0
    lowL_rows = [d for d in ok_rows if d["l_val"] <= p10_L]
    rest_el = [d for d in el if d["status"] != "LP_OK"]

    train_rows = []
    if lowL_rows:
        train_rows.extend(lowL_rows * max(2, min(10, 1200 // len(lowL_rows))))
    if ok_rows:
        train_rows.extend(ok_rows[:2500])
    rng.shuffle(rest_el); rng.shuffle(infs)
    train_rows.extend(rest_el[:3500] + infs[:min(len(infs), 1200)])
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    y_reg = np.array([
        max(0.0, 2.5 - 0.5 * np.log1p(max(0.0, d["score"] - 4.0)))
        if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0
        for d in train_rows
    ], dtype=np.float32)
    y_f = np.array([1.0 if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0 for d in train_rows], dtype=np.float32)
    y_ok = np.array([1.0 if d["status"] == "LP_OK" else 0.0 for d in train_rows], dtype=np.float32)
    y_lowL = np.array([1.0 if (d["status"] == "LP_OK" and d["l_val"] <= p10_L) else 0.0 for d in train_rows], dtype=np.float32)

    n = len(train_rows)
    n_val = max(128, n // 10)
    idx = np.arange(n)
    rng_np = np.random.default_rng(len(evaluated) + 34)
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
                + 1.5 * F.binary_cross_entropy_with_logits(out[:, 2], torch.from_numpy(y_ok[b]).to(device))
                + 3.0 * F.binary_cross_entropy_with_logits(out[:, 3], torch.from_numpy(y_lowL[b]).to(device))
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
        sc = out[:, 0] + 0.35 * (1.0 / (1.0 + np.exp(-out[:, 2]))) + 0.85 * (1.0 / (1.0 + np.exp(-out[:, 3])))
        rho = float(spearmanr(sc, y_reg[val_idx]).statistic)
    return 0.0 if np.isnan(rho) else rho


def sanity_check():
    ext = json.load(open("/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/external_k20_ref.json"))
    res_ext = _eval_elastic_minL_worker((ext["r"], ext["c"]))
    print(f"  [Sanity EXT_K20] status={res_ext['status']} slack={res_ext['slack']} L_LP={res_ext['l_val']} cuts={res_ext['cuts']}", flush=True)
    assert res_ext["status"] == "LP_OK" and abs(res_ext["l_val"] - 4.8106) < 0.02, f"Unexpected EXT_K20: {res_ext}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--cands-per-round", type=int, default=22000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sanity_check()

    seeds = load_seeds()
    rng = random.Random(20261234)
    # Add random perturbations around seeds up to 1400 initial evaluations
    seen = {canon_key(r, c) for r, c in seeds}
    init_batch = list(seeds)
    while len(init_batch) < 1400:
        br, bc = rng.choice(seeds)
        r, c = mutate_grid(br, bc, rng)
        if grid_valid_p34(r, c):
            k = canon_key(r, c)
            if k not in seen:
                seen.add(k)
                init_batch.append((r, c))

    out_jsonl = os.path.join(GOAL_DIR, "pb_k19_p34_elastic_minL.jsonl")
    sum_path = os.path.join(GOAL_DIR, "pillar34_minL_summary.json")
    print(f"=== PILLAR 34: DIRECT ELASTIC min-L_LP GPU PATTERNBOOST | seeds={len(seeds)} init={len(init_batch)} device={device} ===", flush=True)

    model = AxialGridValueNet().to(device)
    ctx = multiprocessing.get_context("fork")
    evaluated = []
    escalated = set()
    found = []
    tot_esc = 0
    ok_fams = set()
    best_L_ok = 99.0

    with open(out_jsonl, "w") as jf, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        ts = time.time()
        res0 = list(ex.map(_eval_elastic_minL_worker, init_batch, chunksize=8))
        for d in res0:
            evaluated.append(d)
            jf.write(json.dumps(d) + "\n")
            if d["status"] == "LP_OK":
                ok_fams.add(multiset_fam(d["r"], d["c"]))
                if d["l_val"] < best_L_ok:
                    best_L_ok = d["l_val"]
        jf.flush()
        n_ok0 = sum(1 for d in res0 if d["status"] == "LP_OK")
        best0 = min([d for d in res0 if d["status"] == "LP_OK"], key=lambda d: d["l_val"])
        print(f"  Init wave ({time.time()-ts:.1f}s): {len(res0)} evals | LP_OK={n_ok0} ({len(ok_fams)} fams) | min_L_OK={best_L_ok:.4f} ({best0['H']}x{best0['W']} r={best0['r']} c={best0['c']})", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_surrogate(model, evaluated, device, ex, rng, epochs=16 if rd == 1 else 10, lr=1.5e-3 if rd <= 3 else 8e-4)
            # Parent pool: top 350 by score + top 250 lowest L_LP among LP_OK
            el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            el.sort(key=lambda d: (d["score"], d["l_val"]))
            oks = [d for d in el if d["status"] == "LP_OK"]
            oks.sort(key=lambda d: d["l_val"])
            parents = [(d["r"], d["c"]) for d in el[:350]] + [(d["r"], d["c"]) for d in oks[:250]]

            cands = []
            c_seen = set()
            att = 0
            while len(cands) < args.cands_per_round and att < args.cands_per_round * 6:
                att += 1
                pr, pc = rng.choice(parents)
                n_steps = 1 if rng.random() < 0.55 else (2 if rng.random() < 0.85 else 3)
                r, c = pr, pc
                for _ in range(n_steps):
                    r, c = mutate_grid(r, c, rng)
                if not grid_valid_p34(r, c):
                    continue
                k = canon_key(r, c)
                if k in seen or k in c_seen:
                    continue
                c_seen.add(k)
                cands.append((r, c))

            if cands:
                cfs, vms, gfs = parallel_featurize(cands, ex)
                preds = []
                model.eval()
                with torch.no_grad():
                    for s in range(0, len(cands), 1024):
                        out = model(
                            torch.from_numpy(cfs[s:s + 1024]).to(device),
                            torch.from_numpy(vms[s:s + 1024]).to(device),
                            torch.from_numpy(gfs[s:s + 1024]).to(device),
                        ).cpu().numpy()
                        sc = out[:, 0] + 0.35 * (1.0 / (1.0 + np.exp(-out[:, 2]))) + 0.85 * (1.0 / (1.0 + np.exp(-out[:, 3])))
                        preds.append(sc)
                p_all = np.concatenate(preds)
                order = np.argsort(-p_all)  # Higher score is better!
                n_top = int(args.evals_per_round * 0.85)
                picked = [cands[i] for i in order[:n_top]]
                pool_e = order[n_top:min(len(order), max(n_top + 1, len(order) // 4))]
                if len(pool_e) > 0:
                    extra = rng.sample(list(pool_e), min(args.evals_per_round - len(picked), len(pool_e)))
                    picked.extend(cands[i] for i in extra)
            else:
                picked = []

            for r, c in picked:
                seen.add(canon_key(r, c))

            rd_res = list(ex.map(_eval_elastic_minL_worker, picked, chunksize=8))
            rd_ok = []
            new_fams_rd = 0
            for d in rd_res:
                evaluated.append(d)
                jf.write(json.dumps(d) + "\n")
                if d["status"] == "LP_OK":
                    rd_ok.append(d)
                    fm = multiset_fam(d["r"], d["c"])
                    if fm not in ok_fams:
                        ok_fams.add(fm)
                        new_fams_rd += 1
                    if d["l_val"] < best_L_ok:
                        best_L_ok = d["l_val"]
            jf.flush()

            rd_ok.sort(key=lambda d: d["l_val"])
            # Escalate ALL LP_OK grids with L_LP < 7.60 (or top 24 lowest L_LP per round!)
            to_esc = []
            for d in rd_ok:
                if d["l_val"] < 7.60 or len(to_esc) < 16:
                    k = canon_key(d["r"], d["c"])
                    if k not in escalated and len(to_esc) < 48:
                        to_esc.append((d["r"], d["c"]))
                        escalated.add(k)
            esc_msg = ""
            if to_esc:
                esc_out = escalate_exact_cadical_batch(to_esc, budget=1000000)
                tot_esc += len(esc_out)
                st_c = Counter(x["status"] for x in esc_out)
                mx = max((x.get("conf", 0) for x in esc_out), default=0)
                esc_msg = f" | ESC_mc49({len(esc_out)}): {dict(st_c)} max_conf={mx}"
                for x in esc_out:
                    if x["status"] == "SAT":
                        found.append(x)
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (PILLAR 34 min-L_LP): {x['file']} !!!\n", flush=True)

            rd_minL = rd_ok[0]["l_val"] if rd_ok else 99.0
            n_lt7 = sum(1 for d in evaluated if d["status"] == "LP_OK" and d["l_val"] < 7.0)
            n_lt72 = sum(1 for d in evaluated if d["status"] == "LP_OK" and d["l_val"] < 7.2)
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"LP_OK={len(rd_ok):4d} (+{new_fams_rd:2d} -> {len(ok_fams):3d} fams) | "
                f"rd_minL={rd_minL:.4f} glob_minL={best_L_ok:.4f} (<7.2:{n_lt72}, <7.0:{n_lt7}){esc_msg}",
                flush=True,
            )
            if rd_ok and rd_ok[0]["l_val"] <= best_L_ok + 0.05:
                b = rd_ok[0]
                print(
                    f"    * LOW-L LP_OK: L_LP={b['l_val']:.4f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) "
                    f"n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}",
                    flush=True,
                )
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: d["l_val"])
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "total_lp_ok": len(all_ok),
        "total_ok_fams": len(ok_fams),
        "min_L_LP": all_ok[0]["l_val"] if all_ok else None,
        "n_lt_7_0": sum(1 for d in all_ok if d["l_val"] < 7.0),
        "n_lt_7_2": sum(1 for d in all_ok if d["l_val"] < 7.2),
        "tot_escalated_mc49": tot_esc,
        "top40_minL": all_ok[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 34 (min-L_LP) DONE ({summary['elapsed_s']}s) | min_L_LP={summary['min_L_LP']} | fams={len(ok_fams)} | esc={tot_esc} | found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
