"""Pillar 25 (K=19 Goal): WAVE-4 Low-`L` Elastic `0H+0V` `flow_reflex` Discovery (0.35 * L inside HiGHS, Forbidding ALL 52 Wave-1/2/3 Families)!

Key algorithmic upgrade over Waves 1-3:
  - Waves 2 & 3 used only `0.05 * reflex_arr` inside HiGHS, so HiGHS returned `L = 9.0..9.8` even on
    grids capable of `L_LP ~ 7.1`. Meanwhile the external engineer's K=20 solution has `L_LP = 4.81`!
  - Pillar 25 puts `0.35 * reflex_arr` directly inside the Elastic `0H+0V` `flow_reflex` HiGHS objective:
      `minimize 20.0 * split_slack + 1.0 * cuts + 0.35 * L`
    so `split_slack -> 0` still dominates (`20 >> 0.35`), while HiGHS simultaneously pulls `L` to its
    true minimum on EVERY grid, giving the GPU Axial Transformer a crisp, noise-free low-`L` gradient!
  - Strictly forbids ALL 52 Wave-1/2/3 `LP_OK` families AND all `c`-multisets that already spawned >= 2
    `LP_OK` families, focusing on `n1 in {4, 5}` (`55%` `n1 = 5`, `45%` `n1 = 4`) across `12x9` (`55%`)
    and `11x10` (`45%`) with cores `(6, 7), (7, 7), (6, 8)` to hunt specifically for `L < 7.0`!
  - Escalates EVERY newly discovered Wave-4 `LP_OK` grid immediately to `1M`-conf zero-cap `complete_mc49`!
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
from scipy.sparse import coo_matrix
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, GOAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from highs_direct import DirectHighsModel, INF
from pillar15_fresh_77_and_13x8_elastic_flow import (
    AxialGridValueNet,
    canon_key,
    escalate_exact_cadical_batch,
    exact_2d_hall_fail,
    multiset_fam,
    orient_shape,
    parallel_featurize,
)

SHAPES_SWEET = {(11, 10), (12, 9)}
CORES_SWEET = {(6, 7), (7, 7), (6, 8)}


def load_wave123_forbids():
    forbid_fams = set()
    c_ms_cnt = Counter()
    for fn in (
        "pb_k19_flow_reflex_v3.jsonl",
        "pb_k19_p12_manifold.jsonl",
        "pb_k19_p14_minL.jsonl",
        "pb_k19_p15_fresh_elastic.jsonl",
        "pb_k19_p16_68_77_breakthrough.jsonl",
        "pb_k19_p18_68_59_13x8.jsonl",
        "pb_k19_p19b_13x8_59_11x10_68.jsonl",
        "pb_k19_p22_wave3_elastic.jsonl",
        "pb_k19_p23_wave3_sharp.jsonl",
    ):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            if d.get("status") == "LP_OK":
                mf = multiset_fam(d["r"], d["c"])
                if mf not in forbid_fams:
                    forbid_fams.add(mf)
                    r, c = orient_shape(d["r"], d["c"])
                    c_ms_cnt[tuple(sorted(c))] += 1
    forbid_c_ms = {cm for cm, cnt in c_ms_cnt.items() if cnt >= 2}
    return forbid_fams, forbid_c_ms


def _eval_lowL_elastic_worker(args):
    """Single-solve Elastic `0H+0V` `flow_reflex` LP with 0.35 * L directly inside HiGHS objective!"""
    r, c = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    n_p = len(polys)
    if n_p > 24000:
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

    # 0.35 * L directly in HiGHS objective!
    add_vars(n_p, cost=0.35 * reflex_arr, lb=0.0, ub=1.0)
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
    res = m.solve(time_limit=4.5, lp_only=True)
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


def grid_valid_w4(r, c, forbid_fams, forbid_c_ms):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_SWEET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49 or r.count(1) < 1 or c.count(1) < 1:
        return False
    if tuple(sorted((max(r), max(c)))) not in CORES_SWEET:
        return False
    n1 = r.count(1) + c.count(1)
    if n1 < 4 or n1 > 5:
        return False
    if multiset_fam(r, c) in forbid_fams:
        return False
    if tuple(sorted(c)) in forbid_c_ms:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def random_w4_seed(rng, forbid_fams, forbid_c_ms):
    for _ in range(40):
        H, W = rng.choices([(12, 9), (11, 10)], weights=[55, 45])[0]
        mx_r, mx_c = rng.choice([(6, 8), (7, 7), (7, 7), (6, 7), (7, 6)])
        if H == 12 and mx_r == 8:
            mx_r, mx_c = 6, 8
        n1_tot = rng.choices([5, 4], weights=[58, 42])[0]
        n1_r = rng.randint(2, min(3, n1_tot - 1)) if n1_tot == 5 else rng.choice([2, 3, 1])
        n1_c = n1_tot - n1_r
        if n1_c < 1 or n1_c > 3:
            continue

        def bvec(k, mx, n1):
            rem_k = k - n1
            rem_sum = 35 - n1
            if rem_sum < 2 * rem_k + (mx - 2) or rem_sum > mx * rem_k:
                return None
            v = [1] * n1 + [mx] + [2] * (rem_k - 1)
            if mx == 8 and rem_k >= 2 and 35 - sum(v) >= 5 and rng.random() < 0.7:
                v[n1 + 1] = 7
            left = 35 - sum(v)
            if left < 0:
                return None
            for _ in range(left):
                idxs = [i for i in range(n1 + 1, k) if v[i] < mx]
                if not idxs:
                    return None
                v[rng.choice(idxs)] += 1
            if sum(v) != 35 or max(v) != mx or v.count(1) != n1:
                return None
            rng.shuffle(v)
            if rng.random() < 0.55:
                im = v.index(mx); i1 = v.index(1)
                if abs(im - i1) != 1:
                    tgt = im + 1 if im + 1 < k else im - 1
                    v[i1], v[tgt] = v[tgt], v[i1]
            return v

        r = bvec(H, mx_r, n1_r)
        c = bvec(W, mx_c, n1_c)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_w4(r, c, forbid_fams, forbid_c_ms):
                return r, c
    return None, None


def mutate_w4(r, c, rng, forbid_fams, forbid_c_ms):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.36:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.58:
        arr = r if rng.random() < 0.5 else c
        for _ in range(rng.randint(2, 3)):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.82:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < 8:
            arr[i] -= 1; arr[j] += 1
    else:
        for arr in (r, c):
            i, j = rng.sample(range(len(arr)), 2)
            if rng.random() < 0.55:
                arr[i], arr[j] = arr[j], arr[i]
            elif arr[i] > 1 and arr[j] < 8:
                arr[i] -= 1; arr[j] += 1
    r, c = orient_shape(r, c)
    return (r, c) if grid_valid_w4(r, c, forbid_fams, forbid_c_ms) else (None, None)


def train_w4(model, evaluated, ex, device, epochs=12, lr=5e-4):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 2525)
    # Composite score rewarding BOTH low cuts AND low L!
    el.sort(key=lambda d: (d["slack"], d["cuts"] + 0.15 * d["l_val"]))

    p25 = el[len(el) // 4]["cuts"] if len(el) >= 12 else 24.0
    p05 = min(19.60, el[max(0, len(el) // 20)]["cuts"]) if len(el) >= 20 else 21.0

    oks = [d for d in el if d["status"] == "LP_OK"]
    top = el[:min(len(el), 1000)]
    rest = el[min(len(el), 1000):]
    rng.shuffle(rest); rng.shuffle(infs)
    train_rows = top * 2 + rest[:3500] + infs[:min(len(infs), 2000)]
    if oks:
        train_rows.extend(oks * max(2, min(14, 500 // len(oks))))
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    y_reg = np.array([
        max(0.0, (32.0 - d["cuts"]) / 14.0 - 0.08 * max(0.0, d["l_val"] - 5.0))
        if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0
        for d in train_rows
    ], dtype=np.float32)
    y_f = np.array([1.0 if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0 for d in train_rows], dtype=np.float32)
    y_25 = np.array([1.0 if (d["status"] in ("LP_OK", "LP_ELASTIC") and d["cuts"] <= p25) else 0.0 for d in train_rows], dtype=np.float32)
    y_05 = np.array([1.0 if (d["status"] == "LP_OK" or (d["status"] == "LP_ELASTIC" and d["cuts"] <= p05)) else 0.0 for d in train_rows], dtype=np.float32)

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
                + 2.5 * F.binary_cross_entropy_with_logits(out[:, 3], torch.from_numpy(y_05[b]).to(device))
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
        sc = out[:, 0] + 0.35 * (1 / (1 + np.exp(-out[:, 2]))) + 0.65 * (1 / (1 + np.exp(-out[:, 3])))
        rho = float(spearmanr(sc, y_reg[val_idx]).statistic)
    return rho, p05


def score_gpu(model, cands, ex, device):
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
            sc = out[:, 0] + 0.35 * torch.sigmoid(out[:, 2]) + 0.65 * torch.sigmoid(out[:, 3])
            scores[st:st + bs] = sc.cpu().numpy()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--init-seeds", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121825)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    forbid_fams, forbid_c_ms = load_wave123_forbids()
    ds_path = os.path.join(GOAL_DIR, "pb_k19_p25_wave4_lowL.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p25_wave4.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar25_wave4_summary.json")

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
    tot_new_ok = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        if len(evaluated) < args.init_seeds:
            seeds = []
            tries = 0
            while len(seeds) < args.init_seeds and tries < args.init_seeds * 12:
                tries += 1
                r, c = random_w4_seed(rng, forbid_fams, forbid_c_ms)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c))
            print(f"=== PILLAR 25: WAVE-4 LOW-L (0.35*L) ELASTIC `flow_reflex` | forbid={len(forbid_fams)} fams + {len(forbid_c_ms)} hot c_ms | seeds={len(seeds)} | device={device} ===", flush=True)
            res0 = list(ex.map(_eval_lowL_elastic_worker, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_fams.add(mf); tot_new_ok += 1
            el0 = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            print(f"  Seed wave done ({time.time()-t0:.1f}s): {len(el0)}/{len(evaluated)} el | LP_OK={len(ok_fams)} | min_cuts={min((d['cuts'] for d in el0), default=99):.4f} min_L={min((d['l_val'] for d in el0), default=99):.2f}", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho, p05 = train_w4(model, evaluated, ex, device, epochs=12, lr=5e-4 if rd <= 8 else 3.5e-4)
            torch.save(model.state_dict(), wt_path)

            el = sorted([d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")], key=lambda d: (d["slack"], d["cuts"] + 0.15 * d["l_val"]))
            parents = []
            pm = Counter()
            for d in el:
                mf = multiset_fam(d["r"], d["c"])
                if pm[mf] < 5:
                    parents.append((d["r"], d["c"]))
                    pm[mf] += 1
                if len(parents) >= 220:
                    break

            cands = []
            c_seen = set()
            n_mut = int(args.cands_per_round * 0.74)
            tries = 0
            while len(cands) < n_mut and tries < n_mut * 8:
                tries += 1
                pr, pc = rng.choice(parents)
                nr, nc = mutate_w4(pr, pc, rng, forbid_fams, forbid_c_ms)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in c_seen:
                        c_seen.add(k); cands.append((nr, nc))
            tries = 0
            while len(cands) < args.cands_per_round and tries < args.cands_per_round * 6:
                tries += 1
                nr, nc = random_w4_seed(rng, forbid_fams, forbid_c_ms)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in c_seen:
                        c_seen.add(k); cands.append((nr, nc))

            scores = score_gpu(model, cands, ex, device)
            adj = []
            for idx, (r, c) in enumerate(cands):
                mf = multiset_fam(r, c)
                nov = 0.08 / (1.0 + 0.14 * ms_counts[mf])
                adj.append((float(scores[idx]) + nov, idx, mf))
            adj.sort(reverse=True)

            selected = []
            sel_ms = Counter()
            for sc, idx, mf in adj:
                if sel_ms[mf] >= 6:
                    continue
                r, c = cands[idx]
                selected.append((r, c))
                sel_ms[mf] += 1; seen.add(canon_key(r, c))
                if len(selected) >= args.evals_per_round:
                    break

            rd_res = list(ex.map(_eval_lowL_elastic_worker, selected, chunksize=8))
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
                        rd_ok.append(d); rd_el.append(d); tot_new_ok += 1
                    elif d["status"] == "LP_ELASTIC":
                        rd_el.append(d)

            rd_ok.sort(key=lambda d: (d["l_val"], d["cuts"]))
            rd_el.sort(key=lambda d: (d["slack"], d["cuts"]))

            to_esc = []
            for d in rd_ok:
                k = canon_key(d["r"], d["c"])
                if k not in escalated and len(to_esc) < 64:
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
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (WAVE-4 LOW-L): {x['file']} !!!\n", flush=True)

            all_el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            all_ok_now = [d for d in all_el if d["status"] == "LP_OK"]
            glob_best = min(all_el, key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            min_L_ok = min((d["l_val"] for d in all_ok_now), default=99.0)
            rd_min = rd_el[0]["cuts"] if rd_el else 99.0
            rd_sp = rd_el[0]["slack"] if rd_el else 99.0
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"W4_OK={len(rd_ok):3d} (+{new_fams_rd:2d} -> {len(ok_fams):3d} W4 fams, min_L_ok={min_L_ok:.2f}) | "
                f"rd_min={rd_min:.3f} (sp={rd_sp:.3f}) glob={glob_best['cuts']:.3f} (L={glob_best['l_val']:.2f}, {glob_best['H']}x{glob_best['W']}){esc_msg}",
                flush=True,
            )
            if rd_ok:
                b = rd_ok[0]
                print(f"    *** WAVE-4 LOW-L LP_OK! cuts={b['cuts']:.4f} L={b['l_val']:.3f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["l_val"], d["cuts"]))
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "wave4_ok": len(all_ok),
        "wave4_fams": len(ok_fams),
        "tot_escalated_mc49": tot_esc,
        "min_l_ok": all_ok[0]["l_val"] if all_ok else None,
        "min_cuts_ok": min((d["cuts"] for d in all_ok), default=None),
        "top40_ok": all_ok[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 25 (WAVE-4 LOW-L) DONE ({summary['elapsed_s']}s) | W4_OK={len(all_ok)} W4_fams={len(ok_fams)} min_L_ok={summary['min_l_ok']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
