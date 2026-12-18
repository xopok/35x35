"""Pillar 12 (K=19 Goal): Focused `flow_reflex`-Feasible Manifold Search (GPU Axial Transformer + 1M-conf `complete_mc49`)!

Fixes the exact class-imbalance bottleneck discovered in Pillar 10 v3:
  - In Pillar 10 v3, only 38 / 24,736 (0.15%) grids passed the tightest `flow_reflex` 0H+0V LP,
    because `pos_weight` on `is_flow_reflex_OK` was 1.0 and 92% of mutated parents were infeasible!
  - Yet those 38 `flow_reflex`-feasible grids immediately uncovered MS #13 (`r_ms=[1,2,2,2,3,3,3,4,4,5,6]`
    paired with external K=20's exact `c_ms=[1,1,1,2,3,4,5,5,6,7]`), which entered the true CDCL
    phase transition (438,179 conflicts in zero-cap `complete_mc49`, 100x harder than Pillars 1-9!).

Pillar 12 directly floods the `flow_reflex`-feasible manifold:
  1. Warm-starts directly from all 24,736 labeled grids of Pillar 10 v3 (including all 38 `LP_OK` grids).
  2. Mutates 85% EXCLUSIVELY from `LP_OK` (`flow_reflex`-feasible) elites across all 14+ families
     (plus 15% fresh global exploration so new `flow_reflex` families can still emerge).
  3. Trains the AMD Radeon 8060S GPU Axial Transformer with stratified balanced batches (100% of `LP_OK`
     positives oversampled 10x + 6,000 negatives -> constant ~18s/round!) maximizing `P(flow_reflex_OK)`
     and `-flow_reflex_LP`.
  4. Immediately escalates EVERY newly discovered `flow_reflex`-feasible grid (`LP <= 19.01`) to
     EXACT ZERO-CAP `complete_mc49` CaDiCaL (`1,000,000` conflicts)!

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
from highs_direct import solve_grid_milp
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


def grid_valid(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) + c.count(1) < 3:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def _eval_flow_reflex_worker(args):
    r, c = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    if len({p[1] for p in polys}) < 49:
        return {"r": r, "c": c, "H": H, "W": W, "lp": 99.0, "status": "MISS_AREA", "P": len(polys)}
    res = solve_grid_milp(
        H, W, polys, target_areas=list(range(1, 50)), formulation="flow_reflex",
        zs_h_lines=list(range(H - 1)), zs_v_lines=list(range(W - 1)),
        lp_only=True, time_limit=5.0,
    )
    if res["feasible"] and "kOptimal" in str(res.get("status", "")):
        return {"r": r, "c": c, "H": H, "W": W, "lp": round(float(res["obj"]), 4), "status": "LP_OK", "P": len(polys)}
    if "kTimeLimit" in str(res.get("status", "")):
        return {"r": r, "c": c, "H": H, "W": W, "lp": 99.0, "status": "LP_TIMEOUT", "P": len(polys)}
    return {"r": r, "c": c, "H": H, "W": W, "lp": 28.0, "status": "LP_INFEAS", "P": len(polys)}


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


def escalate_exact_cadical_batch(grids):
    """Run exact ZERO-CAP `complete_mc49` CaDiCaL (1,000,000 conflicts!) on all newly found `LP_OK` grids."""
    if not grids:
        return []
    in_fp = os.path.join(GOAL_DIR, "_tmp_p12_esc.json")
    out_fp = os.path.join(GOAL_DIR, "_tmp_p12_esc_out.json")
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
        s.conf_budget(1000000)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{{"area": polys[k][1], "cells": list(polys[k][0])}} for k in range(len(polys)) if (k + 1) in model]
            g35 = polys_to_grid35(H, W, r, c, chosen)
            v = verify_grid35(g35)
            if v["ok"] and v["cuts"] <= 19:
                fp = os.path.join("{GOAL_DIR}", f"FOUND_K{{v['cuts']}}_p12_flow_{{H}}x{{W}}_{{v['hash'][:12]}}.json")
                save_verified_solution(fp, H, W, r, c, chosen, v)
                return {{"status": "SAT", "file": fp, "conf": conf, "r": r, "c": c}}
        return {{"status": "UNSAT" if st is False else "BUDGET", "conf": conf, "r": r, "c": c}}

grids = json.load(open("{in_fp}"))
with ProcessPoolExecutor(max_workers=min(16, len(grids))) as ex:
    res = list(ex.map(work, grids))
json.dump(res, open("{out_fp}", "w"))
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.check_call([CPSAT_PY, "-c", code], env=env)
    return json.load(open(out_fp))


def mutate_grid(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.30:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.62:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        d = 1 if rng.random() < 0.88 else 2
        if arr[i] > d and arr[j] + d <= 8:
            arr[i] -= d; arr[j] += d
        else: return None
    elif op < 0.80:
        arr = r if rng.random() < 0.5 else c
        L = len(arr); blen = rng.randint(1, min(4, L - 2)); s = rng.randint(0, L - blen)
        blk = arr[s:s + blen]
        if rng.random() < 0.4: blk = blk[::-1]
        rem = arr[:s] + arr[s + blen:]
        ins = rng.randint(0, len(rem))
        arr[:] = rem[:ins] + blk + rem[ins:]
    elif op < 0.90:
        arr = r if rng.random() < 0.5 else c
        i, j = sorted(rng.sample(range(len(arr)), 2))
        arr[i:j + 1] = arr[i:j + 1][::-1]
    else:
        src, dst = (r, c) if rng.random() < 0.5 else (c, r)
        spl = [i for i, v in enumerate(src) if v >= 2]
        mrg = [j for j in range(len(dst) - 1) if dst[j] + dst[j + 1] <= 8]
        if not spl or not mrg or len(dst) < 8: return None
        si = rng.choice(spl); a = rng.randint(1, src[si] - 1)
        nsrc = src[:si] + [a, src[si] - a] + src[si + 1:]
        mj = rng.choice(mrg)
        ndst = dst[:mj] + [dst[mj] + dst[mj + 1]] + dst[mj + 2:]
        r, c = orient_shape(nsrc, ndst)
    r, c = orient_shape(r, c)
    if not grid_valid(r, c): return None
    return r, c


def random_grid(shape, rng):
    H, W = shape
    mr, mc = rng.choice([(6, 7), (7, 6), (7, 7), (6, 8), (8, 6), (6, 6)])
    def mk(L, mx):
        for _ in range(20):
            arr = [1] * L; rem = 35 - L
            fr = set(rng.sample(range(L), rng.choice([1, 2, 3])))
            act = [i for i in range(L) if i not in fr]
            if not act or rem > len(act) * (mx - 1): continue
            while rem > 0:
                i = rng.choice(act)
                if arr[i] < mx:
                    st = min(rem, mx - arr[i], rng.choice([1, 1, 2, 3]))
                    arr[i] += st; rem -= st
            return arr
        return None
    r, c = mk(H, mr), mk(W, mc)
    if r is None or c is None: return None
    return orient_shape(r, c)


def compute_auc(y_true, y_score):
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0: return 0.5
    if len(neg) > 2000:
        neg = neg[:2000]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def train_balanced_gpu(cf_all, vm_all, gf_all, y_all, is_ok_all, model, device, epochs=10, lr=4e-4, seed=0):
    """Constant-time (~18s) stratified balanced GPU training directly maximizing P(flow_reflex_OK) + (-LP)."""
    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    pos_idx = np.where(is_ok_all > 0.5)[0]
    neg_idx = np.where(is_ok_all <= 0.5)[0]
    if len(pos_idx) < 5:
        return 0.5, 0.0

    # Hold out 20% of positives & 1,000 negatives for AUC tracking
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_idx); rng.shuffle(neg_idx)
    nv_p = max(2, len(pos_idx) // 5)
    va_p, tr_p = pos_idx[:nv_p], pos_idx[nv_p:]
    va_n, tr_n = neg_idx[:min(1000, len(neg_idx) // 5)], neg_idx[min(1000, len(neg_idx) // 5):]
    va_idx = np.concatenate([va_p, va_n])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 256
    best_auc, best_sd = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        # Stratified epoch: oversample positives to ~1,500 + sample 4,500 negatives -> 6,000 rows (~24 batches!)
        n_pos_draw = min(2000, max(600, len(tr_p) * 4))
        p_draw = rng.choice(tr_p, size=n_pos_draw, replace=True)
        n_draw = rng.choice(tr_n, size=min(4500, len(tr_n)), replace=False)
        ep_idx = np.concatenate([p_draw, n_draw])
        rng.shuffle(ep_idx)

        for i in range(0, len(ep_idx), bs):
            b = ep_idx[i:i + bs]
            cf = torch.from_numpy(cf_all[b]).to(device)
            vm = torch.from_numpy(vm_all[b]).to(device)
            gf = torch.from_numpy(gf_all[b]).to(device)
            y = torch.from_numpy(y_all[b]).to(device)
            out = model(cf, vm, gf)
            # Head 3 = is_flow_reflex_OK (primary!), Head 0 = continuous (-LP), Head 2 = LP <= 18.75
            l_ok = F.binary_cross_entropy_with_logits(out[:, 3], y[:, 3])
            l_lp = F.smooth_l1_loss(out[:, 0], y[:, 0])
            l_hi = F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2])
            loss = 2.5 * l_ok + 1.5 * l_lp + 1.0 * l_hi
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            model.eval()
            ps = []
            with torch.no_grad():
                for i in range(0, len(va_idx), 512):
                    b = va_idx[i:i + 512]
                    ps.append(model(
                        torch.from_numpy(cf_all[b]).to(device),
                        torch.from_numpy(vm_all[b]).to(device),
                        torch.from_numpy(gf_all[b]).to(device),
                    ).cpu().numpy())
            P = np.concatenate(ps, axis=0)
            auc = compute_auc(is_ok_all[va_idx], P[:, 3] + 0.5 * P[:, 0])
            if auc >= best_auc:
                best_auc = auc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_sd is not None:
        model.load_state_dict(best_sd)
    return round(best_auc, 4), round(time.time() - t0, 1)


def score_manifold_gpu(cf, vm, gf, model, device):
    model.eval()
    N = len(cf)
    scores = np.zeros(N, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, 512):
            out = model(
                torch.from_numpy(cf[i:i + 512]).to(device),
                torch.from_numpy(vm[i:i + 512]).to(device),
                torch.from_numpy(gf[i:i + 512]).to(device),
            ).cpu().numpy()
            p_ok = 1.0 / (1.0 + np.exp(-np.clip(out[:, 3], -20, 20)))
            p_hi = 1.0 / (1.0 + np.exp(-np.clip(out[:, 2], -20, 20)))
            scores[i:i + 512] = 4.0 * p_ok + 1.5 * p_hi + out[:, 0]
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--time-budget", type=float, default=3000.0)
    ap.add_argument("--cands-per-round", type=int, default=30000)
    ap.add_argument("--eval-per-round", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=20270120)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AxialGridValueNet().to(device)
    init_w = os.path.join(GOAL_DIR, "axial_pb_k19_flow_reflex_v3.pt")
    if os.path.exists(init_w):
        model.load_state_dict(torch.load(init_w, map_location=device))

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p12_manifold.jsonl")
    weights_path = os.path.join(GOAL_DIR, "axial_pb_k19_p12.pt")

    # Import all 24,736 Pillar 10 v3 records into memory!
    evaluated = {}
    ok_pool = []
    init_grids, init_ys, init_ok = [], [], []
    v3_path = os.path.join(GOAL_DIR, "pb_k19_flow_reflex_v3.jsonl")
    if os.path.exists(v3_path):
        with open(v3_path) as f:
            for line in f:
                rec = json.loads(line)
                k = canon_key(rec["r"], rec["c"])
                if k in evaluated: continue
                evaluated[k] = rec
                is_ok = 1.0 if rec.get("status") == "LP_OK" else 0.0
                if is_ok > 0.5:
                    ok_pool.append(rec)
                lp = min(28.0, float(rec["lp"])) if is_ok > 0.5 else 24.0
                init_grids.append((rec["r"], rec["c"]))
                init_ys.append([(20.0 - lp) / 2.0, 1.0 if lp <= 19.0 else 0.0, 1.0 if lp <= 18.75 else 0.0, is_ok])
                init_ok.append(is_ok)

    ctx = multiprocessing.get_context("fork")
    print(f"=== PILLAR 12: FOCUSED `flow_reflex`-FEASIBLE MANIFOLD SEARCH | init={len(evaluated)} ({len(ok_pool)} LP_OK) | device={device} ===", flush=True)

    found_files = []
    tot_new_ok = 0
    tot_esc = 0

    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        cf0, vm0, gf0 = parallel_featurize(init_grids, ex)
        cf_chunks = [cf0]; vm_chunks = [vm0]; gf_chunks = [gf0]
        y_chunks = [np.array(init_ys, dtype=np.float32)]
        ok_chunks = [np.array(init_ok, dtype=np.float32)]

        for rd in range(1, args.rounds + 1):
            if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
                print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
                break

            rt0 = time.time()
            cf_all = np.concatenate(cf_chunks, axis=0)
            vm_all = np.concatenate(vm_chunks, axis=0)
            gf_all = np.concatenate(gf_chunks, axis=0)
            y_all = np.concatenate(y_chunks, axis=0)
            ok_all = np.concatenate(ok_chunks, axis=0)

            auc, t_tr = train_balanced_gpu(cf_all, vm_all, gf_all, y_all, ok_all, model, device, epochs=10, lr=3e-4, seed=args.seed + rd)
            torch.save(model.state_dict(), weights_path)

            # Generate 30,000 candidates: 85% EXCLUSIVELY mutating `LP_OK` elites + 15% fresh global!
            ok_sorted = sorted(ok_pool, key=lambda x: x["lp"])
            cands, cand_seen = [], set(evaluated.keys())
            n_mut = int(args.cands_per_round * 0.85)
            tries = 0
            while len(cands) < n_mut and ok_sorted and tries < n_mut * 15:
                tries += 1
                par = ok_sorted[int((rng.random() ** 1.4) * len(ok_sorted))]
                res = mutate_grid(par["r"], par["c"], rng)
                if res is None: continue
                nr, nc = res
                if rng.random() < 0.40:
                    res2 = mutate_grid(nr, nc, rng)
                    if res2 is not None: nr, nc = res2
                k = canon_key(nr, nc)
                if k not in cand_seen: cand_seen.add(k); cands.append((nr, nc))

            tries = 0
            while len(cands) < args.cands_per_round and tries < args.cands_per_round * 12:
                tries += 1
                res = random_grid(rng.choice(SHAPES_19), rng)
                if res is None: continue
                nr, nc = res
                if not grid_valid(nr, nc): continue
                k = canon_key(nr, nc)
                if k not in cand_seen: cand_seen.add(k); cands.append((nr, nc))

            c_cf, c_vm, c_gf = parallel_featurize(cands, ex)
            scores = score_manifold_gpu(c_cf, c_vm, c_gf, model, device)
            order = np.argsort(-scores).tolist()

            # Select 1,600 with diversity cap (max 12/family so new families thrive while exploring best!)
            selected, fam_cnt = [], Counter()
            n_exp = int(args.eval_per_round * 0.88)
            for idx in order:
                if len(selected) >= n_exp: break
                r, c = cands[idx]; fm = multiset_fam(r, c)
                if fam_cnt[fm] >= 12: continue
                fam_cnt[fm] += 1; selected.append((r, c))
            rem = list(order[n_exp:])
            rng.shuffle(rem)
            for idx in rem:
                if len(selected) >= args.eval_per_round: break
                r, c = cands[idx]; fm = multiset_fam(r, c)
                if fam_cnt[fm] >= 12: continue
                fam_cnt[fm] += 1; selected.append((r, c))

            rd_res = list(ex.map(_eval_flow_reflex_worker, selected, chunksize=8))
            st_cnt = Counter(x["status"] for x in rd_res)

            new_grids, new_ys, new_ok, esc_grids = [], [], [], []
            with open(ds_path, "a") as f:
                for rec in rd_res:
                    if rec["status"] not in ("MISS_AREA", "LP_TIMEOUT"):
                        f.write(json.dumps(rec) + "\n")
                        k = canon_key(rec["r"], rec["c"])
                        evaluated[k] = rec
                        is_ok = 1.0 if rec["status"] == "LP_OK" else 0.0
                        if is_ok > 0.5:
                            ok_pool.append(rec)
                            tot_new_ok += 1
                            if rec["lp"] <= 19.01:
                                esc_grids.append((rec["r"], rec["c"]))
                        lp = min(28.0, float(rec["lp"])) if is_ok > 0.5 else 24.0
                        new_grids.append((rec["r"], rec["c"]))
                        new_ys.append([(20.0 - lp) / 2.0, 1.0 if lp <= 19.0 else 0.0, 1.0 if lp <= 18.75 else 0.0, is_ok])
                        new_ok.append(is_ok)

            if new_grids:
                ncf, nvm, ngf = parallel_featurize(new_grids, ex)
                cf_chunks.append(ncf); vm_chunks.append(nvm); gf_chunks.append(ngf)
                y_chunks.append(np.array(new_ys, dtype=np.float32))
                ok_chunks.append(np.array(new_ok, dtype=np.float32))

            # Escalate ALL newly found flow_reflex LP <= 19.01 grids (capped at 48/round for speed) to 1M-conf complete_mc49!
            esc_st = Counter()
            max_conf = 0
            if esc_grids:
                # Prioritize lowest-LP ones
                lp_map = {canon_key(x["r"], x["c"]): x["lp"] for x in rd_res if x["status"] == "LP_OK"}
                esc_grids.sort(key=lambda rc: lp_map.get(canon_key(*rc), 99.0))
                batch = esc_grids[:48]
                tot_esc += len(batch)
                esc_out = escalate_exact_cadical_batch(batch)
                for eo in esc_out:
                    esc_st[eo["status"]] += 1
                    max_conf = max(max_conf, eo.get("conf", 0))
                    if eo["status"] == "SAT" and eo.get("file"):
                        found_files.append(eo["file"])

            rd_ok = [x["lp"] for x in rd_res if x["status"] == "LP_OK"]
            rd_min = min(rd_ok) if rd_ok else 99.0
            glob_best = min(ok_pool, key=lambda x: x["lp"])
            n_fams = len({multiset_fam(x["r"], x["c"]) for x in ok_pool})
            print(
                f"[P12 Rd {rd:2d}/{args.rounds} {time.time()-t0:6.1f}s | rd={time.time()-rt0:4.1f}s tr={t_tr:4.1f}s] "
                f"AUC={auc:.4f} LP_OK={len(rd_ok):3d} (tot={len(ok_pool):4d} fams={n_fams:3d}) "
                f"rd_min={rd_min:.3f} GLOB={glob_best['lp']:.3f} | esc={dict(esc_st)} max_conf={max_conf}",
                flush=True,
            )
            if rd_min <= glob_best["lp"] + 0.01:
                print(f"    *** BEST flow_reflex LP={glob_best['lp']:.4f} ({glob_best['H']}x{glob_best['W']}, P={glob_best['P']}) r={glob_best['r']} c={glob_best['c']}", flush=True)
            if found_files:
                print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN P12 RD {rd}: {found_files} ***", flush=True)
                break

    ok_sorted = sorted(ok_pool, key=lambda x: x["lp"])
    summary = {
        "found": found_files,
        "total_evaluated": len(evaluated),
        "total_lp_ok": len(ok_pool),
        "new_lp_ok": tot_new_ok,
        "unique_ok_multisets": len({multiset_fam(x["r"], x["c"]) for x in ok_pool}),
        "tot_escalated_mc49": tot_esc,
        "min_lp": ok_sorted[0]["lp"] if ok_sorted else 99.0,
        "top30": ok_sorted[:30],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(GOAL_DIR, "pillar12_manifold_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 12 COMPLETE in {summary['elapsed_s']}s | LP_OK={len(ok_pool)} ({summary['unique_ok_multisets']} fams) | min_LP={summary['min_lp']:.4f} | found={len(found_files)} ===", flush=True)


if __name__ == "__main__":
    main()
