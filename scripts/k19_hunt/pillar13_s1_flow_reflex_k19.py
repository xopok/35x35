"""Pillar 13 (K=19 Goal): (18, 1) `flow_reflex` LP GPU PatternBoost + Exact `s <= 1` DFA `complete_mc49`!

Why Pillar 13 is the #1 untested frontier:
  - All 74 of our K=21 champions were s=1 (1 split line), never s=0.
  - Pillar 3 searched (18, 1) using CP-SAT `max_areas`, which we verified stayed at
    `flow_reflex LP = 25.3..28.2` or `kInfeasible` (completely outside the LP <= 19 manifold!).
  - A 1,200-grid structured probe immediately dropped (18, 1) `flow_reflex LP` from 27.06 to 24.26.
  - Here we run 16 rounds of AMD Radeon 8060S GPU Axial Transformer PatternBoost directly minimizing
    the exact `flow_reflex` LP (zs=None, true lower bound on K = h'+v'+s across ALL split lines!)
    over (10x10, 11x9, 12x8, 13x7, 14x6) with `n1 >= 2` and strict multiset diversity caps.
  - Every grid reaching `flow_reflex LP <= 19.50` (plus round-best probes <= 21.0) is immediately
    escalated to EXACT ZERO-CAP `complete_mc49` (`max_cells=49, max_reflex=99, zs_only=0`)
    5-state DFA CaDiCaL across all 18 split lines!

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
    if r.count(1) < 1 or c.count(1) < 1:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def _eval_s1_flow_reflex(args):
    r, c = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0, max_c2_cells=5)
    P = len(polys)
    if P > 25000:
        return {"r": r, "c": c, "H": H, "W": W, "lp": 99.0, "status": "TOO_MANY_P", "P": P}
    if len({p[1] for p in polys}) < 49:
        return {"r": r, "c": c, "H": H, "W": W, "lp": 99.0, "status": "MISS_AREA", "P": P}
    res = solve_grid_milp(
        H, W, polys, target_areas=list(range(1, 50)), formulation="flow_reflex",
        lp_only=True, time_limit=4.0,
    )
    st = str(res.get("status", ""))
    if res["feasible"] and "kOptimal" in st:
        lp = round(float(res["obj"]), 4)
        return {"r": r, "c": c, "H": H, "W": W, "lp": lp, "status": "LP_FEAS", "P": P}
    if "kTimeLimit" in st:
        return {"r": r, "c": c, "H": H, "W": W, "lp": 99.0, "status": "LP_TIMEOUT", "P": P}
    return {"r": r, "c": c, "H": H, "W": W, "lp": 42.0, "status": "LP_INFEAS", "P": P}


def _feat_chunk_worker(chunk):
    B = len(chunk)
    cfs = np.empty((B, 14, 14, 34), dtype=np.float32)
    vms = np.empty((B, 14, 14), dtype=bool)
    gfs = np.empty((B, 22), dtype=np.float32)
    for j, (r, c) in enumerate(chunk):
        L_min = max(4, 9 - (r.count(1) + c.count(1)))
        cfs[j], vms[j], gfs[j] = featurize_grid(r, c, L_min=L_min, n_p=2500, pmask=0)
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


def escalate_exact_s1_cadical_batch(grids, budget=500000):
    """Run EXACT ZERO-CAP `complete_mc49` (`zs_only=0`) 5-state DFA CaDiCaL across all 18 split lines!"""
    if not grids:
        return []
    in_fp = os.path.join(GOAL_DIR, "_tmp_p13_esc.json")
    out_fp = os.path.join(GOAL_DIR, "_tmp_p13_esc_out.json")
    with open(in_fp, "w") as f:
        json.dump(grids, f)
    code = f"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pysat.solvers import Cadical195
sys.path.insert(0, "{REPO}/src")
sys.path.insert(0, "{REPO}/scripts/exact_k20")
sys.path.insert(0, "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu")
from step1_pool_audit import enumerate_complete
from s1_sinzfree_sat import encode_exact_1split_sat
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

def work(rc):
    r, c = rc
    H, W = len(r), len(c)
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=0, max_polys=350000)
    if len({{p[1] for p in polys}}) < 49:
        return {{"status": "MISS_AREA", "P": len(polys), "r": r, "c": c}}
    tot_conf = 0
    n_unk = 0
    for sl in range((H - 1) + (W - 1)):
        split_spec = ("H", sl) if sl < H - 1 else ("V", sl - (H - 1))
        cnf, fp_idx = encode_exact_1split_sat(H, W, polys, split_line=split_spec)
        if cnf is None:
            continue
        with Cadical195(bootstrap_with=[list(cl) for cl in cnf.clauses]) as s:
            s.conf_budget({budget})
            st = s.solve_limited()
            tot_conf += int(s.accum_stats().get("conflicts", 0))
            if st is True:
                model = set(s.get_model())
                chosen = [{{"area": polys[fp_idx[i]][1], "cells": list(polys[fp_idx[i]][0])}} for i in range(len(fp_idx)) if (i + 1) in model]
                g35 = polys_to_grid35(H, W, r, c, chosen)
                v = verify_grid35(g35)
                if v["ok"] and v["cuts"] <= 19:
                    fp = os.path.join("{GOAL_DIR}", f"FOUND_K{{v['cuts']}}_p13_s1_flow_{{H}}x{{W}}_{{v['hash'][:12]}}.json")
                    save_verified_solution(fp, H, W, r, c, chosen, v)
                    return {{"status": "SAT", "file": fp, "conf": tot_conf, "split": split_spec, "r": r, "c": c}}
            elif st is None:
                n_unk += 1
    return {{"status": "UNSAT_COMPLETE" if n_unk == 0 else f"PARTIAL_{{n_unk}}", "conf": tot_conf, "P": len(polys), "r": r, "c": c}}

grids = json.load(open("{in_fp}"))
with ProcessPoolExecutor(max_workers=min(32, max(1, len(grids)))) as ex:
    out = list(ex.map(work, grids))
json.dump(out, open("{out_fp}", "w"))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([CPSAT_PY, "-c", code], check=True, env=env)
    return json.load(open(out_fp))


def mutate_18(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.30:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.52:
        arr = r if rng.random() < 0.5 else c
        for _ in range(rng.randint(2, 4)):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.78:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < 9:
            arr[i] -= 1
            arr[j] += 1
    elif op < 0.90:
        # Both-axis simultaneous transfer or swap
        for arr in (r, c):
            if rng.random() < 0.5:
                i, j = rng.sample(range(len(arr)), 2)
                arr[i], arr[j] = arr[j], arr[i]
            else:
                i, j = rng.sample(range(len(arr)), 2)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1
                    arr[j] += 1
    else:
        # Shape-preserving split/merge across axes (e.g. 10x10 <-> 11x9 <-> 12x8 <-> 13x7)
        if rng.random() < 0.5 and len(r) < 14 and len(c) > 6:
            cands_i = [i for i, v in enumerate(r) if v >= 2]
            if cands_i:
                i = rng.choice(cands_i)
                a = rng.randint(1, r[i] - 1)
                r = r[:i] + [a, r[i] - a] + r[i + 1:]
                j = rng.randrange(len(c) - 1)
                c = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
        elif len(c) < 10 and len(r) > 10:
            cands_j = [j for j, v in enumerate(c) if v >= 2]
            if cands_j:
                j = rng.choice(cands_j)
                a = rng.randint(1, c[j] - 1)
                c = c[:j] + [a, c[j] - a] + c[j + 1:]
                i = rng.randrange(len(r) - 1)
                r = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
    r, c = orient_shape(r, c)
    return (r, c) if grid_valid_18(r, c) else (None, None)


def random_structured_18(rng):
    # Mix of staircase-seeded (6,7)/(7,7)/(6,8)/(7,8) and general random compositions across all (18,1) shapes
    H, W = rng.choices([(10, 10), (11, 9), (12, 8), (13, 7), (14, 6)], weights=[32, 34, 22, 10, 2])[0]
    mode = rng.random()
    if mode < 0.65:
        def build_vec(k, mx):
            # Include a rich core (1..min(mx, 7)) + random remainder summing to 35
            core = list(range(1, min(mx, 7) + 1))
            if mx >= 8:
                core.append(mx)
            while len(core) > k or sum(core) + (k - len(core)) > 35:
                core.pop(rng.randrange(1, len(core)))
            v = list(core) + [1] * (k - len(core))
            rem = 35 - sum(v)
            if rem < 0:
                return None
            for _ in range(rem):
                idxs = [i for i, x in enumerate(v) if x < mx]
                if not idxs:
                    return None
                v[rng.choice(idxs)] += 1
            rng.shuffle(v)
            return v
        mx_r, mx_c = rng.choice([(7, 7), (6, 7), (7, 6), (6, 8), (8, 6), (7, 8), (5, 8), (5, 9), (6, 6)])
        r = build_vec(H, mx_r)
        c = build_vec(W, mx_c)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_18(r, c):
                return r, c
    # General random
    for _ in range(40):
        mx = rng.choice([6, 7, 8, 9])
        def rcomp(k):
            v = [1] * k
            for _ in range(35 - k):
                idxs = [i for i, x in enumerate(v) if x < mx]
                if not idxs:
                    return None
                v[rng.choice(idxs)] += 1
            rng.shuffle(v)
            return v
        r, c = rcomp(H), rcomp(W)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_18(r, c):
                return r, c
    return None, None


def train_axial_s1(model, evaluated, ex, device, epochs=12, lr=4e-4):
    """Stratified balanced GPU training optimizing both P(LP_FEAS) and continuous (-flow_reflex_LP)."""
    feas = [d for d in evaluated if d["status"] == "LP_FEAS"]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 31)
    # Prioritize lowest-LP feasibles + balanced negatives
    feas_sorted = sorted(feas, key=lambda d: d["lp"])
    top_feas = feas_sorted[:min(len(feas_sorted), 1000)]
    rest_feas = feas_sorted[min(len(feas_sorted), 1000):]
    rng.shuffle(rest_feas)
    sample_feas = top_feas * 2 + rest_feas[:2500]
    rng.shuffle(infs)
    sample_infs = infs[:min(len(infs), max(2000, len(sample_feas)))]
    train_rows = sample_feas + sample_infs
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    # Targets:
    # Head 0: continuous quality = max(0, 38 - lp) / 20.0 (for LP_FEAS), 0.0 for LP_INFEAS
    # Head 1: is_LP_FEAS
    # Head 2: is_lp_le_24 (or adaptive 25th percentile of feas!)
    # Head 3: is_lp_le_21 (or adaptive 5th percentile of feas!)
    lps = [d["lp"] for d in feas_sorted]
    p25 = lps[len(lps) // 4] if len(lps) >= 10 else 28.0
    p05 = lps[max(0, len(lps) // 20)] if len(lps) >= 20 else 25.0

    y_reg = np.array([max(0.0, 40.0 - d["lp"]) / 22.0 if d["status"] == "LP_FEAS" else 0.0 for d in train_rows], dtype=np.float32)
    y_feas = np.array([1.0 if d["status"] == "LP_FEAS" else 0.0 for d in train_rows], dtype=np.float32)
    y_p25 = np.array([1.0 if (d["status"] == "LP_FEAS" and d["lp"] <= p25) else 0.0 for d in train_rows], dtype=np.float32)
    y_p05 = np.array([1.0 if (d["status"] == "LP_FEAS" and d["lp"] <= p05) else 0.0 for d in train_rows], dtype=np.float32)

    n = len(train_rows)
    n_val = max(64, n // 10)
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
            # D4 flip augmentation
            if rng.random() < 0.5:
                cf = torch.flip(cf, dims=[1]); vm = torch.flip(vm, dims=[1])
            if rng.random() < 0.5:
                cf = torch.flip(cf, dims=[2]); vm = torch.flip(vm, dims=[2])
            if rng.random() < 0.5:
                cf = cf.transpose(1, 2); vm = vm.transpose(1, 2)
            out = model(cf, vm, gf)
            t_reg = torch.from_numpy(y_reg[b]).to(device)
            t_f = torch.from_numpy(y_feas[b]).to(device)
            t_25 = torch.from_numpy(y_p25[b]).to(device)
            t_05 = torch.from_numpy(y_p05[b]).to(device)
            loss = (
                2.5 * F.smooth_l1_loss(out[:, 0], t_reg)
                + 1.0 * F.binary_cross_entropy_with_logits(out[:, 1], t_f)
                + 1.5 * F.binary_cross_entropy_with_logits(out[:, 2], t_25)
                + 2.0 * F.binary_cross_entropy_with_logits(out[:, 3], t_05)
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
        score = out[:, 0] + 0.35 * (1 / (1 + np.exp(-out[:, 2]))) + 0.50 * (1 / (1 + np.exp(-out[:, 3])))
        rho = float(spearmanr(score, y_reg[val_idx]).statistic)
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
            sc = out[:, 0] + 0.35 * torch.sigmoid(out[:, 2]) + 0.50 * torch.sigmoid(out[:, 3])
            scores[st:st + bs] = sc.cpu().numpy()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--cands-per-round", type=int, default=16000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--init-seeds", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(20261218)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p13_s1_flow_reflex.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p13_s1_fr.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar13_s1_flow_summary.json")

    model = AxialGridValueNet().to(device)
    init_w = os.path.join(GOAL_DIR, "axial_pb_k19_p12.pt")
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))
    elif os.path.exists(init_w):
        model.load_state_dict(torch.load(init_w, map_location=device, weights_only=True))

    evaluated = []
    seen = set()
    ms_counts = Counter()
    if os.path.exists(ds_path):
        for line in open(ds_path):
            d = json.loads(line)
            k = canon_key(d["r"], d["c"])
            if k not in seen:
                seen.add(k)
                evaluated.append(d)
                ms_counts[multiset_fam(d["r"], d["c"])] += 1

    ctx = multiprocessing.get_context("fork")
    found = []
    tot_esc = 0
    escalated_keys = set()

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        # Step 0: Initial structured seed wave (if fresh)
        if len(evaluated) < args.init_seeds:
            seeds = []
            # Load Pillar 3 top elites first
            p3_fp = os.path.join(GOAL_DIR, "pb_k19_s1_dataset.jsonl")
            if os.path.exists(p3_fp):
                p3_rows = [json.loads(l) for l in open(p3_fp)]
                p3_rows.sort(key=lambda x: (-x.get("max_areas", 0), x.get("n_pieces", 99)))
                for row in p3_rows[:300]:
                    r, c = orient_shape(row["r"], row["c"])
                    if grid_valid_18(r, c):
                        k = canon_key(r, c)
                        if k not in seen:
                            seen.add(k); seeds.append((r, c))
            while len(seeds) < args.init_seeds:
                r, c = random_structured_18(rng)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c))
            print(f"=== PILLAR 13: (18, 1) `flow_reflex` LP GPU PatternBoost | seed_wave={len(seeds)} | device={device} ===", flush=True)
            res0 = list(ex.map(_eval_s1_flow_reflex, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    ms_counts[multiset_fam(d["r"], d["c"])] += 1
            feas0 = [d for d in evaluated if d["status"] == "LP_FEAS"]
            min_lp0 = min((d["lp"] for d in feas0), default=99.0)
            print(f"  Seed wave done ({time.time()-t0:.1f}s): {len(feas0)}/{len(evaluated)} LP_FEAS | min_LP={min_lp0:.4f}", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho, p25, p05 = train_axial_s1(model, evaluated, ex, device, epochs=12, lr=4e-4)
            torch.save(model.state_dict(), wt_path)

            # Build diverse parent pool from lowest-LP LP_FEAS elites (at most 5 per multiset!)
            feas = sorted([d for d in evaluated if d["status"] == "LP_FEAS"], key=lambda d: d["lp"])
            parents = []
            pm_cnt = Counter()
            for d in feas:
                mf = multiset_fam(d["r"], d["c"])
                if pm_cnt[mf] < 6:
                    parents.append((d["r"], d["c"]))
                    pm_cnt[mf] += 1
                if len(parents) >= 300:
                    break

            cands = []
            cand_seen = set()
            # 70% mutated from diverse low-LP parents, 30% fresh structured exploration
            n_mut = int(args.cands_per_round * 0.70)
            tries = 0
            while len(cands) < n_mut and tries < n_mut * 8:
                tries += 1
                pr, pc = rng.choice(parents)
                nr, nc = mutate_18(pr, pc, rng)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in cand_seen:
                        cand_seen.add(k); cands.append((nr, nc))
            tries = 0
            while len(cands) < args.cands_per_round and tries < args.cands_per_round * 6:
                tries += 1
                nr, nc = random_structured_18(rng)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in cand_seen:
                        cand_seen.add(k); cands.append((nr, nc))

            scores = score_candidates_gpu(model, cands, ex, device)
            # Apply novelty bonus for unseen/rare multisets & enforce per-multiset cap of 12 per round!
            adj = []
            for idx, (r, c) in enumerate(cands):
                mf = multiset_fam(r, c)
                nov = 0.08 / (1.0 + 0.15 * ms_counts[mf])
                adj.append((float(scores[idx]) + nov, idx, mf))
            adj.sort(reverse=True)

            selected = []
            sel_ms = Counter()
            sel_sh = Counter()
            # Reserve 85% top-diversity-scored + 15% pure exploration from different shapes
            target_top = int(args.evals_per_round * 0.85)
            for sc, idx, mf in adj:
                r, c = cands[idx]
                if sel_ms[mf] >= 12:
                    continue
                selected.append((r, c))
                sel_ms[mf] += 1
                sel_sh[(len(r), len(c))] += 1
                seen.add(canon_key(r, c))
                if len(selected) >= target_top:
                    break
            # Fill remaining 15% randomly from unseen multisets
            rest_idx = [idx for _, idx, _ in adj[target_top:] if canon_key(*cands[idx]) not in seen]
            rng.shuffle(rest_idx)
            for idx in rest_idx:
                if len(selected) >= args.evals_per_round:
                    break
                r, c = cands[idx]
                selected.append((r, c))
                seen.add(canon_key(r, c))

            rd_res = list(ex.map(_eval_s1_flow_reflex, selected, chunksize=8))
            rd_feas = []
            with open(ds_path, "a") as f:
                for d in rd_res:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    ms_counts[multiset_fam(d["r"], d["c"])] += 1
                    if d["status"] == "LP_FEAS":
                        rd_feas.append(d)

            rd_feas.sort(key=lambda d: d["lp"])
            n_le19 = sum(1 for d in rd_feas if d["lp"] <= 19.05)
            n_le20 = sum(1 for d in rd_feas if d["lp"] <= 20.05)
            n_le21 = sum(1 for d in rd_feas if d["lp"] <= 21.05)
            rd_min = rd_feas[0]["lp"] if rd_feas else 99.0

            all_feas = [d for d in evaluated if d["status"] == "LP_FEAS"]
            all_feas.sort(key=lambda d: d["lp"])
            glob_best = all_feas[0] if all_feas else None

            # Escalate ALL grids with LP <= 19.50 (up to 32/round), plus up to 4 round-best probes <= 21.0!
            to_esc = []
            for d in rd_feas:
                k = canon_key(d["r"], d["c"])
                if k in escalated_keys:
                    continue
                if d["lp"] <= 19.50 and len(to_esc) < 32:
                    to_esc.append((d["r"], d["c"]))
                    escalated_keys.add(k)
                elif d["lp"] <= 21.0 and len(to_esc) < 4:
                    to_esc.append((d["r"], d["c"]))
                    escalated_keys.add(k)

            esc_msg = ""
            if to_esc:
                esc_out = escalate_exact_s1_cadical_batch(to_esc, budget=500000)
                tot_esc += len(esc_out)
                st_c = Counter(x["status"] for x in esc_out)
                max_conf = max((x.get("conf", 0) for x in esc_out), default=0)
                esc_msg = f" | ESC_s1_mc49({len(esc_out)}): {dict(st_c)} max_conf={max_conf}"
                for x in esc_out:
                    if x["status"] == "SAT":
                        found.append(x)
                        print(f"\n!!! FOUND VERIFIED K<=19 (18,1) SOLUTION: {x['file']} !!!\n", flush=True)

            sh_str = dict(Counter(f"{d['H']}x{d['W']}" for d in rd_feas[:50]))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} (p25={p25:.2f},p05={p05:.2f}) | "
                f"feas={len(rd_feas):4d}/{len(rd_res)} <=19:{n_le19} <=20:{n_le20} <=21:{n_le21} | "
                f"rd_min={rd_min:.4f} glob_min={glob_best['lp'] if glob_best else 99:.4f} "
                f"({glob_best['H']}x{glob_best['W'] if glob_best else 0}) top_sh={sh_str}{esc_msg}",
                flush=True,
            )
            if found:
                break

    all_feas = sorted([d for d in evaluated if d["status"] == "LP_FEAS"], key=lambda d: d["lp"])
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "total_lp_feas": len(all_feas),
        "n_lp_le_19": sum(1 for d in all_feas if d["lp"] <= 19.05),
        "n_lp_le_20": sum(1 for d in all_feas if d["lp"] <= 20.05),
        "n_lp_le_21": sum(1 for d in all_feas if d["lp"] <= 21.05),
        "unique_multisets_evaluated": len(ms_counts),
        "tot_escalated_s1_mc49": tot_esc,
        "min_lp": all_feas[0]["lp"] if all_feas else None,
        "top30": all_feas[:30],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 13 DONE ({summary['elapsed_s']}s) | eval={len(evaluated)} feas={len(all_feas)} "
          f"<=19:{summary['n_lp_le_19']} <=20:{summary['n_lp_le_20']} min_LP={summary['min_lp']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
