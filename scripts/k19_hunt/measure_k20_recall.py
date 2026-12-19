"""Step 3C: Recall Test — Retarget the Elastic `flow_reflex` GPU PatternBoost + `complete_mc49` Funnel at
K = 20 (0H+0V, `12x10`, `11x11`, `13x9`) with the External K = 20 Multiset & All Its Neighbors Banned!

Tests whether the K = 19 sampling funnel can actually rediscover ANY K = 20 solution on a fixed budget
(10 rounds x 1,000 LPs + up to 480 `complete_mc49` CaDiCaL checks at 500k conflicts).
If recall is 0 even at K = 20, K = 19 sampling stops permanently in favor of the exact proof ladder.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import ctypes
import glob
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
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_experiment"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts", "k19_hunt"))
sys.path.insert(0, SAT_DIR)

from verify_grid import polys_to_grid35, verify_grid35
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from pillar15_fresh_77_and_13x8_elastic_flow import (
    AxialGridValueNet,
    _eval_elastic_worker,
    canon_key,
    multiset_fam,
    orient_shape,
    parallel_featurize,
)

SHAPES_K20 = {(12, 10), (11, 11), (13, 9)}


def multiset_l1(a, b):
    ca, cb = Counter(a), Counter(b)
    keys = set(ca) | set(cb)
    return sum(abs(ca[k] - cb[k]) for k in keys)


def is_banned_k20(r, c, ext_r_ms, ext_c_ms):
    sr, sc = tuple(sorted(r)), tuple(sorted(c))
    # Ban exact external multiset AND any 1-transfer neighbor (L1 <= 4 on one axis, 0 on other, or <= 2 on both!)
    for a, b in ((sr, sc), (sc, sr)):
        if len(a) == len(ext_r_ms) and len(b) == len(ext_c_ms):
            da = multiset_l1(a, ext_r_ms)
            db = multiset_l1(b, ext_c_ms)
            if da + db <= 4:
                return True
    return False


def grid_valid_k20(r, c, ext_r_ms, ext_c_ms):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_K20:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) > 8 or max(c) > 8 or max(r) * max(c) > 49:
        return False
    if r.count(1) < 1 or c.count(1) < 1:
        return False
    if is_banned_k20(r, c, ext_r_ms, ext_c_ms):
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def random_k20_grid(rng):
    H, W = rng.choice([(12, 10), (12, 10), (11, 11), (13, 9)])
    def mk(L):
        n1 = rng.choice([1, 2, 3, 4])
        mx = rng.choice([6, 7, 7, 8])
        if n1 + mx + 2 * (L - n1 - 1) > 35:
            return None
        v = [1] * n1 + [mx] + [2] * (L - n1 - 1)
        rem = 35 - sum(v)
        for _ in range(rem):
            cs = [i for i in range(n1 + 1, L) if v[i] < mx]
            if not cs:
                return None
            v[rng.choice(cs)] += 1
        rng.shuffle(v)
        return v
    r = mk(H); c = mk(W)
    if r is None or c is None:
        return None
    return orient_shape(r, c)


def mutate_k20(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.35:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.72:
        arr = r if rng.random() < 0.5 else c
        dec = [i for i, v in enumerate(arr) if v > 1]
        inc = [i for i, v in enumerate(arr) if v < 8]
        if dec and inc:
            i = rng.choice(dec); j = rng.choice(inc)
            if i != j:
                arr[i] -= 1; arr[j] += 1
    else:
        for arr in (r, c):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
        arr = r if rng.random() < 0.5 else c
        dec = [i for i, v in enumerate(arr) if v > 1]
        inc = [i for i, v in enumerate(arr) if v < 8]
        if dec and inc:
            i = rng.choice(dec); j = rng.choice(inc)
            if i != j:
                arr[i] -= 1; arr[j] += 1
    return orient_shape(r, c)


def train_surrogate_k20(model, evaluated, device, ex, rng, epochs=14, lr=1.5e-3):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] not in ("LP_OK", "LP_ELASTIC")]
    if len(el) < 100:
        return 0.0
    el.sort(key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
    ok_rows = [d for d in el if d["status"] == "LP_OK"]
    near_rows = [d for d in el if d["status"] == "LP_ELASTIC" and d["cuts"] <= 20.65]
    rest = [d for d in el if d["status"] == "LP_ELASTIC" and d["cuts"] > 20.65]

    train_rows = []
    if ok_rows:
        train_rows.extend(ok_rows * max(2, min(10, 1200 // len(ok_rows))))
    if near_rows:
        train_rows.extend(near_rows[:800] * max(1, min(4, 1400 // len(near_rows))))
    rng.shuffle(rest); rng.shuffle(infs)
    train_rows.extend(rest[:3500] + infs[:min(len(infs), 1200)])
    rng.shuffle(train_rows)

    cfs, vms, gfs = parallel_featurize([(d["r"], d["c"]) for d in train_rows], ex)
    p25 = el[len(el) // 4]["cuts"] if len(el) >= 12 else 22.0
    p05 = min(20.45, el[max(0, len(el) // 20)]["cuts"]) if len(el) >= 20 else 20.8

    y_reg = np.array([
        max(0.0, (29.0 - d["cuts"]) / 10.0) if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0
        for d in train_rows
    ], dtype=np.float32)
    y_f = np.array([1.0 if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0 for d in train_rows], dtype=np.float32)
    y_25 = np.array([1.0 if (d["status"] in ("LP_OK", "LP_ELASTIC") and d["cuts"] <= p25) else 0.0 for d in train_rows], dtype=np.float32)
    y_05 = np.array([1.0 if (d["status"] == "LP_OK" or (d["status"] == "LP_ELASTIC" and d["cuts"] <= p05)) else 0.0 for d in train_rows], dtype=np.float32)

    n = len(train_rows)
    n_val = max(128, n // 10)
    idx = np.arange(n)
    rng_np = np.random.default_rng(len(evaluated) + 20)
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
        out = model(
            torch.from_numpy(cfs[val_idx]).to(device),
            torch.from_numpy(vms[val_idx]).to(device),
            torch.from_numpy(gfs[val_idx]).to(device),
        ).cpu().numpy()
        sc = out[:, 0] + 0.35 * (1.0 / (1.0 + np.exp(-out[:, 2]))) + 0.65 * (1.0 / (1.0 + np.exp(-out[:, 3])))
        rho = float(spearmanr(sc, y_reg[val_idx]).statistic)
    return 0.0 if np.isnan(rho) else rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--cands-per-round", type=int, default=18000)
    ap.add_argument("--evals-per-round", type=int, default=1000)
    ap.add_argument("--esc-per-round", type=int, default=48)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sol_files = sorted(glob.glob(os.path.join(REPO, "solutions/20_cuts/*.json")))
    ext = json.load(open(sol_files[0]))
    ext_r_ms = tuple(sorted(ext["r"]))
    ext_c_ms = tuple(sorted(ext["c"]))

    rng = random.Random(20261220)
    seen = set()
    init_batch = []
    att = 0
    while len(init_batch) < 1200 and att < 100000:
        att += 1
        g = random_k20_grid(rng)
        if g is None:
            continue
        r, c = g
        if not grid_valid_k20(r, c, ext_r_ms, ext_c_ms):
            continue
        k = canon_key(r, c)
        if k not in seen:
            seen.add(k); init_batch.append((r, c))

    print(f"=== STEP 3C: K=20 RECALL TEST (EXT_K20 & NEIGHBORS L1<=4 BANNED) | init={len(init_batch)} rounds={args.rounds} device={device} ===", flush=True)
    model = AxialGridValueNet().to(device)
    ctx = multiprocessing.get_context("fork")
    evaluated = []
    escalated = set()
    found = []
    tot_esc = 0
    ok_fams = set()

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        ts = time.time()
        res0 = list(ex.map(_eval_elastic_worker, init_batch, chunksize=8))
        for d in res0:
            evaluated.append(d)
            if d["status"] == "LP_OK":
                ok_fams.add(multiset_fam(d["r"], d["c"]))
        n_ok0 = sum(1 for d in res0 if d["status"] == "LP_OK")
        print(f"  Init wave ({time.time()-ts:.1f}s): {len(res0)} evals | LP_OK={n_ok0} ({len(ok_fams)} fams)", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_surrogate_k20(model, evaluated, device, ex, rng, epochs=14 if rd == 1 else 9)
            el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            el.sort(key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            parents = [(d["r"], d["c"]) for d in el[:400]]

            cands = []
            c_seen = set()
            att = 0
            while len(cands) < args.cands_per_round and att < args.cands_per_round * 6:
                att += 1
                pr, pc = rng.choice(parents)
                n_st = 1 if rng.random() < 0.55 else (2 if rng.random() < 0.85 else 3)
                r, c = pr, pc
                for _ in range(n_st):
                    r, c = mutate_k20(r, c, rng)
                if not grid_valid_k20(r, c, ext_r_ms, ext_c_ms):
                    continue
                k = canon_key(r, c)
                if k in seen or k in c_seen:
                    continue
                c_seen.add(k); cands.append((r, c))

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
                    preds.append(out[:, 0] + 0.35 * (1.0 / (1.0 + np.exp(-out[:, 2]))) + 0.65 * (1.0 / (1.0 + np.exp(-out[:, 3]))))
            order = np.argsort(-np.concatenate(preds))
            n_top = int(args.evals_per_round * 0.85)
            picked = [cands[i] for i in order[:n_top]]
            pool_e = order[n_top:min(len(order), max(n_top + 1, len(order) // 4))]
            if len(pool_e) > 0:
                extra = rng.sample(list(pool_e), min(args.evals_per_round - len(picked), len(pool_e)))
                picked.extend(cands[i] for i in extra)
            for r, c in picked:
                seen.add(canon_key(r, c))

            rd_res = list(ex.map(_eval_elastic_worker, picked, chunksize=8))
            rd_ok = []
            for d in rd_res:
                evaluated.append(d)
                if d["status"] == "LP_OK":
                    rd_ok.append(d)
                    ok_fams.add(multiset_fam(d["r"], d["c"]))

            rd_ok.sort(key=lambda d: (d["cuts"], d["l_val"]))
            to_esc = []
            for d in rd_ok:
                k = canon_key(d["r"], d["c"])
                if k not in escalated and len(to_esc) < args.esc_per_round:
                    to_esc.append((len(to_esc), d["r"], d["c"], 500000))
                    escalated.add(k)

            esc_msg = ""
            if to_esc:
                # Run complete_mc49 CaDiCaL via subprocess in .venv_cpsat (pysat is in .venv_cpsat!)
                esc_out = run_mc49_batch_cpsat(to_esc)
                tot_esc += len(esc_out)
                st_c = Counter(x["status"] for x in esc_out)
                esc_msg = f" | ESC_mc49({len(esc_out)}): {dict(st_c)}"
                for x in esc_out:
                    if x["status"] == "SAT":
                        found.append(x)
                        print(f"\n!!! K=20 RECALL HIT! cuts={x['cuts']} L={x['L']} X={x['X']} hash={x['hash']} r={x['r']} c={x['c']} !!!\n", flush=True)

            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"LP_OK={len(rd_ok):4d} ({len(ok_fams):4d} fams){esc_msg} | found={len(found)}",
                flush=True,
            )

    out_path = os.path.join(GOAL_DIR, "step3c_k20_recall_summary.json")
    json.dump({
        "total_evaluated": len(evaluated),
        "total_lp_ok": sum(1 for d in evaluated if d["status"] == "LP_OK"),
        "total_ok_fams": len(ok_fams),
        "total_escalated_mc49": tot_esc,
        "n_found_k20": len(found),
        "found_hits": found,
        "elapsed_s": round(time.time() - t0, 1),
    }, open(out_path, "w"), indent=2)
    print(f"\n=== STEP 3C K=20 RECALL DONE ({time.time()-t0:.1f}s) | esc={tot_esc} | FOUND_K20={len(found)} ===", flush=True)


def run_mc49_batch_cpsat(tasks):
    import subprocess, tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_in, \
         tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_out:
        in_p, out_p = tf_in.name, tf_out.name
        json.dump(tasks, tf_in)
    code = f"""
import json, multiprocessing
from concurrent.futures import ProcessPoolExecutor
import sys
sys.path.insert(0, "{os.path.join(REPO, 'scripts', 'k19_hunt')}")
from measure_k20_density_and_complete_lp import _density_worker
tasks = json.load(open("{in_p}"))
ctx = multiprocessing.get_context("fork")
with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
    res = list(ex.map(_density_worker, tasks, chunksize=1))
json.dump(res, open("{out_p}", "w"))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run(
        ["/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/.venv_cpsat/bin/python", "-c", code],
        env=env, check=True,
    )
    res = json.load(open(out_p))
    os.unlink(in_p); os.unlink(out_p)
    return res


if __name__ == "__main__":
    main()
