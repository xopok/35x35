"""Pillar 20B (K=19 Goal): Closing Every Remaining `(19, 0)` Structural Regime (`n1 = 6`, `n1 = 2`, `(6, 6)`, `(5, 8)`) with Elastic `flow_reflex` GPU PatternBoost!

Allocates strict per-bucket quotas across the 4 untested (19, 0) regimes:
  1. `n1_6` (`450`/round): `r.count(1) + c.count(1) == 6` (EXT_K20's exact prime-frame regime!
     Reached `19.4021` passively in P15-P19 without ever having a dedicated bucket).
  2. `n1_2` (`350`/round): `r.count(1) == 1, c.count(1) == 1` (minimal 1-strips, reached `19.9432`
     in just 357 unguided samples).
  3. `66` (`200`/round): `max(r) == 6, max(c) == 6` (no 7-strip; pure 6-core!).
  4. `58` (`200`/round): `sorted((max(r), max(c))) == [5, 8]` (max-5 axis + max-8 axis).

Warm-starts from Pillar 19B's `rho = 0.9546` GPU Axial Transformer (`axial_pb_k19_p19b.pt`) +
all matching prior elastic labels, and immediately escalates EVERY newly discovered `LP_OK` grid
(`split_slack <= 1e-4`) to `1,000,000`-conflict ZERO-CAP `complete_mc49` CaDiCaL!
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
from scipy.stats import spearmanr

GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, GOAL_DIR)

from pillar15_fresh_77_and_13x8_elastic_flow import (
    AxialGridValueNet,
    _eval_elastic_worker,
    canon_key,
    escalate_exact_cadical_batch,
    exact_2d_hall_fail,
    multiset_fam,
    orient_shape,
    parallel_featurize,
)

SHAPES_19_SET = {(11, 10), (12, 9), (13, 8)}
BUCKETS = ["n1_6", "n1_2", "66", "58"]
QUOTAS = {"n1_6": 450, "n1_2": 350, "66": 200, "58": 200}


def classify_p20b(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return None
    mx = tuple(sorted((max(r), max(c))))
    n1 = r.count(1) + c.count(1)
    if n1 == 6 and mx in ((6, 7), (7, 7), (6, 8)):
        return "n1_6"
    if n1 == 2 and mx in ((6, 7), (7, 7), (6, 8)):
        return "n1_2"
    if mx == (6, 6) and n1 >= 2:
        return "66"
    if mx == (5, 8) and n1 >= 2:
        return "58"
    return None


def grid_valid_p20b(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49 or r.count(1) < 1 or c.count(1) < 1:
        return False
    if classify_p20b(r, c) is None:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def build_exact_vec(k, mx, exact_n1, rng):
    """Build length-k vector summing to 35 with max == mx and EXACT count(1) == exact_n1 (if not None)."""
    n1 = exact_n1 if exact_n1 is not None else rng.choices([1, 2, 3], weights=[30, 50, 20])[0]
    if n1 < 1 or n1 >= k:
        return None
    # Remaining k - n1 entries must all be >= 2, max == mx, sum == 35 - n1
    rem_k = k - n1
    rem_sum = 35 - n1
    if rem_sum < 2 * rem_k + (mx - 2) or rem_sum > mx * rem_k:
        return None
    v = [1] * n1 + [mx] + [2] * (rem_k - 1)
    left = 35 - sum(v)
    if left < 0:
        return None
    for _ in range(left):
        idxs = [i for i in range(n1 + 1, k) if v[i] < mx]
        if not idxs:
            return None
        v[rng.choice(idxs)] += 1
    if sum(v) != 35 or max(v) != mx or (exact_n1 is not None and v.count(1) != exact_n1):
        return None
    rng.shuffle(v)
    if rng.random() < 0.5:
        im = v.index(mx); i1 = v.index(1)
        if abs(im - i1) != 1:
            tgt = im + 1 if im + 1 < k else im - 1
            v[i1], v[tgt] = v[tgt], v[i1]
    return v


def random_p20b_seed(rng, bucket):
    for _ in range(40):
        if bucket == "n1_6":
            H, W = rng.choices([(11, 10), (12, 9)], weights=[52, 48])[0]
            mx_r, mx_c = rng.choice([(6, 7), (7, 6), (7, 7), (6, 8)])
            if H == 12 and mx_r == 8:
                mx_r, mx_c = 6, 8
            n1_r, n1_c = rng.choice([(3, 3), (4, 2), (2, 4)])
            r = build_exact_vec(H, mx_r, n1_r, rng)
            c = build_exact_vec(W, mx_c, n1_c, rng)
        elif bucket == "n1_2":
            H, W = rng.choices([(11, 10), (12, 9)], weights=[55, 45])[0]
            mx_r, mx_c = rng.choice([(6, 7), (7, 6), (7, 7), (6, 8)])
            r = build_exact_vec(H, mx_r, 1, rng)
            c = build_exact_vec(W, mx_c, 1, rng)
        elif bucket == "66":
            H, W = rng.choices([(11, 10), (12, 9)], weights=[60, 40])[0]
            r = build_exact_vec(H, 6, None, rng)
            c = build_exact_vec(W, 6, None, rng)
        else:  # "58"
            H, W = rng.choices([(11, 10), (12, 9), (13, 8)], weights=[35, 45, 20])[0]
            r = build_exact_vec(H, 5, None, rng)
            c = build_exact_vec(W, 8, None, rng)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_p20b(r, c) and classify_p20b(r, c) == bucket:
                return r, c
    return None, None


def mutate_p20b(r, c, rng, bucket):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.42:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.65:
        arr = r if rng.random() < 0.5 else c
        for _ in range(rng.randint(2, 3)):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.88:
        # Transfer preserving exact count(1) for n1_6 / n1_2 (decrement entry >= 3, increment entry >= 2)!
        arr = r if rng.random() < 0.5 else c
        mx_c = max(arr)
        if bucket in ("n1_6", "n1_2"):
            dec = [i for i, x in enumerate(arr) if x >= 3]
            inc = [i for i, x in enumerate(arr) if 2 <= x < mx_c]
            if dec and inc:
                i = rng.choice(dec); j = rng.choice(inc)
                if i != j:
                    arr[i] -= 1; arr[j] += 1
        else:
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < mx_c:
                arr[i] -= 1; arr[j] += 1
    else:
        for arr in (r, c):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    r, c = orient_shape(r, c)
    return (r, c) if (grid_valid_p20b(r, c) and classify_p20b(r, c) == bucket) else (None, None)


def train_p20b(model, evaluated, ex, device, epochs=12, lr=3.5e-4):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 2020)

    by_b = {}
    for d in el:
        bk = classify_p20b(d["r"], d["c"]) or "other"
        by_b.setdefault(bk, []).append(d)

    train_rows = []
    for bk, lst in by_b.items():
        lst.sort(key=lambda d: (d["slack"], d["cuts"]))
        top = lst[:min(len(lst), 350)]
        rest = lst[min(len(lst), 350):]
        rng.shuffle(rest)
        train_rows.extend(top * 2 + rest[:900])
    oks = [d for d in el if d["status"] == "LP_OK"]
    if oks:
        train_rows.extend(oks * max(2, min(12, 400 // len(oks))))
    rng.shuffle(infs)
    train_rows.extend(infs[:min(len(infs), 1500)])
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    el_s = sorted(el, key=lambda d: d["cuts"])
    p25 = el_s[len(el_s) // 4]["cuts"] if len(el_s) >= 12 else 23.0
    p05 = min(20.0, el_s[max(0, len(el_s) // 20)]["cuts"]) if len(el_s) >= 20 else 20.5

    y_reg = np.array([
        max(0.0, (28.0 - d["cuts"]) / 10.0 - 0.012 * max(0.0, d["l_val"] - 6.0))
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
    return rho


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
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(20261218202)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p20b_n16_n12_66_58.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p20b.pt")
    p19_wt = os.path.join(GOAL_DIR, "axial_pb_k19_p19b.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar20b_summary.json")

    model = AxialGridValueNet().to(device)
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))
    elif os.path.exists(p19_wt):
        model.load_state_dict(torch.load(p19_wt, map_location=device, weights_only=True))

    evaluated = []
    seen = set()
    ms_counts = Counter()
    ok_fams_by_b = {bk: set() for bk in BUCKETS}
    escalated = set()

    for fp in (
        os.path.join(GOAL_DIR, "pb_k19_p15_fresh_elastic.jsonl"),
        os.path.join(GOAL_DIR, "pb_k19_p16_68_77_breakthrough.jsonl"),
        os.path.join(GOAL_DIR, "pb_k19_p18_68_59_13x8.jsonl"),
        os.path.join(GOAL_DIR, "pb_k19_p19b_13x8_59_11x10_68.jsonl"),
        ds_path,
    ):
        if os.path.exists(fp):
            for l in open(fp):
                d = json.loads(l)
                bk = classify_p20b(d["r"], d["c"])
                if bk is None:
                    continue
                k = canon_key(d["r"], d["c"])
                if k not in seen:
                    seen.add(k); evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        escalated.add(k); ok_fams_by_b[bk].add(mf)

    ctx = multiprocessing.get_context("fork")
    found = []
    tot_esc = 0
    tot_new_ok = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        bk_c = Counter(classify_p20b(d["r"], d["c"]) for d in evaluated)
        seeds = []
        for bk, want in (("n1_6", 400), ("n1_2", 500), ("66", 400), ("58", 400)):
            need = max(0, want - bk_c[bk])
            tries = 0; got = 0
            while got < need and tries < need * 15:
                tries += 1
                r, c = random_p20b_seed(rng, bk)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c)); got += 1
        print(f"=== PILLAR 20B: n1=6 + n1=2 + (6,6) + (5,8) ELASTIC `flow_reflex` | init={len(evaluated)} ({dict(bk_c)}) + seeds={len(seeds)} | device={device} ===", flush=True)
        if seeds:
            res0 = list(ex.map(_eval_elastic_worker, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    bk = classify_p20b(d["r"], d["c"])
                    if d["status"] == "LP_OK" and bk in ok_fams_by_b:
                        ok_fams_by_b[bk].add(mf); tot_new_ok += 1

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_p20b(model, evaluated, ex, device, epochs=12, lr=3.5e-4)
            torch.save(model.state_dict(), wt_path)

            by_b = {bk: [] for bk in BUCKETS}
            for d in evaluated:
                if d["status"] in ("LP_OK", "LP_ELASTIC"):
                    bk = classify_p20b(d["r"], d["c"])
                    if bk in by_b:
                        by_b[bk].append(d)

            cands_by_b = {bk: [] for bk in BUCKETS}
            c_seen = set()
            for bk in BUCKETS:
                lst = sorted(by_b[bk], key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
                parents = []
                pm = Counter()
                for d in lst:
                    mf = multiset_fam(d["r"], d["c"])
                    if pm[mf] < 5:
                        parents.append((d["r"], d["c"]))
                        pm[mf] += 1
                    if len(parents) >= 80:
                        break
                n_want = int(args.cands_per_round * (QUOTAS[bk] / 1200.0))
                n_mut = int(n_want * 0.74) if parents else 0
                tries = 0
                while len(cands_by_b[bk]) < n_mut and tries < n_mut * 8:
                    tries += 1
                    pr, pc = rng.choice(parents)
                    nr, nc = mutate_p20b(pr, pc, rng, bk)
                    if nr is not None:
                        k = canon_key(nr, nc)
                        if k not in seen and k not in c_seen:
                            c_seen.add(k); cands_by_b[bk].append((nr, nc))
                tries = 0
                while len(cands_by_b[bk]) < n_want and tries < n_want * 8:
                    tries += 1
                    nr, nc = random_p20b_seed(rng, bk)
                    if nr is not None:
                        k = canon_key(nr, nc)
                        if k not in seen and k not in c_seen:
                            c_seen.add(k); cands_by_b[bk].append((nr, nc))

            all_cands = []
            bk_slices = {}
            for bk in BUCKETS:
                st_i = len(all_cands)
                all_cands.extend(cands_by_b[bk])
                bk_slices[bk] = (st_i, len(all_cands))

            scores = score_gpu(model, all_cands, ex, device)
            selected = []
            for bk in BUCKETS:
                st_i, en_i = bk_slices[bk]
                adj = []
                for idx in range(st_i, en_i):
                    r, c = all_cands[idx]
                    mf = multiset_fam(r, c)
                    nov = 0.12 / (1.0 + 0.18 * ms_counts[mf])
                    adj.append((float(scores[idx]) + nov, idx, mf))
                adj.sort(reverse=True)
                sel_ms = Counter()
                got = 0
                for sc, idx, mf in adj:
                    if sel_ms[mf] >= 8:
                        continue
                    r, c = all_cands[idx]
                    selected.append((r, c))
                    sel_ms[mf] += 1; seen.add(canon_key(r, c)); got += 1
                    if got >= QUOTAS[bk]:
                        break

            rd_res = list(ex.map(_eval_elastic_worker, selected, chunksize=8))
            rd_ok = []
            with open(ds_path, "a") as f:
                for d in rd_res:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    bk = classify_p20b(d["r"], d["c"])
                    if d["status"] == "LP_OK":
                        if bk in ok_fams_by_b:
                            ok_fams_by_b[bk].add(mf)
                        rd_ok.append(d); tot_new_ok += 1

            rd_ok.sort(key=lambda d: (d["cuts"], d["l_val"]))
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
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION: {x['file']} !!!\n", flush=True)

            bk_min = {}
            for bk in BUCKETS:
                vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_p20b(d["r"], d["c"]) == bk]
                bk_min[bk] = round(min(vals), 3) if vals else 99.0
            fams_str = {bk: len(ok_fams_by_b[bk]) for bk in BUCKETS}
            ok_bk = dict(Counter(classify_p20b(d["r"], d["c"]) for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"NEW_OK={len(rd_ok):3d} {ok_bk} fams={fams_str} | mins={bk_min}{esc_msg}",
                flush=True,
            )
            for b in rd_ok[:2]:
                print(f"    *** LP_OK [{classify_p20b(b['r'], b['c'])}]! cuts={b['cuts']:.4f} L={b['l_val']:.2f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["cuts"], d["l_val"]))
    bk_mins = {}
    for bk in BUCKETS:
        vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_p20b(d["r"], d["c"]) == bk]
        bk_mins[bk] = round(min(vals), 4) if vals else None
    summary = {
        "found": found,
        "new_lp_ok": tot_new_ok,
        "ok_fams_by_bucket": {bk: len(ok_fams_by_b[bk]) for bk in BUCKETS},
        "min_cuts_by_bucket": bk_mins,
        "tot_escalated_mc49": tot_esc,
        "top40_ok": all_ok[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 20B DONE ({summary['elapsed_s']}s) | new_OK={tot_new_ok} fams={summary['ok_fams_by_bucket']} mins={bk_mins} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
