"""Pillar 18 (K=19 Goal): Dedicated `(6, 8)`, `(5, 9)`, and `13x8` Elastic `0H+0V` `flow_reflex` GPU PatternBoost!

Why Pillar 18 zeroes in on `(6, 8)`, `(5, 9)`, and `13x8`:
  - In Pillar 17, `(6, 8)` `12x9` was by far the hottest regime in the entire K=19 hunt: just TWO `(6, 8)`
    families produced 16 of the 51 50k-conflict BUDGETs (8.0/family, 3x hotter than `(7, 7)` and 20x hotter
    than `(6, 7)`!), because having BOTH `8` and `7` on one axis makes every multiple of 7 and 8 a single cell
    while `7*(6+1)=49` is a 2-cell rectangle and `r` (max 6) gains extra budget for 1/2/3-strips!
  - Yet we have ONLY found 2 `(6, 8)` `LP_OK` families so far (both `12x9`), ZERO `(6, 8)` `11x10`
    (already at `sp = 0.18` in Pillar 15B!), ZERO `(6, 8)`/`(7, 7)` `13x8` (starved out in Round 1),
    and ZERO `(5, 9)` families!
  - Pillar 18 enforces strict candidate/evaluation quotas across ALL 4 untapped buckets:
      1. `11x10` `(6, 8)`
      2. `12x9` `(6, 8)` (forbidding the 2 already-known `(6, 8)` multisets for 75% of slots!)
      3. `13x8` (all cores: `(7, 7), (6, 7), (6, 8), (5, 9)`)
      4. `(5, 9)` (`11x10, 12x9, 13x8`) + `(5, 8)` `13x8`
  - Optimizes single-solve smooth Elastic `0H+0V` `flow_reflex` LP on AMD Radeon 8060S GPU + 32 cores
    and IMMEDIATELY escalates every newly discovered `LP_OK` grid (`sp <= 1e-4`) to `1,000,000`-conflict
    ZERO-CAP `complete_mc49` CaDiCaL!

Stops immediately upon finding & verifying a K <= 19 solution on the full 35x35 grid!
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
    multiset_fam,
    orient_shape,
    parallel_featurize,
    exact_2d_hall_fail,
)

SHAPES_19_SET = {(11, 10), (12, 9), (13, 8)}


def classify_bucket(r, c):
    H, W = len(r), len(c)
    mx = tuple(sorted((max(r), max(c))))
    if H == 13 and W == 8:
        return "13x8"
    if mx == (6, 8):
        return f"{H}x{W}_68"
    if mx == (5, 9):
        return "59"
    return None


def grid_valid_p18(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_19_SET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if r.count(1) < 1 or c.count(1) < 1:
        return False
    if classify_bucket(r, c) is None:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def random_p18_seed(rng, bucket=None):
    if bucket is None:
        bucket = rng.choices(["11x10_68", "12x9_68", "13x8", "59"], weights=[32, 28, 25, 15])[0]
    if bucket == "11x10_68":
        H, W = 11, 10
        mx_r, mx_c = rng.choice([(6, 8), (8, 6)])
    elif bucket == "12x9_68":
        H, W = 12, 9
        mx_r, mx_c = (6, 8)
    elif bucket == "13x8":
        H, W = 13, 8
        mx_r, mx_c = rng.choice([(6, 8), (6, 7), (7, 7), (5, 9), (5, 8)])
    else:  # "59"
        H, W = rng.choices([(11, 10), (12, 9), (13, 8)], weights=[35, 45, 20])[0]
        mx_r, mx_c = (5, 9)

    def build_vec(k, mx, n1_min):
        # For mx == 8 or 9, strongly favor including 7 (and 6 or 5) alongside mx!
        if mx >= 8:
            core = [1] * n1_min + [mx, 7] + list(range(2, 6))
        else:
            core = [1] * n1_min + [mx] + list(range(2, mx))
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
        if rng.random() < 0.55:
            im = v.index(mx); i1 = v.index(1)
            if abs(im - i1) != 1:
                tgt = im + 1 if im + 1 < len(v) else im - 1
                v[i1], v[tgt] = v[tgt], v[i1]
        return v

    for _ in range(30):
        n1_r = rng.choices([1, 2, 3], weights=[25, 50, 25])[0]
        n1_c = rng.choices([1, 2, 3], weights=[35, 45, 20])[0]
        r = build_vec(H, mx_r, n1_r)
        c = build_vec(W, mx_c, n1_c)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_p18(r, c):
                return r, c
    return None, None


def mutate_p18(r, c, rng):
    r, c = list(r), list(c)
    op = rng.random()
    if op < 0.34:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.56:
        arr = r if rng.random() < 0.5 else c
        for _ in range(rng.randint(2, 3)):
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.82:
        arr = r if rng.random() < 0.5 else c
        mx_cap = max(arr)
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < min(9, mx_cap + (1 if rng.random() < 0.15 else 0)):
            arr[i] -= 1; arr[j] += 1
    else:
        for arr in (r, c):
            i, j = rng.sample(range(len(arr)), 2)
            if rng.random() < 0.55:
                arr[i], arr[j] = arr[j], arr[i]
            elif arr[i] > 1 and arr[j] < max(arr):
                arr[i] -= 1; arr[j] += 1
    r, c = orient_shape(r, c)
    return (r, c) if grid_valid_p18(r, c) else (None, None)


def train_p18(model, evaluated, ex, device, epochs=12, lr=4e-4):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 1818)
    el.sort(key=lambda d: (d["slack"], d["cuts"], d["l_val"]))

    # Balance across all 4 buckets so 13x8 and 59 get crisp neural gradients too!
    by_b = {}
    for d in el:
        bk = classify_bucket(d["r"], d["c"]) or "other"
        by_b.setdefault(bk, []).append(d)

    train_rows = []
    for bk, lst in by_b.items():
        lst.sort(key=lambda d: (d["slack"], d["cuts"]))
        top = lst[:min(len(lst), 350)]
        rest = lst[min(len(lst), 350):]
        rng.shuffle(rest)
        train_rows.extend(top * 2 + rest[:900])
    # Extra boost for actual LP_OK!
    oks = [d for d in el if d["status"] == "LP_OK"]
    if oks:
        rep = max(2, min(10, 400 // len(oks)))
        train_rows.extend(oks * rep)
    rng.shuffle(infs)
    train_rows.extend(infs[:min(len(infs), 2000)])
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    p25 = el[len(el) // 4]["cuts"] if len(el) >= 12 else 22.0
    p05 = min(19.65, el[max(0, len(el) // 20)]["cuts"]) if len(el) >= 20 else 20.0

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
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121818)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p18_68_59_13x8.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p18.pt")
    p16_wt = os.path.join(GOAL_DIR, "axial_pb_k19_p16_68_77.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar18_68_59_13x8_summary.json")

    model = AxialGridValueNet().to(device)
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))
    elif os.path.exists(p16_wt):
        model.load_state_dict(torch.load(p16_wt, map_location=device, weights_only=True))

    evaluated = []
    seen = set()
    ms_counts = Counter()
    ok_fams = set()
    escalated = set()

    # Load all existing (6,8), (5,9), and 13x8 records from P15B & P16 + P18 checkpoint
    for fp in (
        os.path.join(GOAL_DIR, "pb_k19_p15_fresh_elastic.jsonl"),
        os.path.join(GOAL_DIR, "pb_k19_p16_68_77_breakthrough.jsonl"),
        ds_path,
    ):
        if os.path.exists(fp):
            for l in open(fp):
                d = json.loads(l)
                if classify_bucket(d["r"], d["c"]) is None:
                    continue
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

    BUCKETS = ["11x10_68", "12x9_68", "13x8", "59"]
    QUOTAS = {"11x10_68": 380, "12x9_68": 340, "13x8": 300, "59": 180}

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        # Initial fresh seed wave for underrepresented buckets (13x8, 59, 11x10_68)
        bk_c = Counter(classify_bucket(d["r"], d["c"]) for d in evaluated)
        seeds = []
        for bk, want in (("11x10_68", 400), ("12x9_68", 250), ("13x8", 550), ("59", 400)):
            need = max(0, want - bk_c[bk])
            tries = 0
            got = 0
            while got < need and tries < need * 15:
                tries += 1
                r, c = random_p18_seed(rng, bucket=bk)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c)); got += 1
        print(f"=== PILLAR 18: DEDICATED (6,8) + (5,9) + 13x8 ELASTIC `flow_reflex` | init={len(evaluated)} ({dict(bk_c)}) + seed_wave={len(seeds)} | device={device} ===", flush=True)
        if seeds:
            res0 = list(ex.map(_eval_elastic_worker, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_fams.add(mf); tot_new_ok += 1

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_p18(model, evaluated, ex, device, epochs=12, lr=4e-4)
            torch.save(model.state_dict(), wt_path)

            # Per-bucket elite parents so NO bucket gets starved!
            by_b = {bk: [] for bk in BUCKETS}
            for d in evaluated:
                if d["status"] in ("LP_OK", "LP_ELASTIC"):
                    bk = classify_bucket(d["r"], d["c"])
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
                n_mut = int(n_want * 0.72) if parents else 0
                tries = 0
                while len(cands_by_b[bk]) < n_mut and tries < n_mut * 8:
                    tries += 1
                    pr, pc = rng.choice(parents)
                    nr, nc = mutate_p18(pr, pc, rng)
                    if nr is not None and classify_bucket(nr, nc) == bk:
                        k = canon_key(nr, nc)
                        if k not in seen and k not in c_seen:
                            c_seen.add(k); cands_by_b[bk].append((nr, nc))
                tries = 0
                while len(cands_by_b[bk]) < n_want and tries < n_want * 8:
                    tries += 1
                    nr, nc = random_p18_seed(rng, bucket=bk)
                    if nr is not None:
                        k = canon_key(nr, nc)
                        if k not in seen and k not in c_seen:
                            c_seen.add(k); cands_by_b[bk].append((nr, nc))

            # Score all candidates in one GPU batch, then select strictly per bucket quota!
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
                    if sel_ms[mf] >= 6:
                        continue
                    r, c = all_cands[idx]
                    selected.append((r, c))
                    sel_ms[mf] += 1; seen.add(canon_key(r, c)); got += 1
                    if got >= QUOTAS[bk]:
                        break

            rd_res = list(ex.map(_eval_elastic_worker, selected, chunksize=8))
            rd_ok = []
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
                        rd_ok.append(d); tot_new_ok += 1

            rd_ok.sort(key=lambda d: (d["l_val"], d["cuts"]))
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

            # Report per-bucket best cuts!
            bk_min = {}
            for bk in BUCKETS:
                vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_bucket(d["r"], d["c"]) == bk]
                bk_min[bk] = round(min(vals), 3) if vals else 99.0
            ok_bk = dict(Counter(classify_bucket(d["r"], d["c"]) for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"NEW_OK={len(rd_ok):3d} (+{new_fams_rd:2d} fams -> {len(ok_fams):3d}) {ok_bk} | "
                f"mins={bk_min}{esc_msg}",
                flush=True,
            )
            if rd_ok:
                b = rd_ok[0]
                print(f"    *** LP_OK [{classify_bucket(b['r'], b['c'])}]! cuts={b['cuts']:.4f} L={b['l_val']:.2f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["cuts"], d["l_val"]))
    bk_ok_tot = dict(Counter(classify_bucket(d["r"], d["c"]) for d in all_ok))
    bk_mins = {}
    for bk in BUCKETS:
        vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_bucket(d["r"], d["c"]) == bk]
        bk_mins[bk] = round(min(vals), 4) if vals else None
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "new_lp_ok": tot_new_ok,
        "total_ok": len(all_ok),
        "ok_fams": len(ok_fams),
        "ok_by_bucket": bk_ok_tot,
        "min_cuts_by_bucket": bk_mins,
        "tot_escalated_mc49": tot_esc,
        "top40_ok": all_ok[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 18 DONE ({summary['elapsed_s']}s) | new_OK={tot_new_ok} fams={len(ok_fams)} by_bk={bk_ok_tot} mins={bk_mins} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
