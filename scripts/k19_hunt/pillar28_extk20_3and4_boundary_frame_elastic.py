"""Pillar 28 (K=19 Goal): Dedicated `EXT_K20`-Geometry `3-Boundary-1` & `4-Boundary-1` Frame Elastic `flow_reflex` GPU PatternBoost!

Why Pillar 28 targets `b in {3, 4}` (3 or 4 outer edges equal to `1`):
  - In `0H+0V`, every grid cut must be ONE unbroken segment `[L_i, R_i]`. Only OUTER BOUNDARY
    `1`-strips (`r[0]=1, r[-1]=1, c[0]=1, c[-1]=1`) can merge across arbitrary cut prefixes/suffixes
    to form 0-reflex prime strips `{11, 13, 17, 19, 23, 29, 31}` at ZERO split cost!
  - The external engineer's K=20 solution uses an exact `3-boundary-1` frame (`r[0]=1, c[0]=1, c[-1]=1`,
    with `r[-1]=2`), and our hottest Pillar 27 family (`37.1%` phase-transition density, 44 50k BUDGETs!)
    used dual outer `1`-strips `c[0]=c[-1]=1`.
  - Across all 322k prior records, `4-boundary-1` frames only got 4,735 unguided samples (`0` LP_OK,
    `min = 20.61`) and `3-boundary-1` frames got 10,969 (`30` LP_OK, `min = 18.666`) without ever
    having a dedicated quota!
  - Pillar 28 allocates strict quotas: `700`/round to `3-boundary-1` (`b == 3`) and `500`/round to
    `4-boundary-1` (`b == 4`) across `11x10` and `12x9` (`(6,7), (7,7), (6,8)`), preserving the
    boundary-`1` frame during mutations and immediately escalating EVERY new `LP_OK` grid to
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

SHAPES_SWEET = {(11, 10), (12, 9)}
CORES_SWEET = {(6, 7), (7, 7), (6, 8)}
BUCKETS = ["b3", "b4"]
QUOTAS = {"b3": 700, "b4": 500}


def count_b1(r, c):
    return int(r[0] == 1) + int(r[-1] == 1) + int(c[0] == 1) + int(c[-1] == 1)


def classify_b(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_SWEET:
        return None
    if tuple(sorted((max(r), max(c)))) not in CORES_SWEET:
        return None
    b = count_b1(r, c)
    if b == 3:
        return "b3"
    if b == 4:
        return "b4"
    return None


def grid_valid_p28(r, c):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_SWEET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49:
        return False
    if classify_b(r, c) is None:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def build_framed_vec(k, mx, left1, right1, extra_ones, rng):
    """Build length-k strip vector summing to 35 with exact outer boundary 1s (left1/right1)."""
    v = [0] * k
    fixed = set()
    if left1:
        v[0] = 1; fixed.add(0)
    if right1:
        v[-1] = 1; fixed.add(k - 1)
    free_idx = [i for i in range(k) if i not in fixed]
    if len(free_idx) < extra_ones + 1:
        return None
    rng.shuffle(free_idx)
    for i in free_idx[:extra_ones]:
        v[i] = 1
    rem_idx = free_idx[extra_ones:]
    # Ensure non-1 edges if not left1/right1 are >= 2!
    v[rem_idx[0]] = mx
    for i in rem_idx[1:]:
        v[i] = 2
    if mx == 8 and len(rem_idx) >= 2 and 35 - sum(v) >= 5 and rng.random() < 0.7:
        v[rem_idx[1]] = 7
    left = 35 - sum(v)
    if left < 0:
        return None
    for _ in range(left):
        cands = [i for i in rem_idx if v[i] < mx]
        if not cands:
            return None
        v[rng.choice(cands)] += 1
    if sum(v) != 35 or max(v) != mx:
        return None
    if (v[0] == 1) != left1 or (v[-1] == 1) != right1:
        return None
    # Optionally place 7/8 near an interior 1 or near edge 1
    if rng.random() < 0.45:
        im = v.index(mx)
        ones = [i for i, x in enumerate(v) if x == 1]
        if ones:
            i1 = rng.choice(ones)
            tgt = i1 + 1 if i1 == 0 else (i1 - 1 if i1 == k - 1 else (i1 + 1 if i1 + 1 < k - 1 else i1 - 1))
            if tgt not in fixed and im not in fixed:
                v[im], v[tgt] = v[tgt], v[im]
    return v


def random_p28_seed(rng, bucket):
    for _ in range(40):
        H, W = rng.choices([(11, 10), (12, 9)], weights=[52, 48])[0]
        mx_r, mx_c = rng.choice([(6, 8), (7, 7), (7, 7), (6, 7), (7, 6)])
        if H == 12 and mx_r == 8:
            mx_r, mx_c = 6, 8
        if bucket == "b4":
            er = rng.choices([0, 1], weights=[70, 30])[0]
            ec = rng.choices([0, 1], weights=[75, 25])[0]
            r = build_framed_vec(H, mx_r, True, True, er, rng)
            c = build_framed_vec(W, mx_c, True, True, ec, rng)
        else:  # "b3"
            # Pick which 1 of the 4 edges is NOT 1 (e.g. r[-1] != 1 like EXT_K20!)
            missing = rng.randrange(4)
            rl, rr, cl, cr = (missing != 0, missing != 1, missing != 2, missing != 3)
            er = rng.choices([0, 1, 2], weights=[40, 45, 15])[0]
            ec = rng.choices([0, 1], weights=[65, 35])[0]
            r = build_framed_vec(H, mx_r, rl, rr, er, rng)
            c = build_framed_vec(W, mx_c, cl, cr, ec, rng)
        if r and c:
            r, c = orient_shape(r, c)
            if grid_valid_p28(r, c) and classify_b(r, c) == bucket:
                return r, c
    return None, None


def mutate_p28(r, c, rng, bucket):
    """Frame-preserving mutations: keep outer boundary 1s intact while mutating the interior!"""
    r, c = list(r), list(c)
    op = rng.random()

    def free_positions(arr):
        return [i for i in range(len(arr)) if not ((i == 0 or i == len(arr) - 1) and arr[i] == 1)]

    if op < 0.42:
        arr = r if rng.random() < 0.5 else c
        fp = free_positions(arr)
        if len(fp) >= 2:
            i, j = rng.sample(fp, 2)
            arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.65:
        arr = r if rng.random() < 0.5 else c
        fp = free_positions(arr)
        if len(fp) >= 2:
            for _ in range(rng.randint(2, 3)):
                i, j = rng.sample(fp, 2)
                arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.88:
        arr = r if rng.random() < 0.5 else c
        fp = free_positions(arr)
        if len(fp) >= 2:
            i, j = rng.sample(fp, 2)
            # Don't turn the non-1 outer edge into 1 (keeps exact bucket!)
            if arr[i] > 1 and arr[j] < 8 and not ((i == 0 or i == len(arr) - 1) and arr[i] == 2):
                arr[i] -= 1; arr[j] += 1
    else:
        for arr in (r, c):
            fp = free_positions(arr)
            if len(fp) >= 2:
                i, j = rng.sample(fp, 2)
                arr[i], arr[j] = arr[j], arr[i]
    r, c = orient_shape(r, c)
    return (r, c) if (grid_valid_p28(r, c) and classify_b(r, c) == bucket) else (None, None)


def train_p28(model, evaluated, ex, device, epochs=12, lr=4e-4):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 2828)

    by_b = {bk: [] for bk in BUCKETS}
    for d in el:
        bk = classify_b(d["r"], d["c"])
        if bk in by_b:
            by_b[bk].append(d)

    train_rows = []
    for bk, lst in by_b.items():
        lst.sort(key=lambda d: (d["slack"], d["cuts"]))
        top = lst[:min(len(lst), 450)]
        rest = lst[min(len(lst), 450):]
        rng.shuffle(rest)
        train_rows.extend(top * 2 + rest[:1400])
    oks = [d for d in el if d["status"] == "LP_OK"]
    if oks:
        train_rows.extend(oks * max(2, min(12, 450 // len(oks))))
    rng.shuffle(infs)
    train_rows.extend(infs[:min(len(infs), 1500)])
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    el_s = sorted(el, key=lambda d: d["cuts"])
    p25 = el_s[len(el_s) // 4]["cuts"] if len(el_s) >= 12 else 22.0
    p05 = min(19.65, el_s[max(0, len(el_s) // 20)]["cuts"]) if len(el_s) >= 20 else 20.0

    y_reg = np.array([
        max(0.0, (28.0 - d["cuts"]) / 10.0 - 0.015 * max(0.0, d.get("l_val", 9.0) - 5.5))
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
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121828)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p28_34frame_elastic.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p28_34frame.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar28_34frame_summary.json")

    model = AxialGridValueNet().to(device)
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))

    evaluated = []
    seen = set()
    ms_counts = Counter()
    ok_fams_by_b = {bk: set() for bk in BUCKETS}
    escalated = set()

    # Load all prior elastic records matching b3/b4!
    for fn in (
        "pb_k19_p15_fresh_elastic.jsonl",
        "pb_k19_p16_68_77_breakthrough.jsonl",
        "pb_k19_p18_68_59_13x8.jsonl",
        "pb_k19_p19b_13x8_59_11x10_68.jsonl",
        "pb_k19_p22_wave3_elastic.jsonl",
        "pb_k19_p23_wave3_sharp.jsonl",
        "pb_k19_p25_wave4_lowL.jsonl",
        "pb_k19_p26_wave4_sharp.jsonl",
        "pb_k19_p28_34frame_elastic.jsonl",
    ):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            bk = classify_b(d["r"], d["c"])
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
        bk_c = Counter(classify_b(d["r"], d["c"]) for d in evaluated)
        seeds = []
        for bk, want in (("b3", 900), ("b4", 900)):
            need = max(0, want - bk_c[bk])
            tries = 0; got = 0
            while got < need and tries < need * 15:
                tries += 1
                r, c = random_p28_seed(rng, bk)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c)); got += 1
        print(f"=== PILLAR 28: EXT_K20 3- & 4-BOUNDARY-1 FRAME ELASTIC `flow_reflex` | init={len(evaluated)} ({dict(bk_c)}) + seeds={len(seeds)} | device={device} ===", flush=True)
        if seeds:
            res0 = list(ex.map(_eval_elastic_worker, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    bk = classify_b(d["r"], d["c"])
                    if d["status"] == "LP_OK" and bk in ok_fams_by_b:
                        ok_fams_by_b[bk].add(mf); tot_new_ok += 1

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_p28(model, evaluated, ex, device, epochs=12, lr=4e-4 if rd <= 8 else 3e-4)
            torch.save(model.state_dict(), wt_path)

            by_b = {bk: [] for bk in BUCKETS}
            for d in evaluated:
                if d["status"] in ("LP_OK", "LP_ELASTIC"):
                    bk = classify_b(d["r"], d["c"])
                    if bk in by_b:
                        by_b[bk].append(d)

            cands_by_b = {bk: [] for bk in BUCKETS}
            c_seen = set()
            for bk in BUCKETS:
                lst = sorted(by_b[bk], key=lambda d: (d["slack"], d["cuts"], d.get("l_val", 9.0)))
                parents = []
                pm = Counter()
                for d in lst:
                    mf = multiset_fam(d["r"], d["c"])
                    if pm[mf] < 5:
                        parents.append((d["r"], d["c"]))
                        pm[mf] += 1
                    if len(parents) >= 120:
                        break
                n_want = int(args.cands_per_round * (QUOTAS[bk] / 1200.0))
                n_mut = int(n_want * 0.75) if parents else 0
                tries = 0
                while len(cands_by_b[bk]) < n_mut and tries < n_mut * 8:
                    tries += 1
                    pr, pc = rng.choice(parents)
                    nr, nc = mutate_p28(pr, pc, rng, bk)
                    if nr is not None:
                        k = canon_key(nr, nc)
                        if k not in seen and k not in c_seen:
                            c_seen.add(k); cands_by_b[bk].append((nr, nc))
                tries = 0
                while len(cands_by_b[bk]) < n_want and tries < n_want * 8:
                    tries += 1
                    nr, nc = random_p28_seed(rng, bk)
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
                    nov = 0.12 / (1.0 + 0.16 * ms_counts[mf])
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
                    bk = classify_b(d["r"], d["c"])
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
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (3/4-FRAME): {x['file']} !!!\n", flush=True)

            bk_min = {}
            for bk in BUCKETS:
                vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_b(d["r"], d["c"]) == bk]
                bk_min[bk] = round(min(vals), 3) if vals else 99.0
            fams_str = {bk: len(ok_fams_by_b[bk]) for bk in BUCKETS}
            ok_bk = dict(Counter(classify_b(d["r"], d["c"]) for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"NEW_OK={len(rd_ok):3d} {ok_bk} fams={fams_str} | mins={bk_min}{esc_msg}",
                flush=True,
            )
            for b in rd_ok[:2]:
                print(f"    *** FRAME LP_OK [{classify_b(b['r'], b['c'])}]! cuts={b['cuts']:.4f} L={b['l_val']:.2f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["cuts"], d.get("l_val", 9.0)))
    bk_mins = {}
    for bk in BUCKETS:
        vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_b(d["r"], d["c"]) == bk]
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
    print(f"\n=== PILLAR 28 DONE ({summary['elapsed_s']}s) | new_OK={tot_new_ok} fams={summary['ok_fams_by_bucket']} mins={bk_mins} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
