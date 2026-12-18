"""Pillar 22 (K=19 Goal): WAVE-3 Clean-Slate Elastic `0H+0V` `flow_reflex` Discovery (Strictly Forbidding ALL 41 Wave-1 & Wave-2 `LP_OK` Families AND Their Hot `c`-Multisets)!

Why Wave 3 is high-leverage:
  - Wave 1 (Pillars 10/12/14) discovered 19 `LP_OK` families (clustered around 3 `c`-vectors).
  - Wave 2 (Pillars 15B/16/18/19B) forbade those 19 families and immediately discovered 22 BRAND-NEW
    `LP_OK` families (including the entire `(6, 8)` continent!).
  - Wave 3 starts from a 100% FRESH GPU Axial Transformer, strictly forbids ALL 41 Wave-1+Wave-2
    `LP_OK` families AND forbids the exact `c`-multisets that already spawned >= 2 `LP_OK` families,
    focusing 100% of compute on the ONLY proven `LP_OK` sweet spot: `11x10` & `12x9` with cores
    `(6, 7)`, `(7, 7)`, `(6, 8)` and `n1 in {3, 4, 5}`, with stronger low-`L` weighting to push
    toward `L_LP < 7.0`!
  - Immediately escalates EVERY newly discovered Wave-3 `LP_OK` grid (`split_slack <= 1e-4`) to
    `1,000,000`-conflict ZERO-CAP `complete_mc49` CaDiCaL!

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
    exact_2d_hall_fail,
    multiset_fam,
    orient_shape,
    parallel_featurize,
)

SHAPES_SWEET = {(11, 10), (12, 9)}
CORES_SWEET = {(6, 7), (7, 7), (6, 8)}


def load_wave12_forbids():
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


def grid_valid_w3(r, c, forbid_fams, forbid_c_ms):
    H, W = len(r), len(c)
    if (H, W) not in SHAPES_SWEET:
        return False
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1:
        return False
    if max(r) * max(c) > 49 or r.count(1) < 1 or c.count(1) < 1:
        return False
    mx = tuple(sorted((max(r), max(c))))
    if mx not in CORES_SWEET:
        return False
    n1 = r.count(1) + c.count(1)
    if n1 < 3 or n1 > 5:
        return False
    if multiset_fam(r, c) in forbid_fams:
        return False
    if tuple(sorted(c)) in forbid_c_ms:
        return False
    return exact_2d_hall_fail(H, W, r, c) is None


def random_w3_seed(rng, forbid_fams, forbid_c_ms):
    for _ in range(40):
        H, W = rng.choices([(11, 10), (12, 9)], weights=[52, 48])[0]
        mx_r, mx_c = rng.choice([(6, 8), (6, 8), (7, 7), (7, 7), (6, 7), (7, 6)])
        if H == 12 and mx_r == 8:
            mx_r, mx_c = 6, 8
        n1_tot = rng.choices([3, 4, 5], weights=[25, 45, 30])[0]
        n1_r = rng.randint(1, min(3, n1_tot - 1))
        n1_c = n1_tot - n1_r
        if n1_c < 1 or n1_c > 3:
            continue

        def bvec(k, mx, n1):
            rem_k = k - n1
            rem_sum = 35 - n1
            if rem_sum < 2 * rem_k + (mx - 2) or rem_sum > mx * rem_k:
                return None
            v = [1] * n1 + [mx] + [2] * (rem_k - 1)
            # If mx == 8, prefer including 7 too (70% prob)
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
            if grid_valid_w3(r, c, forbid_fams, forbid_c_ms):
                return r, c
    return None, None


def mutate_w3(r, c, rng, forbid_fams, forbid_c_ms):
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
    elif op < 0.80:
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < 8:
            arr[i] -= 1; arr[j] += 1
    elif op < 0.92:
        for arr in (r, c):
            i, j = rng.sample(range(len(arr)), 2)
            if rng.random() < 0.55:
                arr[i], arr[j] = arr[j], arr[i]
            elif arr[i] > 1 and arr[j] < 8:
                arr[i] -= 1; arr[j] += 1
    else:
        # Shape hop 11x10 <-> 12x9
        if len(r) == 11:
            ci = [i for i, v in enumerate(r) if v >= 2]
            if ci:
                i = rng.choice(ci); a = rng.randint(1, r[i] - 1)
                r = r[:i] + [a, r[i] - a] + r[i + 1:]
                j = rng.randrange(len(c) - 1)
                c = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
        else:
            cj = [j for j, v in enumerate(c) if v >= 2]
            if cj:
                j = rng.choice(cj); a = rng.randint(1, c[j] - 1)
                c = c[:j] + [a, c[j] - a] + c[j + 2:]
                i = rng.randrange(len(r) - 1)
                r = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
    r, c = orient_shape(r, c)
    return (r, c) if grid_valid_w3(r, c, forbid_fams, forbid_c_ms) else (None, None)


def train_w3(model, evaluated, ex, device, epochs=12, lr=5e-4):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 2222)
    el.sort(key=lambda d: (d["slack"], d["cuts"], d["l_val"]))

    p25 = el[len(el) // 4]["cuts"] if len(el) >= 12 else 24.0
    p05 = min(19.65, el[max(0, len(el) // 20)]["cuts"]) if len(el) >= 20 else 21.0

    oks = [d for d in el if d["status"] == "LP_OK"]
    top = el[:min(len(el), 1000)]
    rest = el[min(len(el), 1000):]
    rng.shuffle(rest); rng.shuffle(infs)
    train_rows = top * 2 + rest[:3500] + infs[:min(len(infs), 2000)]
    if oks:
        train_rows.extend(oks * max(2, min(12, 500 // len(oks))))
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    # Stronger low-L reward!
    y_reg = np.array([
        max(0.0, (32.0 - d["cuts"]) / 14.0 - 0.035 * max(0.0, d["l_val"] - 5.5))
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
    return rho, p25, p05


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
    rng = random.Random(2026121822)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    forbid_fams, forbid_c_ms = load_wave12_forbids()
    ds_path = os.path.join(GOAL_DIR, "pb_k19_p22_wave3_elastic.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p22_wave3.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar22_wave3_summary.json")

    # 100% FRESH GPU Axial Transformer (zero memory of Waves 1 & 2!)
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
                r, c = random_w3_seed(rng, forbid_fams, forbid_c_ms)
                if r is not None:
                    k = canon_key(r, c)
                    if k not in seen:
                        seen.add(k); seeds.append((r, c))
            print(f"=== PILLAR 22: WAVE-3 CLEAN-SLATE ELASTIC `flow_reflex` | forbid={len(forbid_fams)} old fams + {len(forbid_c_ms)} hot c_ms | seeds={len(seeds)} | device={device} ===", flush=True)
            res0 = list(ex.map(_eval_elastic_worker, seeds, chunksize=8))
            with open(ds_path, "a") as f:
                for d in res0:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_fams.add(mf); tot_new_ok += 1
            el0 = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            print(f"  Seed wave done ({time.time()-t0:.1f}s): {len(el0)}/{len(evaluated)} el | LP_OK={len(ok_fams)} | min_cuts={min((d['cuts'] for d in el0), default=99):.4f}", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho, p25, p05 = train_w3(model, evaluated, ex, device, epochs=12, lr=5e-4 if rd <= 8 else 3.5e-4)
            torch.save(model.state_dict(), wt_path)

            el = sorted([d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")], key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            parents = []
            pm = Counter()
            for d in el:
                mf = multiset_fam(d["r"], d["c"])
                if pm[mf] < 5:
                    parents.append((d["r"], d["c"]))
                    pm[mf] += 1
                if len(parents) >= 240:
                    break

            cands = []
            c_seen = set()
            n_mut = int(args.cands_per_round * 0.74)
            tries = 0
            while len(cands) < n_mut and tries < n_mut * 8:
                tries += 1
                pr, pc = rng.choice(parents)
                nr, nc = mutate_w3(pr, pc, rng, forbid_fams, forbid_c_ms)
                if nr is not None:
                    k = canon_key(nr, nc)
                    if k not in seen and k not in c_seen:
                        c_seen.add(k); cands.append((nr, nc))
            tries = 0
            while len(cands) < args.cands_per_round and tries < args.cands_per_round * 6:
                tries += 1
                nr, nc = random_w3_seed(rng, forbid_fams, forbid_c_ms)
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
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (WAVE 3): {x['file']} !!!\n", flush=True)

            all_el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            glob_best = min(all_el, key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            rd_min = rd_el[0]["cuts"] if rd_el else 99.0
            rd_sp = rd_el[0]["slack"] if rd_el else 99.0
            cores_ok = dict(Counter(f"({min(max(d['r']),max(d['c']))},{max(max(d['r']),max(d['c']))})" for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} (p05={p05:.2f}) | "
                f"W3_OK={len(rd_ok):3d} (+{new_fams_rd:2d} -> {len(ok_fams):3d} W3 fams) {cores_ok} | "
                f"rd_min={rd_min:.3f} (sp={rd_sp:.3f}) glob={glob_best['cuts']:.3f} (sp={glob_best['slack']:.3f}, L={glob_best['l_val']:.2f}, {glob_best['H']}x{glob_best['W']}){esc_msg}",
                flush=True,
            )
            if rd_ok:
                b = rd_ok[0]
                print(f"    *** WAVE-3 LP_OK! cuts={b['cuts']:.4f} L={b['l_val']:.2f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["l_val"], d["cuts"]))
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "wave3_ok": len(all_ok),
        "wave3_fams": len(ok_fams),
        "tot_escalated_mc49": tot_esc,
        "min_cuts": all_ok[0]["cuts"] if all_ok else None,
        "min_l_val": all_ok[0]["l_val"] if all_ok else None,
        "top40_ok": all_ok[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 22 (WAVE 3) DONE ({summary['elapsed_s']}s) | eval={len(evaluated)} W3_OK={len(all_ok)} W3_fams={len(ok_fams)} esc={tot_esc} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
