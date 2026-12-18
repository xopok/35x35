"""Pillar 26 (K=19 Goal): Wave-4 Sharpened Low-`L` Elastic `flow_reflex` Breakthrough (`n1 in {4, 5}`, Forbidding ALL 52 Wave-1/2/3 Families + 13 Hot `c`-Multisets)!

Warm-starts directly from Pillar 25's 25,800 Wave-4 low-`L` (`0.35 * L` inside HiGHS) labels
(`1` Wave-4 `LP_OK` beachhead `c=[1,4,5,2,5,6,4,3,4,1]` hitting 102,257 conflicts + `sp = 0.030` elites)
and applies sharpened boundary training (`cuts <= 19.45` / `<= 19.15` / `LP_OK` heavy oversampling)
for 18 rounds, escalating EVERY newly discovered Wave-4 `LP_OK` grid immediately to `1M`-conf
ZERO-CAP `complete_mc49` CaDiCaL!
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
    canon_key,
    escalate_exact_cadical_batch,
    multiset_fam,
    parallel_featurize,
)
from pillar25_wave4_lowL_n1_5_elastic import (
    _eval_lowL_elastic_worker,
    load_wave123_forbids,
    mutate_w4,
    random_w4_seed,
)


def train_w4_sharp(model, evaluated, ex, device, epochs=12, lr=3.5e-4):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    infs = [d for d in evaluated if d["status"] == "LP_INFEAS"]
    rng = random.Random(len(evaluated) + 2626)
    el.sort(key=lambda d: (d["slack"], d["cuts"] + 0.15 * d["l_val"]))

    ok_rows = [d for d in el if d["status"] == "LP_OK"]
    near_rows = [d for d in el if d["status"] == "LP_ELASTIC" and d["cuts"] <= 19.60]
    mid_rows = [d for d in el if d["status"] == "LP_ELASTIC" and 19.60 < d["cuts"] <= 20.60]
    far_rows = [d for d in el if d["status"] == "LP_ELASTIC" and d["cuts"] > 20.60]

    pos_boost = []
    if ok_rows:
        pos_boost.extend(ok_rows * max(2, min(15, 600 // len(ok_rows))))
    if near_rows:
        pos_boost.extend(near_rows[:600] * max(1, min(5, 1800 // len(near_rows))))
    rng.shuffle(mid_rows); rng.shuffle(far_rows); rng.shuffle(infs)
    train_rows = pos_boost + mid_rows[:2400] + far_rows[:2400] + infs[:1500]
    rng.shuffle(train_rows)

    grids = [(d["r"], d["c"]) for d in train_rows]
    cfs, vms, gfs = parallel_featurize(grids, ex)

    y_reg = np.array([
        max(0.0, (26.0 - d["cuts"]) / 8.0 - 0.06 * max(0.0, d["l_val"] - 5.0))
        if d["status"] in ("LP_OK", "LP_ELASTIC") else 0.0
        for d in train_rows
    ], dtype=np.float32)
    y_h1 = np.array([1.0 if (d["status"] in ("LP_OK", "LP_ELASTIC") and d["cuts"] <= 20.20) else 0.0 for d in train_rows], dtype=np.float32)
    y_h2 = np.array([1.0 if (d["status"] in ("LP_OK", "LP_ELASTIC") and d["cuts"] <= 19.50) else 0.0 for d in train_rows], dtype=np.float32)
    y_h3 = np.array([1.0 if (d["status"] == "LP_OK" or (d["status"] == "LP_ELASTIC" and d["cuts"] <= 19.18)) else 0.0 for d in train_rows], dtype=np.float32)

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
                + 1.0 * F.binary_cross_entropy_with_logits(out[:, 1], torch.from_numpy(y_h1[b]).to(device))
                + 1.5 * F.binary_cross_entropy_with_logits(out[:, 2], torch.from_numpy(y_h2[b]).to(device))
                + 2.5 * F.binary_cross_entropy_with_logits(out[:, 3], torch.from_numpy(y_h3[b]).to(device))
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
        sc = out[:, 0] + 0.35 * (1 / (1 + np.exp(-out[:, 2]))) + 0.70 * (1 / (1 + np.exp(-out[:, 3])))
        rho = float(spearmanr(sc, y_reg[val_idx]).statistic)
    return rho, len(ok_rows), len(near_rows)


def score_sharp_gpu(model, cands, ex, device):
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
            sc = out[:, 0] + 0.35 * torch.sigmoid(out[:, 2]) + 0.70 * torch.sigmoid(out[:, 3])
            scores[st:st + bs] = sc.cpu().numpy()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(2026121826)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    forbid_fams, forbid_c_ms = load_wave123_forbids()
    p25_ds = os.path.join(GOAL_DIR, "pb_k19_p25_wave4_lowL.jsonl")
    ds_path = os.path.join(GOAL_DIR, "pb_k19_p26_wave4_sharp.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p26_wave4_sharp.pt")
    p25_wt = os.path.join(GOAL_DIR, "axial_pb_k19_p25_wave4.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar26_wave4_sharp_summary.json")

    model = AxialGridValueNet().to(device)
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))
    elif os.path.exists(p25_wt):
        model.load_state_dict(torch.load(p25_wt, map_location=device, weights_only=True))

    evaluated = []
    seen = set()
    ms_counts = Counter()
    ok_fams = set()
    escalated = set()

    for fp in (p25_ds, ds_path):
        if os.path.exists(fp):
            for l in open(fp):
                d = json.loads(l)
                k = canon_key(d["r"], d["c"])
                if k not in seen:
                    seen.add(k); evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        ok_fams.add(mf); escalated.add(k)

    print(f"=== PILLAR 26: WAVE-4 SHARPENED LOW-L BREAKTHROUGH | init={len(evaluated)} w4_fams={len(ok_fams)} | device={device} ===", flush=True)
    ctx = multiprocessing.get_context("fork")
    found = []
    tot_esc = 0
    tot_new_ok = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho, n_ok_tot, n_near = train_w4_sharp(model, evaluated, ex, device, epochs=12, lr=3.5e-4)
            torch.save(model.state_dict(), wt_path)

            el = sorted([d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")], key=lambda d: (d["slack"], d["cuts"] + 0.15 * d["l_val"]))
            parents = []
            pm = Counter()
            for d in el:
                mf = multiset_fam(d["r"], d["c"])
                cap = 8 if d["status"] == "LP_OK" else 5
                if pm[mf] < cap:
                    parents.append((d["r"], d["c"]))
                    pm[mf] += 1
                if len(parents) >= 180:
                    break

            cands = []
            c_seen = set()
            n_mut = int(args.cands_per_round * 0.78)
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

            scores = score_sharp_gpu(model, cands, ex, device)
            adj = []
            for idx, (r, c) in enumerate(cands):
                mf = multiset_fam(r, c)
                nov = 0.08 / (1.0 + 0.14 * ms_counts[mf])
                adj.append((float(scores[idx]) + nov, idx, mf))
            adj.sort(reverse=True)

            selected = []
            sel_ms = Counter()
            for sc, idx, mf in adj:
                if sel_ms[mf] >= 8:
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
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (WAVE-4 SHARP): {x['file']} !!!\n", flush=True)

            all_el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
            all_ok_now = [d for d in all_el if d["status"] == "LP_OK"]
            glob_best = min(all_el, key=lambda d: (d["slack"], d["cuts"], d["l_val"]))
            min_L_ok = min((d["l_val"] for d in all_ok_now), default=99.0)
            rd_min = rd_el[0]["cuts"] if rd_el else 99.0
            rd_sp = rd_el[0]["slack"] if rd_el else 99.0
            n_le195 = sum(1 for d in rd_el if d["cuts"] <= 19.50)
            cores_ok = dict(Counter(f"({min(max(d['r']),max(d['c']))},{max(max(d['r']),max(d['c']))})" for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} (ok_tot={n_ok_tot}, <=19.6={n_near}) | "
                f"<=19.5:{n_le195:3d} W4_OK={len(rd_ok):3d} (+{new_fams_rd:2d} -> {len(ok_fams):3d} fams, min_L_ok={min_L_ok:.2f}) {cores_ok} | "
                f"rd_min={rd_min:.3f} (sp={rd_sp:.3f}) glob={glob_best['cuts']:.3f} (L={glob_best['l_val']:.2f}, {glob_best['H']}x{glob_best['W']}){esc_msg}",
                flush=True,
            )
            if rd_ok:
                b = rd_ok[0]
                print(f"    *** WAVE-4 LP_OK! cuts={b['cuts']:.4f} L={b['l_val']:.3f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: (d["l_val"], d["cuts"]))
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "new_wave4_ok": tot_new_ok,
        "total_wave4_ok": len(all_ok),
        "wave4_fams": len(ok_fams),
        "tot_escalated_mc49": tot_esc,
        "min_l_ok": all_ok[0]["l_val"] if all_ok else None,
        "min_cuts_ok": min((d["cuts"] for d in all_ok), default=None),
        "top40_ok": all_ok[:40],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 26 (WAVE-4 SHARP) DONE ({summary['elapsed_s']}s) | new_OK={tot_new_ok} tot_OK={len(all_ok)} W4_fams={len(ok_fams)} min_L_ok={summary['min_l_ok']} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
