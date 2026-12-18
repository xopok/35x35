"""Pillar 19B (K=19 Goal): Focused Breakthrough Push on `13x8` (`19.1247`), `11x10 (6, 8)` (`23` BUDGETs!), and `(5, 9)` (`19.6513`)!

Warm-starts directly from Pillar 18's `rho = 0.9482` GPU Axial Transformer (`axial_pb_k19_p18.pt`)
and focuses 100% of compute on the 3 highest-potential unfinished frontiers:
  - `13x8` (`450`/round): sits at `cuts = 19.1247` (`sp = 0.1247`) -> push across `sp = 0.000` (`LP_OK`)!
  - `11x10 (6, 8)` (`450`/round): our single hottest family (`23` `50k`-conf BUDGETs in Pillar 19A!),
    yet only 2 `11x10 (6, 8)` `LP_OK` families exist so far -> expand to 10-20+ new families!
  - `(5, 9)` (`300`/round): dropped from `25+` to `19.6513` in Pillar 18 -> push toward `< 19.000`!

Immediately escalates EVERY newly discovered `LP_OK` grid (`sp <= 1e-4`) to `1,000,000`-conflict
ZERO-CAP `complete_mc49` CaDiCaL, stopping immediately on verified `K <= 19` SAT!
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
import torch

GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, GOAL_DIR)

from pillar18_68_59_13x8_elastic_flow import (
    AxialGridValueNet,
    _eval_elastic_worker,
    canon_key,
    classify_bucket,
    escalate_exact_cadical_batch,
    multiset_fam,
    mutate_p18,
    random_p18_seed,
    score_gpu,
    train_p18,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--cands-per-round", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(20261218192)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = os.path.join(GOAL_DIR, "pb_k19_p19b_13x8_59_11x10_68.jsonl")
    wt_path = os.path.join(GOAL_DIR, "axial_pb_k19_p19b.pt")
    p18_wt = os.path.join(GOAL_DIR, "axial_pb_k19_p18.pt")
    sum_path = os.path.join(GOAL_DIR, "pillar19b_summary.json")

    model = AxialGridValueNet().to(device)
    if os.path.exists(wt_path):
        model.load_state_dict(torch.load(wt_path, map_location=device, weights_only=True))
    elif os.path.exists(p18_wt):
        model.load_state_dict(torch.load(p18_wt, map_location=device, weights_only=True))

    BUCKETS = ["11x10_68", "13x8", "59"]
    QUOTAS = {"11x10_68": 450, "13x8": 450, "59": 300}

    evaluated = []
    seen = set()
    ms_counts = Counter()
    ok_fams_by_b = {bk: set() for bk in BUCKETS}
    escalated = set()

    for fp in (
        os.path.join(GOAL_DIR, "pb_k19_p15_fresh_elastic.jsonl"),
        os.path.join(GOAL_DIR, "pb_k19_p16_68_77_breakthrough.jsonl"),
        os.path.join(GOAL_DIR, "pb_k19_p18_68_59_13x8.jsonl"),
        ds_path,
    ):
        if os.path.exists(fp):
            for l in open(fp):
                d = json.loads(l)
                bk = classify_bucket(d["r"], d["c"])
                if bk is None:
                    continue
                k = canon_key(d["r"], d["c"])
                if k not in seen:
                    seen.add(k); evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    if d["status"] == "LP_OK":
                        escalated.add(k)
                        if bk in ok_fams_by_b:
                            ok_fams_by_b[bk].add(mf)

    bk_c = Counter(classify_bucket(d["r"], d["c"]) for d in evaluated)
    print(f"=== PILLAR 19B: FOCUSED 11x10(6,8) + 13x8 + (5,9) BREAKTHROUGH | init={len(evaluated)} ({dict(bk_c)}) ok_fams={{k:len(v) for k,v in ok_fams_by_b.items()}} | device={device} ===", flush=True)

    ctx = multiprocessing.get_context("fork")
    found = []
    tot_esc = 0
    tot_new_ok = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_p18(model, evaluated, ex, device, epochs=12, lr=3.5e-4)
            torch.save(model.state_dict(), wt_path)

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
                    if len(parents) >= 90:
                        break
                n_want = int(args.cands_per_round * (QUOTAS[bk] / 1200.0))
                n_mut = int(n_want * 0.78) if parents else 0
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
            new_fams_rd = Counter()
            with open(ds_path, "a") as f:
                for d in rd_res:
                    f.write(json.dumps(d) + "\n")
                    evaluated.append(d)
                    mf = multiset_fam(d["r"], d["c"])
                    ms_counts[mf] += 1
                    bk = classify_bucket(d["r"], d["c"])
                    if d["status"] == "LP_OK":
                        if bk in ok_fams_by_b and mf not in ok_fams_by_b[bk]:
                            ok_fams_by_b[bk].add(mf); new_fams_rd[bk] += 1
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
                vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_bucket(d["r"], d["c"]) == bk]
                bk_min[bk] = round(min(vals), 3) if vals else 99.0
            fams_str = {bk: len(ok_fams_by_b[bk]) for bk in BUCKETS}
            ok_bk = dict(Counter(classify_bucket(d["r"], d["c"]) for d in rd_ok))
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"NEW_OK={len(rd_ok):3d} {ok_bk} fams={fams_str} | mins={bk_min}{esc_msg}",
                flush=True,
            )
            for b in rd_ok[:2]:
                print(f"    *** LP_OK [{classify_bucket(b['r'], b['c'])}]! cuts={b['cuts']:.4f} L={b['l_val']:.2f} {b['H']}x{b['W']} max=({max(b['r'])},{max(b['c'])}) n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}", flush=True)
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK" and classify_bucket(d["r"], d["c"]) in BUCKETS], key=lambda d: (d["cuts"], d["l_val"]))
    bk_mins = {}
    for bk in BUCKETS:
        vals = [d["cuts"] for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC") and classify_bucket(d["r"], d["c"]) == bk]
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
    print(f"\n=== PILLAR 19B DONE ({summary['elapsed_s']}s) | new_OK={tot_new_ok} fams={summary['ok_fams_by_bucket']} mins={bk_mins} found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
