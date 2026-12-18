"""Pillar 36 (K=19 Goal): Diversity-Capped `min-L_LP` Elastic GPU PatternBoost (Forbidding Pillar 34's
Dominant `c_sorted=(1,1,3,3,3,4,5,7,8)` Basin -> Driving `11x10` & Other `12x9` Families Below `L_LP < 7.0`)!

Why Pillar 36 complements Pillar 34 cleanly:
  - In Pillar 34, the single `12x9 (6,8)` basin `c_sorted=(1,1,3,3,3,4,5,7,8)` dropped to `L_LP = 6.4416`
    so fast that it captured 761 of 1,369 `LP_OK` evaluations and 84/84 `< 7.0` hits.
  - Meanwhile, `11x10` has 110 cells (vs 108 on `12x9`) and has NEVER been directly optimized for `min-L_LP`
    without collapsing into that 12x9 basin (its current best is only `L_LP = 7.5251`, yet it already hit
    14 50k-conflict BUDGETs in Pillar 35!).
  - Pillar 36 forbids `c_sorted == (1,1,3,3,3,4,5,7,8)`, enforces a strict per-family parent cap
    (`max 18 parents per multiset family`) plus a `65%` `11x10` candidate quota, and runs 20 rounds of
    exact-active elastic `min-L_LP` GPU PatternBoost with immediate `1M`-conf `complete_mc49` escalation!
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
from scipy.stats import spearmanr

GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, GOAL_DIR)

from pillar15_fresh_77_and_13x8_elastic_flow import (
    AxialGridValueNet,
    canon_key,
    escalate_exact_cadical_batch,
    exact_2d_hall_fail,
    multiset_fam,
    orient_shape,
    parallel_featurize,
)
from pillar34_elastic_minL_k19 import (
    _eval_elastic_minL_worker,
    grid_valid_p34,
    mutate_grid,
    sanity_check,
    train_surrogate,
)

FORBID_C_MS = {(1, 1, 3, 3, 3, 4, 5, 7, 8)}


def grid_valid_p36(r, c):
    if not grid_valid_p34(r, c):
        return False
    if tuple(sorted(c)) in FORBID_C_MS or tuple(sorted(r)) in FORBID_C_MS:
        return False
    return True


def load_diverse_seeds():
    seeds = []
    seen = set()
    by_fam_cnt = Counter()
    for fn in (
        "pb_k19_p34_elastic_minL.jsonl",
        "pb_k19_flow_reflex_v3.jsonl", "pb_k19_p12_manifold.jsonl", "pb_k19_p14_minL.jsonl",
        "pb_k19_p15_fresh_elastic.jsonl", "pb_k19_p16_68_77_breakthrough.jsonl",
        "pb_k19_p18_68_59_13x8.jsonl", "pb_k19_p19b_13x8_59_11x10_68.jsonl",
        "pb_k19_p22_wave3_elastic.jsonl", "pb_k19_p23_wave3_sharp.jsonl",
        "pb_k19_p25_wave4_lowL.jsonl", "pb_k19_p26_wave4_sharp.jsonl",
        "pb_k19_p28_34frame_elastic.jsonl", "pb_k19_p31_wave5_extk20.jsonl",
    ):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            if d.get("status") != "LP_OK":
                continue
            r, c = orient_shape(d["r"], d["c"])
            if not grid_valid_p36(r, c):
                continue
            fm = multiset_fam(r, c)
            if by_fam_cnt[fm] >= 12:
                continue
            k = canon_key(r, c)
            if k not in seen:
                seen.add(k)
                by_fam_cnt[fm] += 1
                seeds.append((r, c))
    return seeds


def select_diverse_parents(evaluated, max_per_fam=18, total_el=360, total_ok=260):
    el = [d for d in evaluated if d["status"] in ("LP_OK", "LP_ELASTIC")]
    el.sort(key=lambda d: (d["score"], d["l_val"]))
    oks = [d for d in el if d["status"] == "LP_OK"]
    oks.sort(key=lambda d: d["l_val"])
    parents = []
    fc = Counter()
    for d in oks:
        fm = multiset_fam(d["r"], d["c"])
        if fc[fm] < max_per_fam:
            fc[fm] += 1
            parents.append((d["r"], d["c"]))
            if len(parents) >= total_ok:
                break
    fc2 = Counter()
    for d in el:
        fm = multiset_fam(d["r"], d["c"])
        if fc2[fm] < max_per_fam:
            fc2[fm] += 1
            parents.append((d["r"], d["c"]))
            if len(parents) >= total_ok + total_el:
                break
    return parents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--cands-per-round", type=int, default=22000)
    ap.add_argument("--evals-per-round", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sanity_check()

    seeds = load_diverse_seeds()
    rng = random.Random(20261236)
    seen = {canon_key(r, c) for r, c in seeds}
    init_batch = list(seeds)
    while len(init_batch) < 1400:
        br, bc = rng.choice(seeds)
        r, c = mutate_grid(br, bc, rng)
        if grid_valid_p36(r, c):
            k = canon_key(r, c)
            if k not in seen:
                seen.add(k)
                init_batch.append((r, c))

    out_jsonl = os.path.join(GOAL_DIR, "pb_k19_p36_diverse_minL.jsonl")
    sum_path = os.path.join(GOAL_DIR, "pillar36_diverse_minL_summary.json")
    print(f"=== PILLAR 36: DIVERSITY-CAPPED min-L_LP GPU PATTERNBOOST (11x10 + non-c317) | seeds={len(seeds)} init={len(init_batch)} device={device} ===", flush=True)

    model = AxialGridValueNet().to(device)
    ctx = multiprocessing.get_context("fork")
    evaluated = []
    escalated = set()
    found = []
    tot_esc = 0
    ok_fams = set()
    best_L_11x10 = 99.0
    best_L_12x9 = 99.0

    with open(out_jsonl, "w") as jf, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        ts = time.time()
        res0 = list(ex.map(_eval_elastic_minL_worker, init_batch, chunksize=8))
        for d in res0:
            evaluated.append(d)
            jf.write(json.dumps(d) + "\n")
            if d["status"] == "LP_OK":
                ok_fams.add(multiset_fam(d["r"], d["c"]))
                if d["H"] == 11 and d["l_val"] < best_L_11x10:
                    best_L_11x10 = d["l_val"]
                if d["H"] == 12 and d["l_val"] < best_L_12x9:
                    best_L_12x9 = d["l_val"]
        jf.flush()
        n_ok0 = sum(1 for d in res0 if d["status"] == "LP_OK")
        print(f"  Init wave ({time.time()-ts:.1f}s): {len(res0)} evals | LP_OK={n_ok0} ({len(ok_fams)} fams) | minL 11x10={best_L_11x10:.4f} 12x9={best_L_12x9:.4f}", flush=True)

        for rd in range(1, args.rounds + 1):
            t_rd = time.time()
            rho = train_surrogate(model, evaluated, device, ex, rng, epochs=16 if rd == 1 else 10, lr=1.5e-3 if rd <= 3 else 8e-4)
            parents = select_diverse_parents(evaluated, max_per_fam=18)

            cands_11, cands_12 = [], []
            c_seen = set()
            att = 0
            target_11 = int(args.cands_per_round * 0.65)
            target_12 = args.cands_per_round - target_11
            while (len(cands_11) < target_11 or len(cands_12) < target_12) and att < args.cands_per_round * 8:
                att += 1
                pr, pc = rng.choice(parents)
                n_steps = 1 if rng.random() < 0.55 else (2 if rng.random() < 0.85 else 3)
                r, c = pr, pc
                for _ in range(n_steps):
                    r, c = mutate_grid(r, c, rng)
                if not grid_valid_p36(r, c):
                    continue
                if len(r) == 11 and len(cands_11) >= target_11:
                    continue
                if len(r) == 12 and len(cands_12) >= target_12:
                    continue
                k = canon_key(r, c)
                if k in seen or k in c_seen:
                    continue
                c_seen.add(k)
                if len(r) == 11:
                    cands_11.append((r, c))
                else:
                    cands_12.append((r, c))

            cands = cands_11 + cands_12
            picked = []
            if cands:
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
                        sc = out[:, 0] + 0.35 * (1.0 / (1.0 + np.exp(-out[:, 2]))) + 0.85 * (1.0 / (1.0 + np.exp(-out[:, 3])))
                        preds.append(sc)
                p_all = np.concatenate(preds)
                # Pick with per-shape quota (65% 11x10, 35% 12x9) AND per-family cap (max 60/fam per round!)
                order = np.argsort(-p_all)
                n_pick_11 = int(args.evals_per_round * 0.65)
                n_pick_12 = args.evals_per_round - n_pick_11
                got_11 = got_12 = 0
                rd_fc = Counter()
                for idx in order:
                    r, c = cands[idx]
                    fm = multiset_fam(r, c)
                    if rd_fc[fm] >= 60:
                        continue
                    if len(r) == 11 and got_11 < n_pick_11:
                        picked.append((r, c)); got_11 += 1; rd_fc[fm] += 1
                    elif len(r) == 12 and got_12 < n_pick_12:
                        picked.append((r, c)); got_12 += 1; rd_fc[fm] += 1
                    if got_11 >= n_pick_11 and got_12 >= n_pick_12:
                        break
                # Fill any remaining slots with exploration
                if len(picked) < args.evals_per_round:
                    p_set = {canon_key(r, c) for r, c in picked}
                    for idx in order[:len(order) // 3]:
                        r, c = cands[idx]
                        k = canon_key(r, c)
                        if k not in p_set:
                            picked.append((r, c)); p_set.add(k)
                            if len(picked) >= args.evals_per_round:
                                break

            for r, c in picked:
                seen.add(canon_key(r, c))

            rd_res = list(ex.map(_eval_elastic_minL_worker, picked, chunksize=8))
            rd_ok = []
            new_fams_rd = 0
            for d in rd_res:
                evaluated.append(d)
                jf.write(json.dumps(d) + "\n")
                if d["status"] == "LP_OK":
                    rd_ok.append(d)
                    fm = multiset_fam(d["r"], d["c"])
                    if fm not in ok_fams:
                        ok_fams.add(fm)
                        new_fams_rd += 1
                    if d["H"] == 11 and d["l_val"] < best_L_11x10:
                        best_L_11x10 = d["l_val"]
                    if d["H"] == 12 and d["l_val"] < best_L_12x9:
                        best_L_12x9 = d["l_val"]
            jf.flush()

            rd_ok.sort(key=lambda d: d["l_val"])
            to_esc = []
            for d in rd_ok:
                if d["l_val"] < 7.50 or len(to_esc) < 16:
                    k = canon_key(d["r"], d["c"])
                    if k not in escalated and len(to_esc) < 40:
                        to_esc.append((d["r"], d["c"]))
                        escalated.add(k)
            esc_msg = ""
            if to_esc:
                esc_out = escalate_exact_cadical_batch(to_esc, budget=1000000)
                tot_esc += len(esc_out)
                st_c = Counter(x["status"] for x in esc_out)
                mx = max((x.get("conf", 0) for x in esc_out), default=0)
                esc_msg = f" | ESC_mc49({len(esc_out)}): {dict(st_c)} max_conf={mx}"
                for x in esc_out:
                    if x["status"] == "SAT":
                        found.append(x)
                        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (PILLAR 36): {x['file']} !!!\n", flush=True)

            rd_min11 = min((d["l_val"] for d in rd_ok if d["H"] == 11), default=99.0)
            rd_min12 = min((d["l_val"] for d in rd_ok if d["H"] == 12), default=99.0)
            print(
                f"  Rd {rd:2d}/{args.rounds} ({time.time()-t_rd:4.1f}s) rho={rho:.4f} | "
                f"LP_OK={len(rd_ok):4d} (+{new_fams_rd:2d} -> {len(ok_fams):3d} fams) | "
                f"11x10={rd_min11:.4f} (glob {best_L_11x10:.4f}) | 12x9={rd_min12:.4f} (glob {best_L_12x9:.4f}){esc_msg}",
                flush=True,
            )
            for b in rd_ok[:2]:
                if (b["H"] == 11 and b["l_val"] <= best_L_11x10 + 0.05) or (b["H"] == 12 and b["l_val"] <= best_L_12x9 + 0.05):
                    print(
                        f"    * LOW-L ({b['H']}x{b['W']}): L_LP={b['l_val']:.4f} max=({max(b['r'])},{max(b['c'])}) "
                        f"n1={b['r'].count(1)+b['c'].count(1)} r={b['r']} c={b['c']}",
                        flush=True,
                    )
            if found:
                break

    all_ok = sorted([d for d in evaluated if d["status"] == "LP_OK"], key=lambda d: d["l_val"])
    all_11 = [d for d in all_ok if d["H"] == 11]
    all_12 = [d for d in all_ok if d["H"] == 12]
    summary = {
        "found": found,
        "total_evaluated": len(evaluated),
        "total_lp_ok": len(all_ok),
        "total_ok_fams": len(ok_fams),
        "min_L_11x10": all_11[0]["l_val"] if all_11 else None,
        "min_L_12x9": all_12[0]["l_val"] if all_12 else None,
        "tot_escalated_mc49": tot_esc,
        "top25_11x10": all_11[:25],
        "top25_12x9": all_12[:25],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(sum_path, "w"), indent=2)
    print(f"\n=== PILLAR 36 DONE ({summary['elapsed_s']}s) | 11x10_minL={summary['min_L_11x10']} | 12x9_minL={summary['min_L_12x9']} | fams={len(ok_fams)} | esc={tot_esc} | found={len(found)} ===", flush=True)


if __name__ == "__main__":
    main()
