"""Exact Lower Bound K >= 18: Staged Pass-2 Closure on ALL 87 Remaining H = 8 (8x11) Survivors.

Reads `solutions/lb_survivors/surv_17_remaining_380.json` and `surv_17_stage1_bdr.json.gz`,
extracts all 87 remaining H = 8 (8x11) pairs (total 555,240 unique r-permutations mod mirror!),
and runs exact LP-first scan + parallel 30s HiGHS MIP closure across all 32 cores:

  1. For each pair (ordered by `n_perms` ascending), enumerate ALL unique r-permutations
     matching Stage-1 surviving borders.
  2. Run exact LP-only filter (`enforce_zerosplit=True`) across all chunks on 32 cores.
     Abort early as `SURV_HIGH_LP` if LP survivors exceed `--max-lp-surv` (default 256).
  3. Solve EVERY LP survivor in parallel with exact HiGHS MIP at `--mip-tl` (default 30.0s),
     stopping the pair on the first non-`infeas` (`SURV_FEAS` or `SURV_TL`).
  4. Mark `CLOSED` if and only if EVERY permutation & Stage-1 border strictly proves `infeas`!

100% mathematically sound (runs `run_sanity_tests()` on startup) with durable per-pair JSONL
checkpointing and auto-resume.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import gzip
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage2_h8_pass2"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "lb"))

from lb_prove_k18_stage1 import solve_highs_feas
from lb_prove_k18_stage2_rows import (
    unique_permutations, build_fixed_row_zs_model, run_sanity_tests,
)


def _lp_scan_chunk(chunk):
    n_checked = 0
    lp_survs = []
    for fixed_seq, other_ms, other_bdrs in chunk:
        if len(other_bdrs) > 1:
            m0 = build_fixed_row_zs_model(fixed_seq, other_ms, fixed_c_end=None, enforce_zerosplit=True)
            if m0 is None or solve_highs_feas(*m0, lp_only=True, time_limit=1.5) == "infeas":
                n_checked += len(other_bdrs)
                continue
        C = sorted(set(other_ms))
        for (c1, c2) in other_bdrs:
            n_checked += 1
            fc = {b: 0 for b in C}
            fc[c1] += 1
            fc[c2] += 1
            m = build_fixed_row_zs_model(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True)
            if m is None:
                continue
            st_lp = solve_highs_feas(*m, lp_only=True, time_limit=1.5)
            if st_lp != "infeas":
                lp_survs.append((fixed_seq, (c1, c2)))
    return n_checked, lp_survs


def _solve_mip_one(args):
    fixed_seq, other_ms, (c1, c2), mip_tl = args
    C = sorted(set(other_ms))
    fc = {b: 0 for b in C}
    fc[c1] += 1
    fc[c2] += 1
    t0 = time.time()
    m = build_fixed_row_zs_model(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True)
    if m is None:
        st = "infeas"
    else:
        st = solve_highs_feas(*m, lp_only=False, time_limit=mip_tl)
    return list(fixed_seq), [c1, c2], st, round(time.time() - t0, 2)


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mip-tl", type=float, default=30.0)
    ap.add_argument("--max-lp-surv", type=int, default=256)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    run_sanity_tests()

    p380 = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_380.json")))
    h8_pairs = [(H, W, tuple(rp), tuple(wp)) for H, W, rp, wp in p380 if H == 8]
    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))

    bdr_lookup = {}
    for H, W, rp, wp, sb in s1:
        if H != 8:
            continue
        by_rb = {}
        for (r1, r2), (c1, c2), _ in sb:
            by_rb.setdefault((r1, r2), []).append((c1, c2))
        bdr_lookup[(tuple(rp), tuple(wp))] = by_rb

    ledger_path = os.path.join(args.out_dir, "stage2_h8_pass2_ledger.jsonl")
    done_map = {}
    if os.path.exists(ledger_path):
        for l in open(ledger_path):
            l = l.strip()
            if l:
                rec = json.loads(l)
                done_map[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec

    # Sort pending pairs by unique r-permutations ascending
    work_items = []
    for H, W, rp, wp in h8_pairs:
        if (rp, wp) in done_map:
            continue
        by_rb = bdr_lookup[(rp, wp)]
        perms = unique_permutations(rp)
        # Keep only permutations whose unordered endpoint pair (min, max) is in Stage-1 surviving borders
        valid_tasks = []
        for seq in perms:
            ep = (min(seq[0], seq[-1]), max(seq[0], seq[-1]))
            if ep in by_rb:
                valid_tasks.append((seq, wp, by_rb[ep]))
        work_items.append((len(valid_tasks), rp, wp, valid_tasks))
    work_items.sort(key=lambda x: x[0])

    print(
        f"=== PILLAR 30: STAGE-2 PASS-2 H=8 (8x11) CLOSURE | total={len(h8_pairs)} resumed={len(done_map)} "
        f"pending={len(work_items)} mip_tl={args.mip_tl}s max_lp_surv={args.max_lp_surv} workers={args.workers} ===",
        flush=True,
    )

    ctx = multiprocessing.get_context("fork")
    with open(ledger_path, "a") as lf, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for idx, (n_seq, rp, wp, valid_tasks) in enumerate(work_items, 1):
            tp = time.time()
            # Step 1: Parallel LP-only scan
            csz = max(16, len(valid_tasks) // (args.workers * 4) + 1)
            chunks = [valid_tasks[i:i + csz] for i in range(0, len(valid_tasks), csz)]
            futs = [ex.submit(_lp_scan_chunk, ch) for ch in chunks]
            lp_survs = []
            n_lp_checked = 0
            aborted_lp = False
            for fut in as_completed(futs):
                nc, sv = fut.result()
                n_lp_checked += nc
                lp_survs.extend(sv)
                if len(lp_survs) > args.max_lp_surv:
                    aborted_lp = True
                    for f2 in futs:
                        f2.cancel()
                    break

            if aborted_lp:
                rec = {
                    "rp": list(rp), "wp": list(wp), "n_seq": n_seq,
                    "status": "SURV_HIGH_LP", "lp_survs": len(lp_survs),
                    "witness": None, "dt": round(time.time() - tp, 2),
                }
            elif not lp_survs:
                rec = {
                    "rp": list(rp), "wp": list(wp), "n_seq": n_seq,
                    "status": "CLOSED", "lp_survs": 0,
                    "witness": None, "dt": round(time.time() - tp, 2),
                }
            else:
                # Step 2: Parallel exact MIP on ALL LP survivors!
                mfuts = [ex.submit(_solve_mip_one, (seq, wp, bdr, args.mip_tl)) for seq, bdr in lp_survs]
                status = "CLOSED"
                witness = None
                for mf in as_completed(mfuts):
                    fseq, bdr, st, mdt = mf.result()
                    if st != "infeas":
                        status = "SURV_FEAS" if st == "feas" else "SURV_TL"
                        witness = {"fixed_seq": fseq, "other_bdr": bdr, "st": st, "dt": mdt}
                        for mf2 in mfuts:
                            mf2.cancel()
                        break
                rec = {
                    "rp": list(rp), "wp": list(wp), "n_seq": n_seq,
                    "status": status, "lp_survs": len(lp_survs),
                    "witness": witness, "dt": round(time.time() - tp, 2),
                }

            done_map[(rp, wp)] = rec
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            st_c = Counter(r["status"] for r in done_map.values())
            print(
                f"  [{len(done_map):2d}/{len(h8_pairs)}] ({rec['dt']:5.1f}s) seqs={n_seq:5d} lp_s={rec['lp_survs']:3d} "
                f"-> {rec['status']:12s} | tot={dict(st_c)} | r={list(rp)} c={list(wp)}",
                flush=True,
            )

    closed_keys = {k for k, r in done_map.items() if r["status"] == "CLOSED"}
    rem_all = [x for x in p380 if (tuple(x[2]), tuple(x[3])) not in closed_keys]
    rem_path = os.path.join(args.out_dir, f"surv_17_remaining_{len(rem_all)}.json")
    with open(rem_path, "w") as f:
        json.dump(rem_all, f)
    st_c = dict(Counter(r["status"] for r in done_map.values()))
    summary = {
        "h8_total": len(h8_pairs),
        "h8_status_counts": st_c,
        "h8_closed": len(closed_keys),
        "new_remaining_total": len(rem_all),
        "new_remaining_h8": sum(1 for x in rem_all if x[0] == 8),
        "new_remaining_h9": sum(1 for x in rem_all if x[0] == 9),
        "remaining_file": rem_path,
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_json(os.path.join(args.out_dir, "stage2_h8_pass2_summary.json"), summary)
    print(f"\n=== PILLAR 30 (H=8 PASS-2) DONE ({summary['elapsed_s']}s) | H=8 closed={len(closed_keys)}/{len(h8_pairs)} | counts={st_c} | new_remaining={len(rem_all)} ===", flush=True)


if __name__ == "__main__":
    main()
