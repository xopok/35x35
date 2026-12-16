"""Exact Lower Bound K >= 18: Resumable Stage-2 Fixed-Side Zero-Split Closure on H = 9 (463 pairs).

Uses the 100%-sound `build_fixed_row_zs_model` (verified on startup by `run_sanity_tests()` on
synthetic 4x4 zero-split and real 23-cut 13x10 solutions) across all 463 H = 9 pairs in
`solutions/lb_survivors/surv_17_stage1_bdr.json.gz`, with:
  1. Transpose min-permutation symmetry: fixes whichever axis (rows H=9 or cols W=10) has fewer
     unique permutations given the Stage-1 surviving border pairs (100% lossless).
  2. Pair-level early exit: cancels remaining chunks of a pair on the first Stage-2 survivor.
  3. Per-pair durable JSONL checkpointing (`stage2_h9_ledger.jsonl`) and automatic resume:
     re-running the same command skips already-recorded pairs and periodically refreshes
     `surv_17_remaining_latest.json` and `stage2_h9_summary.json` atomically.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage2_h9_overnight"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "lb"))

from lb_prove_k18_stage1 import solve_highs_feas
from lb_prove_k18_stage2_rows import (
    unique_permutations, build_fixed_row_zs_model, run_sanity_tests,
)


def fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def _check_chunk_early(args):
    """Check a small chunk of (fixed_seq, other_ms, other_bdrs); stop immediately on first survivor."""
    chunk, mip_tl = args
    n_checked, n_lp_ok = 0, 0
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
            if st_lp == "infeas":
                continue
            n_lp_ok += 1
            st_mip = solve_highs_feas(*m, lp_only=False, time_limit=mip_tl)
            if st_mip != "infeas":
                return n_checked, n_lp_ok, (list(fixed_seq), [c1, c2], st_mip)
    return n_checked, n_lp_ok, None


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def write_snapshots(out_dir, p550, ledger_map, tot_checks, tot_lp_ok, t0, h9_total):
    closed_keys = {k for k, rec in ledger_map.items() if rec["status"] == "CLOSED"}
    surv_keys = {k for k, rec in ledger_map.items() if rec["status"] != "CLOSED"}
    remaining_all = [x for x in p550 if (tuple(x[2]), tuple(x[3])) not in closed_keys]
    rem_path = os.path.join(out_dir, "surv_17_remaining_latest.json")
    tmp = rem_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(remaining_all, f)
    os.replace(tmp, rem_path)

    summary = {
        "initial_total_pairs": len(p550),
        "initial_h8": sum(1 for x in p550 if x[0] == 8),
        "initial_h9": sum(1 for x in p550 if x[0] == 9),
        "h9_total": h9_total,
        "h9_completed": len(ledger_map),
        "h9_proven_closed": len(closed_keys),
        "h9_survived_stage2": len(surv_keys),
        "h9_unchecked": h9_total - len(ledger_map),
        "new_remaining_total": len(remaining_all),
        "new_remaining_h8": sum(1 for x in remaining_all if x[0] == 8),
        "new_remaining_h9": sum(1 for x in remaining_all if x[0] == 9),
        "tot_checks_this_run": tot_checks,
        "tot_lp_ok_this_run": tot_lp_ok,
        "remaining_file": rem_path,
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_json(os.path.join(out_dir, "stage2_h9_summary.json"), summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-budget", type=float, default=36000.0, help="Max wall seconds (0 = unlimited)")
    ap.add_argument("--mip-tl", type=float, default=3.0, help="HiGHS MIP time limit per LP-surviving ordering")
    ap.add_argument("--workers", type=int, default=32, help="Number of parallel CPU workers")
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT, help="Checkpoint and snapshot directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    run_sanity_tests()

    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))
    p550 = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_550.json")))

    h9_pairs = []
    for H, W, rp, wp, sb in s1:
        if H != 9:
            continue
        by_rb, by_cb = {}, {}
        for (r1, r2), (c1, c2), _ in sb:
            by_rb.setdefault((r1, r2), []).append((c1, c2))
            by_cb.setdefault((c1, c2), []).append((r1, r2))

        def cnt_side(seq, by_b):
            tot = 0
            for (a, b) in by_b:
                rem = list(seq)
                rem.remove(a)
                rem.remove(b)
                c = Counter(rem)
                d = 1
                for v in c.values():
                    d *= fact(v)
                p = fact(len(rem)) // d
                if a == b:
                    p = (p + 1) // 2
                tot += p
            return tot

        cr = cnt_side(rp, by_rb)
        cc = cnt_side(wp, by_cb)
        if cr <= cc:
            h9_pairs.append((cr, "R", rp, wp, by_rb))
        else:
            h9_pairs.append((cc, "C", wp, rp, by_cb))

    h9_pairs.sort(key=lambda x: x[0])

    # Load existing durable JSONL ledger for seamless auto-resume
    ledger_path = os.path.join(args.out_dir, "stage2_h9_ledger.jsonl")
    ledger_map = {}
    if os.path.exists(ledger_path):
        with open(ledger_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ledger_map[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec

    n_prev_closed = sum(1 for rec in ledger_map.values() if rec["status"] == "CLOSED")
    budget_lbl = f"{args.time_budget/3600:.1f}h" if args.time_budget > 0 else "unlimited"
    print(
        f"=== RESUMABLE STAGE-2 K >= 18 CLOSURE ON H = 9 ({len(h9_pairs)} pairs, budget={budget_lbl}, "
        f"mip_tl={args.mip_tl}s, workers={args.workers}) ===",
        flush=True,
    )
    print(f"Resumed ledger: {len(ledger_map)}/{len(h9_pairs)} already completed ({n_prev_closed} CLOSED).", flush=True)

    tot_checks = 0
    tot_lp_ok = 0
    newly_done = 0

    with open(ledger_path, "a") as lf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        for pi, (n_perms, side, fix_ms, oth_ms, by_bdr) in enumerate(h9_pairs):
            orig_rp, orig_wp = (fix_ms, oth_ms) if side == "R" else (oth_ms, fix_ms)
            pkey = (tuple(orig_rp), tuple(orig_wp))
            if pkey in ledger_map:
                continue
            if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
                print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
                break

            pt0 = time.time()
            items = []
            oth_t = tuple(oth_ms)
            for (a, b), obdrs in by_bdr.items():
                rem = list(fix_ms)
                rem.remove(a)
                rem.remove(b)
                for mid in unique_permutations(rem):
                    if a == b and mid > mid[::-1]:
                        continue
                    items.append(((a,) + mid + (b,), oth_t, obdrs))

            csz = max(8, min(48, len(items) // (args.workers * 2) + 1))
            chunks = [(items[i:i + csz], args.mip_tl) for i in range(0, len(items), csz)]
            futs = [ex.submit(_check_chunk_early, ch) for ch in chunks]
            surv_witness = None
            p_chk, p_lp = 0, 0
            for fut in as_completed(futs):
                nc, nlp, wit = fut.result()
                p_chk += nc
                p_lp += nlp
                if wit is not None and surv_witness is None:
                    surv_witness = wit
                    for f in futs:
                        f.cancel()
                    break

            tot_checks += p_chk
            tot_lp_ok += p_lp
            newly_done += 1
            rec = {
                "pair_idx": pi,
                "rp": orig_rp,
                "wp": orig_wp,
                "side": side,
                "n_perms": n_perms,
                "checked": p_chk,
                "lp_ok": p_lp,
                "status": "CLOSED" if surv_witness is None else "SURV",
                "witness_status": None if surv_witness is None else surv_witness[2],
                "witness": None if surv_witness is None else {
                    "fixed_seq": surv_witness[0],
                    "other_bdr": surv_witness[1],
                    "status": surv_witness[2],
                },
                "dt": round(time.time() - pt0, 2),
                "ts": round(time.time(), 1),
            }
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            ledger_map[pkey] = rec

            n_closed = sum(1 for r in ledger_map.values() if r["status"] == "CLOSED")
            n_surv = len(ledger_map) - n_closed
            status_s = "CLOSED_100%_EXACT!" if surv_witness is None else f"SURV({surv_witness[2]})"
            print(
                f"  [{len(ledger_map):3d}/{len(h9_pairs)} {time.time()-t0:7.1f}s | {rec['dt']:5.1f}s] "
                f"pi={pi:3d} perms={n_perms:5d} side={side} chk={p_chk:6d} lp_ok={p_lp:3d} -> {status_s:24s} | "
                f"CLOSED={n_closed} SURV={n_surv} REM_TOT={550 - n_closed}",
                flush=True,
            )
            if newly_done % 10 == 0:
                write_snapshots(args.out_dir, p550, ledger_map, tot_checks, tot_lp_ok, t0, len(h9_pairs))

    summary = write_snapshots(args.out_dir, p550, ledger_map, tot_checks, tot_lp_ok, t0, len(h9_pairs))
    print("\n=== RESUMABLE STAGE-2 H=9 K >= 18 RUN COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
