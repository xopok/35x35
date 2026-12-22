"""Exact Lower Bound K >= 18 End-to-End Closer: Stage-2 V4/V4++ LP+MIP + Exact C++ CaDiCaL 0H+0V SAT!

For each open (H, W, rp, wp) pair (H+W = 19, K = 17, 0H+0V):
  Phase 1: Fast 4-tier V4 LP scan (Prefilter -> AGG(None) -> AGG(fc) -> V4 -> V4++), 32 cores.
           If 0 LP survivors -> CLOSED (V4_LP).
  Phase 2: Full V4 + V4++ MIP on ALL LP survivors (NO early abort!), 32 cores.
           If 0 MIP survivors -> CLOSED (V4_MIP).
  Phase 3: Exact C++ OpenMP CaDiCaL (`src/prove_0h0v_cseq_sat --batch 32`) exhaustively proves
           EVERY remaining (fixed_seq, other_ms, c1, c2) MIP survivor UNSAT over 100% of all
           permutations of `other_ms` with endpoints {c1, c2}, using the 100%-complete
           `max_cells=49, max_reflex=99, zs_only=1` 0H+0V shape pool (verifying trunc==0).
           If all tasks return UNSAT -> CLOSED (V4_MIP+CADICAL_SAT).

Durably checkpoints every single pair to a JSONL ledger and supports resuming + skipping already-closed pairs.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import gzip
import json
import math
import multiprocessing
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage2_v4_sat_closer"
SAT_BIN = os.path.join(REPO, "src", "prove_0h0v_cseq_sat")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "lb"))

from lb_prove_k18_stage2_rows import unique_permutations
from lb_prove_k18_stage2_v4_tight import (
    run_v4_soundness_suite, _lp_scan_chunk_v4, _solve_mip_cascade_v4
)


def _n_perms_raw(s):
    v = math.factorial(len(s))
    for cnt in Counter(s).values():
        v //= math.factorial(cnt)
    return v


def _n_inner_perms(other_ms, c1, c2):
    cnt = Counter(other_ms)
    cnt[c1] -= 1
    cnt[c2] -= 1
    if any(v < 0 for v in cnt.values()):
        return 0
    v = math.factorial(len(other_ms) - 2)
    for k in cnt.values():
        v //= math.factorial(k)
    if c1 == c2:
        v //= 2
    return v


def run_cpp_sat_batch(mip_survs, other_ms, threads=32):
    """Run exact C++ OpenMP CaDiCaL prover on all (fixed_seq, (c1, c2)) MIP survivors."""
    lines = []
    oms_csv = ",".join(map(str, other_ms))
    for fseq, (c1, c2) in mip_survs:
        r_csv = ",".join(map(str, fseq))
        lines.append(f"{r_csv} {oms_csv} {c1} {c2}\n")
    inp = "".join(lines)
    t0 = time.time()
    proc = subprocess.run(
        [SAT_BIN, "--batch", str(threads)],
        input=inp, text=True, capture_output=True, check=True,
    )
    dt = time.time() - t0
    out_lines = [l.strip() for l in proc.stdout.splitlines() if l.strip().startswith("TASK ")]
    if len(out_lines) != len(mip_survs):
        return "ERROR", 0, dt, proc.stdout[-400:]
    tot_n = 0
    for l in out_lines:
        parts = l.split()
        st = parts[2]
        if st == "SAT":
            return "SAT_FOUND", tot_n, dt, l
        if st != "UNSAT":
            return f"NON_UNSAT({st})", tot_n, dt, l
        for p in parts:
            if p.startswith("n_cseq="):
                tot_n += int(p.split("=")[1])
    return "ALL_UNSAT", tot_n, dt, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, required=True, choices=[8, 9])
    ap.add_argument("--in-json", type=str, required=True)
    ap.add_argument("--skip-closed-ledgers", type=str, default="")
    ap.add_argument("--only-pairs-from-ledger", type=str, default="",
                    help="Optional jsonl/jsonl.gz: only process pairs whose status is in --only-statuses")
    ap.add_argument("--only-statuses", type=str, default="SURV_TL,SKIPPED_OVER_LP_CAP,SURV_FEAS")
    ap.add_argument("--axis", type=str, default="auto", choices=["auto", "r", "c", "dual"])
    ap.add_argument("--mip-tl", type=float, default=15.0)
    ap.add_argument("--v4pp-tl", type=float, default=25.0)
    ap.add_argument("--max-lp-surv", type=int, default=1536)
    ap.add_argument("--max-sat-grids", type=int, default=2500000)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT)
    ap.add_argument("--ledger-name", type=str, default="")
    args = ap.parse_args()

    assert os.path.exists(SAT_BIN), f"Missing compiled C++ SAT binary: {SAT_BIN}"
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    run_v4_soundness_suite()

    skip_closed = set()
    if args.skip_closed_ledgers:
        for lp_path in args.skip_closed_ledgers.split(","):
            lp_path = lp_path.strip()
            if not lp_path or not os.path.exists(lp_path):
                continue
            op = gzip.open(lp_path, "rt") if lp_path.endswith(".gz") else open(lp_path)
            for l in op:
                if l.strip():
                    r = json.loads(l)
                    if r.get("status") == "CLOSED":
                        skip_closed.add((tuple(r["rp"]), tuple(r["wp"])))

    only_filter = None
    if args.only_pairs_from_ledger:
        want_st = set(s.strip() for s in args.only_statuses.split(",") if s.strip())
        only_filter = set()
        lp_path = args.only_pairs_from_ledger
        op = gzip.open(lp_path, "rt") if lp_path.endswith(".gz") else open(lp_path)
        for l in op:
            if l.strip():
                r = json.loads(l)
                if r.get("status") in want_st:
                    only_filter.add((tuple(r["rp"]), tuple(r["wp"])))

    p_in = json.load(open(os.path.join(REPO, args.in_json) if not os.path.isabs(args.in_json) else args.in_json))
    target_pairs = []
    for H, W, rp, wp in p_in:
        if H != args.H:
            continue
        key = (tuple(rp), tuple(wp))
        if key in skip_closed:
            continue
        if only_filter is not None and key not in only_filter:
            continue
        target_pairs.append((H, W, tuple(rp), tuple(wp)))

    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))
    bdr_lookup_r, bdr_lookup_c = {}, {}
    for H, W, rp, wp, sb in s1:
        if H != args.H:
            continue
        by_rb, by_cb = {}, {}
        for (r1, r2), (c1, c2), _ in sb:
            by_rb.setdefault((r1, r2), []).append((c1, c2))
            by_cb.setdefault((c1, c2), []).append((r1, r2))
        bdr_lookup_r[(tuple(rp), tuple(wp))] = by_rb
        bdr_lookup_c[(tuple(rp), tuple(wp))] = by_cb

    lname = args.ledger_name or f"v4_sat_h{args.H}_{args.axis}_ledger.jsonl"
    ledger_path = os.path.join(args.out_dir, lname)
    done_map = {}
    if os.path.exists(ledger_path):
        for l in open(ledger_path):
            if l.strip():
                rec = json.loads(l)
                done_map[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec

    work_items = []
    for H, W, rp, wp in target_pairs:
        if (rp, wp) in done_map:
            continue
        if args.axis == "r":
            use_c = False
        elif args.axis == "c":
            use_c = True
        elif args.axis == "dual":
            use_c = (_n_perms_raw(wp) >= _n_perms_raw(rp))
        else:
            use_c = (_n_perms_raw(wp) < _n_perms_raw(rp))
        if use_c:
            by_b = bdr_lookup_c[(rp, wp)]
            fix_ms, oth_ms, ax = wp, rp, "c"
        else:
            by_b = bdr_lookup_r[(rp, wp)]
            fix_ms, oth_ms, ax = rp, wp, "r"
        valid_tasks = []
        for seq in unique_permutations(fix_ms):
            if seq > seq[::-1]:
                continue
            ep = (min(seq[0], seq[-1]), max(seq[0], seq[-1]))
            if ep in by_b:
                valid_tasks.append((seq, oth_ms, by_b[ep]))
        work_items.append((len(valid_tasks), rp, wp, oth_ms, ax, valid_tasks))
    work_items.sort(key=lambda x: x[0])
    if args.max_pairs > 0:
        work_items = work_items[:args.max_pairs]

    n_c_ax = sum(1 for x in work_items if x[4] == "c")
    print(
        f"=== V4+CADICAL-SAT CLOSER H={args.H} axis={args.axis} [{n_c_ax} on c] | "
        f"target={len(target_pairs)} resumed={len(done_map)} pending={len(work_items)} "
        f"mip_tl={args.mip_tl}s v4pp_tl={args.v4pp_tl}s max_lp={args.max_lp_surv} max_sat_grids={args.max_sat_grids:,} ===",
        flush=True,
    )

    ctx = multiprocessing.get_context("fork")
    with open(ledger_path, "a") as lf:
        for idx, (n_seq, rp, wp, oth_ms, ax, valid_tasks) in enumerate(work_items, 1):
            tp = time.time()
            # Phase 1 + Phase 2 in a per-pair pool so Phase 3 (OpenMP C++ SAT) has 100% of all 32 cores cleanly!
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                csz = max(16, len(valid_tasks) // (args.workers * 4) + 1)
                chunks = [valid_tasks[i:i + csz] for i in range(0, len(valid_tasks), csz)]
                futs = [ex.submit(_lp_scan_chunk_v4, ch) for ch in chunks]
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
                t_lp = time.time() - tp

                mip_survs = []
                t_mip = 0.0
                if not aborted_lp and lp_survs:
                    tm0 = time.time()
                    mip_futs = [
                        ex.submit(_solve_mip_cascade_v4, (seq, oth_ms, cb, args.mip_tl, args.v4pp_tl, 0.0))
                        for seq, cb in lp_survs
                    ]
                    for mf in as_completed(mip_futs):
                        fseq, cb, st, dt_m = mf.result()
                        if st != "infeas":
                            mip_survs.append((fseq, tuple(cb)))
                    t_mip = time.time() - tm0

            # Phase 3: Exact C++ CaDiCaL SAT on ALL mip_survs (32 OpenMP threads!)
            closed_by = None
            sat_grids = 0
            t_sat = 0.0
            detail = ""
            saved_mip_survs = None

            if aborted_lp:
                status = "SKIPPED_OVER_LP_CAP"
            elif not lp_survs:
                status = "CLOSED"
                closed_by = "V4_LP"
            elif not mip_survs:
                status = "CLOSED"
                closed_by = "V4_MIP"
            else:
                est_grids = sum(_n_inner_perms(oth_ms, cb[0], cb[1]) for _, cb in mip_survs)
                if est_grids > args.max_sat_grids:
                    status = "SURV_OVER_SAT_CAP"
                    sat_grids = est_grids
                    saved_mip_survs = [(fseq, list(cb)) for fseq, cb in mip_survs]
                else:
                    sat_st, sat_grids, t_sat, detail = run_cpp_sat_batch(mip_survs, oth_ms, threads=args.workers)
                    if sat_st == "ALL_UNSAT":
                        status = "CLOSED"
                        closed_by = "V4_MIP+CADICAL_SAT"
                    elif sat_st == "SAT_FOUND":
                        status = "SAT_WITNESS_FOUND"
                        print(f"!!! CRITICAL: K=17 SAT WITNESS FOUND: {rp} {wp} {detail}", flush=True)
                    else:
                        status = "SURV_SAT_TRUNC"
                        saved_mip_survs = [(fseq, list(cb)) for fseq, cb in mip_survs]

            rec = {
                "H": args.H, "W": 19 - args.H,
                "rp": list(rp), "wp": list(wp), "fixed_axis": ax,
                "n_seq_mirrorfree": n_seq, "n_lp_checked": n_lp_checked,
                "lp_survs": len(lp_survs), "mip_survs": len(mip_survs),
                "sat_grids": sat_grids, "status": status, "closed_by": closed_by,
                "t_lp": round(t_lp, 1), "t_mip": round(t_mip, 1), "t_sat": round(t_sat, 1),
                "dt": round(time.time() - tp, 1),
            }
            if saved_mip_survs is not None:
                rec["open_mip_survs"] = saved_mip_survs
            if detail:
                rec["detail"] = detail

            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            done_map[(rp, wp)] = rec

            st_c = Counter(x["status"] for x in done_map.values())
            print(
                f"  [{idx:3d}/{len(work_items)}] {status:19s} ({ax}) n_seq={n_seq:5d} "
                f"lp={len(lp_survs):4d} mip={len(mip_survs):3d} grids={sat_grids:7d} "
                f"({t_lp:4.1f}+{t_mip:4.1f}+{t_sat:4.1f}={rec['dt']:5.1f}s) | tot={dict(st_c)} | rp={list(rp)} wp={list(wp)}",
                flush=True,
            )
            if status == "SAT_WITNESS_FOUND":
                sys.exit(2)

    st_final = Counter(x["status"] for x in done_map.values())
    print(f"\n=== V4+CADICAL-SAT CLOSER H={args.H} DONE ({time.time()-t0:.1f}s) | {dict(st_final)} ===", flush=True)


if __name__ == "__main__":
    main()
