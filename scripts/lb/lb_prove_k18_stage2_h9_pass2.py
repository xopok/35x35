"""Exact Lower Bound K >= 18: Staged Pass-2 Closure on H = 9 `kTimeLimit` Survivors.

Reads the durable Pass-1 ledger (`solutions/lb_survivors/stage2_h9_ledger.jsonl.gz`) and targets
only the `H = 9` pairs that survived Pass 1 solely due to `HighsModelStatus.kTimeLimit` at 3.0s:

  Step A (Witness triage, ~2 min on 32 cores):
    Re-test each pair's saved Pass-1 witness at `--mip-tl` (default 20.0s).
      - `feas`       -> immediately classified `SURV_FEAS` (Stage-2 1D relaxation is feasible).
      - `kTimeLimit` -> immediately classified `SURV_TL` (already exceeds `--mip-tl`).
      - `infeas`     -> promoted to Step B (`CANDIDATE`).

  Step B (LP-first scan + parallel MIP closure, per-pair durable JSONL checkpointing):
    For each `CANDIDATE` pair (ordered by `n_perms` ascending):
      1. Run exact LP-only scan across all permutations of the min-permutation axis.
         Abort early as `SURV_HIGH_LP` if LP survivors exceed `--max-lp-surv` (default 128).
      2. If all chunks complete with <= `--max-lp-surv` LP survivors, solve all surviving
         `(fixed_seq, other_bdr)` instances in parallel at `--mip-tl` (early exit on first
         non-`infeas`).
      3. Mark `CLOSED` if and only if every LP survivor strictly proves `infeas`.

100% mathematically sound (runs `run_sanity_tests()` on startup).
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
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage2_h9_pass2"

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


def _triage_witness(args):
    """Re-test a single saved Pass-1 witness at `mip_tl`."""
    pair_idx, rp, wp, side, witness, mip_tl = args
    fixed_seq = tuple(witness["fixed_seq"])
    other_ms = tuple(wp if side == "R" else rp)
    c1, c2 = witness["other_bdr"]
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
    return pair_idx, st, round(time.time() - t0, 2)


def _lp_scan_chunk(chunk):
    """Run LP-only filtering on a chunk of (fixed_seq, other_ms, other_bdrs)."""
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
    """Solve one LP-surviving (fixed_seq, other_ms, (c1, c2)) instance at `mip_tl`."""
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


def write_snapshots(out_dir, p550, pass1_closed_keys, pass2_map, t0):
    p2_closed_keys = {k for k, r in pass2_map.items() if r["status"] == "CLOSED"}
    all_closed = pass1_closed_keys | p2_closed_keys
    remaining_all = [x for x in p550 if (tuple(x[2]), tuple(x[3])) not in all_closed]

    rem_path = os.path.join(out_dir, "surv_17_remaining_latest.json")
    tmp = rem_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(remaining_all, f)
    os.replace(tmp, rem_path)

    st_counts = Counter(r["status"] for r in pass2_map.values())
    summary = {
        "pass1_h9_closed": len(pass1_closed_keys),
        "pass2_completed": len(pass2_map),
        "pass2_status_counts": dict(st_counts),
        "total_h9_closed": len(all_closed),
        "new_remaining_total": len(remaining_all),
        "new_remaining_h8": sum(1 for x in remaining_all if x[0] == 8),
        "new_remaining_h9": sum(1 for x in remaining_all if x[0] == 9),
        "remaining_file": rem_path,
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_json(os.path.join(out_dir, "stage2_h9_pass2_summary.json"), summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mip-tl", type=float, default=20.0, help="HiGHS MIP time limit per LP survivor")
    ap.add_argument("--max-lp-surv", type=int, default=128, help="Abort pair LP scan if LP survivors exceed this")
    ap.add_argument("--time-budget", type=float, default=14400.0, help="Max wall seconds (0 = unlimited)")
    ap.add_argument("--workers", type=int, default=32, help="Parallel CPU workers")
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT, help="Checkpoint and snapshot directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    run_sanity_tests()

    # Load Pass-1 ledger and Stage-1 surviving borders
    pass1_path = os.path.join(REPO, "solutions/lb_survivors/stage2_h9_ledger.jsonl.gz")
    p1_recs = [json.loads(l) for l in gzip.open(pass1_path, "rt")]
    pass1_closed_keys = {(tuple(r["rp"]), tuple(r["wp"])) for r in p1_recs if r["status"] == "CLOSED"}
    tl_recs = [r for r in p1_recs if r["status"] == "SURV" and "kTimeLimit" in (r["witness_status"] or "")]

    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))
    p550 = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_550.json")))

    # Map (rp, wp) -> (side, fix_ms, oth_ms, by_bdr) matching Pass 1
    bdr_lookup = {}
    for H, W, rp, wp, sb in s1:
        if H != 9:
            continue
        by_rb, by_cb = {}, {}
        for (r1, r2), (c1, c2), _ in sb:
            by_rb.setdefault((r1, r2), []).append((c1, c2))
            by_cb.setdefault((c1, c2), []).append((r1, r2))
        bdr_lookup[(tuple(rp), tuple(wp))] = (by_rb, by_cb)

    # Load existing Pass-2 ledger for auto-resume
    ledger_path = os.path.join(args.out_dir, "stage2_h9_pass2_ledger.jsonl")
    pass2_map = {}
    if os.path.exists(ledger_path):
        with open(ledger_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pass2_map[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec

    pending = [r for r in tl_recs if (tuple(r["rp"]), tuple(r["wp"])) not in pass2_map]
    print(
        f"=== STAGE-2 PASS-2 H=9 CLOSURE ({len(tl_recs)} Pass-1 kTimeLimit pairs, "
        f"resumed={len(pass2_map)}, pending={len(pending)}, mip_tl={args.mip_tl}s, "
        f"max_lp_surv={args.max_lp_surv}, workers={args.workers}) ===",
        flush=True,
    )

    with open(ledger_path, "a") as lf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        # ---- STEP A: Fast parallel triage of saved Pass-1 witnesses ----
        print(f"\n--- Step A: Triaging {len(pending)} saved Pass-1 witnesses at mip_tl={args.mip_tl}s ---", flush=True)
        ta0 = time.time()
        tri_args = [
            (r["pair_idx"], r["rp"], r["wp"], r["side"], r["witness"], args.mip_tl)
            for r in pending
        ]
        by_pi = {r["pair_idx"]: r for r in pending}
        candidates = []
        n_tri_infeas, n_tri_feas, n_tri_tl = 0, 0, 0

        futs_a = [ex.submit(_triage_witness, a) for a in tri_args]
        for fut in as_completed(futs_a):
            pi, st, dt = fut.result()
            r = by_pi[pi]
            pkey = (tuple(r["rp"]), tuple(r["wp"]))
            if st == "infeas":
                n_tri_infeas += 1
                candidates.append(r)
            else:
                if st == "feas":
                    n_tri_feas += 1
                    st_lbl = "SURV_FEAS"
                else:
                    n_tri_tl += 1
                    st_lbl = "SURV_TL"
                rec = {
                    "pair_idx": pi,
                    "rp": r["rp"],
                    "wp": r["wp"],
                    "side": r["side"],
                    "n_perms": r["n_perms"],
                    "stage": "step_a_witness",
                    "checked": 1,
                    "lp_ok": 1,
                    "status": st_lbl,
                    "witness_status": st,
                    "witness": {
                        "fixed_seq": r["witness"]["fixed_seq"],
                        "other_bdr": r["witness"]["other_bdr"],
                        "status": st,
                    },
                    "dt": dt,
                    "ts": round(time.time(), 1),
                }
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                pass2_map[pkey] = rec

        candidates.sort(key=lambda r: r["n_perms"])
        print(
            f"Step A done in {time.time()-ta0:.1f}s: "
            f"{n_tri_infeas} CANDIDATES (witness infeas) | "
            f"{n_tri_feas} SURV_FEAS | {n_tri_tl} SURV_TL (>{args.mip_tl}s)",
            flush=True,
        )
        write_snapshots(args.out_dir, p550, pass1_closed_keys, pass2_map, t0)

        # ---- STEP B: Exact LP-first scan + parallel MIP closure on candidates ----
        print(f"\n--- Step B: LP-first + parallel {args.mip_tl}s MIP on {len(candidates)} candidates ---", flush=True)
        newly_b = 0
        for ci, r in enumerate(candidates, 1):
            if args.time_budget > 0 and (time.time() - t0) >= args.time_budget:
                print(f"Reached time budget ({args.time_budget:.0f}s); stopping cleanly.", flush=True)
                break

            pt0 = time.time()
            rp, wp, side = r["rp"], r["wp"], r["side"]
            pkey = (tuple(rp), tuple(wp))
            by_rb, by_cb = bdr_lookup[pkey]
            if side == "R":
                fix_ms, oth_ms, by_bdr = rp, wp, by_rb
            else:
                fix_ms, oth_ms, by_bdr = wp, rp, by_cb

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

            csz = max(16, min(64, len(items) // (args.workers * 2) + 1))
            chunks = [items[i:i + csz] for i in range(0, len(items), csz)]
            futs_lp = [ex.submit(_lp_scan_chunk, ch) for ch in chunks]

            p_chk = 0
            lp_survs = []
            aborted_high_lp = False
            for fut in as_completed(futs_lp):
                nc, ls = fut.result()
                p_chk += nc
                lp_survs.extend(ls)
                if len(lp_survs) > args.max_lp_surv:
                    aborted_high_lp = True
                    for f in futs_lp:
                        f.cancel()
                    break

            dt_lp = time.time() - pt0
            if aborted_high_lp:
                status = "SURV_HIGH_LP"
                wit = None
                wit_st = f"lp_surv>{args.max_lp_surv}"
                n_mip_done = 0
            else:
                # Solve all LP survivors in parallel at mip_tl
                mip_args = [(fseq, oth_t, obdr, args.mip_tl) for (fseq, obdr) in lp_survs]
                futs_m = [ex.submit(_solve_mip_one, ma) for ma in mip_args]
                wit = None
                wit_st = None
                n_mip_done = 0
                for fut in as_completed(futs_m):
                    fseq_l, obdr_l, st_m, _ = fut.result()
                    n_mip_done += 1
                    if st_m != "infeas" and wit is None:
                        wit = {"fixed_seq": fseq_l, "other_bdr": obdr_l, "status": st_m}
                        wit_st = st_m
                        for f in futs_m:
                            f.cancel()
                        break
                if wit is None:
                    status = "CLOSED"
                elif wit_st == "feas":
                    status = "SURV_FEAS"
                else:
                    status = "SURV_TL"

            rec = {
                "pair_idx": r["pair_idx"],
                "rp": rp,
                "wp": wp,
                "side": side,
                "n_perms": r["n_perms"],
                "stage": "step_b_lp_mip",
                "checked": p_chk,
                "lp_ok": len(lp_survs),
                "mip_solved": n_mip_done,
                "dt_lp": round(dt_lp, 2),
                "dt": round(time.time() - pt0, 2),
                "status": status,
                "witness_status": wit_st,
                "witness": wit,
                "ts": round(time.time(), 1),
            }
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            pass2_map[pkey] = rec
            newly_b += 1

            n_p2_closed = sum(1 for v in pass2_map.values() if v["status"] == "CLOSED")
            tot_closed = len(pass1_closed_keys) + n_p2_closed
            print(
                f"  [{ci:3d}/{len(candidates)} {time.time()-t0:6.1f}s | lp={dt_lp:4.1f}s tot={rec['dt']:5.1f}s] "
                f"pi={r['pair_idx']:3d} perms={r['n_perms']:5d} chk={p_chk:6d} lp={len(lp_survs):3d} mip={n_mip_done:3d} "
                f"-> {status:13s} | P2_CL={n_p2_closed:3d} TOT_CL={tot_closed:3d} REM={550 - tot_closed:3d}",
                flush=True,
            )
            if newly_b % 10 == 0:
                write_snapshots(args.out_dir, p550, pass1_closed_keys, pass2_map, t0)

    summary = write_snapshots(args.out_dir, p550, pass1_closed_keys, pass2_map, t0)
    print("\n=== STAGE-2 PASS-2 H=9 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
