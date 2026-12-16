"""Option 2 (Exact Lower Bound K >= 18): Stage-2 Exact Fixed-Side Zero-Split Closure on H = 9 (463 pairs)!

Uses the 100%-sound `build_fixed_row_zs_model` (verified by `run_sanity_tests()` on synthetic 4x4
zero-split and real 23-cut 13x10 solutions) across the 463 H = 9 pairs in `surv_17_stage1_bdr.json.gz`,
with TWO huge lossless speedups:
  1. Min-permutation axis symmetry: fixes whichever axis (rows H=9 or cols W=10) has fewer unique
     permutations given the Stage-1 surviving border pairs (100% equivalent by transpose symmetry!).
  2. Pair-level early-exit (when checking pair closure): evaluates pairs from fewest permutations
     upward across 32 cores; as soon as a pair is proved `0` survivors across ALL orderings, it is
     100% MATHEMATICALLY CLOSED FOR K >= 18! If any ordering survives Stage 2 (LP+MIP feasible/timeout),
     cancels remaining orderings of that pair so we scan maximum pairs within the 8-minute budget!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"
os.makedirs(OUT_DIR, exist_ok=True)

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
    """Check a small chunk of (fixed_seq, other_ms, other_bdrs); stop immediately on first survivor!"""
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
            fc = {b: 0 for b in C}; fc[c1] += 1; fc[c2] += 1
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


def main():
    t0 = time.time()
    run_sanity_tests()
    TIME_BUDGET_S = 420.0  # 7 minutes focused closure on 32 cores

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
                rem = list(seq); rem.remove(a); rem.remove(b)
                c = Counter(rem); d = 1
                for v in c.values(): d *= fact(v)
                p = fact(len(rem)) // d
                if a == b: p = (p + 1) // 2
                tot += p
            return tot

        cr = cnt_side(rp, by_rb)
        cc = cnt_side(wp, by_cb)
        if cr <= cc:
            h9_pairs.append((cr, "R", rp, wp, by_rb))
        else:
            h9_pairs.append((cc, "C", wp, rp, by_cb))

    h9_pairs.sort(key=lambda x: x[0])
    print(f"=== OPTION 2: EXACT STAGE-2 K >= 18 CLOSURE ON H = 9 ({len(h9_pairs)} pairs, 7-min budget, 32 cores) ===", flush=True)

    closed_h9 = []
    survived_h9 = []
    unchecked_h9 = []
    tot_checks = 0
    tot_lp_ok = 0

    with ProcessPoolExecutor(max_workers=32) as ex:
        for pi, (n_perms, side, fix_ms, oth_ms, by_bdr) in enumerate(h9_pairs):
            if (time.time() - t0) >= TIME_BUDGET_S:
                unchecked_h9.extend(h9_pairs[pi:])
                break
            pt0 = time.time()
            # Expand all unique fixed-side orderings
            items = []
            oth_t = tuple(oth_ms)
            for (a, b), obdrs in by_bdr.items():
                rem = list(fix_ms); rem.remove(a); rem.remove(b)
                for mid in unique_permutations(rem):
                    if a == b and mid > mid[::-1]:
                        continue
                    items.append(((a,) + mid + (b,), oth_t, obdrs))

            # Submit in 64-item chunks so early-exit cancels pending chunks cleanly!
            csz = max(8, min(40, len(items) // 64 + 1))
            chunks = [(items[i:i + csz], 1.5) for i in range(0, len(items), csz)]
            futs = [ex.submit(_check_chunk_early, ch) for ch in chunks]
            surv_witness = None
            p_chk, p_lp = 0, 0
            for fut in as_completed(futs):
                nc, nlp, wit = fut.result()
                p_chk += nc; p_lp += nlp
                if wit is not None and surv_witness is None:
                    surv_witness = wit
                    for f in futs:
                        f.cancel()
                    break
            tot_checks += p_chk; tot_lp_ok += p_lp
            orig_rp, orig_wp = (fix_ms, oth_ms) if side == "R" else (oth_ms, fix_ms)
            if surv_witness is None:
                closed_h9.append([9, 10, orig_rp, orig_wp])
                status_s = "CLOSED_100%_EXACT!"
            else:
                survived_h9.append([9, 10, orig_rp, orig_wp, surv_witness[2]])
                status_s = f"SURV({surv_witness[2]})"
            if len(closed_h9) <= 20 or (pi + 1) % 20 == 0 or surv_witness is None:
                print(f"  [{pi+1:3d}/{len(h9_pairs)} {time.time()-t0:5.1f}s | {time.time()-pt0:4.1f}s] "
                      f"perms={n_perms:5d} side={side} chk={p_chk:5d} lp_ok={p_lp:3d} -> {status_s:22s} | "
                      f"CLOSED={len(closed_h9)} SURV={len(survived_h9)}", flush=True)

    # Build exact updated remaining pairs list (87 H=8 + remaining H=9)!
    closed_set = {(9, 10, tuple(x[2]), tuple(x[3])) for x in closed_h9}
    remaining_all = [x for x in p550 if (x[0], x[1], tuple(x[2]), tuple(x[3])) not in closed_set]
    out_rem = os.path.join(OUT_DIR, f"surv_17_remaining_{len(remaining_all)}.json")
    with open(out_rem, "w") as f:
        json.dump(remaining_all, f)
    summary = {
        "initial_total_pairs": len(p550),
        "initial_h8": sum(1 for x in p550 if x[0] == 8),
        "initial_h9": sum(1 for x in p550 if x[0] == 9),
        "h9_tested": len(closed_h9) + len(survived_h9),
        "h9_proven_closed": len(closed_h9),
        "h9_survived_stage2": len(survived_h9),
        "h9_unchecked": len(unchecked_h9),
        "new_remaining_total": len(remaining_all),
        "new_remaining_h8": sum(1 for x in remaining_all if x[0] == 8),
        "new_remaining_h9": sum(1 for x in remaining_all if x[0] == 9),
        "tot_checks": tot_checks,
        "tot_lp_ok": tot_lp_ok,
        "remaining_file": out_rem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "opt2_stage2_h9_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== OPTION 2 (STAGE-2 H=9 K >= 18) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
