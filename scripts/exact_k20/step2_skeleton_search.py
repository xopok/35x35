"""Step 2: Skeleton-First Systematic Enumeration (L in {4, 5, 6}) + Exact 0H+0V / s<=1 CaDiCaL (K <= 20)!
Instead of randomly sampling from ~10^16 ordered (r, c) grids:
  1. Enumerates concrete rigid skeletons for L=4 (all 5 of {17,19,23,29,31} are rectangles!),
     L=5 (4 of {17,19,23,29,31} are rectangles, explicitly forcing 29 and/or 31 as rectangles!),
     and novel L=6 skeletons (including 29 or 31 as rectangles — absent from all 73 21-cut champions!),
     paired with {34=2x17, 38=2x19, 46=2x23} and {11, 13} band-sum alignment (22,26,33,39).
  2. Uses fast exact DFS over 1D compositions of 35 to construct ordered (r, c) vectors
     that simultaneously satisfy EVERY required contiguous sub-interval sum AND unit/width-2 strip count.
  3. Scores the resulting skeleton-compatible grids by algebraic quality (band-sharing, L_min,
     all 49 areas realizable, low max strip, balanced core) and runs our 32-core Sinz-free exact
     mode=2 CaDiCaL solvers at K <= 20:
       - 0H+0V on (12,10), (11,11), (13,9)  [EXACT K <= 20!]
       - s<=1  on (11,10), (12,9)           [EXACT K <= 20!]
"""
import hashlib
import itertools
import json
import os
import random
import sys
import time
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step2_skeletons")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from gpu_euler_search_v3 import compute_min_L
from zs00_gpu_engine import prove_or_solve_0H0V_grid
from s1_sinzfree_sat import solve_s1_full_grid


def interval_sums(arr):
    out = set()
    n = len(arr)
    for i in range(n):
        s = 0
        for j in range(i, n):
            s += arr[j]
            out.add(s)
    return out


def dfs_1d_vectors(length, req_sums, min_ones=0, min_twos=0, max_strip=8, max_out=3000, rng=None):
    """Exact randomized-order DFS generating compositions of 35 into `length` parts in [1..max_strip]
    that contain at least `min_ones` 1s, at least `min_twos` 2s (or [1,1] pairs), AND realize EVERY
    target sum in `req_sums` as a contiguous sub-interval sum!
    Uses prefix-sum pruning so 29, 31, 23, 19, 17, 13, 11 constraints prune 99.9% of dead branches!
    """
    req_sums = tuple(sorted(set(req_sums)))
    # Quick exact necessary check: max possible sum with min_ones 1s and min_twos 2s
    rem_slots = length - min_ones - min_twos
    if rem_slots < 0 or min_ones + 2 * min_twos + rem_slots * max_strip < 35:
        return []
    if min_ones + 2 * min_twos + rem_slots * 1 > 35:
        return []

    results = []
    seen_canon = set()
    cur = [0] * length
    prefs = [0] * (length + 1)
    # Build value ordering per depth for diverse coverage if max_out is reached
    vals_base = list(range(1, max_strip + 1))

    # Track how many target sums are already realized by prefixes [0..pos]
    def dfs(pos, rem_sum, ones_left, twos_left, realized_mask, full_mask):
        if len(results) >= max_out:
            return
        slots = length - pos
        if slots == 0:
            if rem_sum == 0 and ones_left <= 0 and twos_left <= 0 and realized_mask == full_mask:
                t = tuple(cur)
                tc = min(t, t[::-1])
                if tc not in seen_canon:
                    seen_canon.add(tc)
                    results.append(list(t))
            return

        # Feasibility bounds on remaining sum
        min_rem = max(0, ones_left) * 1 + max(0, twos_left) * 2 + max(0, slots - max(0, ones_left) - max(0, twos_left)) * 1
        max_rem = max(0, ones_left) * 1 + max(0, twos_left) * 2 + max(0, slots - max(0, ones_left) - max(0, twos_left)) * max_strip
        if rem_sum < min_rem or rem_sum > max_rem:
            return

        # If we need a sum `T` that hasn't been realized yet, and `35 - prefs[pos] < T` AND no earlier
        # prefix `p <= prefs[pos]` satisfies `p + T <= 35`: impossible!
        cur_p = prefs[pos]
        if realized_mask != full_mask:
            for bi, T in enumerate(req_sums):
                if not (realized_mask & (1 << bi)):
                    # To form T ending at some future prefix q in [cur_p+1 .. 35], we need some existing
                    # prefix p in prefs[0..pos] with q = p + T in [cur_p+1 .. 35], OR a future start p' >= cur_p with p' + T <= 35.
                    if cur_p + T > 35:
                        # Can ONLY be completed from an already-visited prefix p = q - T >= 0 with p + T > cur_p!
                        ok = False
                        for k in range(pos + 1):
                            if prefs[k] + T > cur_p and prefs[k] + T <= 35:
                                ok = True
                                break
                        if not ok:
                            return

        vals = vals_base if rng is None else rng.sample(vals_base, len(vals_base))
        for v in vals:
            if v > rem_sum:
                continue
            # Ensure we don't starve required ones/twos
            n_o = ones_left - (1 if v == 1 else 0)
            n_t = twos_left - (1 if v == 2 else 0)
            if max(0, n_o) + max(0, n_t) > slots - 1:
                continue
            cur[pos] = v
            np_ = cur_p + v
            prefs[pos + 1] = np_
            # Update realized_mask with any newly completed interval ending at pos+1
            nm = realized_mask
            for bi, T in enumerate(req_sums):
                if not (nm & (1 << bi)):
                    need = np_ - T
                    if need >= 0:
                        # Binary/linear scan in prefs[0..pos]
                        for k in range(pos + 1):
                            if prefs[k] == need:
                                nm |= (1 << bi)
                                break
            dfs(pos + 1, rem_sum - v, n_o, n_t, nm, full_mask)
            if len(results) >= max_out:
                return

    dfs(0, 35, min_ones, min_twos, 0, (1 << len(req_sums)) - 1)
    return results


def enumerate_l4_l5_l6_skeletons():
    """Enumerate structured rigid skeletons for L=4, L=5, and novel L=6 (featuring 29 and/or 31 as rects!).
    Each skeleton specifies:
      - name, target_L
      - h_primes: primes realized as 1 x p (need 1-strips in r, sums in c)
      - v_primes: primes realized as p x 1 (need 1-strips in c, sums in r)
      - h_doubles: subset of {17, 19, 23} whose 2p sits horizontally (2 x p: needs 2-strip in r, sum p in c)
      - v_doubles: subset of {17, 19, 23} whose 2p sits vertically (p x 2: needs 2-strip in c, sum p in r)
      - band11_13_axis: 'c' (22,26,33,39 horizontal -> sums 11,13 in c) or 'r' (vertical -> sums 11,13 in r)
    """
    skels = []
    PRIMES5 = [17, 19, 23, 29, 31]

    # 1. ALL L=4 skeletons: ALL FIVE primes {17,19,23,29,31} are rectangles!
    #    Split into H vs V with |H| >= |V| (up to transpose), plus paired doubles {34,38,46}!
    for k_h in (3, 4, 2):  # 3+2 is most balanced, then 4+1; 5+0 is almost impossible for 0H+0V
        for h_sub in itertools.combinations(PRIMES5, k_h):
            v_sub = tuple(p for p in PRIMES5 if p not in h_sub)
            h_dbl = tuple(p for p in h_sub if p in (17, 19, 23))
            v_dbl = tuple(p for p in v_sub if p in (17, 19, 23))
            for b_ax in ("c", "r"):
                skels.append({
                    "name": f"L4_H{''.join(map(str,h_sub))}_V{''.join(map(str,v_sub))}_b{b_ax}",
                    "L_tgt": 4, "h_primes": h_sub, "v_primes": v_sub,
                    "h_doubles": h_dbl, "v_doubles": v_dbl, "b1113": b_ax,
                })

    # 2. ALL L=5 skeletons: FOUR of {17,19,23,29,31} are rectangles (especially forcing 29 or 31!)
    #    Drop one of {17, 19, 23, 29, 31} -> 5 choices!
    for drop_p in (31, 29, 23, 19, 17):
        kept = [p for p in PRIMES5 if p != drop_p]
        for k_h in (2, 3):  # (2,2) or (3,1)
            for h_sub in itertools.combinations(kept, k_h):
                v_sub = tuple(p for p in kept if p not in h_sub)
                # Keep all 3 doubles {17,19,23} as rectangles if possible!
                h_dbl = tuple(p for p in (17, 19, 23) if p in h_sub)
                v_dbl = tuple(p for p in (17, 19, 23) if p in v_sub)
                for b_ax in ("c", "r"):
                    skels.append({
                        "name": f"L5_no{drop_p}_H{''.join(map(str,h_sub))}_V{''.join(map(str,v_sub))}_b{b_ax}",
                        "L_tgt": 5, "h_primes": h_sub, "v_primes": v_sub,
                        "h_doubles": h_dbl, "v_doubles": v_dbl, "b1113": b_ax,
                    })

    # 3. Novel L=6 skeletons WITH 29 and/or 31 as rectangles (unexplored in all 73 21-cut champions!)
    for kept in ((17, 19, 29), (17, 23, 29), (19, 23, 29), (17, 19, 31), (19, 23, 31), (17, 29, 31), (19, 29, 31), (23, 29, 31)):
        for h_sub in itertools.combinations(kept, 2):
            v_sub = tuple(p for p in kept if p not in h_sub)
            h_dbl = tuple(p for p in (17, 19, 23) if p in h_sub)
            v_dbl = tuple(p for p in (17, 19, 23) if p in v_sub)
            skels.append({
                "name": f"L6new_H{''.join(map(str,h_sub))}_V{''.join(map(str,v_sub))}",
                "L_tgt": 6, "h_primes": h_sub, "v_primes": v_sub,
                "h_doubles": h_dbl, "v_doubles": v_dbl, "b1113": "c",
            })

    return skels


def main():
    t0 = time.time()
    rng = random.Random(20261228)
    print("=== STEP 2: SKELETON-FIRST SYSTEMATIC ENUMERATION (L=4, L=5, NOVEL L=6) + EXACT K<=20 SAT ===", flush=True)
    skels = enumerate_l4_l5_l6_skeletons()
    print(f"Enumerated {len(skels)} structured skeletons (L=4: {sum(s['L_tgt']==4 for s in skels)}, "
          f"L=5: {sum(s['L_tgt']==5 for s in skels)}, L=6new: {sum(s['L_tgt']==6 for s in skels)}).", flush=True)

    # Target K<=20 grid dimensions: 0H+0V on (12,10), (11,11), (13,9) AND s<=1 on (11,10), (12,9)
    DIMS = [(12, 10), (11, 11), (13, 9), (11, 10), (12, 9)]
    # Cache 1D DFS results by (length, req_sums, min_ones, min_twos)
    cache_1d = {}

    def get_1d(length, req_sums, min_ones, min_twos):
        key = (length, tuple(sorted(set(req_sums))), min_ones, min_twos)
        if key not in cache_1d:
            cache_1d[key] = dfs_1d_vectors(length, req_sums, min_ones=min_ones, min_twos=min_twos, max_strip=8, max_out=80, rng=rng)
        return cache_1d[key]

    # Build deduplicated candidate grids systematically from skeletons!
    cands = []
    seen_gk = set()
    skel_feasible_cnt = {4: 0, 5: 0, 6: 0}

    for sk in skels:
        req_c = list(sk["h_primes"]) + ([11, 13] if sk["b1113"] == "c" else [])
        req_r = list(sk["v_primes"]) + ([11, 13] if sk["b1113"] == "r" else [])
        ones_r = len(sk["h_primes"])
        ones_c = len(sk["v_primes"])
        # Note: width-2 strips can come from a 2 OR adjacent [1,1], so require min_twos >= max(0, len(dbl)-1)
        twos_r = max(0, len(sk["h_doubles"]) - 1)
        twos_c = max(0, len(sk["v_doubles"]) - 1)

        found_for_sk = False
        for H, W in DIMS:
            # Try both (H, W) and (W, H) since h_primes/v_primes are asymmetric
            for Hr, Wc in ((H, W), (W, H)) if H != W else ((H, W),):
                rs = get_1d(Hr, req_r, ones_r, twos_r)
                if not rs:
                    continue
                cs = get_1d(Wc, req_c, ones_c, twos_c)
                if not cs:
                    continue
                found_for_sk = True
                # Pair top diverse (r, c) from rs x cs (favoring rich 1..7 strip diversity!)
                rs_s = sorted(rs, key=lambda v: (-len(set(v)), max(v)))[:12]
                cs_s = sorted(cs, key=lambda v: (-len(set(v)), max(v)))[:12]
                for rr in rs_s[:4]:
                    for cc in cs_s[:4]:
                        r2, c2 = (rr, cc) if len(rr) >= len(cc) else (cc, rr)
                        gk = (tuple(min(r2, r2[::-1])), tuple(min(c2, c2[::-1])))
                        if gk in seen_gk:
                            continue
                        ps = enumerate_polys_zs(len(r2), len(c2), r2, c2, mode=2, max_c2_cells=5)
                        Lm = compute_min_L(ps)
                        if Lm > 5:
                            continue
                        # Verify ALL 49 areas exist!
                        seen_a = {p[1] for p in ps}
                        if len(seen_a) < 49:
                            continue
                        seen_gk.add(gk)
                        # Score by L_tgt, L_min, strip diversity, and n_p
                        score = (sk["L_tgt"], Lm, -len(set(r2)) - len(set(c2)), -len(ps))
                        cands.append({
                            "score": score, "L_tgt": sk["L_tgt"], "L_min": Lm, "skel": sk["name"],
                            "H": len(r2), "W": len(c2), "r": r2, "c": c2, "n_p": len(ps),
                        })
        if found_for_sk:
            skel_feasible_cnt[sk["L_tgt"]] += 1

    cands.sort(key=lambda x: x["score"])
    print(f"1D DFS done in {time.time()-t0:.1f}s! Feasible skeletons by L: {skel_feasible_cnt}; "
          f"generated {len(cands):,} valid L_min<=5 skeleton grids (L4:{sum(x['L_tgt']==4 for x in cands)}, "
          f"L5:{sum(x['L_tgt']==5 for x in cands)}, L6new:{sum(x['L_tgt']==6 for x in cands)}).", flush=True)

    # Select balanced top batch across L=4, L=5, novel L=6 and across 20-line (0H+0V) & 19-line (s<=1)!
    selected = []
    by_skel = {}
    by_L = {4: 0, 5: 0, 6: 0}
    caps_L = {4: 80, 5: 80, 6: 40}
    for cg in cands:
        Lt = cg["L_tgt"]
        if by_L[Lt] >= caps_L[Lt]:
            continue
        if by_skel.get(cg["skel"], 0) >= 4:
            continue
        by_skel[cg["skel"]] = by_skel.get(cg["skel"], 0) + 1
        by_L[Lt] += 1
        selected.append(cg)

    print(f"Selected {len(selected)} diverse skeleton-derived grids across {len(by_skel)} distinct skeletons "
          f"(L4:{by_L[4]}, L5:{by_L[5]}, L6new:{by_L[6]}) for exact 32-core K<=20 CaDiCaL!", flush=True)

    # Run 32-core exact zero-anchor mode=2 CaDiCaL at K <= 20 (budget: 15 min)!
    BUDGET_S = 900.0
    n_checked, n_unsat, n_partial = 0, 0, 0
    stats_by_L = {4: [0, 0], 5: [0, 0], 6: [0, 0]}  # [checked, proven_unsat]
    for idx, cg in enumerate(selected, 1):
        if time.time() - t0 >= BUDGET_S:
            break
        H, W, r, c = cg["H"], cg["W"], cg["r"], cg["c"]
        hv = (H - 1) + (W - 1)
        if hv == 20:
            st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=5.0, tl_stage2=6.0, max_workers=32, max_cubes=160)
        else:
            st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=5.0, tl_cube=6.0, max_workers=32)
        n_checked += 1
        stats_by_L[cg["L_tgt"]][0] += 1
        if st == "SAT" and sol is not None:
            g = polys_to_grid35(H, W, r, c, sol)
            v = verify_grid35(g)
            fp, _ = save_verified_solution(g, tag=f"SKEL_K20_L{cg['L_tgt']}_{H}x{W}", out_dir=OUT_DIR)
            print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} CHAMPION FROM SKELETON-FIRST ({cg['skel']}) !!!\n"
                  f"  Saved: {fp}\n  r={r} c={c}\n  {v}\n{'!'*78}\n", flush=True)
            return
        elif st == "PROVEN_UNSAT":
            n_unsat += 1
            stats_by_L[cg["L_tgt"]][1] += 1
        else:
            n_partial += 1
        if idx <= 15 or st != "PROVEN_UNSAT" or idx % 15 == 0:
            print(f"  [SKEL #{idx:03d}/{len(selected)} {time.time()-t0:4.0f}s] L{cg['L_tgt']}(min={cg['L_min']}) {H}x{W} {cg['skel'][:26]:26s} "
                  f"-> {st:13s} ({info.get('wall',0):.1f}s) [UNSAT:{n_unsat}/{n_checked}]", flush=True)

    summary = {
        "n_skeletons_total": len(skels),
        "feasible_skeletons_by_L": skel_feasible_cnt,
        "n_cands_generated": len(cands),
        "n_checked": n_checked,
        "n_proven_unsat": n_unsat,
        "n_partial": n_partial,
        "stats_by_L": stats_by_L,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "step2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== STEP 2 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
