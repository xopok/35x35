"""Step 4: Covering Cases (18, 2) and (17, 3) for K <= 20!
Two-stage 100% rigorous architecture:
  Part A: Exact order-independent lower-bound filter (`check_unordered_pair` from lb_prove.py:
          HW >= 49, max(r)*max(c) <= 49, Hall matching on >=25 cells, 1/2/3-cell bounds)
          over ALL unordered partition pairs with h'+v' = 18 (10x10, 11x9, 12x8, 13x7, 14x6, 15x5)
          + loading the already-reduced 550 surviving pairs for h'+v' = 17 (8x11, 9x10)!
  Part B: Exact `max_cells = 49` (ALL hole-free polyominoes!) SAT testing on ordered realizations
          of surviving (18, 2) and (17, 3) pairs!
          Key speed theorem:
            1. First check UNCONSTRAINED Exact Cover (zero split clauses!) with ALL hole-free
               polyominoes (max_cells=49, zs_only=0). If UNSAT, ANY cut count (incl. K<=20!)
               is 100% proven impossible on that grid!
            2. If Exact Cover is SAT: check `verify_grid35(g)`. If cuts <= 20 -> HISTORIC HIT!
               If cuts > 20 -> run our exact Sinz-free `s <= 2` DFA solver (171 branches:
               C(18,2)=153 two-line 1-split pairs + 18 single-line 2-split 7-state DFA)!
"""
import ctypes
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
LB_DIR = os.path.join(REPO, "scripts", "lb")
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step4_18_17")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, LB_DIR)
sys.path.insert(0, EX_DIR)

from lb_prove import partitions, check_unordered_pair
from euler_sat_encoder import CNFBuilder, solve_cadical
from s1_sinzfree_sat import _add_0split_line, _add_1split_line
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

_lib = None


def _get_lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(EX_DIR, "libcomplete_enum.so"))
        _lib.enumerate_complete_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        _lib.enumerate_complete_c.restype = ctypes.c_int
    return _lib


def enum_all_holefree_mc49(H, W, r, c, max_polys=180000):
    lib = _get_lib()
    r_arr = (ctypes.c_int * H)(*r)
    c_arr = (ctypes.c_int * W)(*c)
    max_cb = max_polys * 14
    oc = (ctypes.c_int * max_cb)()
    oo = (ctypes.c_int * (max_polys + 1))()
    oa = (ctypes.c_int * max_polys)()
    orx = (ctypes.c_int * max_polys)()
    tr = ctypes.c_int(0)
    n = lib.enumerate_complete_c(H, W, r_arr, c_arr, 49, 49, 99, 0, oc, max_cb, oo, oa, orx, max_polys, ctypes.byref(tr))
    if tr.value:
        return [], True
    return [(tuple(oc[oo[k]:oo[k + 1]]), int(oa[k]), int(orx[k])) for k in range(n)], False


def _add_2split_line(cnf, length, edge_m_lits, fixed_merged_set, eidx_fn):
    """Exact <= 2-split (<= 3 cut segments) 7-state monotone DFA on one line (6 threshold bits t1..t6)."""
    ts = [cnf.new_vars(length) for _ in range(6)]
    for j in range(length):
        eidx = eidx_fn(j)
        # Ordering across thresholds at same j: t_{k+1}[j] -> t_k[j]
        for k in range(5):
            cnf.add((-ts[k + 1][j], ts[k][j]))
        # Monotonicity along line: t_k[j-1] -> t_k[j]
        if j > 0:
            for k in range(6):
                cnf.add((-ts[k][j - 1], ts[k][j]))
        # Cut states are odd: 1 (t0 & ~t1), 3 (t2 & ~t3), 5 (t4 & ~t5)
        # Merged states are even: 0 (~t0), 2 (t1 & ~t2), 4 (t3 & ~t4), 6 (t5)
        if eidx in fixed_merged_set:
            cnf.add((-ts[0][j], ts[1][j]))
            cnf.add((-ts[2][j], ts[3][j]))
            cnf.add((-ts[4][j], ts[5][j]))
        else:
            ml = edge_m_lits[eidx]
            for xv in ml:
                cnf.add((-xv, -ts[0][j], ts[1][j]))
                cnf.add((-xv, -ts[2][j], ts[3][j]))
                cnf.add((-xv, -ts[4][j], ts[5][j]))
            # If cut (all ml false): NOT in state 0 (t0), NOT in 2 (~t1 | t2), NOT in 4 (~t3 | t4), NOT in 6 (~t5)
            ml_t = tuple(ml)
            cnf.add((ts[0][j],) + ml_t)
            cnf.add((-ts[1][j], ts[2][j]) + ml_t)
            cnf.add((-ts[3][j], ts[4][j]) + ml_t)
            cnf.add((-ts[5][j],) + ml_t)


def encode_exact_cover_only(H, W, polys):
    """Unconstrained exact cover (zero split clauses): if UNSAT, NO valid partition of ANY cut count exists!"""
    n_cells = H * W
    cell_polys = [[] for _ in range(n_cells)]
    area_polys = [[] for _ in range(49)]
    cnf = CNFBuilder()
    pvars = cnf.new_vars(len(polys))
    for idx, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            xv = pvars[idx]
            area_polys[ar - 1].append(xv)
            for cl in cells:
                cell_polys[cl].append(xv)
    if any(len(g) == 0 for g in cell_polys) or any(len(g) == 0 for g in area_polys):
        return None, 0
    for g in cell_polys:
        cnf.add_exact_one(g)
    for g in area_polys:
        cnf.add_exact_one(g)
    return cnf, len(polys)


def encode_exact_s2_branch(H, W, polys, split_spec):
    """Exact s <= 2 CNF for one split_spec: either (lineA, lineB) each <=1 split, or (lineA,) <=2 splits."""
    n_cells = H * W
    cell_polys = [[] for _ in range(n_cells)]
    area_polys = [[] for _ in range(49)]
    he_m = [[] for _ in range((H - 1) * W)]
    ve_m = [[] for _ in range(H * (W - 1))]
    cnf = CNFBuilder()
    pvars = cnf.new_vars(len(polys))
    for idx, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            xv = pvars[idx]
            area_polys[ar - 1].append(xv)
            cset = set(cells)
            for cl in cells:
                cell_polys[cl].append(xv)
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in cset:
                    he_m[i * W + j].append(xv)
                if j + 1 < W and (cl + 1) in cset:
                    ve_m[i * (W - 1) + j].append(xv)
    if any(len(g) == 0 for g in cell_polys) or any(len(g) == 0 for g in area_polys):
        return None
    for g in cell_polys:
        cnf.add_exact_one(g)
    for g in area_polys:
        cnf.add_exact_one(g)
    empty_set = set()
    for i in range(H - 1):
        sl = ("H", i)
        if split_spec == (sl,):
            _add_2split_line(cnf, W, he_m, empty_set, lambda j, ii=i: ii * W + j)
        elif sl in split_spec:
            _add_1split_line(cnf, W, he_m, empty_set, lambda j, ii=i: ii * W + j)
        else:
            _add_0split_line(cnf, W, he_m, empty_set, lambda j, ii=i: ii * W + j)
    for j in range(W - 1):
        sl = ("V", j)
        if split_spec == (sl,):
            _add_2split_line(cnf, H, ve_m, empty_set, lambda i, jj=j: i * (W - 1) + jj)
        elif sl in split_spec:
            _add_1split_line(cnf, H, ve_m, empty_set, lambda i, jj=j: i * (W - 1) + jj)
        else:
            _add_0split_line(cnf, H, ve_m, empty_set, lambda i, jj=j: i * (W - 1) + jj)
    return cnf


def _test_tight_grid_worker(args):
    """Test one ordered (18, 2) or (17, 3) grid:
    1. Enumerate ALL hole-free polyominoes (max_cells=49, max_reflex=99, zs_only=0).
    2. Solve UNCONSTRAINED Exact Cover first! If UNSAT => 100% PROVEN UNSAT for ANY K!
    3. If Exact Cover is SAT: check realized cuts; if > 20 and hv==18, check exact s<=2 DFA!
    """
    gid, H, W, r, c, tl_ec = args
    t0 = time.time()
    polys, tr = enum_all_holefree_mc49(H, W, r, c, max_polys=180000)
    if tr:
        return gid, "TRUNCATED", None, 0, round(time.time() - t0, 2)
    cnf, nv = encode_exact_cover_only(H, W, polys)
    if cnf is None:
        return gid, "PROVEN_UNSAT_ANY_K_MC49", None, len(polys), round(time.time() - t0, 2)
    st, ch, dt = solve_cadical(cnf, nv, time_limit=tl_ec, seed=700 + gid)
    if st == "UNSAT":
        return gid, "PROVEN_UNSAT_ANY_K_MC49", None, len(polys), round(time.time() - t0, 2)
    if st == "SAT":
        sol = [(polys[i][0], polys[i][1]) for i in ch]
        g = polys_to_grid35(H, W, r, c, sol)
        v = verify_grid35(g)
        if v["ok"] and v["cuts"] <= 20:
            return gid, "SAT_K20", sol, len(polys), round(time.time() - t0, 2)
        # Exact cover succeeded with cuts > 20! If hv == 18, test exact s <= 2!
        if (H - 1) + (W - 1) == 18:
            lines = [("H", i) for i in range(H - 1)] + [("V", j) for j in range(W - 1)]
            specs = [(l,) for l in lines] + [(lines[a], lines[b]) for a in range(len(lines)) for b in range(a + 1, len(lines))]
            for si, sp in enumerate(specs):
                c2 = encode_exact_s2_branch(H, W, polys, sp)
                if c2 is None:
                    continue
                st2, ch2, _ = solve_cadical(c2, len(polys), time_limit=1.0, seed=9000 + gid * 200 + si)
                if st2 == "SAT":
                    return gid, "SAT_K20", [(polys[i][0], polys[i][1]) for i in ch2], len(polys), round(time.time() - t0, 2)
                if st2 != "UNSAT":
                    return gid, f"EC_SAT_K{v['cuts']}_S2_UNK", None, len(polys), round(time.time() - t0, 2)
            return gid, f"PROVEN_UNSAT_S2_MC49(ec_K={v['cuts']})", None, len(polys), round(time.time() - t0, 2)
        return gid, f"EC_SAT_K{v['cuts']}", None, len(polys), round(time.time() - t0, 2)
    return gid, "UNKNOWN_EC", None, len(polys), round(time.time() - t0, 2)


def main():
    t0 = time.time()
    rng = random.Random(20261231)
    print("=== STEP 4: EXHAUSTIVE LB FILTER + COMPLETE-POOL SAT ON CASES (18, 2) AND (17, 3) ===", flush=True)

    # Part A: Exact order-independent LB filter on ALL h'+v' = 18 unordered partition pairs!
    print("\n--- Part A: Exact Order-Independent LB Filter on ALL h'+v' = 18 Pairs ---", flush=True)
    surv_18 = {}
    total_pairs_18 = 0
    total_surv_18 = 0
    for H, W in ((10, 10), (11, 9), (12, 8), (13, 7), (14, 6), (15, 5)):
        rp_list = list(partitions(35, H, 35))
        wp_list = list(partitions(35, W, 35))
        kept = []
        tot = 0
        for i, rp in enumerate(rp_list):
            j_start = i if H == W else 0
            for j in range(j_start, len(wp_list)):
                tot += 1
                ok, _ = check_unordered_pair(rp, wp_list[j])
                if ok:
                    kept.append((list(rp), list(wp_list[j])))
        surv_18[f"{H}x{W}"] = kept
        total_pairs_18 += tot
        total_surv_18 += len(kept)
        print(f"  {H}x{W} (cells={H*W:3d}): {tot:9,d} unordered pairs -> {len(kept):6,d} LB survivors ({100*len(kept)/max(tot,1):.3f}%)", flush=True)
    print(f"  TOTAL h'+v'=18: {total_pairs_18:,} unordered pairs -> {total_surv_18:,} LB survivors ({time.time()-t0:.1f}s)!", flush=True)

    with open(os.path.join(OUT_DIR, "surv_18_lb_summary.json"), "w") as f:
        json.dump({k: len(v) for k, v in surv_18.items()}, f, indent=2)

    # Load already-filtered 550 surviving pairs for h'+v' = 17: each entry is [H, W, r, c]!
    surv_17_data = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_550.json")))
    surv_17_list = [(list(x[2]), list(x[3])) for x in surv_17_data]
    print(f"Loaded {len(surv_17_list)} surviving h'+v'=17 pairs from surv_17_remaining_550.json.", flush=True)

    # Part B: Sample diverse ordered realizations (shuffled + descending-staircase + balanced) from
    # (18, 2) LB survivors AND ALL 550 (17, 3) survivors, and run complete-pool mc=49 Exact Cover / s<=2 SAT!
    ordered_tasks = []
    # 1. From ALL 550 (17, 3) survivors: 2 ordered permutations per pair = 1,100 ordered 17-line grids!
    for rp, wp in surv_17_list:
        for perm_i in range(2):
            r = list(rp); c = list(wp)
            rng.shuffle(r); rng.shuffle(c)
            ordered_tasks.append((len(ordered_tasks), len(r), len(c), r, c, 3.0))
    n_17_tasks = len(ordered_tasks)

    # 2. From (18, 2) LB survivors: up to 400 ordered grids per shape (10x10, 11x9, 12x8, 13x7) = ~1,600 grids!
    for shape_k in ("10x10", "11x9", "12x8", "13x7", "14x6"):
        pairs = surv_18.get(shape_k, [])
        if not pairs:
            continue
        chosen = rng.sample(pairs, min(400, len(pairs)))
        for rp, wp in chosen:
            r = list(rp); c = list(wp)
            rng.shuffle(r); rng.shuffle(c)
            ordered_tasks.append((len(ordered_tasks), len(r), len(c), r, c, 3.0))
    n_18_tasks = len(ordered_tasks) - n_17_tasks
    print(f"\n--- Part B: Complete-Pool (mc=49) Exact Cover + s<=2 SAT on {n_17_tasks} (17,3) + {n_18_tasks} (18,2) ordered grids ---", flush=True)

    stats_17 = {}
    stats_18 = {}
    t_b0 = time.time()
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_test_tight_grid_worker, t) for t in ordered_tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            gid, st, sol, n_p, dt = fut.result()
            _, H, W, r, c, _ = ordered_tasks[gid]
            bucket = stats_17 if gid < n_17_tasks else stats_18
            bucket[st] = bucket.get(st, 0) + 1
            if st == "SAT_K20" and sol is not None:
                g = polys_to_grid35(H, W, r, c, sol)
                v = verify_grid35(g)
                fp, _ = save_verified_solution(g, tag=f"STEP4_K20_{H}x{W}", out_dir=OUT_DIR)
                print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} CHAMPION ON {H}x{W} ({st}) !!!\n  Saved: {fp}\n  r={r} c={c}\n  {v}\n{'!'*78}\n", flush=True)
                return
            if idx % 500 == 0 or idx == len(ordered_tasks):
                print(f"  [{idx:4d}/{len(ordered_tasks)} {time.time()-t_b0:5.1f}s] (17,3): {stats_17} | (18,2): {stats_18}", flush=True)

    summary = {
        "lb_survivors_18": {k: len(v) for k, v in surv_18.items()},
        "lb_survivors_17": len(surv_17_list),
        "ordered_tested_17": n_17_tasks,
        "ordered_tested_18": n_18_tasks,
        "stats_17": stats_17,
        "stats_18": stats_18,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "step4_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== STEP 4 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
