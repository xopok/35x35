import json
import os
import time
from collections import Counter
from multiprocessing import Pool
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from lb_prove import partitions, check_unordered_pair
from lb_prove_v2 import check_hungarian_strong


def build_celltype_model(rp, wp):
    """
    Build 100% mathematically sound, ORDER-INDEPENDENT Cell-Type Conservation model
    for unordered multisets (rp, wp).
    If the LP or MILP is infeasible, NO permutation of (rp, wp) can admit ANY partition
    into 49 4-connected polyominoes of areas 1..49 (even with arbitrary split lines!).
    """
    H, W = len(rp), len(wp)
    r_cnt = Counter(rp)
    w_cnt = Counter(wp)
    R = sorted(r_cnt.keys())
    C = sorted(w_cnt.keys())
    r_min1 = R[0]
    r_min2 = R[1] if len(R) > 1 else r_min1
    w_min1 = C[0]
    w_min2 = C[1] if len(C) > 1 else w_min1

    # Cell types: index t -> (a, b)
    types = []
    type_idx = {}
    M = []
    area = []
    delta = []
    all_areas = []
    for a in R:
        r_other = r_min1 if (a != r_min1 or r_cnt[r_min1] > 1) else r_min2
        for b in C:
            w_other = w_min1 if (b != w_min1 or w_cnt[w_min1] > 1) else w_min2
            t = len(types)
            types.append((a, b))
            type_idx[(a, b)] = t
            cnt = r_cnt[a] * w_cnt[b]
            M.append(cnt)
            ar = a * b
            area.append(ar)
            delta.append(min(a * w_other, r_other * b))
            all_areas.extend([ar] * cnt)
    all_areas.sort()
    min_4_area = sum(all_areas[:4])
    n_types = len(types)

    # Enumerate ALL distinct connected cell-type multisets of size 1, 2, 3 with area in 1..49
    # Pattern represented as sorted tuple of type indices -> area T
    pats_by_T = [set() for _ in range(50)]

    # Size 1
    for t, (a, b) in enumerate(types):
        ar = a * b
        if 1 <= ar <= 49:
            pats_by_T[ar].add((t,))

    # Size 2: same row or same col
    for a in R:
        for i1, b1 in enumerate(C):
            t1 = type_idx[(a, b1)]
            for i2 in range(i1, len(C)):
                b2 = C[i2]
                if i1 == i2 and w_cnt[b1] < 2:
                    continue
                ar = a * (b1 + b2)
                if ar <= 49:
                    t2 = type_idx[(a, b2)]
                    pats_by_T[ar].add((t1, t2) if t1 <= t2 else (t2, t1))
    for b in C:
        for i1, a1 in enumerate(R):
            t1 = type_idx[(a1, b)]
            for i2 in range(i1, len(R)):
                a2 = R[i2]
                if i1 == i2 and r_cnt[a1] < 2:
                    continue
                ar = (a1 + a2) * b
                if ar <= 49:
                    t2 = type_idx[(a2, b)]
                    pats_by_T[ar].add((t1, t2) if t1 <= t2 else (t2, t1))

    # Size 3: 1x3, 3x1, L-tromino
    # 1x3 in row a
    for a in R:
        for i1, b1 in enumerate(C):
            if a * b1 >= 49:
                break
            t1 = type_idx[(a, b1)]
            for i2 in range(i1, len(C)):
                b2 = C[i2]
                if i1 == i2 and w_cnt[b1] < 2:
                    continue
                if a * (b1 + b2) >= 49:
                    break
                t2 = type_idx[(a, b2)]
                for i3 in range(i2, len(C)):
                    b3 = C[i3]
                    ar = a * (b1 + b2 + b3)
                    if ar > 49:
                        break
                    # Check multiplicity in {b1, b2, b3}
                    if i1 == i2 == i3:
                        if w_cnt[b1] < 3:
                            continue
                    elif i2 == i3:
                        if w_cnt[b2] < 2:
                            continue
                    t3 = type_idx[(a, b3)]
                    pats_by_T[ar].add(tuple(sorted((t1, t2, t3))))

    # 3x1 in col b
    for b in C:
        for i1, a1 in enumerate(R):
            if a1 * b >= 49:
                break
            t1 = type_idx[(a1, b)]
            for i2 in range(i1, len(R)):
                a2 = R[i2]
                if i1 == i2 and r_cnt[a1] < 2:
                    continue
                if (a1 + a2) * b >= 49:
                    break
                t2 = type_idx[(a2, b)]
                for i3 in range(i2, len(R)):
                    a3 = R[i3]
                    ar = (a1 + a2 + a3) * b
                    if ar > 49:
                        break
                    if i1 == i2 == i3:
                        if r_cnt[a1] < 3:
                            continue
                    elif i2 == i3:
                        if r_cnt[a2] < 2:
                            continue
                    t3 = type_idx[(a3, b)]
                    pats_by_T[ar].add(tuple(sorted((t1, t2, t3))))

    # L-tromino: corner (a1, b1), arm1 (a1, b2), arm2 (a2, b1)
    # requires {a1, a2} sub-multiset of rp and {b1, b2} sub-multiset of wp
    for a1 in R:
        for b1 in C:
            v1 = a1 * b1
            if v1 >= 48:
                continue
            t1 = type_idx[(a1, b1)]
            for b2 in C:
                if b2 == b1 and w_cnt[b1] < 2:
                    continue
                v12 = v1 + a1 * b2
                if v12 >= 49:
                    continue
                t2 = type_idx[(a1, b2)]
                for a2 in R:
                    if a2 == a1 and r_cnt[a1] < 2:
                        continue
                    ar = v12 + a2 * b1
                    if ar <= 49:
                        t3 = type_idx[(a2, b1)]
                        pats_by_T[ar].add(tuple(sorted((t1, t2, t3))))

    # Build variable indexing:
    # 1. x_P variables (binary 0..1)
    # 2. z_T variables (binary 0..1) for T >= min_4_area
    # 3. u_{T, t} variables (integer 0..ub) for T >= min_4_area and feasible t
    var_ub = []
    var_is_int = []
    rows = []
    cols = []
    vals = []
    lbs = []
    ubs = []

    def add_row(entries, lb, ub):
        r_idx = len(lbs)
        for c_idx, v in entries:
            rows.append(r_idx)
            cols.append(c_idx)
            vals.append(v)
        lbs.append(lb)
        ubs.append(ub)

    # First register x_P variables
    x_vars_by_T = [[] for _ in range(50)]
    x_uses_by_type = [[] for _ in range(n_types)]
    for T in range(1, 50):
        for pat in pats_by_T[T]:
            vid = len(var_ub)
            var_ub.append(1.0)
            var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            pc = Counter(pat)
            for t, cnt in pc.items():
                x_uses_by_type[t].append((vid, cnt))

    # Register z_T and u_{T, t} variables
    z_var = {}
    u_vars_by_T = {}
    u_uses_by_type = [[] for _ in range(n_types)]
    for T in range(min_4_area, 50):
        # Check which cell types t can participate in a >=4-cell connected shape of area T
        feas_t = []
        for t in range(n_types):
            if area[t] + delta[t] + 2 <= T:
                feas_t.append(t)
        if not feas_t:
            continue
        # Quick check: max possible cells using feas_t >= 4 and max possible area >= T
        if sum(M[t] for t in feas_t) < 4:
            continue
        if sum(M[t] * area[t] for t in feas_t) < T:
            continue
        zid = len(var_ub)
        var_ub.append(1.0)
        var_is_int.append(1)
        z_var[T] = zid
        u_map = {}
        for t in feas_t:
            uid = len(var_ub)
            ub_val = min(M[t], (T - delta[t] - 2) // area[t] + 1)
            ub_val = min(ub_val, M[t], T // area[t])
            # Even tighter: if cell t is used k times, remaining cells have area >= max(0, 4-k)
            # Keep sound ub = min(M[t], T // area[t])
            ub_val = min(M[t], T // area[t])
            var_ub.append(float(ub_val))
            var_is_int.append(1)
            u_map[t] = (uid, ub_val)
            u_uses_by_type[t].append(uid)
        u_vars_by_T[T] = u_map

    n_vars = len(var_ub)

    # Constraint 1: Target coverage for each T = 1..49
    for T in range(1, 50):
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var:
            ents.append((z_var[T], 1.0))
        if not ents:
            return None  # Immediately infeasible!
        add_row(ents, 1.0, 1.0)

    # Constraint 2: Exact cell-type conservation for each type t
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]:
            ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    # Constraint 3: For each T with z_T:
    #   (a) sum_t u_{T,t} >= 4 z_T
    #   (b) sum_t area[t] u_{T,t} == T z_T
    #   (c) u_{T,t} <= ub * z_T
    #   (d) neighbor constraint when 2 * area[t] > T (so u_{T,t} in {0,1}):
    #       u_{T,t} - sum_{t' != t, shares row or col} u_{T,t'} <= 0
    nbrs = []
    for t, (a, b) in enumerate(types):
        nbrs.append([t2 for t2, (a2, b2) in enumerate(types) if t2 != t and (a2 == a or b2 == b)])

    for T, zid in z_var.items():
        u_map = u_vars_by_T[T]
        # (a) sum u - 4 z >= 0
        ents = [(uid, 1.0) for uid, _ in u_map.values()] + [(zid, -4.0)]
        add_row(ents, 0.0, np.inf)
        # (b) sum area[t] u - T z == 0
        ents = [(uid, float(area[t])) for t, (uid, _) in u_map.items()] + [(zid, -float(T))]
        add_row(ents, 0.0, 0.0)
        # (c) u - ub * z <= 0
        for t, (uid, ub_val) in u_map.items():
            add_row([(uid, 1.0), (zid, -float(ub_val))], -np.inf, 0.0)
        # (d) neighbor constraint when 2 * area[t] > T
        for t, (uid, _) in u_map.items():
            if 2 * area[t] > T:
                ents = [(uid, 1.0)]
                for t2 in nbrs[t]:
                    if t2 in u_map:
                        ents.append((u_map[t2][0], -1.0))
                add_row(ents, -np.inf, 0.0)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars))
    return n_vars, var_ub, var_is_int, A, np.array(lbs), np.array(ubs)


def check_pair_lp_milp(args):
    H, W, rp, wp, do_milp, tl = args
    model = build_celltype_model(rp, wp)
    if model is None:
        return (H, W, rp, wp, "no_pat")
    n_vars, var_ub, var_is_int, A, lbs, ubs = model
    c = np.zeros(n_vars)
    res_lp = milp(
        c=c,
        integrality=np.zeros(n_vars),
        bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
        constraints=LinearConstraint(A, lbs, ubs),
        options={"presolve": True, "time_limit": 5.0},
    )
    if res_lp.status == 2:
        return (H, W, rp, wp, "lp_infeas")
    if not do_milp:
        return (H, W, rp, wp, f"lp_ok({res_lp.status})")

    res_mip = milp(
        c=c,
        integrality=np.array(var_is_int),
        bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
        constraints=LinearConstraint(A, lbs, ubs),
        options={"presolve": True, "time_limit": tl},
    )
    if res_mip.status == 2:
        return (H, W, rp, wp, "mip_infeas")
    elif res_mip.status == 0:
        return (H, W, rp, wp, "mip_feas")
    else:
        return (H, W, rp, wp, f"mip_other({res_mip.status})")


def sanity_test_valid_solutions():
    print("=== SANITY TEST ON KNOWN VALID SOLUTIONS ===")
    sol_files = [
        "bh_sol_25_c13.json",
        "ref35r2_sol_26_c19.json",
        "ref35r2_sol_26_c26.json",
        "bh_sol_26_c25.json",
        "bh_sol_26_c27.json",
        "deep_sol_28_H11W9_c0.json",
    ]
    base = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle"
    for fn in sol_files:
        p = os.path.join(base, fn)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            d = json.load(f)
        if "r" in d and "c" in d:
            rp = tuple(sorted(d["r"]))
            wp = tuple(sorted(d["c"]))
        else:
            ys = sorted(set(d["ys"]))
            xs = sorted(set(d["xs"]))
            rp = tuple(sorted(ys[i + 1] - ys[i] for i in range(len(ys) - 1)))
            wp = tuple(sorted(xs[i + 1] - xs[i] for i in range(len(xs) - 1)))
        _, _, _, _, st = check_pair_lp_milp((len(rp), len(wp), rp, wp, True, 5.0))
        print(f"  {fn}: H={len(rp)} W={len(wp)} rp={rp} wp={wp} -> {st}")
        assert st == "mip_feas", f"SANITY TEST FAILED on valid solution {fn}: got {st}!"
    print("  ALL SANITY TESTS PASSED!\n", flush=True)


if __name__ == "__main__":
    sanity_test_valid_solutions()

    t0 = time.time()
    surv_h = []
    total_lines = 17
    for H in range(2, (total_lines + 2) // 2 + 1):
        W = total_lines + 2 - H
        if H * W < 49:
            continue
        r_parts = [(1,) + p for p in partitions(34, H - 1, 49, 1)]
        w_parts = [(1,) + p for p in partitions(34, W - 1, 49, 1)]
        for rp in r_parts:
            for wp in w_parts:
                if H == W and rp > wp:
                    continue
                ok, _ = check_unordered_pair(rp, wp)
                if not ok:
                    continue
                ok2, slack = check_hungarian_strong(rp, wp)
                if ok2:
                    surv_h.append((H, W, rp, wp))
    print(f"Collected {len(surv_h)} Hungarian survivors for h'+v'=17 in {time.time()-t0:.2f}s", flush=True)

    # STAGE 1: LP ONLY
    t1 = time.time()
    lp_tasks = [(H, W, rp, wp, False, 0.0) for (H, W, rp, wp) in surv_h]
    lp_surv = []
    lp_cnt = Counter()
    with Pool(28) as pool:
        for idx, res in enumerate(pool.imap_unordered(check_pair_lp_milp, lp_tasks, chunksize=32), 1):
            lp_cnt[res[4]] += 1
            if res[4] not in ("no_pat", "lp_infeas"):
                lp_surv.append(res[:4])
            if idx % 1000 == 0 or idx == len(lp_tasks):
                print(f"  [LP] {idx}/{len(lp_tasks)} ({time.time()-t1:.1f}s): {dict(lp_cnt)}", flush=True)

    print(f"\n=== STAGE 1 LP SURVIVORS: {len(lp_surv)} / {len(surv_h)} ({time.time()-t1:.1f}s) ===", flush=True)
    print("  By (H, W):", dict(Counter((r[0], r[1]) for r in lp_surv)), flush=True)

    # STAGE 2: FAST MILP (1.5s) on LP survivors
    if lp_surv:
        t2 = time.time()
        mip_tasks = [(H, W, rp, wp, True, 1.5) for (H, W, rp, wp) in lp_surv]
        mip_surv = []
        mip_cnt = Counter()
        with Pool(28) as pool:
            for idx, res in enumerate(pool.imap_unordered(check_pair_lp_milp, mip_tasks, chunksize=16), 1):
                mip_cnt[res[4]] += 1
                if res[4] not in ("no_pat", "lp_infeas", "mip_infeas"):
                    mip_surv.append(res)
                if idx % 500 == 0 or idx == len(mip_tasks):
                    print(f"  [MIP] {idx}/{len(mip_tasks)} ({time.time()-t2:.1f}s): {dict(mip_cnt)}", flush=True)
        print(f"\n=== STAGE 2 MIP SURVIVORS: {len(mip_surv)} ({time.time()-t2:.1f}s) ===")
        print("  Status breakdown:", dict(mip_cnt))
        print("  By (H, W):", dict(Counter((r[0], r[1]) for r in mip_surv)))
        for r in mip_surv[:20]:
            print("   ", r)
