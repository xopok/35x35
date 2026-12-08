import json
import os
import time
import itertools
import multiprocessing as mp
from collections import Counter
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import milp, LinearConstraint, Bounds
from lb_prove_v6_slots import build_rowslot_model


def build_rowslot_sym_model(rp, wp, enforce_zerosplit=True, targets=None):
    """
    100% mathematically sound Individual-Row-Slot Path-Adjacency Zero-Split MILP
    WITH 100% mathematically sound symmetry breaking on identical-height row blocks!

    Soundness proof of symmetry breaking:
    For any maximal contiguous block B = [i0, i0+1, ..., i1] of rows with identical height
    (rp[i0] == ... == rp[i1]), define for each i in B:
        score(i) = 100 * r_end[i] + sum_{k not in B} (k + 1) * er[{i, k}]
    Under any relabeling (permutation) of the vertices inside B leaving all k not in B fixed,
    the multiset {score(i) : i in B} is unchanged (just permuted!). Since all rows in B have
    identical height and identical cell capacities, ANY valid solution can be relabeled within B
    so that score(i0) >= score(i0+1) >= ... >= score(i1).
    """
    model = build_rowslot_model(rp, wp, enforce_zerosplit=enforce_zerosplit, targets=targets)
    if model is None:
        return None
    n_vars, var_ub, var_is_int, A, lbs, ubs = model

    H = len(rp)
    r = list(rp)
    w_cnt = Counter(wp)
    C = sorted(w_cnt.keys())
    r_pairs = [(i1, i2) for i1 in range(H) for i2 in range(i1 + 1, H)]
    c_pairs = [(C[j1], C[j2]) for j1 in range(len(C)) for j2 in range(j1, len(C)) if not (j1 == j2 and w_cnt[C[j1]] < 2)]

    # Variable offsets match build_rowslot_model EXACTLY:
    # er: 0 .. len(r_pairs)-1
    # ec: len(r_pairs) .. len(r_pairs)+len(c_pairs)-1
    # r_end: len(r_pairs)+len(c_pairs) .. +H-1
    er_var = {p: idx for idx, p in enumerate(r_pairs)}
    r_end_off = len(r_pairs) + len(c_pairs)
    r_end_var = {i: r_end_off + i for i in range(H)}

    def rkey(i1, i2): return (i1, i2) if i1 < i2 else (i2, i1)

    extra_rows, extra_cols, extra_vals, extra_lb, extra_ub = [], [], [], [], []
    # Find maximal blocks of identical heights in sorted rp
    i0 = 0
    while i0 < H:
        i1 = i0
        while i1 + 1 < H and r[i1 + 1] == r[i0]:
            i1 += 1
        if i1 > i0:
            B = set(range(i0, i1 + 1))
            outside = [k for k in range(H) if k not in B]
            for i in range(i0, i1):
                rid = len(extra_lb)
                # score(i) - score(i+1) >= 0
                extra_rows.append(rid); extra_cols.append(r_end_var[i]); extra_vals.append(100.0)
                extra_rows.append(rid); extra_cols.append(r_end_var[i + 1]); extra_vals.append(-100.0)
                for k in outside:
                    w = float(k + 1)
                    extra_rows.append(rid); extra_cols.append(er_var[rkey(i, k)]); extra_vals.append(w)
                    extra_rows.append(rid); extra_cols.append(er_var[rkey(i + 1, k)]); extra_vals.append(-w)
                extra_lb.append(0.0); extra_ub.append(np.inf)
        i0 = i1 + 1

    if extra_lb:
        from scipy.sparse import vstack
        A_ext = csc_matrix((extra_vals, (extra_rows, extra_cols)), shape=(len(extra_lb), n_vars))
        A = vstack([A, A_ext], format="csc")
        lbs = np.concatenate([lbs, np.array(extra_lb)])
        ubs = np.concatenate([ubs, np.array(extra_ub)])

    return n_vars, var_ub, var_is_int, A, lbs, ubs


def check_sym_pair(args):
    H, W, rp, wp, enforce_zs, tl, targets = args
    t0 = time.time()
    model = build_rowslot_sym_model(rp, wp, enforce_zerosplit=enforce_zs, targets=targets)
    if model is None:
        return (H, W, rp, wp, "no_pat", time.time() - t0)
    n_vars, var_ub, var_is_int, A, lbs, ubs = model
    c = np.zeros(n_vars)
    res_lp = milp(c=c, integrality=np.zeros(n_vars),
                  bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
                  constraints=LinearConstraint(A, lbs, ubs),
                  options={"presolve": True, "time_limit": 5.0})
    if res_lp.status == 2:
        return (H, W, rp, wp, "lp_infeas", time.time() - t0)
    res_mip = milp(c=c, integrality=np.array(var_is_int),
                   bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
                   constraints=LinearConstraint(A, lbs, ubs),
                   options={"presolve": True, "time_limit": tl})
    dt = time.time() - t0
    if res_mip.status == 2: return (H, W, rp, wp, "mip_infeas", dt)
    elif res_mip.status == 0: return (H, W, rp, wp, "mip_feas", dt)
    else: return (H, W, rp, wp, f"mip_other({res_mip.status})", dt)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    # Sanity test: 4x4 zero-split (including duplicate height test!) + real 9x12 (has duplicate 2s, 5s!)
    targets_syn = [5, 6, 7, 8, 10, 12, 18, 21, 35, 72, 78]
    with open("bh_sol_26_c25.json") as f: d = json.load(f)
    stasks = [
        (4, 4, (1, 2, 6, 7), (1, 3, 5, 8), True, 10.0, targets_syn),
        (len(d["r"]), len(d["c"]), tuple(sorted(d["r"])), tuple(sorted(d["c"])), False, 25.0, None),
    ]
    with ctx.Pool(2) as pool:
        sres = pool.map(check_sym_pair, stasks)
    for i, r in enumerate(sres):
        print(f"Sanity #{i}: {r[0]}x{r[1]} -> {r[4]} ({r[5]:.1f}s)", flush=True)
        assert r[4] == "mip_feas", f"SANITY FAILED: {r}"

    # Test ALL 5 (7x12) + 12 (8x11) + 11 (9x10) with tl=45s!
    with open("surv_17_zerosplit.json") as f: surv = json.load(f)
    sample = [x for x in surv if x[0] == 7][:5] + \
             [x for x in surv if x[0] == 8 and x[4] == "mip_feas"][:12] + \
             [x for x in surv if x[0] == 9 and x[4] == "mip_feas"][:11]
    print(f"\nTesting {len(sample)} hardest base-17 survivors with SYMMETRY-BROKEN Individual-Row-Slot Zero-Split (tl=45s)...", flush=True)
    t0 = time.time()
    tasks = [(x[0], x[1], tuple(x[2]), tuple(x[3]), True, 45.0, None) for x in sample]
    with ctx.Pool(28) as pool:
        res = pool.map(check_sym_pair, tasks)
    print(f"Done ({time.time()-t0:.1f}s): {dict(Counter(r[4] for r in res))}", flush=True)
    for r in res:
        print(f"  ({r[0]}x{r[1]}) {r[2]} x {r[3]} -> {r[4]} ({r[5]:.1f}s)")
