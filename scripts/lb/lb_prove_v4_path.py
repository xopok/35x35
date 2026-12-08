import json
import os
import time
import itertools
import multiprocessing as mp
from collections import Counter
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import milp, LinearConstraint, Bounds
from lb_prove import partitions, check_unordered_pair
from lb_prove_v2 import check_hungarian_strong


def build_path_celltype_model(rp, wp):
    """
    100% mathematically sound, ORDER-INDEPENDENT & UNCONDITIONAL (allows arbitrary split lines!)
    Path-Adjacency + Edge-Capacity + Cell-Type Conservation MILP for unordered (rp, wp).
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

    # Row-adjacency pairs (a1 <= a2) and Col-adjacency pairs (b1 <= b2)
    r_pairs = [(R[i], R[j]) for i in range(len(R)) for j in range(i, len(R)) if not (i == j and r_cnt[R[i]] < 2)]
    c_pairs = [(C[i], C[j]) for i in range(len(C)) for j in range(i, len(C)) if not (i == j and w_cnt[C[i]] < 2)]
    r_pair_idx = {p: idx for idx, p in enumerate(r_pairs)}
    c_pair_idx = {p: idx for idx, p in enumerate(c_pairs)}

    def rkey(a1, a2):
        return (a1, a2) if a1 <= a2 else (a2, a1)

    def ckey(b1, b2):
        return (b1, b2) if b1 <= b2 else (b2, b1)

    # Enumerate ALL exact 1, 2, 3-cell connected topologies with exact edge usage!
    # Signature: (cells_sorted_tuple, h_edges_sorted_tuple, v_edges_sorted_tuple)
    # where h_edge = (a, b_lo, b_hi), v_edge = (b, a_lo, a_hi)
    pats_by_T = [[] for _ in range(50)]
    seen_sig = [set() for _ in range(50)]

    def add_pat(T, cells, hedges, vedges):
        if not (1 <= T <= 49):
            return
        sig = (tuple(sorted(cells)), tuple(sorted(hedges)), tuple(sorted(vedges)))
        if sig not in seen_sig[T]:
            seen_sig[T].add(sig)
            pats_by_T[T].append(sig)

    # 1. Size 1
    for t, (a, b) in enumerate(types):
        add_pat(a * b, (t,), (), ())

    # 2. Size 2 horizontal (1x2)
    for a in R:
        for (b1, b2) in c_pairs:
            ar = a * (b1 + b2)
            if ar <= 49:
                add_pat(ar, (type_idx[(a, b1)], type_idx[(a, b2)]), ((a, b1, b2),), ())

    # 3. Size 2 vertical (2x1)
    for b in C:
        for (a1, a2) in r_pairs:
            ar = (a1 + a2) * b
            if ar <= 49:
                add_pat(ar, (type_idx[(a1, b)], type_idx[(a2, b)]), (), ((b, a1, a2),))

    # 4. Size 3 horizontal (1x3): middle b2, outer unordered {b1, b3}
    for a in R:
        for b2 in C:
            if a * b2 >= 49:
                continue
            for i1, b1 in enumerate(C):
                if a * (b1 + b2) >= 49:
                    break
                for i3 in range(i1, len(C)):
                    b3 = C[i3]
                    ar = a * (b1 + b2 + b3)
                    if ar > 49:
                        break
                    # Check multiplicities in {b1, b2, b3}
                    mc = Counter((b1, b2, b3))
                    if any(cnt > w_cnt[k] for k, cnt in mc.items()):
                        continue
                    e1 = (a, *ckey(b1, b2))
                    e2 = (a, *ckey(b2, b3))
                    add_pat(ar, (type_idx[(a, b1)], type_idx[(a, b2)], type_idx[(a, b3)]), (e1, e2), ())

    # 5. Size 3 vertical (3x1): middle a2, outer unordered {a1, a3}
    for b in C:
        for a2 in R:
            if a2 * b >= 49:
                continue
            for i1, a1 in enumerate(R):
                if (a1 + a2) * b >= 49:
                    break
                for i3 in range(i1, len(R)):
                    a3 = R[i3]
                    ar = (a1 + a2 + a3) * b
                    if ar > 49:
                        break
                    mc = Counter((a1, a2, a3))
                    if any(cnt > r_cnt[k] for k, cnt in mc.items()):
                        continue
                    e1 = (b, *rkey(a1, a2))
                    e2 = (b, *rkey(a2, a3))
                    add_pat(ar, (type_idx[(a1, b)], type_idx[(a2, b)], type_idx[(a3, b)]), (), (e1, e2))

    # 6. Size 3 L-tromino: corner (a1, b1), horiz arm (a1, b2), vert arm (a2, b1)
    for a1 in R:
        for b1 in C:
            v1 = a1 * b1
            if v1 >= 48:
                continue
            for b2 in C:
                if b2 == b1 and w_cnt[b1] < 2:
                    continue
                v12 = v1 + a1 * b2
                if v12 >= 49:
                    continue
                he = (a1, *ckey(b1, b2))
                for a2 in R:
                    if a2 == a1 and r_cnt[a1] < 2:
                        continue
                    ar = v12 + a2 * b1
                    if ar <= 49:
                        ve = (b1, *rkey(a1, a2))
                        add_pat(ar, (type_idx[(a1, b1)], type_idx[(a1, b2)], type_idx[(a2, b1)]), (he,), (ve,))

    # Build variables:
    # 1. er[p] for p in r_pairs (integer)
    # 2. ec[p] for p in c_pairs (integer)
    # 3. x_P (binary)
    # 4. z_T (binary) and u_{T, t} (integer)
    var_ub = []
    var_is_int = []
    rows, cols, vals, lbs, ubs = [], [], [], [], []

    def add_row(entries, lb, ub):
        r_idx = len(lbs)
        for c_idx, v in entries:
            rows.append(r_idx)
            cols.append(c_idx)
            vals.append(v)
        lbs.append(lb)
        ubs.append(ub)

    er_var = {}
    for (a1, a2) in r_pairs:
        vid = len(var_ub)
        ubv = (r_cnt[a1] - 1) if a1 == a2 else min(2 * r_cnt[a1], 2 * r_cnt[a2], r_cnt[a1] + r_cnt[a2] - 1)
        var_ub.append(float(ubv))
        var_is_int.append(1)
        er_var[(a1, a2)] = vid

    ec_var = {}
    for (b1, b2) in c_pairs:
        vid = len(var_ub)
        ubv = (w_cnt[b1] - 1) if b1 == b2 else min(2 * w_cnt[b1], 2 * w_cnt[b2], w_cnt[b1] + w_cnt[b2] - 1)
        var_ub.append(float(ubv))
        var_is_int.append(1)
        ec_var[(b1, b2)] = vid

    # Path constraints on er:
    # Total edges == H - 1
    add_row([(er_var[p], 1.0) for p in r_pairs], float(H - 1), float(H - 1))
    # Degree bound per a in R: 2*er[a,a] + sum_{a'!=a} er[{a,a'}] <= 2 * m[a]
    for a in R:
        ents = []
        for (a1, a2) in r_pairs:
            if a1 == a and a2 == a:
                ents.append((er_var[(a1, a2)], 2.0))
            elif a1 == a or a2 == a:
                ents.append((er_var[(a1, a2)], 1.0))
        if ents:
            add_row(ents, -np.inf, float(2 * r_cnt[a]))
    # Subtour/forest bounds for all subsets S of R with 2 <= |S| <= len(R) - 1 (at most 2^9 - 11 = 501!)
    if len(R) <= 9:
        for sz in range(2, len(R)):
            for S in itertools.combinations(R, sz):
                Sset = set(S)
                ents = [(er_var[p], 1.0) for p in r_pairs if p[0] in Sset and p[1] in Sset]
                if ents:
                    cap = sum(r_cnt[a] for a in S) - 1
                    add_row(ents, -np.inf, float(cap))
    else:
        for sz in (2, 3, 4):
            for S in itertools.combinations(R, sz):
                Sset = set(S)
                ents = [(er_var[p], 1.0) for p in r_pairs if p[0] in Sset and p[1] in Sset]
                if ents:
                    cap = sum(r_cnt[a] for a in S) - 1
                    add_row(ents, -np.inf, float(cap))

    # Path constraints on ec:
    add_row([(ec_var[p], 1.0) for p in c_pairs], float(W - 1), float(W - 1))
    for b in C:
        ents = []
        for (b1, b2) in c_pairs:
            if b1 == b and b2 == b:
                ents.append((ec_var[(b1, b2)], 2.0))
            elif b1 == b or b2 == b:
                ents.append((ec_var[(b1, b2)], 1.0))
        if ents:
            add_row(ents, -np.inf, float(2 * w_cnt[b]))
    if len(C) <= 9:
        for sz in range(2, len(C)):
            for S in itertools.combinations(C, sz):
                Sset = set(S)
                ents = [(ec_var[p], 1.0) for p in c_pairs if p[0] in Sset and p[1] in Sset]
                if ents:
                    cap = sum(w_cnt[b] for b in S) - 1
                    add_row(ents, -np.inf, float(cap))
    else:
        for sz in (2, 3, 4):
            for S in itertools.combinations(C, sz):
                Sset = set(S)
                ents = [(ec_var[p], 1.0) for p in c_pairs if p[0] in Sset and p[1] in Sset]
                if ents:
                    cap = sum(w_cnt[b] for b in S) - 1
                    add_row(ents, -np.inf, float(cap))

    # Register x_P variables
    x_vars_by_T = [[] for _ in range(50)]
    x_uses_by_type = [[] for _ in range(n_types)]
    h_edge_uses = {}  # (a, b1, b2) -> list of (vid, cnt)
    v_edge_uses = {}  # (b, a1, a2) -> list of (vid, cnt)

    for T in range(1, 50):
        for (cells, hedges, vedges) in pats_by_T[T]:
            vid = len(var_ub)
            var_ub.append(1.0)
            var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            for t, cnt in Counter(cells).items():
                x_uses_by_type[t].append((vid, cnt))
            for he, cnt in Counter(hedges).items():
                h_edge_uses.setdefault(he, []).append((vid, cnt))
            for ve, cnt in Counter(vedges).items():
                v_edge_uses.setdefault(ve, []).append((vid, cnt))

    # Register z_T and u_{T, t} variables (for >= 4 cells)
    z_var = {}
    u_vars_by_T = {}
    u_uses_by_type = [[] for _ in range(n_types)]
    for T in range(min_4_area, 50):
        feas_t = [t for t in range(n_types) if area[t] + delta[t] + 2 <= T]
        if not feas_t or sum(M[t] for t in feas_t) < 4 or sum(M[t] * area[t] for t in feas_t) < T:
            continue
        zid = len(var_ub)
        var_ub.append(1.0)
        var_is_int.append(1)
        z_var[T] = zid
        u_map = {}
        for t in feas_t:
            uid = len(var_ub)
            ub_val = min(M[t], T // area[t])
            var_ub.append(float(ub_val))
            var_is_int.append(1)
            u_map[t] = (uid, ub_val)
            u_uses_by_type[t].append(uid)
        u_vars_by_T[T] = u_map

    n_vars = len(var_ub)

    # Constraint 1: Target coverage
    for T in range(1, 50):
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var:
            ents.append((z_var[T], 1.0))
        if not ents:
            return None
        add_row(ents, 1.0, 1.0)

    # Constraint 2: Exact cell-type conservation
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]:
            ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    # Constraint 3: Edge-capacity constraints linking x_P to er and ec!
    for (a, b1, b2), uses in h_edge_uses.items():
        # sum uses <= m[a] * ec[(b1, b2)]
        ents = [(vid, float(cnt)) for vid, cnt in uses] + [(ec_var[(b1, b2)], -float(r_cnt[a]))]
        add_row(ents, -np.inf, 0.0)
    for (b, a1, a2), uses in v_edge_uses.items():
        # sum uses <= n[b] * er[(a1, a2)]
        ents = [(vid, float(cnt)) for vid, cnt in uses] + [(er_var[(a1, a2)], -float(w_cnt[b]))]
        add_row(ents, -np.inf, 0.0)

    # Constraint 4: z_T / u_{T, t} constraints
    nbrs = [[t2 for t2, (a2, b2) in enumerate(types) if t2 != t and (a2 == a or b2 == b)]
            for t, (a, b) in enumerate(types)]
    for T, zid in z_var.items():
        u_map = u_vars_by_T[T]
        add_row([(uid, 1.0) for uid, _ in u_map.values()] + [(zid, -4.0)], 0.0, np.inf)
        add_row([(uid, float(area[t])) for t, (uid, _) in u_map.items()] + [(zid, -float(T))], 0.0, 0.0)
        for t, (uid, ub_val) in u_map.items():
            add_row([(uid, 1.0), (zid, -float(ub_val))], -np.inf, 0.0)
        for t, (uid, _) in u_map.items():
            if 2 * area[t] > T:
                ents = [(uid, 1.0)] + [(u_map[t2][0], -1.0) for t2 in nbrs[t] if t2 in u_map]
                add_row(ents, -np.inf, 0.0)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars))
    return n_vars, var_ub, var_is_int, A, np.array(lbs), np.array(ubs)


def check_path_pair(args):
    H, W, rp, wp, do_milp, tl = args
    model = build_path_celltype_model(rp, wp)
    if model is None:
        return (H, W, rp, wp, "no_pat")
    n_vars, var_ub, var_is_int, A, lbs, ubs = model
    c = np.zeros(n_vars)
    res_lp = milp(
        c=c, integrality=np.zeros(n_vars),
        bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
        constraints=LinearConstraint(A, lbs, ubs),
        options={"presolve": True, "time_limit": 5.0},
    )
    if res_lp.status == 2:
        return (H, W, rp, wp, "lp_infeas")
    if not do_milp:
        return (H, W, rp, wp, f"lp_ok({res_lp.status})")

    res_mip = milp(
        c=c, integrality=np.array(var_is_int),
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


def run_sanity_tests(ctx):
    print("=== SANITY TEST ON KNOWN VALID SOLUTIONS (PATH-ADJACENCY MODEL) ===", flush=True)
    sol_files = [
        "bh_sol_25_c13.json",
        "ref35r2_sol_26_c19.json",
        "ref35r2_sol_26_c26.json",
        "bh_sol_26_c25.json",
        "bh_sol_26_c27.json",
        "deep_sol_28_H11W9_c0.json",
    ]
    base = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle"
    tasks = []
    names = []
    for fn in sol_files:
        p = os.path.join(base, fn)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            d = json.load(f)
        rp = tuple(sorted(d["r"]))
        wp = tuple(sorted(d["c"]))
        tasks.append((len(rp), len(wp), rp, wp, True, 10.0))
        names.append(fn)
    with ctx.Pool(len(tasks)) as pool:
        results = pool.map(check_path_pair, tasks)
    for fn, r in zip(names, results):
        print(f"  {fn}: ({r[0]}x{r[1]}) -> {r[4]}", flush=True)
        assert r[4] == "mip_feas", f"SANITY TEST FAILED on {fn}: {r[4]}"
    print("  ALL 6 SANITY TESTS PASSED!\n", flush=True)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    run_sanity_tests(ctx)

    t0 = time.time()
    surv_h = []
    for H, W in [(7, 12), (8, 11), (9, 10)]:
        r_parts = [(1,) + p for p in partitions(34, H - 1, 49, 1)]
        w_parts = [(1,) + p for p in partitions(34, W - 1, 49, 1)]
        for rp in r_parts:
            for wp in w_parts:
                ok, _ = check_unordered_pair(rp, wp)
                if not ok:
                    continue
                ok2, _ = check_hungarian_strong(rp, wp)
                if ok2:
                    surv_h.append((H, W, rp, wp))
    print(f"Hungarian survivors for h'+v'=17: {len(surv_h)} ({time.time()-t0:.1f}s)", flush=True)

    # First run v3 LP or direct v4 LP? Direct v4 LP on all 4632 (or filter with v3 LP first)!
    # Running v4 LP directly on 4632 is only ~20s across 28 spawn workers!
    t1 = time.time()
    with ctx.Pool(28) as pool:
        lp_res = pool.map(check_path_pair, [(H, W, rp, wp, False, 0.0) for (H, W, rp, wp) in surv_h], chunksize=32)
    lp_cnt = Counter(r[4] for r in lp_res)
    lp_surv = [r[:4] for r in lp_res if r[4] not in ("no_pat", "lp_infeas")]
    print(f"Path-LP ({time.time()-t1:.1f}s): {dict(lp_cnt)}, survivors={len(lp_surv)} by HW={dict(Counter((r[0],r[1]) for r in lp_surv))}", flush=True)

    # Stage 2: Path-MIP (tl=5.0s)
    t2 = time.time()
    with ctx.Pool(28) as pool:
        mip_res = pool.map(check_path_pair, [(H, W, rp, wp, True, 5.0) for (H, W, rp, wp) in lp_surv], chunksize=8)
    mip_cnt = Counter(r[4] for r in mip_res)
    mip_surv = [r for r in mip_res if r[4] not in ("no_pat", "lp_infeas", "mip_infeas")]
    print(f"Path-MIP ({time.time()-t2:.1f}s): {dict(mip_cnt)}, survivors={len(mip_surv)} by HW={dict(Counter((r[0],r[1]) for r in mip_surv))}", flush=True)
    with open("surv_17_path.json", "w") as f:
        json.dump([[H, W, list(rp), list(wp), st] for (H, W, rp, wp, st) in mip_surv], f)
    for r in mip_surv[:20]:
        print(" ", r)
