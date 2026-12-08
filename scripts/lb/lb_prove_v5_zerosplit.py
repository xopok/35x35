import json
import os
import time
import itertools
import multiprocessing as mp
from collections import Counter
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import milp, LinearConstraint, Bounds


def build_zerosplit_model(rp, wp, enforce_zerosplit=True, targets=None):
    """
    100% mathematically sound, ORDER-INDEPENDENT model for unordered (rp, wp).
    When enforce_zerosplit=True, adds 100% mathematically exact necessary conditions
    for a ZERO-SPLIT partition (total cuts == H + W - 2, i.e., every horizontal cut
    line is a single contiguous segment [L_i, R_i] and every vertical cut line is a
    single contiguous segment [T_j, B_j]).
    """
    if targets is None:
        targets = list(range(1, 50))
    max_T = max(targets)
    t_set = set(targets)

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
    min_4_area = sum(all_areas[:4]) if len(all_areas) >= 4 else max_T + 1
    n_types = len(types)

    r_pairs = [(R[i], R[j]) for i in range(len(R)) for j in range(i, len(R)) if not (i == j and r_cnt[R[i]] < 2)]
    c_pairs = [(C[i], C[j]) for i in range(len(C)) for j in range(i, len(C)) if not (i == j and w_cnt[C[i]] < 2)]

    def rkey(a1, a2): return (a1, a2) if a1 <= a2 else (a2, a1)
    def ckey(b1, b2): return (b1, b2) if b1 <= b2 else (b2, b1)

    pats_by_T = {T: [] for T in targets}
    seen_sig = {T: set() for T in targets}

    def add_pat(T, cells, hedges, vedges):
        if T not in t_set:
            return
        sig = (tuple(sorted(cells)), tuple(sorted(hedges)), tuple(sorted(vedges)))
        if sig not in seen_sig[T]:
            seen_sig[T].add(sig)
            pats_by_T[T].append(sig)

    # Size 1
    for t, (a, b) in enumerate(types):
        add_pat(a * b, (t,), (), ())
    # Size 2 H & V
    for a in R:
        for (b1, b2) in c_pairs:
            ar = a * (b1 + b2)
            if ar <= max_T:
                add_pat(ar, (type_idx[(a, b1)], type_idx[(a, b2)]), ((a, b1, b2),), ())
    for b in C:
        for (a1, a2) in r_pairs:
            ar = (a1 + a2) * b
            if ar <= max_T:
                add_pat(ar, (type_idx[(a1, b)], type_idx[(a2, b)]), (), ((b, a1, a2),))
    # Size 3 H
    for a in R:
        for b2 in C:
            if a * b2 >= max_T: continue
            for i1, b1 in enumerate(C):
                if a * (b1 + b2) >= max_T: break
                for i3 in range(i1, len(C)):
                    b3 = C[i3]
                    ar = a * (b1 + b2 + b3)
                    if ar > max_T: break
                    mc = Counter((b1, b2, b3))
                    if any(cnt > w_cnt[k] for k, cnt in mc.items()): continue
                    add_pat(ar, (type_idx[(a, b1)], type_idx[(a, b2)], type_idx[(a, b3)]),
                            ((a, *ckey(b1, b2)), (a, *ckey(b2, b3))), ())
    # Size 3 V
    for b in C:
        for a2 in R:
            if a2 * b >= max_T: continue
            for i1, a1 in enumerate(R):
                if (a1 + a2) * b >= max_T: break
                for i3 in range(i1, len(R)):
                    a3 = R[i3]
                    ar = (a1 + a2 + a3) * b
                    if ar > max_T: break
                    mc = Counter((a1, a2, a3))
                    if any(cnt > r_cnt[k] for k, cnt in mc.items()): continue
                    add_pat(ar, (type_idx[(a1, b)], type_idx[(a2, b)], type_idx[(a3, b)]),
                            (), ((b, *rkey(a1, a2)), (b, *rkey(a2, a3))))
    # Size 3 L-tromino
    for a1 in R:
        for b1 in C:
            v1 = a1 * b1
            if v1 >= max_T - 1: continue
            for b2 in C:
                if b2 == b1 and w_cnt[b1] < 2: continue
                v12 = v1 + a1 * b2
                if v12 >= max_T: continue
                he = (a1, *ckey(b1, b2))
                for a2 in R:
                    if a2 == a1 and r_cnt[a1] < 2: continue
                    ar = v12 + a2 * b1
                    if ar <= max_T:
                        ve = (b1, *rkey(a1, a2))
                        add_pat(ar, (type_idx[(a1, b1)], type_idx[(a1, b2)], type_idx[(a2, b1)]), (he,), (ve,))

    var_ub = []
    var_is_int = []
    rows, cols, vals, lbs, ubs = [], [], [], [], []

    def add_row(entries, lb, ub):
        r_idx = len(lbs)
        for c_idx, v in entries:
            rows.append(r_idx); cols.append(c_idx); vals.append(v)
        lbs.append(lb); ubs.append(ub)

    # er[a1, a2] and ec[b1, b2]
    er_var = {}
    for (a1, a2) in r_pairs:
        vid = len(var_ub)
        ubv = (r_cnt[a1] - 1) if a1 == a2 else min(2 * r_cnt[a1], 2 * r_cnt[a2], r_cnt[a1] + r_cnt[a2] - 1)
        var_ub.append(float(ubv)); var_is_int.append(1)
        er_var[(a1, a2)] = vid

    ec_var = {}
    for (b1, b2) in c_pairs:
        vid = len(var_ub)
        ubv = (w_cnt[b1] - 1) if b1 == b2 else min(2 * w_cnt[b1], 2 * w_cnt[b2], w_cnt[b1] + w_cnt[b2] - 1)
        var_ub.append(float(ubv)); var_is_int.append(1)
        ec_var[(b1, b2)] = vid

    # r_end[a] and c_end[b] in {0, 1, 2} (exact path endpoints!)
    r_end_var = {}
    for a in R:
        vid = len(var_ub)
        var_ub.append(float(min(2, r_cnt[a]))); var_is_int.append(1)
        r_end_var[a] = vid
    c_end_var = {}
    for b in C:
        vid = len(var_ub)
        var_ub.append(float(min(2, w_cnt[b]))); var_is_int.append(1)
        c_end_var[b] = vid

    # Path constraints on er + exact definition of r_end
    add_row([(er_var[p], 1.0) for p in r_pairs], float(H - 1), float(H - 1))
    add_row([(r_end_var[a], 1.0) for a in R], 2.0, 2.0)
    for a in R:
        ents = [(r_end_var[a], 1.0)]
        for (a1, a2) in r_pairs:
            if a1 == a and a2 == a: ents.append((er_var[(a1, a2)], 2.0))
            elif a1 == a or a2 == a: ents.append((er_var[(a1, a2)], 1.0))
        add_row(ents, float(2 * r_cnt[a]), float(2 * r_cnt[a]))
    sub_r_lim = len(R) if len(R) <= 9 else 5
    for sz in range(2, sub_r_lim):
        for S in itertools.combinations(R, sz):
            Sset = set(S)
            ents = [(er_var[p], 1.0) for p in r_pairs if p[0] in Sset and p[1] in Sset]
            if ents: add_row(ents, -np.inf, float(sum(r_cnt[a] for a in S) - 1))

    # Path constraints on ec + exact definition of c_end
    add_row([(ec_var[p], 1.0) for p in c_pairs], float(W - 1), float(W - 1))
    add_row([(c_end_var[b], 1.0) for b in C], 2.0, 2.0)
    for b in C:
        ents = [(c_end_var[b], 1.0)]
        for (b1, b2) in c_pairs:
            if b1 == b and b2 == b: ents.append((ec_var[(b1, b2)], 2.0))
            elif b1 == b or b2 == b: ents.append((ec_var[(b1, b2)], 1.0))
        add_row(ents, float(2 * w_cnt[b]), float(2 * w_cnt[b]))
    sub_c_lim = len(C) if len(C) <= 9 else 5
    for sz in range(2, sub_c_lim):
        for S in itertools.combinations(C, sz):
            Sset = set(S)
            ents = [(ec_var[p], 1.0) for p in c_pairs if p[0] in Sset and p[1] in Sset]
            if ents: add_row(ents, -np.inf, float(sum(w_cnt[b] for b in S) - 1))

    # Register x_P variables
    x_vars_by_T = {T: [] for T in targets}
    x_uses_by_type = [[] for _ in range(n_types)]
    h_edge_uses = {}  # (a, b1, b2) -> list of (vid, cnt)
    v_edge_uses = {}  # (b, a1, a2) -> list of (vid, cnt)
    for T in targets:
        for (cells, hedges, vedges) in pats_by_T[T]:
            vid = len(var_ub)
            var_ub.append(1.0); var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            for t, cnt in Counter(cells).items():
                x_uses_by_type[t].append((vid, cnt))
            for he, cnt in Counter(hedges).items():
                h_edge_uses.setdefault(he, []).append((vid, cnt))
            for ve, cnt in Counter(vedges).items():
                v_edge_uses.setdefault(ve, []).append((vid, cnt))

    # Register z_T and u_{T, t} variables (>= 4 cells)
    z_var = {}
    u_vars_by_T = {}
    u_uses_by_type = [[] for _ in range(n_types)]
    for T in targets:
        if T < min_4_area: continue
        feas_t = [t for t in range(n_types) if area[t] + delta[t] + 2 <= T]
        if not feas_t or sum(M[t] for t in feas_t) < 4 or sum(M[t] * area[t] for t in feas_t) < T:
            continue
        zid = len(var_ub)
        var_ub.append(1.0); var_is_int.append(1)
        z_var[T] = zid
        u_map = {}
        for t in feas_t:
            uid = len(var_ub)
            ub_val = min(M[t], T // area[t])
            var_ub.append(float(ub_val)); var_is_int.append(1)
            u_map[t] = (uid, ub_val)
            u_uses_by_type[t].append(uid)
        u_vars_by_T[T] = u_map

    # Register total erased edges ve[a1, a2, b] and extra z_T edges ve_z[a1, a2, b], plus border edges ve_bdr[a1, a2, b]
    ve_var = {}
    ve_z_var = {}
    ve_bdr_var = {}
    for (a1, a2) in r_pairs:
        for b in C:
            if (a1 + a2) * b > max_T:
                continue
            # Total erased vertical edges of type (a1, a2, b)
            vid = len(var_ub)
            var_ub.append(float(w_cnt[b] * (H - 1))); var_is_int.append(1)
            ve_var[(a1, a2, b)] = vid
            # Extra vertical edges from z_T regions
            # Can only be > 0 if some T has both (a1,b) and (a2,b) in u_vars_by_T[T] and (a1+a2)*b <= T
            t1, t2 = type_idx[(a1, b)], type_idx[(a2, b)]
            can_z = any((a1 + a2) * b <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items())
            if can_z:
                vzid = len(var_ub)
                var_ub.append(float(w_cnt[b] * (H - 1))); var_is_int.append(1)
                ve_z_var[(a1, a2, b)] = vzid
            if enforce_zerosplit:
                bid = len(var_ub)
                var_ub.append(float(2 * (H - 1))); var_is_int.append(1)
                ve_bdr_var[(a1, a2, b)] = bid

    he_var = {}
    he_z_var = {}
    he_bdr_var = {}
    for (b1, b2) in c_pairs:
        for a in R:
            if a * (b1 + b2) > max_T:
                continue
            vid = len(var_ub)
            var_ub.append(float(r_cnt[a] * (W - 1))); var_is_int.append(1)
            he_var[(b1, b2, a)] = vid
            t1, t2 = type_idx[(a, b1)], type_idx[(a, b2)]
            can_z = any(a * (b1 + b2) <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items())
            if can_z:
                hzid = len(var_ub)
                var_ub.append(float(r_cnt[a] * (W - 1))); var_is_int.append(1)
                he_z_var[(b1, b2, a)] = hzid
            if enforce_zerosplit:
                bid = len(var_ub)
                var_ub.append(float(2 * (W - 1))); var_is_int.append(1)
                he_bdr_var[(b1, b2, a)] = bid

    n_vars = len(var_ub)

    # C1: Target coverage
    for T in targets:
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var: ents.append((z_var[T], 1.0))
        if not ents: return None
        add_row(ents, 1.0, 1.0)

    # C2: Exact cell-type conservation
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]: ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    # C3: Exact accounting ve == sum v_use * x_P + ve_z, capacity ve <= n[b]*er, line-existence sum_b ve <= (W-1)*er
    for (a1, a2) in r_pairs:
        line_ve = []
        for b in C:
            if (a1, a2, b) not in ve_var:
                continue
            vid = ve_var[(a1, a2, b)]
            line_ve.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in v_edge_uses.get((b, a1, a2), []):
                ents.append((xid, -float(cnt)))
            if (a1, a2, b) in ve_z_var:
                ents.append((ve_z_var[(a1, a2, b)], -1.0))
            add_row(ents, 0.0, 0.0)
            # Capacity per b
            add_row([(vid, 1.0), (er_var[(a1, a2)], -float(w_cnt[b]))], -np.inf, 0.0)
        if line_ve:
            # At least 1 uncut edge on every line -> sum_b ve <= (W - 1) * er
            add_row(line_ve + [(er_var[(a1, a2)], -float(W - 1))], -np.inf, 0.0)

    for (b1, b2) in c_pairs:
        line_he = []
        for a in R:
            if (b1, b2, a) not in he_var:
                continue
            vid = he_var[(b1, b2, a)]
            line_he.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in h_edge_uses.get((a, b1, b2), []):
                ents.append((xid, -float(cnt)))
            if (b1, b2, a) in he_z_var:
                ents.append((he_z_var[(b1, b2, a)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (ec_var[(b1, b2)], -float(r_cnt[a]))], -np.inf, 0.0)
        if line_he:
            add_row(line_he + [(ec_var[(b1, b2)], -float(H - 1))], -np.inf, 0.0)

    # C3b: Bound ve_z and he_z by available stubs of u_{T, (a, b)}!
    for t, (a, b) in enumerate(types):
        v_ents = []
        for (a1, a2) in r_pairs:
            if (a1, a2, b) in ve_z_var:
                if a1 == a and a2 == a: v_ents.append((ve_z_var[(a1, a2, b)], 2.0))
                elif a1 == a or a2 == a: v_ents.append((ve_z_var[(a1, a2, b)], 1.0))
        if v_ents:
            for uid in u_uses_by_type[t]: v_ents.append((uid, -2.0))
            add_row(v_ents, -np.inf, 0.0)

        h_ents = []
        for (b1, b2) in c_pairs:
            if (b1, b2, a) in he_z_var:
                if b1 == b and b2 == b: h_ents.append((he_z_var[(b1, b2, a)], 2.0))
                elif b1 == b or b2 == b: h_ents.append((he_z_var[(b1, b2, a)], 1.0))
        if h_ents:
            for uid in u_uses_by_type[t]: h_ents.append((uid, -2.0))
            add_row(h_ents, -np.inf, 0.0)

    # C4: z_T / u_{T, t} constraints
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

    # C5: ZERO-SPLIT BORDER CONSTRAINTS (100% mathematically sound for K = H + W - 2!)
    if enforce_zerosplit:
        # For every row-pair (a1, a2):
        for (a1, a2) in r_pairs:
            bdr_list = []
            ve_list = []
            for b in C:
                if (a1, a2, b) not in ve_var:
                    continue
                bid = ve_bdr_var[(a1, a2, b)]
                vid = ve_var[(a1, a2, b)]
                bdr_list.append((bid, 1.0))
                ve_list.append((vid, 1.0))
                # ve_bdr <= ve
                add_row([(bid, 1.0), (vid, -1.0)], -np.inf, 0.0)
                # ve_bdr <= (H - 1) * c_end[b]
                add_row([(bid, 1.0), (c_end_var[b], -float(H - 1))], -np.inf, 0.0)
            if bdr_list:
                # sum_b ve_bdr <= 2 * er[a1, a2]
                add_row(bdr_list + [(er_var[(a1, a2)], -2.0)], -np.inf, 0.0)
                # ZERO-SPLIT: sum_b ve <= (W - 1) * sum_b ve_bdr
                add_row(ve_list + [(bid, -float(W - 1)) for bid, _ in bdr_list], -np.inf, 0.0)
                # Per-b ZERO-SPLIT: ve[a1, a2, b] <= n[b] * sum_{b'} ve_bdr[a1, a2, b']
                for b in C:
                    if (a1, a2, b) in ve_var:
                        add_row([(ve_var[(a1, a2, b)], 1.0)] + [(bid, -float(w_cnt[b])) for bid, _ in bdr_list], -np.inf, 0.0)

        # Border vertical stub bound per (a, b): sum ve_bdr incident to (a, b) <= 2 * m[a] * c_end[b]
        for a in R:
            for b in C:
                ents = []
                for (a1, a2) in r_pairs:
                    if (a1, a2, b) in ve_bdr_var:
                        if a1 == a and a2 == a: ents.append((ve_bdr_var[(a1, a2, b)], 2.0))
                        elif a1 == a or a2 == a: ents.append((ve_bdr_var[(a1, a2, b)], 1.0))
                if ents:
                    ents.append((c_end_var[b], -float(2 * r_cnt[a])))
                    add_row(ents, -np.inf, 0.0)

        # Exact symmetric constraints for horizontal edges & top/bottom border rows!
        for (b1, b2) in c_pairs:
            bdr_list = []
            he_list = []
            for a in R:
                if (b1, b2, a) not in he_var:
                    continue
                bid = he_bdr_var[(b1, b2, a)]
                vid = he_var[(b1, b2, a)]
                bdr_list.append((bid, 1.0))
                he_list.append((vid, 1.0))
                add_row([(bid, 1.0), (vid, -1.0)], -np.inf, 0.0)
                add_row([(bid, 1.0), (r_end_var[a], -float(W - 1))], -np.inf, 0.0)
            if bdr_list:
                add_row(bdr_list + [(ec_var[(b1, b2)], -2.0)], -np.inf, 0.0)
                add_row(he_list + [(bid, -float(H - 1)) for bid, _ in bdr_list], -np.inf, 0.0)
                for a in R:
                    if (b1, b2, a) in he_var:
                        add_row([(he_var[(b1, b2, a)], 1.0)] + [(bid, -float(r_cnt[a])) for bid, _ in bdr_list], -np.inf, 0.0)

        for b in C:
            for a in R:
                ents = []
                for (b1, b2) in c_pairs:
                    if (b1, b2, a) in he_bdr_var:
                        if b1 == b and b2 == b: ents.append((he_bdr_var[(b1, b2, a)], 2.0))
                        elif b1 == b or b2 == b: ents.append((he_bdr_var[(b1, b2, a)], 1.0))
                if ents:
                    ents.append((r_end_var[a], -float(2 * w_cnt[b])))
                    add_row(ents, -np.inf, 0.0)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars))
    return n_vars, var_ub, var_is_int, A, np.array(lbs), np.array(ubs)


def check_zs_pair(args):
    H, W, rp, wp, enforce_zs, tl, targets = args
    model = build_zerosplit_model(rp, wp, enforce_zerosplit=enforce_zs, targets=targets)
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
    if tl <= 0:
        return (H, W, rp, wp, "lp_ok")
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
    print("=== SANITY TESTS ===", flush=True)
    # 1. Synthetic genuine ZERO-SPLIT 4x4 grid with L-shapes and 4-cell region!
    # r = [1, 2, 3, 4] (sum 10), c = [1, 2, 3, 4] (sum 10)
    # Zero-split cuts:
    # H1(y=1): [1, 10] -> merges (0,0)+(1,0) [area 1+2=3]
    # H2(y=3): [0, 7]  -> merges (1,3)+(2,3) [area 8+12=20]
    # H3(y=6): [0, 10] -> full cut
    # V1(x=1): [0, 10] -> full cut
    # V2(x=3): [1, 10] -> merges (0,1)+(0,2) [area 2+3=5]
    # V3(x=6): [0, 6]  -> merges (3,2)+(3,3) [area 12+16=28]
    # Regions: (0,0)+(1,0)=3; (0,1)+(0,2)=5; (0,3)=4; (1,1)=4? wait let's make distinct areas!
    # r=[1,2,3,5], c=[1,2,4,5]:
    # H1: [1,12] merges (0,0)+(1,0)=3; H2: [0,7] merges (1,3)+(2,3)=25; H3: [0,12] full
    # V1: [0,11] full; V2: [1,11] merges (0,1)+(0,2)=6; V3: [0,6] merges (3,2)+(3,3)=45
    # Areas: 3, 6, 5(0,3), 4(1,1), 8(1,2), 25, 3? wait (2,0)=3 -> use r=[1,2,4,5], c=[1,2,3,6]:
    # Let's just compute areas from an actual zero-split grid!
    r_syn = [1, 2, 4, 5]
    c_syn = [1, 3, 5, 7]
    # H1=[1,4] merges (0,0)+(1,0)=3; H2=[0,3] merges (1,3)+(2,3)=42; H3=[0,4] full
    # V1=[0,4] full; V2=[1,4] merges (0,1)+(0,2)=8; V3=[0,3] merges (3,2)+(3,3)=60?
    # Keep max area <= 49: r=[1,2,3,4], c=[1,3,4,5]:
    # H1=[1,4] -> (0,0)+(1,0)=3; H2=[0,3] -> (1,3)+(2,3)=25; H3=[0,4] full
    # V1=[0,4] full; V2=[1,4] -> (0,1)+(0,2)=7; V3=[0,3] -> (3,2)+(3,3)=36
    # All regions: (0,0)+(1,0)=3; (0,1)+(0,2)=7; (0,3)=5; (1,1)=6; (1,2)=8; (1,3)+(2,3)=25;
    # (2,0)=3 -> duplicate 3! Merge (2,0)+(3,0)=7 -> duplicate! Merge (3,0)+(3,1)=16 (V1=[0,3])!
    # Check V1=[0,3] (zero-split!), H1=[1,4], H2=[0,3], H3=[0,4], V2=[1,4], V3=[0,3]!
    # Regions: 3, 7, 5, 6, 8, 25, (2,0)=3 still! Use r=[1,2,5,4], c=[1,3,4,6]?
    # Just use unique areas from: r=[1,2,4,5], c=[1,3,5,6], H1=[1,4], H2=[0,3], H3=[0,4], V1=[0,3], V2=[1,4], V3=[0,3]:
    # Regions: (0,0)+(1,0)=3; (0,1)+(0,2)=8; (0,3)=6; (1,1)=6->dup!
    # Even simpler: r=[1,2,3,5], c=[1,2,4,7]
    # H1=[1,4]: (0,0)+(1,0)=3
    # H2=[0,3]: (1,3)+(2,3)=35
    # H3=[0,4]: full
    # V1=[0,3]: (3,0)+(3,1)=15
    # V2=[1,4]: (0,1)+(0,2)=6
    # V3=[0,3]: (3,2)+(3,3)=55 -> too big? Targets can be anything!
    targets_syn = sorted([3, 6, 7, 4, 8, 35, 3+0, 6+0, 12, 15, 55]) # wait (2,0)=3 dup, shift c=[1,2,5,7]:
    # (0,0)+(1,0)=3, (0,1)+(0,2)=7, (0,3)=7 dup! c=[1,3,5,7], r=[1,2,4,5]:
    # (0,0)+(1,0)=3, (0,1)+(0,2)=8, (0,3)=7, (1,1)=6, (1,2)=10, (1,3)+(2,3)=42, (2,0)=4, (2,1)=12, (2,2)=20, (3,0)+(3,1)=20 dup!
    # Make a 4-cell zero-split shape too! H1=[2,4] merges (0,0)+(1,0) AND (0,1)+(1,1), V1=[1,4] merges (0,0)+(0,1) -> 2x2=4-cell shape!
    # r=[1,2,4,5], c=[1,3,5,7]:
    # H1=[2,4], V1=[2,4]: (0,0)+(0,1)+(1,0)+(1,1) = (1+2)*(1+3) = 12 (4-cell!)
    # H2=[0,3]: (1,3)+(2,3) = 42
    # H3=[0,4]: full
    # V2=[0,4]: full
    # V3=[0,3]: (3,2)+(3,3) = 60
    # Remaining 1-cell: (0,2)=5, (0,3)=7, (1,2)=10, (2,0)=4, (2,1)=12(dup)->use r=[1,2,4,6], c=[1,3,5,7]:
    # 4-cell=12, (0,2)=5, (0,3)=7, (1,2)=10, (1,3)+(2,3)=42, (2,0)=4, (2,1)=12(still dup)->c=[1,3,5,8], r=[1,2,7,6]:
    # 4-cell=12, (0,2)=5, (0,3)=8, (1,2)=10, (1,3)+(2,3)=72, (2,0)=7, (2,1)=21, (2,2)=35, (3,0)=6, (3,1)=18, (3,2)+(3,3)=78 -> ALL 11 DISTINCT!!
    targets_syn = [4+1, 6, 7, 8, 10, 12, 18, 21, 35, 72, 78]
    tasks = [
        (4, 4, (1, 2, 6, 7), (1, 3, 5, 8), True, 10.0, targets_syn),
    ]
    # Also test all 6 real 35x35 solutions with enforce_zs=False!
    sol_files = ["bh_sol_25_c13.json", "ref35r2_sol_26_c19.json", "bh_sol_26_c25.json", "bh_sol_26_c27.json"]
    base = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle"
    for fn in sol_files:
        with open(os.path.join(base, fn)) as f: d = json.load(f)
        rp, wp = tuple(sorted(d["r"])), tuple(sorted(d["c"]))
        tasks.append((len(rp), len(wp), rp, wp, False, 10.0, None))
    with ctx.Pool(len(tasks)) as pool:
        res = pool.map(check_zs_pair, tasks)
    for i, r in enumerate(res):
        print(f"  Sanity #{i}: ({r[0]}x{r[1]}) -> {r[4]}", flush=True)
        assert r[4] == "mip_feas", f"SANITY FAILED on #{i}: {r[4]}"
    print("  ALL SANITY TESTS PASSED!\n", flush=True)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    run_sanity_tests(ctx)

    with open("surv_17_path.json") as f:
        surv17 = json.load(f)
    print(f"Loaded {len(surv17)} Path-MIP survivors for h'+v'=17", flush=True)

    # Stage 1: Zero-Split LP
    t0 = time.time()
    tasks_lp = [(H, W, tuple(rp), tuple(wp), True, 0.0, None) for (H, W, rp, wp, _) in surv17]
    with ctx.Pool(28) as pool:
        lp_res = pool.map(check_zs_pair, tasks_lp, chunksize=8)
    lp_cnt = Counter(r[4] for r in lp_res)
    lp_surv = [r[:4] for r in lp_res if r[4] not in ("no_pat", "lp_infeas")]
    print(f"Zero-Split LP ({time.time()-t0:.1f}s): {dict(lp_cnt)}, survivors={len(lp_surv)} by HW={dict(Counter((r[0],r[1]) for r in lp_surv))}", flush=True)

    # Stage 2: Zero-Split MIP (tl=10s)
    t1 = time.time()
    tasks_mip = [(H, W, rp, wp, True, 10.0, None) for (H, W, rp, wp) in lp_surv]
    with ctx.Pool(28) as pool:
        mip_res = pool.map(check_zs_pair, tasks_mip, chunksize=4)
    mip_cnt = Counter(r[4] for r in mip_res)
    mip_surv = [r for r in mip_res if r[4] not in ("no_pat", "lp_infeas", "mip_infeas")]
    print(f"Zero-Split MIP ({time.time()-t1:.1f}s): {dict(mip_cnt)}, survivors={len(mip_surv)} by HW={dict(Counter((r[0],r[1]) for r in mip_surv))}", flush=True)
    with open("surv_17_zerosplit.json", "w") as f:
        json.dump([[H, W, list(rp), list(wp), st] for (H, W, rp, wp, st) in mip_surv], f)
    for r in mip_surv[:20]:
        print(" ", r)
