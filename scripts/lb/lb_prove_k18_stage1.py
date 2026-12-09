"""Stage 1 Exact K >= 18 Prover: Compact Zero-Split + Spanning-Forest + Border-Reflex MILP
with Explicit Outer-Border-Pair Branching (r_end, c_end fixed to exact constants!).

100% mathematically sound (every constraint verified against genuine zero-split grids):
  1. Compact v5 pattern set (sizes 1, 2, 3 + z_T for >=4 cells -> only ~250 vars, 1-3ms LP!)
  2. Spanning-forest LB: sum(ve_z) + sum(he_z) >= sum(u) - sum(z)
  3. Exact Zero-Split Border-Reflex Theorem (sound even with holes):
       sum(ve_bdr) >= max(4, 9 - n_1),  sum(he_bdr) >= max(4, 9 - n_1)
       sum(ve_bdr) >= sum(x_L3) + sum_{p in {37,41,43,47}} z_p
       sum(he_bdr) >= sum(x_L3) + sum_{p in {37,41,43,47}} z_p
  4. Exact Outer-Border-Pair Branching:
     For each unordered pair (rp, wp), branches over ALL valid unordered pairs of
     border row heights {rb1, rb2} and border column widths {cb1, cb2}, fixing r_end[a]
     and c_end[b] to exact integers in {0, 1, 2}. Eliminates all non-border ve_bdr/he_bdr
     variables and immediately kills border pairs that cannot support L_lb border merges!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import itertools
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
import numpy as np
from scipy.sparse import csc_matrix

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
import scipy.optimize._highspy._core as hc

INF = 1e30


def solve_highs_feas(A_csc, lbs, ubs, var_ub, var_is_int, lp_only=False, time_limit=5.0):
    n_row, n_col = A_csc.shape
    lp = hc.HighsLp()
    lp.num_col_ = int(n_col)
    lp.num_row_ = int(n_row)
    lp.col_cost_ = np.zeros(n_col, dtype=np.float64)
    lp.col_lower_ = np.zeros(n_col, dtype=np.float64)
    lp.col_upper_ = np.ascontiguousarray(var_ub, dtype=np.float64)
    lp.row_lower_ = np.ascontiguousarray(lbs, dtype=np.float64)
    lp.row_upper_ = np.ascontiguousarray(ubs, dtype=np.float64)
    lp.sense_ = hc.ObjSense.kMinimize
    if not lp_only:
        lp.integrality_ = [hc.HighsVarType.kInteger if v else hc.HighsVarType.kContinuous for v in var_is_int]
    lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = int(n_col)
    lp.a_matrix_.num_row_ = int(n_row)
    lp.a_matrix_.start_ = np.ascontiguousarray(A_csc.indptr, dtype=np.int32)
    lp.a_matrix_.index_ = np.ascontiguousarray(A_csc.indices, dtype=np.int32)
    lp.a_matrix_.value_ = np.ascontiguousarray(A_csc.data, dtype=np.float64)

    h = hc._Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(time_limit))
    if not lp_only:
        h.setOptionValue("mip_max_improving_sols", 1)
    h.passModel(lp)
    h.run()
    st = h.getModelStatus()
    if st == hc.HighsModelStatus.kInfeasible:
        return "infeas"
    if st in (hc.HighsModelStatus.kOptimal, hc.HighsModelStatus.kSolutionLimit):
        return "feas"
    return f"other({st})"


def build_compact_zs_model(rp, wp, fixed_r_end=None, fixed_c_end=None, enforce_zerosplit=True, targets=None):
    """
    Build compact zero-split + spanning-forest + Border-Reflex model.
    If fixed_r_end / fixed_c_end are dicts mapping value -> count in {0, 1, 2},
    fixes r_end and c_end to those exact constants!
    """
    if targets is None:
        targets = list(range(1, 50))
    is_full49 = (targets == list(range(1, 50)))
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
    M, area, delta, all_areas = [], [], [], []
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

    # Fast combinatorial border-capacity pre-check before building matrix!
    if enforce_zerosplit and is_full49 and fixed_c_end is not None and fixed_r_end is not None:
        n_1 = r_cnt.get(1, 0) + w_cnt.get(1, 0)
        L_const = max(4, 9 - n_1)
        # Count max possible vertical border merges on fixed_c_end
        max_vb = 0
        for b, cb in fixed_c_end.items():
            if cb <= 0: continue
            # At most (H-1) adjacent row pairs per border column, and only if min2_r * b <= 49
            # Actually count max adjacent pairs of rows with (a1+a2)*b <= 49 (bounded by sum of rows with a*b < 49)
            usable_rows = sum(r_cnt[a] for a in R if (a + r_min1) * b <= 49)
            max_vb += cb * max(0, min(H - 1, usable_rows - 1))
        if max_vb < L_const:
            return None
        max_hb = 0
        for a, ra in fixed_r_end.items():
            if ra <= 0: continue
            usable_cols = sum(w_cnt[b] for b in C if a * (b + w_min1) <= 49)
            max_hb += ra * max(0, min(W - 1, usable_cols - 1))
        if max_hb < L_const:
            return None

    def rkey(a1, a2): return (a1, a2) if a1 <= a2 else (a2, a1)
    def ckey(b1, b2): return (b1, b2) if b1 <= b2 else (b2, b1)

    pats_by_T = {T: [] for T in targets}
    seen_sig = {T: set() for T in targets}

    def add_pat(T, cells, hedges, vedges, reflex=0):
        if T not in t_set: return
        sig = (tuple(sorted(cells)), tuple(sorted(hedges)), tuple(sorted(vedges)), int(reflex))
        if sig not in seen_sig[T]:
            seen_sig[T].add(sig)
            pats_by_T[T].append(sig)

    for t, (a, b) in enumerate(types):
        add_pat(a * b, (t,), (), (), 0)
    for a in R:
        for (b1, b2) in c_pairs:
            ar = a * (b1 + b2)
            if ar <= max_T:
                add_pat(ar, (type_idx[(a, b1)], type_idx[(a, b2)]), ((a, b1, b2),), (), 0)
    for b in C:
        for (a1, a2) in r_pairs:
            ar = (a1 + a2) * b
            if ar <= max_T:
                add_pat(ar, (type_idx[(a1, b)], type_idx[(a2, b)]), (), ((b, a1, a2),), 0)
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
                            ((a, *ckey(b1, b2)), (a, *ckey(b2, b3))), (), 0)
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
                            (), ((b, *rkey(a1, a2)), (b, *rkey(a2, a3))), 0)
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
                        add_pat(ar, (type_idx[(a1, b1)], type_idx[(a1, b2)], type_idx[(a2, b1)]), (he,), (ve,), 1)

    var_ub, var_is_int = [], []
    rows, cols, vals, lbs, ubs = [], [], [], [], []

    def add_row(entries, lb, ub):
        r_idx = len(lbs)
        for c_idx, v in entries:
            rows.append(r_idx); cols.append(c_idx); vals.append(v)
        lbs.append(lb); ubs.append(ub)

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

    r_end_var = {}
    for a in R:
        vid = len(var_ub)
        ubv = float(fixed_r_end[a]) if fixed_r_end is not None else float(min(2, r_cnt[a]))
        var_ub.append(ubv); var_is_int.append(1)
        r_end_var[a] = vid
        if fixed_r_end is not None and fixed_r_end[a] > 0:
            add_row([(vid, 1.0)], float(fixed_r_end[a]), float(fixed_r_end[a]))

    c_end_var = {}
    for b in C:
        vid = len(var_ub)
        ubv = float(fixed_c_end[b]) if fixed_c_end is not None else float(min(2, w_cnt[b]))
        var_ub.append(ubv); var_is_int.append(1)
        c_end_var[b] = vid
        if fixed_c_end is not None and fixed_c_end[b] > 0:
            add_row([(vid, 1.0)], float(fixed_c_end[b]), float(fixed_c_end[b]))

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
            if ents: add_row(ents, -INF, float(sum(r_cnt[a] for a in S) - 1))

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
            if ents: add_row(ents, -INF, float(sum(w_cnt[b] for b in S) - 1))

    x_vars_by_T = {T: [] for T in targets}
    x_reflex_vars = []
    x_uses_by_type = [[] for _ in range(n_types)]
    h_edge_uses, v_edge_uses = {}, {}
    for T in targets:
        for (cells, hedges, vedges, reflex) in pats_by_T[T]:
            vid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            if reflex > 0: x_reflex_vars.append((vid, float(reflex)))
            for t, cnt in Counter(cells).items(): x_uses_by_type[t].append((vid, cnt))
            for he, cnt in Counter(hedges).items(): h_edge_uses.setdefault(he, []).append((vid, cnt))
            for ve, cnt in Counter(vedges).items(): v_edge_uses.setdefault(ve, []).append((vid, cnt))

    z_var, u_vars_by_T = {}, {}
    u_uses_by_type = [[] for _ in range(n_types)]
    for T in targets:
        if T < min_4_area: continue
        feas_t = [t for t in range(n_types) if area[t] + delta[t] + 2 <= T]
        if not feas_t or sum(M[t] for t in feas_t) < 4 or sum(M[t] * area[t] for t in feas_t) < T:
            continue
        zid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
        z_var[T] = zid
        u_map = {}
        for t in feas_t:
            uid = len(var_ub)
            ub_val = min(M[t], T // area[t])
            var_ub.append(float(ub_val)); var_is_int.append(1)
            u_map[t] = (uid, ub_val)
            u_uses_by_type[t].append(uid)
        u_vars_by_T[T] = u_map

    ve_var, ve_z_var, ve_bdr_var = {}, {}, {}
    for (a1, a2) in r_pairs:
        for b in C:
            if (a1 + a2) * b > max_T: continue
            vid = len(var_ub); var_ub.append(float(w_cnt[b] * (H - 1))); var_is_int.append(1)
            ve_var[(a1, a2, b)] = vid
            t1, t2 = type_idx[(a1, b)], type_idx[(a2, b)]
            if any((a1 + a2) * b <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items()):
                vzid = len(var_ub); var_ub.append(float(w_cnt[b] * (H - 1))); var_is_int.append(1)
                ve_z_var[(a1, a2, b)] = vzid
            if enforce_zerosplit:
                if fixed_c_end is None or fixed_c_end[b] > 0:
                    bid = len(var_ub)
                    ub_b = float((fixed_c_end[b] if fixed_c_end is not None else 2) * (H - 1))
                    var_ub.append(ub_b); var_is_int.append(1)
                    ve_bdr_var[(a1, a2, b)] = bid

    he_var, he_z_var, he_bdr_var = {}, {}, {}
    for (b1, b2) in c_pairs:
        for a in R:
            if a * (b1 + b2) > max_T: continue
            vid = len(var_ub); var_ub.append(float(r_cnt[a] * (W - 1))); var_is_int.append(1)
            he_var[(b1, b2, a)] = vid
            t1, t2 = type_idx[(a, b1)], type_idx[(a, b2)]
            if any(a * (b1 + b2) <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items()):
                hzid = len(var_ub); var_ub.append(float(r_cnt[a] * (W - 1))); var_is_int.append(1)
                he_z_var[(b1, b2, a)] = hzid
            if enforce_zerosplit:
                if fixed_r_end is None or fixed_r_end[a] > 0:
                    bid = len(var_ub)
                    ub_b = float((fixed_r_end[a] if fixed_r_end is not None else 2) * (W - 1))
                    var_ub.append(ub_b); var_is_int.append(1)
                    he_bdr_var[(b1, b2, a)] = bid

    n_vars = len(var_ub)

    for T in targets:
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var: ents.append((z_var[T], 1.0))
        if not ents: return None
        add_row(ents, 1.0, 1.0)
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]: ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    for (a1, a2) in r_pairs:
        line_ve = []
        for b in C:
            if (a1, a2, b) not in ve_var: continue
            vid = ve_var[(a1, a2, b)]
            line_ve.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in v_edge_uses.get((b, a1, a2), []): ents.append((xid, -float(cnt)))
            if (a1, a2, b) in ve_z_var: ents.append((ve_z_var[(a1, a2, b)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (er_var[(a1, a2)], -float(w_cnt[b]))], -INF, 0.0)
        if line_ve:
            add_row(line_ve + [(er_var[(a1, a2)], -float(W - 1))], -INF, 0.0)

    for (b1, b2) in c_pairs:
        line_he = []
        for a in R:
            if (b1, b2, a) not in he_var: continue
            vid = he_var[(b1, b2, a)]
            line_he.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in h_edge_uses.get((a, b1, b2), []): ents.append((xid, -float(cnt)))
            if (b1, b2, a) in he_z_var: ents.append((he_z_var[(b1, b2, a)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (ec_var[(b1, b2)], -float(r_cnt[a]))], -INF, 0.0)
        if line_he:
            add_row(line_he + [(ec_var[(b1, b2)], -float(H - 1))], -INF, 0.0)

    for t, (a, b) in enumerate(types):
        v_ents = []
        for (a1, a2) in r_pairs:
            if (a1, a2, b) in ve_z_var:
                if a1 == a and a2 == a: v_ents.append((ve_z_var[(a1, a2, b)], 2.0))
                elif a1 == a or a2 == a: v_ents.append((ve_z_var[(a1, a2, b)], 1.0))
        if v_ents:
            for uid in u_uses_by_type[t]: v_ents.append((uid, -2.0))
            add_row(v_ents, -INF, 0.0)
        h_ents = []
        for (b1, b2) in c_pairs:
            if (b1, b2, a) in he_z_var:
                if b1 == b and b2 == b: h_ents.append((he_z_var[(b1, b2, a)], 2.0))
                elif b1 == b or b2 == b: h_ents.append((he_z_var[(b1, b2, a)], 1.0))
        if h_ents:
            for uid in u_uses_by_type[t]: h_ents.append((uid, -2.0))
            add_row(h_ents, -INF, 0.0)

    # Spanning-forest LB (100% sound!)
    if z_var:
        sf_ents = [(vz, 1.0) for vz in ve_z_var.values()] + [(hz, 1.0) for hz in he_z_var.values()]
        for T, u_map in u_vars_by_T.items():
            for uid, _ in u_map.values(): sf_ents.append((uid, -1.0))
            sf_ents.append((z_var[T], 1.0))
        add_row(sf_ents, 0.0, INF)

    nbrs = [[t2 for t2, (a2, b2) in enumerate(types) if t2 != t and (a2 == a or b2 == b)]
            for t, (a, b) in enumerate(types)]
    for T, zid in z_var.items():
        u_map = u_vars_by_T[T]
        add_row([(uid, 1.0) for uid, _ in u_map.values()] + [(zid, -4.0)], 0.0, INF)
        add_row([(uid, float(area[t])) for t, (uid, _) in u_map.items()] + [(zid, -float(T))], 0.0, 0.0)
        for t, (uid, ub_val) in u_map.items():
            add_row([(uid, 1.0), (zid, -float(ub_val))], -INF, 0.0)
        for t, (uid, _) in u_map.items():
            if 2 * area[t] > T:
                ents = [(uid, 1.0)] + [(u_map[t2][0], -1.0) for t2 in nbrs[t] if t2 in u_map]
                add_row(ents, -INF, 0.0)

    if enforce_zerosplit:
        for (a1, a2) in r_pairs:
            bdr_list, ve_list = [], []
            for b in C:
                if (a1, a2, b) not in ve_var: continue
                vid = ve_var[(a1, a2, b)]
                ve_list.append((vid, 1.0))
                if (a1, a2, b) in ve_bdr_var:
                    bid = ve_bdr_var[(a1, a2, b)]
                    bdr_list.append((bid, 1.0))
                    add_row([(bid, 1.0), (vid, -1.0)], -INF, 0.0)
                    add_row([(bid, 1.0), (c_end_var[b], -float(H - 1))], -INF, 0.0)
            if ve_list:
                if not bdr_list:
                    # NO border column can merge (a1, a2) -> ALL ve[(a1, a2, b)] MUST be 0!
                    for vid, _ in ve_list:
                        add_row([(vid, 1.0)], 0.0, 0.0)
                else:
                    add_row(bdr_list + [(er_var[(a1, a2)], -2.0)], -INF, 0.0)
                    add_row(ve_list + [(bid, -float(W - 1)) for bid, _ in bdr_list], -INF, 0.0)
                    for b in C:
                        if (a1, a2, b) in ve_var:
                            add_row([(ve_var[(a1, a2, b)], 1.0)] + [(bid, -float(w_cnt[b])) for bid, _ in bdr_list], -INF, 0.0)

        for a in R:
            for b in C:
                ents = []
                for (a1, a2) in r_pairs:
                    if (a1, a2, b) in ve_bdr_var:
                        if a1 == a and a2 == a: ents.append((ve_bdr_var[(a1, a2, b)], 2.0))
                        elif a1 == a or a2 == a: ents.append((ve_bdr_var[(a1, a2, b)], 1.0))
                if ents:
                    ents.append((c_end_var[b], -float(2 * r_cnt[a])))
                    add_row(ents, -INF, 0.0)

        for (b1, b2) in c_pairs:
            bdr_list, he_list = [], []
            for a in R:
                if (b1, b2, a) not in he_var: continue
                vid = he_var[(b1, b2, a)]
                he_list.append((vid, 1.0))
                if (b1, b2, a) in he_bdr_var:
                    bid = he_bdr_var[(b1, b2, a)]
                    bdr_list.append((bid, 1.0))
                    add_row([(bid, 1.0), (vid, -1.0)], -INF, 0.0)
                    add_row([(bid, 1.0), (r_end_var[a], -float(W - 1))], -INF, 0.0)
            if he_list:
                if not bdr_list:
                    for vid, _ in he_list:
                        add_row([(vid, 1.0)], 0.0, 0.0)
                else:
                    add_row(bdr_list + [(ec_var[(b1, b2)], -2.0)], -INF, 0.0)
                    add_row(he_list + [(bid, -float(H - 1)) for bid, _ in bdr_list], -INF, 0.0)
                    for a in R:
                        if (b1, b2, a) in he_var:
                            add_row([(he_var[(b1, b2, a)], 1.0)] + [(bid, -float(r_cnt[a])) for bid, _ in bdr_list], -INF, 0.0)

        for b in C:
            for a in R:
                ents = []
                for (b1, b2) in c_pairs:
                    if (b1, b2, a) in he_bdr_var:
                        if b1 == b and b2 == b: ents.append((he_bdr_var[(b1, b2, a)], 2.0))
                        elif b1 == b or b2 == b: ents.append((he_bdr_var[(b1, b2, a)], 1.0))
                if ents:
                    ents.append((r_end_var[a], -float(2 * w_cnt[b])))
                    add_row(ents, -INF, 0.0)

        # Border-Reflex Theorem (100% sound even with holes!)
        all_ve_bdr = [(bid, 1.0) for bid in ve_bdr_var.values()]
        all_he_bdr = [(bid, 1.0) for bid in he_bdr_var.values()]
        if not all_ve_bdr or not all_he_bdr:
            return None
        l_lb_neg = [(vid, -w) for vid, w in x_reflex_vars]
        if is_full49:
            for p in (37, 41, 43, 47):
                if p in z_var: l_lb_neg.append((z_var[p], -1.0))
        if l_lb_neg:
            add_row(all_ve_bdr + l_lb_neg, 0.0, INF)
            add_row(all_he_bdr + l_lb_neg, 0.0, INF)
        if is_full49:
            n_1 = r_cnt.get(1, 0) + w_cnt.get(1, 0)
            L_const = max(4, 9 - n_1)
            add_row(all_ve_bdr, float(L_const), INF)
            add_row(all_he_bdr, float(L_const), INF)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars), dtype=np.float64)
    return A, np.array(lbs, dtype=np.float64), np.array(ubs, dtype=np.float64), np.array(var_ub, dtype=np.float64), var_is_int


def check_pair_border_branch(args):
    """Test ALL valid unordered outer-border pairs (rb1, rb2) x (cb1, cb2) for one (H, W, rp, wp)."""
    idx, H, W, rp, wp, mip_tl = args
    r_cnt = Counter(rp); w_cnt = Counter(wp)
    R = sorted(r_cnt.keys()); C = sorted(w_cnt.keys())

    r_bdr_opts = [(R[i], R[j]) for i in range(len(R)) for j in range(i, len(R)) if not (i == j and r_cnt[R[i]] < 2)]
    c_bdr_opts = [(C[i], C[j]) for i in range(len(C)) for j in range(i, len(C)) if not (i == j and w_cnt[C[i]] < 2)]

    surv_borders = []
    n_tot = len(r_bdr_opts) * len(c_bdr_opts)
    n_lp_ok = 0
    for (r1, r2) in r_bdr_opts:
        fr = {a: 0 for a in R}
        fr[r1] += 1; fr[r2] += 1
        for (c1, c2) in c_bdr_opts:
            fc = {b: 0 for b in C}
            fc[c1] += 1; fc[c2] += 1
            m = build_compact_zs_model(rp, wp, fixed_r_end=fr, fixed_c_end=fc, enforce_zerosplit=True)
            if m is None:
                continue
            A, lbs, ubs, vub, vint = m
            st_lp = solve_highs_feas(A, lbs, ubs, vub, vint, lp_only=True, time_limit=2.0)
            if st_lp == "infeas":
                continue
            n_lp_ok += 1
            st_mip = solve_highs_feas(A, lbs, ubs, vub, vint, lp_only=False, time_limit=mip_tl)
            if st_mip != "infeas":
                surv_borders.append(((r1, r2), (c1, c2), st_mip))
    return idx, H, W, rp, wp, n_tot, n_lp_ok, surv_borders


def run_sanity_tests():
    print("=== STAGE 1 K>=18 SANITY TESTS ===", flush=True)
    # 1. Synthetic genuine zero-split 4x4 grid: r=[1,2,7,6] (borders {1,6}), c=[1,3,5,8] (borders {1,8})
    targets_syn = [5, 6, 7, 8, 10, 12, 18, 21, 35, 72, 78]
    rp, wp = (1, 2, 6, 7), (1, 3, 5, 8)
    fr = {1: 1, 2: 0, 6: 1, 7: 0}
    fc = {1: 1, 3: 0, 5: 0, 8: 1}
    m = build_compact_zs_model(rp, wp, fixed_r_end=fr, fixed_c_end=fc, enforce_zerosplit=True, targets=targets_syn)
    assert m is not None
    st = solve_highs_feas(*m, lp_only=False, time_limit=5.0)
    print(f"  Sanity #0 (4x4 zero-split exact borders): {st}", flush=True)
    assert st == "feas", f"SANITY #0 FAILED: {st}"

    # 2. Real 23-cut Champion A (13x10, borders r={1,2}, c={2,2}) with enforce_zerosplit=False
    p23 = os.path.join(REPO, "solutions", "23_cuts", "sol23_5_13x10_0H2V_x12_y33.json")
    with open(p23) as f:
        d = json.load(f)
    rp2, wp2 = tuple(sorted(d["r"])), tuple(sorted(d["c"]))
    fr2 = {a: 0 for a in set(rp2)}; fr2[d["r"][0]] += 1; fr2[d["r"][-1]] += 1
    fc2 = {b: 0 for b in set(wp2)}; fc2[d["c"][0]] += 1; fc2[d["c"][-1]] += 1
    m2 = build_compact_zs_model(rp2, wp2, fixed_r_end=fr2, fixed_c_end=fc2, enforce_zerosplit=False)
    st2 = solve_highs_feas(*m2, lp_only=False, time_limit=5.0)
    print(f"  Sanity #1 (23-cut 13x10 exact borders, zs=False): {st2}", flush=True)
    assert st2 == "feas", f"SANITY #1 FAILED: {st2}"
    print("  ALL SANITY TESTS PASSED 100%!\n", flush=True)


if __name__ == "__main__":
    run_sanity_tests()
    surv_path = os.path.join(REPO, "solutions", "lb_survivors", "surv_17_v8.json")
    with open(surv_path) as f:
        surv = json.load(f)
    mip_tl = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    print(f"Loaded {len(surv)} v8 survivors. Running Border-Pair Exact Branching (mip_tl={mip_tl}s, {n_w} cores)...", flush=True)

    tasks = [(i, H, W, tuple(rp), tuple(wp), mip_tl) for i, (H, W, rp, wp, _) in enumerate(surv)]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    survivors_out = []
    tot_bdr, tot_lp, tot_surv_bdr = 0, 0, 0
    done = 0
    with ctx.Pool(n_w) as pool:
        for res in pool.imap_unordered(check_pair_border_branch, tasks, chunksize=1):
            idx, H, W, rp, wp, nb, nlp, sb = res
            done += 1
            tot_bdr += nb; tot_lp += nlp; tot_surv_bdr += len(sb)
            if sb:
                survivors_out.append([H, W, list(rp), list(wp), sb])
            if done % 50 == 0 or done == len(tasks):
                print(f"[{done:3d}/{len(tasks)}] ({time.time()-t0:.1f}s) pairs_surv={len(survivors_out)} | bdr_tot={tot_bdr:,} lp_ok={tot_lp:,} bdr_surv={tot_surv_bdr:,}", flush=True)

    by_hw = Counter((x[0], x[1]) for x in survivors_out)
    print(f"\nSTAGE 1 COMPLETE in {time.time()-t0:.1f}s: {len(surv)} -> {len(survivors_out)} surviving pairs! By HW: {dict(by_hw)}", flush=True)
    out_p = os.path.join(REPO, "solutions", "lb_survivors", "surv_17_stage1_bdr.json")
    with open(out_p, "w") as f:
        json.dump(survivors_out, f)
    print(f"Saved -> {out_p}", flush=True)
