"""Phase 0 Pilot 3: Proven Lower Bound K >= 18 Gate (lb_prove_v8_euler).
Upgrades lb_prove_v5_zerosplit with 3 100%-sound missing constraints:
  1. Spanning-forest LB: sum(ve_z) + sum(he_z) >= sum(u) - sum(z)
  2. Exact Zero-Split Border-Reflex Theorem (100% sound even with holes):
       sum(ve_bdr) >= L_lb  AND  sum(he_bdr) >= L_lb
     where L_lb = sum(x_L3) + sum(x_L4) + sum_{p in {37,41,43,47}} z_p,
     AND unconditionally sum(ve_bdr), sum(he_bdr) >= max(4, 9 - n_1) for 1..49!
  3. Complete Zero-Split 4-Cell Enumeration (1x4, 4x1, 2x2, L4; T4 and Z4 strictly
     impossible at s=0 by Theorem 2), pushing z_T up to >= 5 cells!
Runs a 10-minute pilot on the 681 survivors from surv_17_zerosplit.json.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import itertools
import json
import multiprocessing as mp
import time
from collections import Counter
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import milp, LinearConstraint, Bounds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2_DIR = os.path.dirname(os.path.abspath(__file__))


def build_zerosplit_v8_model(rp, wp, enforce_zerosplit=True, targets=None):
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
    min_z_cells = 5 if enforce_zerosplit else 4
    min_z_area = sum(all_areas[:min_z_cells]) if len(all_areas) >= min_z_cells else max_T + 1
    n_types = len(types)

    r_pairs = [(R[i], R[j]) for i in range(len(R)) for j in range(i, len(R)) if not (i == j and r_cnt[R[i]] < 2)]
    c_pairs = [(C[i], C[j]) for i in range(len(C)) for j in range(i, len(C)) if not (i == j and w_cnt[C[i]] < 2)]

    def rkey(a1, a2): return (a1, a2) if a1 <= a2 else (a2, a1)
    def ckey(b1, b2): return (b1, b2) if b1 <= b2 else (b2, b1)

    pats_by_T = {T: [] for T in targets}
    seen_sig = {T: set() for T in targets}

    # Each pattern stores (cells, hedges, vedges, reflex)
    def add_pat(T, cells, hedges, vedges, reflex=0):
        if T not in t_set:
            return
        sig = (tuple(sorted(cells)), tuple(sorted(hedges)), tuple(sorted(vedges)), int(reflex))
        if sig not in seen_sig[T]:
            seen_sig[T].add(sig)
            pats_by_T[T].append(sig)

    # Size 1
    for t, (a, b) in enumerate(types):
        add_pat(a * b, (t,), (), (), 0)
    # Size 2 H & V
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
                            ((a, *ckey(b1, b2)), (a, *ckey(b2, b3))), (), 0)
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
                            (), ((b, *rkey(a1, a2)), (b, *rkey(a2, a3))), 0)
    # Size 3 L-tromino (reflex = 1)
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

    # Complete Zero-Split Size 4 Patterns (1x4, 4x1, 2x2, L4) when enforce_zerosplit=True!
    if enforce_zerosplit:
        # 1x4 H
        for a in R:
            for b1 in C:
                if a * b1 >= max_T: break
                for b2 in C:
                    if a * (b1 + b2) >= max_T: break
                    for b3 in C:
                        if a * (b1 + b2 + b3) >= max_T: break
                        for b4 in C:
                            ar = a * (b1 + b2 + b3 + b4)
                            if ar > max_T: break
                            if (b1, b2, b3, b4) > (b4, b3, b2, b1): continue
                            mc = Counter((b1, b2, b3, b4))
                            if any(cnt > w_cnt[k] for k, cnt in mc.items()): continue
                            add_pat(ar,
                                    (type_idx[(a, b1)], type_idx[(a, b2)], type_idx[(a, b3)], type_idx[(a, b4)]),
                                    ((a, *ckey(b1, b2)), (a, *ckey(b2, b3)), (a, *ckey(b3, b4))), (), 0)
        # 4x1 V
        for b in C:
            for a1 in R:
                if a1 * b >= max_T: break
                for a2 in R:
                    if (a1 + a2) * b >= max_T: break
                    for a3 in R:
                        if (a1 + a2 + a3) * b >= max_T: break
                        for a4 in R:
                            ar = (a1 + a2 + a3 + a4) * b
                            if ar > max_T: break
                            if (a1, a2, a3, a4) > (a4, a3, a2, a1): continue
                            mc = Counter((a1, a2, a3, a4))
                            if any(cnt > r_cnt[k] for k, cnt in mc.items()): continue
                            add_pat(ar,
                                    (type_idx[(a1, b)], type_idx[(a2, b)], type_idx[(a3, b)], type_idx[(a4, b)]),
                                    (), ((b, *rkey(a1, a2)), (b, *rkey(a2, a3)), (b, *rkey(a3, a4))), 0)
        # 2x2 rect (reflex = 0)
        for (a1, a2) in r_pairs:
            for (b1, b2) in c_pairs:
                ar = (a1 + a2) * (b1 + b2)
                if ar <= max_T:
                    add_pat(ar,
                            (type_idx[(a1, b1)], type_idx[(a1, b2)], type_idx[(a2, b1)], type_idx[(a2, b2)]),
                            ((a1, b1, b2), (a2, b1, b2)),
                            ((b1, a1, a2), (b2, a1, a2)), 0)
        # L4 horizontal-arm (3 in row a1: b1-b2-b3, plus (a2, b1)) -> reflex = 1
        for a1 in R:
            for a2 in R:
                if a2 == a1 and r_cnt[a1] < 2: continue
                for b1 in C:
                    base_ar = (a1 + a2) * b1
                    if base_ar >= max_T: break
                    for b2 in C:
                        ar2 = base_ar + a1 * b2
                        if ar2 >= max_T: break
                        for b3 in C:
                            ar = ar2 + a1 * b3
                            if ar > max_T: break
                            mc = Counter((b1, b2, b3))
                            if any(cnt > w_cnt[k] for k, cnt in mc.items()): continue
                            add_pat(ar,
                                    (type_idx[(a1, b1)], type_idx[(a1, b2)], type_idx[(a1, b3)], type_idx[(a2, b1)]),
                                    ((a1, *ckey(b1, b2)), (a1, *ckey(b2, b3))),
                                    ((b1, *rkey(a1, a2)),), 1)
        # L4 vertical-arm (3 in col b1: a1-a2-a3, plus (a1, b2)) -> reflex = 1
        for b1 in C:
            for b2 in C:
                if b2 == b1 and w_cnt[b1] < 2: continue
                for a1 in R:
                    base_ar = a1 * (b1 + b2)
                    if base_ar >= max_T: break
                    for a2 in R:
                        ar2 = base_ar + a2 * b1
                        if ar2 >= max_T: break
                        for a3 in R:
                            ar = ar2 + a3 * b1
                            if ar > max_T: break
                            mc = Counter((a1, a2, a3))
                            if any(cnt > r_cnt[k] for k, cnt in mc.items()): continue
                            add_pat(ar,
                                    (type_idx[(a1, b1)], type_idx[(a2, b1)], type_idx[(a3, b1)], type_idx[(a1, b2)]),
                                    ((a1, *ckey(b1, b2)),),
                                    ((b1, *rkey(a1, a2)), (b1, *rkey(a2, a3))), 1)

    var_ub = []
    var_is_int = []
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
        var_ub.append(float(min(2, r_cnt[a]))); var_is_int.append(1)
        r_end_var[a] = vid
    c_end_var = {}
    for b in C:
        vid = len(var_ub)
        var_ub.append(float(min(2, w_cnt[b]))); var_is_int.append(1)
        c_end_var[b] = vid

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

    x_vars_by_T = {T: [] for T in targets}
    x_reflex_vars = []
    x_uses_by_type = [[] for _ in range(n_types)]
    h_edge_uses = {}
    v_edge_uses = {}
    for T in targets:
        for (cells, hedges, vedges, reflex) in pats_by_T[T]:
            vid = len(var_ub)
            var_ub.append(1.0); var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            if reflex > 0:
                x_reflex_vars.append((vid, float(reflex)))
            for t, cnt in Counter(cells).items():
                x_uses_by_type[t].append((vid, cnt))
            for he, cnt in Counter(hedges).items():
                h_edge_uses.setdefault(he, []).append((vid, cnt))
            for ve, cnt in Counter(vedges).items():
                v_edge_uses.setdefault(ve, []).append((vid, cnt))

    z_var = {}
    u_vars_by_T = {}
    u_uses_by_type = [[] for _ in range(n_types)]
    for T in targets:
        if T < min_z_area: continue
        feas_t = [t for t in range(n_types) if area[t] + delta[t] + (min_z_cells - 2) <= T]
        if not feas_t or sum(M[t] for t in feas_t) < min_z_cells or sum(M[t] * area[t] for t in feas_t) < T:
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
                bid = len(var_ub); var_ub.append(float(2 * (H - 1))); var_is_int.append(1)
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
                bid = len(var_ub); var_ub.append(float(2 * (W - 1))); var_is_int.append(1)
                he_bdr_var[(b1, b2, a)] = bid

    n_vars = len(var_ub)

    # C1 & C2
    for T in targets:
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var: ents.append((z_var[T], 1.0))
        if not ents: return None
        add_row(ents, 1.0, 1.0)
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]: ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    # C3: edge accounting & capacities
    for (a1, a2) in r_pairs:
        line_ve = []
        for b in C:
            if (a1, a2, b) not in ve_var: continue
            vid = ve_var[(a1, a2, b)]
            line_ve.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in v_edge_uses.get((b, a1, a2), []):
                ents.append((xid, -float(cnt)))
            if (a1, a2, b) in ve_z_var:
                ents.append((ve_z_var[(a1, a2, b)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (er_var[(a1, a2)], -float(w_cnt[b]))], -np.inf, 0.0)
        if line_ve:
            add_row(line_ve + [(er_var[(a1, a2)], -float(W - 1))], -np.inf, 0.0)

    for (b1, b2) in c_pairs:
        line_he = []
        for a in R:
            if (b1, b2, a) not in he_var: continue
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

    # C3b: stub bounds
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

    # NEW CONSTRAINT #1: Spanning-forest lower bound on z_T edges!
    # sum(ve_z) + sum(he_z) - sum(u) + sum(z) >= 0
    if z_var:
        sf_ents = [(vz, 1.0) for vz in ve_z_var.values()] + [(hz, 1.0) for hz in he_z_var.values()]
        for T, u_map in u_vars_by_T.items():
            for uid, _ in u_map.values():
                sf_ents.append((uid, -1.0))
            sf_ents.append((z_var[T], 1.0))
        add_row(sf_ents, 0.0, np.inf)

    # C4: z_T / u_{T,t} constraints (with min_z_cells = 5 when enforce_zerosplit!)
    nbrs = [[t2 for t2, (a2, b2) in enumerate(types) if t2 != t and (a2 == a or b2 == b)]
            for t, (a, b) in enumerate(types)]
    for T, zid in z_var.items():
        u_map = u_vars_by_T[T]
        add_row([(uid, 1.0) for uid, _ in u_map.values()] + [(zid, -float(min_z_cells))], 0.0, np.inf)
        add_row([(uid, float(area[t])) for t, (uid, _) in u_map.items()] + [(zid, -float(T))], 0.0, 0.0)
        for t, (uid, ub_val) in u_map.items():
            add_row([(uid, 1.0), (zid, -float(ub_val))], -np.inf, 0.0)
        for t, (uid, _) in u_map.items():
            if 2 * area[t] > T:
                ents = [(uid, 1.0)] + [(u_map[t2][0], -1.0) for t2 in nbrs[t] if t2 in u_map]
                add_row(ents, -np.inf, 0.0)

    # C5: Zero-split border constraints + NEW CONSTRAINT #2 (Exact Zero-Split Border-Reflex Theorem!)
    if enforce_zerosplit:
        for (a1, a2) in r_pairs:
            bdr_list, ve_list = [], []
            for b in C:
                if (a1, a2, b) not in ve_var: continue
                bid, vid = ve_bdr_var[(a1, a2, b)], ve_var[(a1, a2, b)]
                bdr_list.append((bid, 1.0)); ve_list.append((vid, 1.0))
                add_row([(bid, 1.0), (vid, -1.0)], -np.inf, 0.0)
                add_row([(bid, 1.0), (c_end_var[b], -float(H - 1))], -np.inf, 0.0)
            if bdr_list:
                add_row(bdr_list + [(er_var[(a1, a2)], -2.0)], -np.inf, 0.0)
                add_row(ve_list + [(bid, -float(W - 1)) for bid, _ in bdr_list], -np.inf, 0.0)
                for b in C:
                    if (a1, a2, b) in ve_var:
                        add_row([(ve_var[(a1, a2, b)], 1.0)] + [(bid, -float(w_cnt[b])) for bid, _ in bdr_list], -np.inf, 0.0)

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

        for (b1, b2) in c_pairs:
            bdr_list, he_list = [], []
            for a in R:
                if (b1, b2, a) not in he_var: continue
                bid, vid = he_bdr_var[(b1, b2, a)], he_var[(b1, b2, a)]
                bdr_list.append((bid, 1.0)); he_list.append((vid, 1.0))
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

        # NEW CONSTRAINT #2: Exact Zero-Split Border-Reflex Theorem!
        # At s=0: sum(ve_bdr) = B_miss_h >= L_total, sum(he_bdr) = B_miss_v >= L_total
        all_ve_bdr = [(bid, 1.0) for bid in ve_bdr_var.values()]
        all_he_bdr = [(bid, 1.0) for bid in he_bdr_var.values()]
        # 2a) Pattern-level reflex LB: sum(x_L3, x_L4) + sum_{p in {37,41,43,47}} z_p
        l_lb_neg = [(vid, -w) for vid, w in x_reflex_vars]
        if is_full49:
            for p in (37, 41, 43, 47):
                if p in z_var:
                    l_lb_neg.append((z_var[p], -1.0))
        if l_lb_neg:
            add_row(all_ve_bdr + l_lb_neg, 0.0, np.inf)
            add_row(all_he_bdr + l_lb_neg, 0.0, np.inf)
        # 2b) Unconditional prime-strip reflex LB for full 1..49: L >= max(4, 9 - n_1)
        if is_full49:
            n_1 = r_cnt.get(1, 0) + w_cnt.get(1, 0)
            L_const = max(4, 9 - n_1)
            add_row(all_ve_bdr, float(L_const), np.inf)
            add_row(all_he_bdr, float(L_const), np.inf)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars))
    return n_vars, var_ub, var_is_int, A, np.array(lbs), np.array(ubs)


def check_v8_pair(args):
    H, W, rp, wp, enforce_zs, tl, targets = args
    model = build_zerosplit_v8_model(rp, wp, enforce_zerosplit=enforce_zs, targets=targets)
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
    print("=== LB v8 SANITY TESTS ===", flush=True)
    # 1. Synthetic genuine zero-split 4x4 grid with 2x2 (4-cell) region
    targets_syn = [5, 6, 7, 8, 10, 12, 18, 21, 35, 72, 78]
    tasks = [(4, 4, (1, 2, 6, 7), (1, 3, 5, 8), True, 10.0, targets_syn)]
    # 2. Real 35x35 champions (including Champion A 13x10!) with enforce_zs=False
    sol_files = [
        os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_07173021cb22.json"),
        os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_10564f8f58d8.json"),
        os.path.join(ROOT, "bh_sol_25_c13.json"),
    ]
    for fp in sol_files:
        with open(fp) as f:
            d = json.load(f)
        rp, wp = tuple(sorted(d["r"])), tuple(sorted(d["c"]))
        tasks.append((len(rp), len(wp), rp, wp, False, 10.0, None))
    with ctx.Pool(4) as pool:
        res = pool.map(check_v8_pair, tasks)
    for i, r in enumerate(res):
        print(f"  Sanity #{i} ({r[0]}x{r[1]}): {r[4]}", flush=True)
        assert r[4] == "mip_feas", f"SANITY FAILED on #{i}: {r[4]}"
    print("  ALL LB v8 SANITY TESTS PASSED!\n", flush=True)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    run_sanity_tests(ctx)

    surv_path = os.path.join(ROOT, "surv_17_zerosplit.json")
    with open(surv_path) as f:
        surv = json.load(f)
    print(f"Loaded {len(surv)} v5 zero-split survivors for h'+v'=17", flush=True)

    t0 = time.time()
    tasks_lp = [(H, W, tuple(rp), tuple(wp), True, 0.0, None) for (H, W, rp, wp, _) in surv]
    with ctx.Pool(4) as pool:
        lp_res = pool.map(check_v8_pair, tasks_lp, chunksize=8)
    lp_cnt = Counter(r[4] for r in lp_res)
    lp_surv = [r[:4] for r in lp_res if r[4] not in ("no_pat", "lp_infeas")]
    print(f"v8 LP ({time.time()-t0:.1f}s): {dict(lp_cnt)}, survivors={len(lp_surv)} by HW={dict(Counter((r[0],r[1]) for r in lp_surv))}", flush=True)

    t1 = time.time()
    tasks_mip = [(H, W, rp, wp, True, 8.0, None) for (H, W, rp, wp) in lp_surv]
    with ctx.Pool(4) as pool:
        mip_res = pool.map(check_v8_pair, tasks_mip, chunksize=4)
    mip_cnt = Counter(r[4] for r in mip_res)
    mip_surv = [r for r in mip_res if r[4] not in ("no_pat", "lp_infeas", "mip_infeas")]
    print(f"v8 MIP ({time.time()-t1:.1f}s): {dict(mip_cnt)}, survivors={len(mip_surv)} by HW={dict(Counter((r[0],r[1]) for r in mip_surv))}", flush=True)
    out_p = os.path.join(V2_DIR, "surv_17_v8.json")
    with open(out_p, "w") as f:
        json.dump([[H, W, list(rp), list(wp), st] for (H, W, rp, wp, st) in mip_surv], f)
    print(f"Saved {len(mip_surv)} v8 survivors to {out_p}", flush=True)
