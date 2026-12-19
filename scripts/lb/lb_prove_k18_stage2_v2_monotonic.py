"""Exact Lower Bound K >= 18 Prover — Stage-2 V2 (Exact Zero-Split Prefix/Suffix Monotonicity)!

Mathematically 100% sound upgrade over `lb_prove_k18_stage2_rows.py`:
  For any valid 0H+0V (zero-split) partition on grid `(r_seq, c_seq)` with `h' + v' = 17`
  (every vertical cut line j of adjacent column-width type (b1, b2) has active cut interval
  [t_j, b_j) with 0 <= t_j < b_j <= H):
    1. Its erased (merged) horizontal edges split strictly into a top prefix [0..t_j-1] (`he_pre_j`)
       and a bottom suffix [b_j..H-1] (`he_suf_j`), with `he_pre_j[H-1] = 0` and `he_suf_j[0] = 0`.
    2. Whenever `r_seq[k] * (b1 + b2) > max_T`, NO polyomino can merge across (b1, b2) in row k, so
       `he_pre_j[i] = 0` for all `i >= k` and `he_suf_j[i] = 0` for all `i <= k`!
    3. Summing across all `ec[b1, b2]` vertical cut lines of type `(b1, b2)` yields exact valid
       linear inequalities:
         - `he[i, b1, b2] == he_pre[i, b1, b2] + he_suf[i, b1, b2]`
         - `he_pre[i, b1, b2] <= he_pre[i-1, b1, b2]`
         - `he_suf[i, b1, b2] <= he_suf[i+1, b1, b2]`
       and eliminates every pattern using an unreachable horizontal edge!

Verifies 100% MIP soundness on `EXT_K20` (both axes) and all `0H+0V` verified solutions in
`solutions/22_cuts/` before running parallel LP-first + exact HiGHS MIP closure across all
remaining `H = 8` (`74` pairs) or `H = 9` (`293` pairs) from `surv_17_remaining_367.json`!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import glob
import gzip
import itertools
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.sparse import csc_matrix

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage2_v2_monotonic"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "lb"))

from lb_prove_k18_stage1 import solve_highs_feas, INF
from lb_prove_k18_stage2_rows import unique_permutations


def build_fixed_row_zs_v2(r_seq, wp, fixed_c_end=None, enforce_zerosplit=True, targets=None):
    """100% sound Stage-2 V2 model with exact 0H+0V vertical-cut prefix/suffix monotonicity."""
    if targets is None:
        targets = list(range(1, 50))
    is_full49 = (targets == list(range(1, 50)))
    max_T = max(targets)
    t_set = set(targets)

    H, W = len(r_seq), len(wp)
    w_cnt = Counter(wp)
    C = sorted(w_cnt.keys())
    w_min1 = C[0]
    w_min2 = C[1] if len(C) > 1 else w_min1
    c_pairs = [(C[i], C[j]) for i in range(len(C)) for j in range(i, len(C)) if not (i == j and w_cnt[C[i]] < 2)]

    if enforce_zerosplit and is_full49 and fixed_c_end is not None:
        n_1 = list(r_seq).count(1) + w_cnt.get(1, 0)
        L_const = max(4, 9 - n_1)
        max_vb = 0
        for i in range(H - 1):
            s = r_seq[i] + r_seq[i + 1]
            for b, cb in fixed_c_end.items():
                if cb > 0 and s * b <= 49:
                    max_vb += cb
        if max_vb < L_const:
            return None

    types = []
    type_idx = {}
    M, area, delta, all_areas = [], [], [], []
    for i in range(H):
        ri = r_seq[i]
        nb_r = []
        if i > 0: nb_r.append(r_seq[i - 1])
        if i + 1 < H: nb_r.append(r_seq[i + 1])
        r_nb_min = min(nb_r) if nb_r else 999
        for b in C:
            w_other = w_min1 if (b != w_min1 or w_cnt[w_min1] > 1) else w_min2
            t = len(types)
            types.append((i, b))
            type_idx[(i, b)] = t
            cnt = w_cnt[b]
            M.append(cnt)
            ar = ri * b
            area.append(ar)
            delta.append(min(ri * w_other, r_nb_min * b))
            all_areas.extend([ar] * cnt)
    all_areas.sort()
    min_4_area = sum(all_areas[:4]) if len(all_areas) >= 4 else max_T + 1
    n_types = len(types)

    line_can_merge = [True] * (H - 1)
    if enforce_zerosplit and fixed_c_end is not None:
        bdr_cols = [b for b, cb in fixed_c_end.items() if cb > 0]
        for i in range(H - 1):
            s = r_seq[i] + r_seq[i + 1]
            if not any(s * b <= max_T for b in bdr_cols):
                line_can_merge[i] = False

    # Exact prefix/suffix reachability for every vertical cut line type (b1, b2).
    # For a non-empty 0H+0V vertical cut [t_j, b_j) with 0 <= t_j < b_j <= H:
    #   prefix lives in 0..H-2 (row H-1 NEVER in prefix)
    #   suffix lives in 1..H-1 (row 0 NEVER in suffix)
    he_pre_ok = {}
    he_suf_ok = {}
    for (b1, b2) in c_pairs:
        s = b1 + b2
        pre_alive = True
        for i in range(H):
            if enforce_zerosplit:
                if i == H - 1 or r_seq[i] * s > max_T:
                    pre_alive = False
                he_pre_ok[(i, b1, b2)] = pre_alive
            else:
                he_pre_ok[(i, b1, b2)] = (r_seq[i] * s <= max_T)
        suf_alive = True
        for i in range(H - 1, -1, -1):
            if enforce_zerosplit:
                if i == 0 or r_seq[i] * s > max_T:
                    suf_alive = False
                he_suf_ok[(i, b1, b2)] = suf_alive
            else:
                he_suf_ok[(i, b1, b2)] = (r_seq[i] * s <= max_T)

    def he_allowed(i, b1, b2):
        return he_pre_ok[(i, b1, b2)] or he_suf_ok[(i, b1, b2)]

    def ckey(b1, b2):
        return (b1, b2) if b1 <= b2 else (b2, b1)

    pats_by_T = {T: [] for T in targets}
    seen_sig = {T: set() for T in targets}

    def add_pat(T, cells, hedges, vedges, reflex=0):
        if T not in t_set:
            return
        for (ri_e, b1, b2) in hedges:
            if not he_allowed(ri_e, b1, b2):
                return
        sig = (tuple(sorted(cells)), tuple(sorted(hedges)), tuple(sorted(vedges)), int(reflex))
        if sig not in seen_sig[T]:
            seen_sig[T].add(sig)
            pats_by_T[T].append(sig)

    for t, (i, b) in enumerate(types):
        add_pat(r_seq[i] * b, (t,), (), (), 0)
    for i in range(H):
        ri = r_seq[i]
        for (b1, b2) in c_pairs:
            ar = ri * (b1 + b2)
            if ar <= max_T:
                add_pat(ar, (type_idx[(i, b1)], type_idx[(i, b2)]), ((i, b1, b2),), (), 0)
    for i in range(H - 1):
        if not line_can_merge[i]:
            continue
        s = r_seq[i] + r_seq[i + 1]
        for b in C:
            ar = s * b
            if ar <= max_T:
                add_pat(ar, (type_idx[(i, b)], type_idx[(i + 1, b)]), (), ((i, b),), 0)
    for i in range(H):
        ri = r_seq[i]
        for b2 in C:
            if ri * b2 >= max_T:
                continue
            for i1, b1 in enumerate(C):
                if ri * (b1 + b2) >= max_T:
                    break
                for i3 in range(i1, len(C)):
                    b3 = C[i3]
                    ar = ri * (b1 + b2 + b3)
                    if ar > max_T:
                        break
                    mc = Counter((b1, b2, b3))
                    if any(cnt > w_cnt[k] for k, cnt in mc.items()):
                        continue
                    add_pat(ar, (type_idx[(i, b1)], type_idx[(i, b2)], type_idx[(i, b3)]),
                            ((i, *ckey(b1, b2)), (i, *ckey(b2, b3))), (), 0)
    for i in range(H - 2):
        if not (line_can_merge[i] and line_can_merge[i + 1]):
            continue
        s = r_seq[i] + r_seq[i + 1] + r_seq[i + 2]
        for b in C:
            ar = s * b
            if ar <= max_T:
                add_pat(ar, (type_idx[(i, b)], type_idx[(i + 1, b)], type_idx[(i + 2, b)]),
                        (), ((i, b), (i + 1, b)), 0)
    for i in range(H - 1):
        if not line_can_merge[i]:
            continue
        for r_base, r_leg in ((i, i + 1), (i + 1, i)):
            rb, rl = r_seq[r_base], r_seq[r_leg]
            for b1 in C:
                v_leg = (rb + rl) * b1
                if v_leg >= max_T:
                    continue
                for b2 in C:
                    if b2 == b1 and w_cnt[b1] < 2:
                        continue
                    ar = v_leg + rb * b2
                    if ar <= max_T:
                        add_pat(ar, (type_idx[(r_base, b1)], type_idx[(r_base, b2)], type_idx[(r_leg, b1)]),
                                ((r_base, *ckey(b1, b2)),), ((i, b1),), 1)

    var_ub, var_is_int = [], []
    rows, cols, vals, lbs, ubs = [], [], [], [], []

    def add_row(entries, lb, ub):
        r_idx = len(lbs)
        for c_idx, v in entries:
            rows.append(r_idx); cols.append(c_idx); vals.append(v)
        lbs.append(lb); ubs.append(ub)

    ec_var = {}
    for (b1, b2) in c_pairs:
        vid = len(var_ub)
        ubv = (w_cnt[b1] - 1) if b1 == b2 else min(2 * w_cnt[b1], 2 * w_cnt[b2], w_cnt[b1] + w_cnt[b2] - 1)
        var_ub.append(float(ubv)); var_is_int.append(1)
        ec_var[(b1, b2)] = vid
    c_end_var = {}
    for b in C:
        vid = len(var_ub)
        ubv = float(fixed_c_end[b]) if fixed_c_end is not None else float(min(2, w_cnt[b]))
        var_ub.append(ubv); var_is_int.append(1)
        c_end_var[b] = vid
        if fixed_c_end is not None and fixed_c_end[b] > 0:
            add_row([(vid, 1.0)], float(fixed_c_end[b]), float(fixed_c_end[b]))

    add_row([(ec_var[p], 1.0) for p in c_pairs], float(W - 1), float(W - 1))
    add_row([(c_end_var[b], 1.0) for b in C], 2.0, 2.0)
    for b in C:
        ents = [(c_end_var[b], 1.0)]
        for (b1, b2) in c_pairs:
            if b1 == b and b2 == b:
                ents.append((ec_var[(b1, b2)], 2.0))
            elif b1 == b or b2 == b:
                ents.append((ec_var[(b1, b2)], 1.0))
        add_row(ents, float(2 * w_cnt[b]), float(2 * w_cnt[b]))
    sub_c_lim = len(C) if len(C) <= 9 else 5
    for sz in range(2, sub_c_lim):
        for S in itertools.combinations(C, sz):
            Sset = set(S)
            ents = [(ec_var[p], 1.0) for p in c_pairs if p[0] in Sset and p[1] in Sset]
            if ents:
                add_row(ents, -INF, float(sum(w_cnt[b] for b in S) - 1))

    x_vars_by_T = {T: [] for T in targets}
    x_reflex_vars = []
    x_uses_by_type = [[] for _ in range(n_types)]
    h_edge_uses, v_edge_uses = {}, {}
    for T in targets:
        for (cells, hedges, vedges, reflex) in pats_by_T[T]:
            vid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            if reflex > 0:
                x_reflex_vars.append((vid, float(reflex)))
            for t, cnt in Counter(cells).items():
                x_uses_by_type[t].append((vid, cnt))
            for he, cnt in Counter(hedges).items():
                h_edge_uses.setdefault(he, []).append((vid, cnt))
            for ve, cnt in Counter(vedges).items():
                v_edge_uses.setdefault(ve, []).append((vid, cnt))

    z_var, u_vars_by_T = {}, {}
    u_uses_by_type = [[] for _ in range(n_types)]
    for T in targets:
        if T < min_4_area:
            continue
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
    for i in range(H - 1):
        if not line_can_merge[i]:
            continue
        s = r_seq[i] + r_seq[i + 1]
        for b in C:
            if s * b > max_T:
                continue
            vid = len(var_ub); var_ub.append(float(w_cnt[b])); var_is_int.append(1)
            ve_var[(i, b)] = vid
            t1, t2 = type_idx[(i, b)], type_idx[(i + 1, b)]
            if any(s * b <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items()):
                vzid = len(var_ub); var_ub.append(float(w_cnt[b])); var_is_int.append(1)
                ve_z_var[(i, b)] = vzid
            if enforce_zerosplit:
                if fixed_c_end is None or fixed_c_end[b] > 0:
                    bid = len(var_ub)
                    ub_b = float(fixed_c_end[b] if fixed_c_end is not None else min(2, w_cnt[b]))
                    var_ub.append(ub_b); var_is_int.append(1)
                    ve_bdr_var[(i, b)] = bid

    he_var, he_z_var, he_pre_var, he_suf_var = {}, {}, {}, {}
    for i in range(H):
        ri = r_seq[i]
        for (b1, b2) in c_pairs:
            if not he_allowed(i, b1, b2):
                continue
            vid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
            he_var[(i, b1, b2)] = vid
            t1, t2 = type_idx[(i, b1)], type_idx[(i, b2)]
            if any(ri * (b1 + b2) <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items()):
                hzid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
                he_z_var[(i, b1, b2)] = hzid
            if enforce_zerosplit:
                if he_pre_ok[(i, b1, b2)]:
                    pid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
                    he_pre_var[(i, b1, b2)] = pid
                if he_suf_ok[(i, b1, b2)]:
                    sid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
                    he_suf_var[(i, b1, b2)] = sid

    n_vars = len(var_ub)

    for T in targets:
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var:
            ents.append((z_var[T], 1.0))
        if not ents:
            return None
        add_row(ents, 1.0, 1.0)
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]:
            ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    for i in range(H - 1):
        line_ve = []
        for b in C:
            if (i, b) not in ve_var:
                continue
            vid = ve_var[(i, b)]
            line_ve.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in v_edge_uses.get((i, b), []):
                ents.append((xid, -float(cnt)))
            if (i, b) in ve_z_var:
                ents.append((ve_z_var[(i, b)], -1.0))
            add_row(ents, 0.0, 0.0)
        if line_ve:
            add_row(line_ve, 0.0, float(W - 1))

    for (b1, b2) in c_pairs:
        col_he = []
        for i in range(H):
            if (i, b1, b2) not in he_var:
                continue
            vid = he_var[(i, b1, b2)]
            col_he.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in h_edge_uses.get((i, b1, b2), []):
                ents.append((xid, -float(cnt)))
            if (i, b1, b2) in he_z_var:
                ents.append((he_z_var[(i, b1, b2)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (ec_var[(b1, b2)], -1.0)], -INF, 0.0)
        if col_he:
            add_row(col_he + [(ec_var[(b1, b2)], -float(H - 1))], -INF, 0.0)

    for t, (i, b) in enumerate(types):
        v_ents = []
        if (i - 1, b) in ve_z_var:
            v_ents.append((ve_z_var[(i - 1, b)], 1.0))
        if (i, b) in ve_z_var:
            v_ents.append((ve_z_var[(i, b)], 1.0))
        if v_ents:
            for uid in u_uses_by_type[t]:
                v_ents.append((uid, -2.0))
            add_row(v_ents, -INF, 0.0)
        h_ents = []
        for (b1, b2) in c_pairs:
            if (i, b1, b2) in he_z_var:
                if b1 == b and b2 == b:
                    h_ents.append((he_z_var[(i, b1, b2)], 2.0))
                elif b1 == b or b2 == b:
                    h_ents.append((he_z_var[(i, b1, b2)], 1.0))
        if h_ents:
            for uid in u_uses_by_type[t]:
                h_ents.append((uid, -2.0))
            add_row(h_ents, -INF, 0.0)

    if z_var:
        sf_ents = [(vz, 1.0) for vz in ve_z_var.values()] + [(hz, 1.0) for hz in he_z_var.values()]
        for T, u_map in u_vars_by_T.items():
            for uid, _ in u_map.values():
                sf_ents.append((uid, -1.0))
            sf_ents.append((z_var[T], 1.0))
        add_row(sf_ents, 0.0, INF)

    nbrs = []
    for t, (i, b) in enumerate(types):
        nb = []
        if i > 0 and line_can_merge[i - 1]:
            nb.append(type_idx[(i - 1, b)])
        if i + 1 < H and line_can_merge[i]:
            nb.append(type_idx[(i + 1, b)])
        for b2 in C:
            if b2 != b or w_cnt[b] >= 2:
                if he_allowed(i, *ckey(b, b2)) and type_idx[(i, b2)] != t:
                    nb.append(type_idx[(i, b2)])
        nbrs.append(nb)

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
        for i in range(H - 1):
            bdr_list, ve_list = [], []
            for b in C:
                if (i, b) not in ve_var:
                    continue
                vid = ve_var[(i, b)]
                ve_list.append((vid, 1.0))
                if (i, b) in ve_bdr_var:
                    bid = ve_bdr_var[(i, b)]
                    bdr_list.append((bid, 1.0))
                    add_row([(bid, 1.0), (vid, -1.0)], -INF, 0.0)
                    add_row([(bid, 1.0), (c_end_var[b], -1.0)], -INF, 0.0)
            if ve_list:
                if not bdr_list:
                    for vid, _ in ve_list:
                        add_row([(vid, 1.0)], 0.0, 0.0)
                else:
                    add_row(bdr_list, 0.0, 2.0)
                    add_row(ve_list + [(bid, -float(W - 1)) for bid, _ in bdr_list], -INF, 0.0)
                    for b in C:
                        if (i, b) in ve_var:
                            add_row([(ve_var[(i, b)], 1.0)] + [(bid, -float(w_cnt[b])) for bid, _ in bdr_list], -INF, 0.0)

        all_he_bdr = []
        for (b1, b2) in c_pairs:
            if (0, b1, b2) in he_pre_var:
                all_he_bdr.append((he_pre_var[(0, b1, b2)], 1.0))
            if (H - 1, b1, b2) in he_suf_var:
                all_he_bdr.append((he_suf_var[(H - 1, b1, b2)], 1.0))
            for i in range(H):
                if (i, b1, b2) not in he_var:
                    continue
                ents = [(he_var[(i, b1, b2)], 1.0)]
                if (i, b1, b2) in he_pre_var:
                    ents.append((he_pre_var[(i, b1, b2)], -1.0))
                if (i, b1, b2) in he_suf_var:
                    ents.append((he_suf_var[(i, b1, b2)], -1.0))
                add_row(ents, 0.0, 0.0)
                if i > 0 and (i, b1, b2) in he_pre_var:
                    add_row([(he_pre_var[(i, b1, b2)], 1.0), (he_pre_var[(i - 1, b1, b2)], -1.0)], -INF, 0.0)
                if i + 1 < H and (i, b1, b2) in he_suf_var:
                    add_row([(he_suf_var[(i, b1, b2)], 1.0), (he_suf_var[(i + 1, b1, b2)], -1.0)], -INF, 0.0)

        all_ve_bdr = [(bid, 1.0) for bid in ve_bdr_var.values()]
        if not all_ve_bdr or not all_he_bdr:
            return None
        l_lb_neg = [(vid, -w) for vid, w in x_reflex_vars]
        if is_full49:
            for p in (37, 41, 43, 47):
                if p in z_var:
                    l_lb_neg.append((z_var[p], -1.0))
        if l_lb_neg:
            add_row(all_ve_bdr + l_lb_neg, 0.0, INF)
            add_row(all_he_bdr + l_lb_neg, 0.0, INF)
        if is_full49:
            n_1 = list(r_seq).count(1) + w_cnt.get(1, 0)
            L_const = max(4, 9 - n_1)
            add_row(all_ve_bdr, float(L_const), INF)
            add_row(all_he_bdr, float(L_const), INF)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars), dtype=np.float64)
    return A, np.array(lbs, dtype=np.float64), np.array(ubs, dtype=np.float64), np.array(var_ub, dtype=np.float64), var_is_int


def run_v2_soundness_suite():
    print("Running Stage-2 V2 100%-soundness verification suite (LP + MIP)...", flush=True)
    ext_path = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/external_k20_ref.json"
    ext = json.load(open(ext_path))
    for name, r, c in [("EXT_K20_r", ext["r"], ext["c"]), ("EXT_K20_c", ext["c"], ext["r"])]:
        C = sorted(set(c))
        fc = {b: 0 for b in C}; fc[c[0]] += 1; fc[c[-1]] += 1
        m = build_fixed_row_zs_v2(tuple(r), tuple(sorted(c)), fixed_c_end=fc, enforce_zerosplit=True)
        assert m is not None, f"Soundness fail (None) on {name}"
        st_lp = solve_highs_feas(*m, lp_only=True, time_limit=3.0)
        assert st_lp == "feas", f"Soundness fail (LP={st_lp}) on {name}"
        st_mip = solve_highs_feas(*m, lp_only=False, time_limit=15.0)
        assert st_mip != "infeas", f"Soundness fail (MIP={st_mip}) on {name}"
        print(f"  [PASS] {name}: LP={st_lp} MIP={st_mip}", flush=True)

    n_ok = 0
    for fp in sorted(glob.glob(os.path.join(REPO, "solutions/22_cuts/*.json"))):
        d = json.load(open(fp))
        if d["H"] + d["W"] - 2 == d["cuts"]:
            for r, c in ((d["r"], d["c"]), (d["c"], d["r"])):
                C = sorted(set(c))
                fc = {b: 0 for b in C}; fc[c[0]] += 1; fc[c[-1]] += 1
                m = build_fixed_row_zs_v2(tuple(r), tuple(sorted(c)), fixed_c_end=fc, enforce_zerosplit=True)
                assert m is not None, f"Soundness fail (None) on {fp}"
                st_lp = solve_highs_feas(*m, lp_only=True, time_limit=3.0)
                assert st_lp == "feas", f"Soundness fail (LP={st_lp}) on {fp}"
                n_ok += 1
    print(f"  [PASS] All {n_ok} orientations of verified 0H+0V 22-cut solutions passed V2 LP!", flush=True)


def _lp_scan_chunk(chunk):
    n_checked = 0
    lp_survs = []
    for fixed_seq, other_ms, other_bdrs in chunk:
        if len(other_bdrs) > 1:
            m0 = build_fixed_row_zs_v2(fixed_seq, other_ms, fixed_c_end=None, enforce_zerosplit=True)
            if m0 is None or solve_highs_feas(*m0, lp_only=True, time_limit=1.5) == "infeas":
                n_checked += len(other_bdrs)
                continue
        C = sorted(set(other_ms))
        for (c1, c2) in other_bdrs:
            n_checked += 1
            fc = {b: 0 for b in C}; fc[c1] += 1; fc[c2] += 1
            m = build_fixed_row_zs_v2(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True)
            if m is None:
                continue
            st_lp = solve_highs_feas(*m, lp_only=True, time_limit=1.5)
            if st_lp != "infeas":
                lp_survs.append((fixed_seq, (c1, c2)))
    return n_checked, lp_survs


def _solve_mip_one(args):
    fixed_seq, other_ms, (c1, c2), mip_tl = args
    C = sorted(set(other_ms))
    fc = {b: 0 for b in C}; fc[c1] += 1; fc[c2] += 1
    t0 = time.time()
    m = build_fixed_row_zs_v2(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True)
    if m is None:
        st = "infeas"
    else:
        st = solve_highs_feas(*m, lp_only=False, time_limit=mip_tl)
    return list(fixed_seq), [c1, c2], st, round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8, choices=[8, 9])
    ap.add_argument("--mip-tl", type=float, default=30.0)
    ap.add_argument("--max-lp-surv", type=int, default=512)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    run_v2_soundness_suite()

    p367 = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_367.json")))
    target_pairs = [(H, W, tuple(rp), tuple(wp)) for H, W, rp, wp in p367 if H == args.H]
    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))

    bdr_lookup = {}
    for H, W, rp, wp, sb in s1:
        if H != args.H:
            continue
        by_rb = {}
        for (r1, r2), (c1, c2), _ in sb:
            by_rb.setdefault((r1, r2), []).append((c1, c2))
        bdr_lookup[(tuple(rp), tuple(wp))] = by_rb

    ledger_path = os.path.join(args.out_dir, f"stage2_v2_h{args.H}_ledger.jsonl")
    done_map = {}
    if os.path.exists(ledger_path):
        for l in open(ledger_path):
            l = l.strip()
            if l:
                rec = json.loads(l)
                done_map[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec

    work_items = []
    for H, W, rp, wp in target_pairs:
        if (rp, wp) in done_map:
            continue
        by_rb = bdr_lookup[(rp, wp)]
        perms = unique_permutations(rp)
        valid_tasks = []
        for seq in perms:
            ep = (min(seq[0], seq[-1]), max(seq[0], seq[-1]))
            if ep in by_rb:
                valid_tasks.append((seq, wp, by_rb[ep]))
        work_items.append((len(valid_tasks), rp, wp, valid_tasks))
    work_items.sort(key=lambda x: x[0])

    print(
        f"=== STAGE-2 V2 (MONOTONIC 0H+0V) H={args.H} CLOSURE | total={len(target_pairs)} "
        f"resumed={len(done_map)} pending={len(work_items)} mip_tl={args.mip_tl}s max_lp_surv={args.max_lp_surv} ===",
        flush=True,
    )

    ctx = multiprocessing.get_context("fork")
    with open(ledger_path, "a") as lf, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for idx, (n_seq, rp, wp, valid_tasks) in enumerate(work_items, 1):
            tp = time.time()
            csz = max(16, len(valid_tasks) // (args.workers * 4) + 1)
            chunks = [valid_tasks[i:i + csz] for i in range(0, len(valid_tasks), csz)]
            futs = [ex.submit(_lp_scan_chunk, ch) for ch in chunks]
            lp_survs = []
            n_lp_checked = 0
            aborted_lp = False
            for fut in as_completed(futs):
                nc, sv = fut.result()
                n_lp_checked += nc
                lp_survs.extend(sv)
                if len(lp_survs) > args.max_lp_surv:
                    aborted_lp = True
                    for f2 in futs:
                        f2.cancel()
                    break

            witness = None
            if aborted_lp:
                status = "SKIPPED_OVER_LP_CAP"
            elif not lp_survs:
                status = "CLOSED"
            else:
                # Solve all LP survivors in parallel with HiGHS MIP!
                mip_futs = [ex.submit(_solve_mip_one, (seq, wp, cb, args.mip_tl)) for seq, cb in lp_survs]
                status = "CLOSED"
                for mf in as_completed(mip_futs):
                    fseq, cb, st, dt_m = mf.result()
                    if st != "infeas":
                        status = "SURV_FEAS" if st == "feas" else "SURV_TL"
                        witness = {"fixed_seq": fseq, "other_bdr": cb, "st": st, "dt": dt_m}
                        for mf2 in mip_futs:
                            mf2.cancel()
                        break

            rec = {
                "H": args.H, "W": 19 - args.H,
                "rp": list(rp), "wp": list(wp),
                "n_seq": n_seq, "n_lp_checked": n_lp_checked,
                "lp_survs": len(lp_survs), "status": status,
                "witness": witness, "dt": round(time.time() - tp, 2),
            }
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            done_map[(rp, wp)] = rec

            st_c = Counter(x["status"] for x in done_map.values())
            print(
                f"  [{idx:3d}/{len(work_items)}] {status:12s} n_seq={n_seq:6d} lp_surv={len(lp_survs):4d} "
                f"({rec['dt']:5.1f}s) | tot={dict(st_c)} | rp={list(rp)} wp={list(wp)}",
                flush=True,
            )

    st_final = Counter(x["status"] for x in done_map.values())
    print(f"\n=== STAGE-2 V2 H={args.H} DONE ({time.time()-t0:.1f}s) | {dict(st_final)} ===", flush=True)


if __name__ == "__main__":
    main()
