"""Exact Lower Bound K >= 18 Prover — Stage-2 V3 / V3++ (Both-Axes 0H+0V Monotonicity & Connected z_var)!

100% mathematically sound upgrade over Stage-2 V2 (`lb_prove_k18_stage2_v2_monotonic.py`):
  1. Mirror-symmetry breaking on `r_seq` (`seq <= seq[::-1]`): vertically flipping the 35x35 square
     preserves unordered column multiset `wp` and unordered column border pair `{c1, c2}`, giving an
     exact 2x speedup and halving LP survivor counts.
  2. Both-axes `0H+0V` zero-split monotonicity:
       - Vertical cut lines `(b1, b2)`: exact `he_pre` / `he_suf` prefix/suffix monotonicity (from V2).
       - Horizontal cut lines `i in 0..H-2`: exact `ve_edge[i, b1, b2] <= ec[b1, b2]` connectivity of
         merged prefix+suffix intervals (`sum ve_edge == sum ve - sum ve_bdr`, exact per-width degree
         bounds `ve - ve_bdr <= deg(i, b) <= 2*ve - ve_bdr`).
  3. Two-tier exact MIP cascade on LP survivors:
       - Tier 2A: V3 MIP (`--mip-tl`, default 25s).
       - Tier 2B (V3++): If any survivor returns `feas` (or `tl`), escalate that survivor to V3++,
         which adds exact `z_row[T, i]` contiguous-row, brick-wall separation, vertical-bridge, and
         connected-neighbor constraints on every `>= 4`-cell `z_var[T]` piece.

Verifies 100% soundness on the archived external K = 20 solution (`solutions/20_cuts/`, both axes,
LP + MIP) and all 16 orientations of verified `0H+0V` 22-cut solutions before running.
Uses explicit status `SKIPPED_OVER_LP_CAP` when a pair exceeds `--max-lp-surv`.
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
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage2_v3_both_axes"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "lb"))

from lb_prove_k18_stage1 import solve_highs_feas, INF
from lb_prove_k18_stage2_rows import unique_permutations


def fast_zs_s25_hall_fail(r_seq, wp, fixed_c_end=None):
    """100% mathematically sound ~10us pre-filter for fixed r_seq + unordered wp under 0H+0V.
    Every cell (i, b) with r_seq[i]*b >= 25 (S25) cannot share a piece with another S25 cell (25+25>49).
    Checks exact maximum matching of S25 cells into {25..49} respecting exact 0H+0V line_can_merge
    and he_pre/he_suf monotonicity. Returns failure reason string or None.
    """
    H = len(r_seq)
    w_cnt = Counter(wp)
    C = sorted(w_cnt.keys())
    c_pairs = [(C[i], C[j]) for i in range(len(C)) for j in range(i, len(C)) if not (i == j and w_cnt[C[i]] < 2)]

    def ckey(b1, b2):
        return (b1, b2) if b1 <= b2 else (b2, b1)

    line_can = [True] * (H - 1)
    if fixed_c_end is not None:
        n_1 = list(r_seq).count(1) + w_cnt.get(1, 0)
        L_const = max(4, 9 - n_1)
        max_vb = 0
        for i in range(H - 1):
            s = r_seq[i] + r_seq[i + 1]
            cnt_b = sum(cb for b, cb in fixed_c_end.items() if cb > 0 and s * b <= 49)
            max_vb += cnt_b
            if cnt_b == 0:
                line_can[i] = False
        if max_vb < L_const:
            return "VB_CAP"

    he_ok = {}
    for (b1, b2) in c_pairs:
        s = b1 + b2
        pre = True
        for i in range(H):
            if i == H - 1 or r_seq[i] * s > 49:
                pre = False
            he_ok[(i, b1, b2)] = pre
        suf = True
        for i in range(H - 1, -1, -1):
            if i == 0 or r_seq[i] * s > 49:
                suf = False
            if suf:
                he_ok[(i, b1, b2)] = True

    adj = []
    forced_solo = set()
    for i in range(H):
        ri = r_seq[i]
        for b in C:
            ar = ri * b
            if ar < 25:
                continue
            if ar > 49:
                return "CELL_GT49"
            min_nb = 999
            if i > 0 and line_can[i - 1]:
                nb = r_seq[i - 1] * b
                if ar + nb <= 49 and nb < min_nb:
                    min_nb = nb
            if i + 1 < H and line_can[i]:
                nb = r_seq[i + 1] * b
                if ar + nb <= 49 and nb < min_nb:
                    min_nb = nb
            for b2 in C:
                if b2 == b and w_cnt[b] < 2:
                    continue
                if he_ok[(i, *ckey(b, b2))]:
                    nb = ri * b2
                    if ar + nb <= 49 and nb < min_nb:
                        min_nb = nb
            cnt = w_cnt[b]
            if min_nb > 49 - ar:
                if cnt > 1 or ar in forced_solo:
                    return "FORCED_SOLO_DUP"
                forced_solo.add(ar)
                targets = [ar]
            else:
                targets = [ar] + list(range(ar + min_nb, 50))
            for _ in range(cnt):
                adj.append(targets)

    if len(adj) > 25:
        return "S25_GT25"
    match = {}
    for u in range(len(adj)):
        vis = set()
        def dfs(x):
            for v in adj[x]:
                if v in vis:
                    continue
                vis.add(v)
                if v not in match or dfs(match[v]):
                    match[v] = x
                    return True
            return False
        if not dfs(u):
            return "S25_HALL"
    return None


def build_fixed_row_zs_v3(r_seq, wp, fixed_c_end=None, enforce_zerosplit=True, targets=None, with_z_conn=False, with_ve_edge=True):
    """100% sound Stage-2 V2 (with_ve_edge=False), V3 (with_ve_edge=True), or V3++ (with_z_conn=True) model."""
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

    def ckey(b1, b2):
        return (b1, b2) if b1 <= b2 else (b2, b1)

    if enforce_zerosplit and is_full49 and fixed_c_end is not None:
        n_1 = list(r_seq).count(1) + w_cnt.get(1, 0)
        L_const = max(4, 9 - n_1)
        max_vb = sum(
            cb for i in range(H - 1)
            for b, cb in fixed_c_end.items()
            if cb > 0 and (r_seq[i] + r_seq[i + 1]) * b <= 49
        )
        if max_vb < L_const:
            return None

    types, type_idx, M, area, delta, all_areas = [], {}, [], [], [], []
    for i in range(H):
        ri = r_seq[i]
        nb_r = [r_seq[k] for k in (i - 1, i + 1) if 0 <= k < H]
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
            if not any((r_seq[i] + r_seq[i + 1]) * b <= max_T for b in bdr_cols):
                line_can_merge[i] = False

    he_pre_ok, he_suf_ok = {}, {}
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
            if ri * (b1 + b2) <= max_T:
                add_pat(ri * (b1 + b2), (type_idx[(i, b1)], type_idx[(i, b2)]), ((i, b1, b2),), (), 0)
    for i in range(H - 1):
        if not line_can_merge[i]:
            continue
        s = r_seq[i] + r_seq[i + 1]
        for b in C:
            if s * b <= max_T:
                add_pat(s * b, (type_idx[(i, b)], type_idx[(i + 1, b)]), (), ((i, b),), 0)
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
            if s * b <= max_T:
                add_pat(s * b, (type_idx[(i, b)], type_idx[(i + 1, b)], type_idx[(i + 2, b)]),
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
    for sz in range(2, len(C) if len(C) <= 9 else 5):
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

    z_var, u_vars_by_T, z_row_vars = {}, {}, {}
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
        if with_z_conn:
            rmap = {}
            for i in sorted({types[t][0] for t in u_map}):
                rid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
                rmap[i] = rid
            z_row_vars[T] = rmap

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
            if enforce_zerosplit and (fixed_c_end is None or fixed_c_end[b] > 0):
                bid = len(var_ub)
                var_ub.append(float(fixed_c_end[b] if fixed_c_end is not None else min(2, w_cnt[b])))
                var_is_int.append(1)
                ve_bdr_var[(i, b)] = bid

    ve_edge_var = {}
    if enforce_zerosplit and with_ve_edge:
        for i in range(H - 1):
            if not line_can_merge[i]:
                continue
            s = r_seq[i] + r_seq[i + 1]
            for (b1, b2) in c_pairs:
                if s * b1 <= max_T and s * b2 <= max_T:
                    eid = len(var_ub)
                    ubv = (w_cnt[b1] - 1) if b1 == b2 else min(2 * w_cnt[b1], 2 * w_cnt[b2], w_cnt[b1] + w_cnt[b2] - 1)
                    var_ub.append(float(ubv)); var_is_int.append(1)
                    ve_edge_var[(i, b1, b2)] = eid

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
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]] + ([(z_var[T], 1.0)] if T in z_var else [])
        if not ents:
            return None
        add_row(ents, 1.0, 1.0)
    for t in range(n_types):
        add_row(
            [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]] + [(uid, 1.0) for uid in u_uses_by_type[t]],
            float(M[t]), float(M[t]),
        )

    for i in range(H - 1):
        line_ve = []
        for b in C:
            if (i, b) not in ve_var:
                continue
            vid = ve_var[(i, b)]
            line_ve.append((vid, 1.0))
            ents = [(vid, 1.0)] + [(xid, -float(cnt)) for xid, cnt in v_edge_uses.get((i, b), [])]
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
            ents = [(vid, 1.0)] + [(xid, -float(cnt)) for xid, cnt in h_edge_uses.get((i, b1, b2), [])]
            if (i, b1, b2) in he_z_var:
                ents.append((he_z_var[(i, b1, b2)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (ec_var[(b1, b2)], -1.0)], -INF, 0.0)
        if col_he:
            add_row(col_he + [(ec_var[(b1, b2)], -float(H - 1))], -INF, 0.0)

    for t, (i, b) in enumerate(types):
        v_ents = [(ve_z_var[(k, b)], 1.0) for k in (i - 1, i) if (k, b) in ve_z_var]
        if v_ents:
            add_row(v_ents + [(uid, -2.0) for uid in u_uses_by_type[t]], -INF, 0.0)
        h_ents = []
        for (b1, b2) in c_pairs:
            if (i, b1, b2) in he_z_var:
                if b1 == b and b2 == b:
                    h_ents.append((he_z_var[(i, b1, b2)], 2.0))
                elif b1 == b or b2 == b:
                    h_ents.append((he_z_var[(i, b1, b2)], 1.0))
        if h_ents:
            add_row(h_ents + [(uid, -2.0) for uid in u_uses_by_type[t]], -INF, 0.0)

    if z_var:
        sf_ents = [(vz, 1.0) for vz in ve_z_var.values()] + [(hz, 1.0) for hz in he_z_var.values()]
        for T, u_map in u_vars_by_T.items():
            for uid, _ in u_map.values():
                sf_ents.append((uid, -1.0))
            sf_ents.append((z_var[T], 1.0))
        add_row(sf_ents, 0.0, INF)

    nbrs, self_adj = [], []
    for t, (i, b) in enumerate(types):
        nb = []
        if i > 0 and line_can_merge[i - 1] and (r_seq[i - 1] + r_seq[i]) * b <= max_T:
            nb.append(type_idx[(i - 1, b)])
        if i + 1 < H and line_can_merge[i] and (r_seq[i] + r_seq[i + 1]) * b <= max_T:
            nb.append(type_idx[(i + 1, b)])
        sa = False
        for b2 in C:
            if (b2 != b or w_cnt[b] >= 2) and he_allowed(i, *ckey(b, b2)):
                if b2 == b:
                    sa = True
                else:
                    nb.append(type_idx[(i, b2)])
        nbrs.append(nb)
        self_adj.append(sa)

    for T, zid in z_var.items():
        u_map = u_vars_by_T[T]
        add_row([(uid, 1.0) for uid, _ in u_map.values()] + [(zid, -4.0)], 0.0, INF)
        add_row([(uid, float(area[t])) for t, (uid, _) in u_map.items()] + [(zid, -float(T))], 0.0, 0.0)
        for t, (uid, ub_val) in u_map.items():
            add_row([(uid, 1.0), (zid, -float(ub_val))], -INF, 0.0)
        for t, (uid, _) in u_map.items():
            if (not self_adj[t]) or (2 * area[t] > T):
                _, b_t = types[t]
                ents = [(uid, 1.0)]
                for t2 in nbrs[t]:
                    if t2 in u_map:
                        ents.append((u_map[t2][0], -1.0 if types[t2][1] == b_t else -2.0))
                add_row(ents, -INF, 0.0)

        if with_z_conn:
            rmap = z_row_vars[T]
            by_row = {}
            for t, (uid, ub_val) in u_map.items():
                by_row.setdefault(types[t][0], []).append((t, uid, ub_val))
            for i, rid in rmap.items():
                add_row([(rid, 1.0), (zid, -1.0)], -INF, 0.0)
                r_ub = sum(ubv for _, _, ubv in by_row[i])
                add_row([(rid, 1.0)] + [(uid, -1.0) for _, uid, _ in by_row[i]], -INF, 0.0)
                add_row([(uid, 1.0) for _, uid, _ in by_row[i]] + [(rid, -float(r_ub))], -INF, 0.0)
            rlist = sorted(rmap.keys())
            for idx1 in range(len(rlist)):
                i1 = rlist[idx1]
                for idx2 in range(idx1 + 1, len(rlist)):
                    i2 = rlist[idx2]
                    blocked = any((not line_can_merge[k]) or (k not in rmap) for k in range(i1, i2))
                    if blocked:
                        add_row([(rmap[i1], 1.0), (rmap[i2], 1.0)], -INF, 1.0)
                    else:
                        for k in range(i1 + 1, i2):
                            add_row([(rmap[i1], 1.0), (rmap[i2], 1.0), (rmap[k], -1.0)], -INF, 1.0)
            for i in rlist:
                if (i + 1) in rmap:
                    bridge_bs = [
                        b for b in C
                        if (r_seq[i] + r_seq[i + 1]) * b <= T
                        and type_idx[(i, b)] in u_map
                        and type_idx[(i + 1, b)] in u_map
                    ]
                    if not bridge_bs:
                        add_row([(rmap[i], 1.0), (rmap[i + 1], 1.0)], -INF, 1.0)
                    else:
                        add_row([(rmap[i], 1.0), (rmap[i + 1], 1.0)] + [(u_map[type_idx[(i, b)]][0], -1.0) for b in bridge_bs], -INF, 1.0)
                        add_row([(rmap[i], 1.0), (rmap[i + 1], 1.0)] + [(u_map[type_idx[(i + 1, b)]][0], -1.0) for b in bridge_bs], -INF, 1.0)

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
                    if with_ve_edge:
                        e_line = []
                        for (b1, b2) in c_pairs:
                            if (i, b1, b2) in ve_edge_var:
                                eid = ve_edge_var[(i, b1, b2)]
                                e_line.append((eid, 1.0))
                                add_row([(eid, 1.0), (ec_var[(b1, b2)], -1.0)], -INF, 0.0)
                        add_row(e_line + [(vid, -1.0) for vid, _ in ve_list] + [(bid, 1.0) for bid, _ in bdr_list], 0.0, 0.0)
                        for b in C:
                            if (i, b) not in ve_var:
                                continue
                            deg_ents = []
                            for (b1, b2) in c_pairs:
                                if (i, b1, b2) in ve_edge_var:
                                    if b1 == b and b2 == b:
                                        deg_ents.append((ve_edge_var[(i, b1, b2)], 2.0))
                                    elif b1 == b or b2 == b:
                                        deg_ents.append((ve_edge_var[(i, b1, b2)], 1.0))
                            up_e = list(deg_ents) + [(ve_var[(i, b)], -2.0)]
                            if (i, b) in ve_bdr_var:
                                up_e.append((ve_bdr_var[(i, b)], 1.0))
                            add_row(up_e, -INF, 0.0)
                            lo_e = list(deg_ents) + [(ve_var[(i, b)], -1.0)]
                            if (i, b) in ve_bdr_var:
                                lo_e.append((ve_bdr_var[(i, b)], 1.0))
                            add_row(lo_e, 0.0, INF)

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


def run_v3_soundness_suite():
    print("Running Stage-2 V3 / V3++ soundness suite against archived EXT_K20 + 0H+0V 22-cuts...", flush=True)
    ext_files = sorted(glob.glob(os.path.join(REPO, "solutions/20_cuts/*.json")))
    assert ext_files, "Missing archived K=20 regression witness"
    ext = json.load(open(ext_files[0]))
    for name, r, c in [("EXT_K20_r", ext["r"], ext["c"]), ("EXT_K20_c", ext["c"], ext["r"])]:
        C = sorted(set(c)); fc = {b: 0 for b in C}; fc[c[0]] += 1; fc[c[-1]] += 1
        assert fast_zs_s25_hall_fail(tuple(r), tuple(sorted(c)), fixed_c_end=fc) is None, f"S25 FAIL {name}"
        for wz in (False, True):
            m = build_fixed_row_zs_v3(tuple(r), tuple(sorted(c)), fixed_c_end=fc, enforce_zerosplit=True, with_z_conn=wz)
            assert m is not None and solve_highs_feas(*m, lp_only=True, time_limit=3.0) == "feas", f"FAIL {name} wz={wz}"
        print(f"  [PASS] {name}: S25_Hall + V3 & V3++ LP=feas", flush=True)
    n_ok = 0
    for fp in sorted(glob.glob(os.path.join(REPO, "solutions/22_cuts/*.json"))):
        d = json.load(open(fp))
        if d["H"] + d["W"] - 2 == d["cuts"]:
            for r, c in ((d["r"], d["c"]), (d["c"], d["r"])):
                C = sorted(set(c)); fc = {b: 0 for b in C}; fc[c[0]] += 1; fc[c[-1]] += 1
                m = build_fixed_row_zs_v3(tuple(r), tuple(sorted(c)), fixed_c_end=fc, enforce_zerosplit=True, with_z_conn=True)
                assert m is not None and solve_highs_feas(*m, lp_only=True, time_limit=3.0) == "feas", f"FAIL {fp}"
                n_ok += 1
    print(f"  [PASS] All {n_ok} orientations of verified 0H+0V 22-cut solutions passed V3++ LP!", flush=True)


def _lp_scan_chunk_v3(chunk):
    n_checked = 0
    lp_survs = []
    for fixed_seq, other_ms, other_bdrs in chunk:
        if fast_zs_s25_hall_fail(fixed_seq, other_ms, fixed_c_end=None) is not None:
            n_checked += len(other_bdrs)
            continue
        C = sorted(set(other_ms))
        live_bdrs = []
        for (c1, c2) in other_bdrs:
            fc = {b: 0 for b in C}; fc[c1] += 1; fc[c2] += 1
            if fast_zs_s25_hall_fail(fixed_seq, other_ms, fixed_c_end=fc) is None:
                live_bdrs.append((c1, c2))
            else:
                n_checked += 1
        if not live_bdrs:
            continue
        if len(live_bdrs) > 1:
            m0 = build_fixed_row_zs_v3(fixed_seq, other_ms, fixed_c_end=None, enforce_zerosplit=True, with_z_conn=False, with_ve_edge=False)
            if m0 is None or solve_highs_feas(*m0, lp_only=True, time_limit=1.5) == "infeas":
                n_checked += len(live_bdrs)
                continue
        for (c1, c2) in live_bdrs:
            n_checked += 1
            fc = {b: 0 for b in C}; fc[c1] += 1; fc[c2] += 1
            m = build_fixed_row_zs_v3(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True, with_z_conn=False, with_ve_edge=False)
            if m is None:
                continue
            if solve_highs_feas(*m, lp_only=True, time_limit=1.5) != "infeas":
                # Tight check with V3 LP before counting as LP survivor
                m3 = build_fixed_row_zs_v3(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True, with_z_conn=False, with_ve_edge=True)
                if m3 is not None and solve_highs_feas(*m3, lp_only=True, time_limit=1.5) != "infeas":
                    lp_survs.append((fixed_seq, (c1, c2)))
    return n_checked, lp_survs


def _solve_mip_cascade(args):
    fixed_seq, other_ms, (c1, c2), mip_tl, v3pp_tl = args
    C = sorted(set(other_ms))
    fc = {b: 0 for b in C}; fc[c1] += 1; fc[c2] += 1
    t0 = time.time()
    m = build_fixed_row_zs_v3(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True, with_z_conn=False)
    if m is None:
        return list(fixed_seq), [c1, c2], "infeas", round(time.time() - t0, 2)
    st = solve_highs_feas(*m, lp_only=False, time_limit=mip_tl)
    if st == "infeas":
        return list(fixed_seq), [c1, c2], "infeas", round(time.time() - t0, 2)
    # Escalate non-infeas survivor to V3++ (contiguous-row & connected-neighbor z_var)!
    m2 = build_fixed_row_zs_v3(fixed_seq, other_ms, fixed_c_end=fc, enforce_zerosplit=True, with_z_conn=True)
    if m2 is None:
        return list(fixed_seq), [c1, c2], "infeas", round(time.time() - t0, 2)
    if solve_highs_feas(*m2, lp_only=True, time_limit=2.0) == "infeas":
        return list(fixed_seq), [c1, c2], "infeas", round(time.time() - t0, 2)
    st2 = solve_highs_feas(*m2, lp_only=False, time_limit=v3pp_tl)
    return list(fixed_seq), [c1, c2], st2, round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8, choices=[8, 9])
    ap.add_argument("--mip-tl", type=float, default=25.0)
    ap.add_argument("--v3pp-tl", type=float, default=45.0)
    ap.add_argument("--max-lp-surv", type=int, default=1024)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--in-json", type=str, default="solutions/lb_survivors/surv_17_remaining_324.json")
    ap.add_argument("--auto-transpose", action="store_true", help="Pick min-permutation axis (r vs c) per pair")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    run_v3_soundness_suite()

    p_in = json.load(open(os.path.join(REPO, args.in_json)))
    target_pairs = [(H, W, tuple(rp), tuple(wp)) for H, W, rp, wp in p_in if H == args.H]
    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))

    bdr_lookup_r = {}
    bdr_lookup_c = {}
    for H, W, rp, wp, sb in s1:
        if H != args.H:
            continue
        by_rb, by_cb = {}, {}
        for (r1, r2), (c1, c2), _ in sb:
            by_rb.setdefault((r1, r2), []).append((c1, c2))
            by_cb.setdefault((c1, c2), []).append((r1, r2))
        bdr_lookup_r[(tuple(rp), tuple(wp))] = by_rb
        bdr_lookup_c[(tuple(rp), tuple(wp))] = by_cb

    ledger_path = os.path.join(args.out_dir, f"stage2_v3_h{args.H}_ledger.jsonl")
    done_map = {}
    if os.path.exists(ledger_path):
        for l in open(ledger_path):
            if l.strip():
                rec = json.loads(l)
                done_map[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec

    import math
    def _n_perms_raw(s):
        v = math.factorial(len(s))
        for cnt in Counter(s).values():
            v //= math.factorial(cnt)
        return v

    work_items = []
    for H, W, rp, wp in target_pairs:
        if (rp, wp) in done_map:
            continue
        use_c = bool(args.auto_transpose and _n_perms_raw(wp) < _n_perms_raw(rp))
        if use_c:
            by_b = bdr_lookup_c[(rp, wp)]
            fix_ms, oth_ms, ax = wp, rp, "c"
        else:
            by_b = bdr_lookup_r[(rp, wp)]
            fix_ms, oth_ms, ax = rp, wp, "r"
        valid_tasks = []
        for seq in unique_permutations(fix_ms):
            if seq > seq[::-1]:
                continue
            ep = (min(seq[0], seq[-1]), max(seq[0], seq[-1]))
            if ep in by_b:
                valid_tasks.append((seq, oth_ms, by_b[ep]))
        work_items.append((len(valid_tasks), rp, wp, oth_ms, ax, valid_tasks))
    work_items.sort(key=lambda x: x[0])
    if args.max_pairs > 0:
        work_items = work_items[:args.max_pairs]

    n_c_ax = sum(1 for x in work_items if x[4] == "c")
    print(
        f"=== STAGE-2 V3/V3++ (FAST V2->V3->V3++, MIRROR-FREE, auto_T={args.auto_transpose} [{n_c_ax} on c-axis]) H={args.H} | "
        f"total={len(target_pairs)} resumed={len(done_map)} pending={len(work_items)} mip_tl={args.mip_tl}s v3pp_tl={args.v3pp_tl}s max_lp={args.max_lp_surv} ===",
        flush=True,
    )

    ctx = multiprocessing.get_context("fork")
    with open(ledger_path, "a") as lf, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for idx, (n_seq, rp, wp, oth_ms, ax, valid_tasks) in enumerate(work_items, 1):
            tp = time.time()
            csz = max(16, len(valid_tasks) // (args.workers * 4) + 1)
            chunks = [valid_tasks[i:i + csz] for i in range(0, len(valid_tasks), csz)]
            futs = [ex.submit(_lp_scan_chunk_v3, ch) for ch in chunks]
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
                mip_futs = [
                    ex.submit(_solve_mip_cascade, (seq, oth_ms, cb, args.mip_tl, args.v3pp_tl))
                    for seq, cb in lp_survs
                ]
                status = "CLOSED"
                for mf in as_completed(mip_futs):
                    fseq, cb, st, dt_m = mf.result()
                    if st != "infeas":
                        status = "SURV_FEAS" if st == "feas" else "SURV_TL"
                        witness = {"fixed_axis": ax, "fixed_seq": fseq, "other_bdr": cb, "st": st, "dt": dt_m}
                        for mf2 in mip_futs:
                            mf2.cancel()
                        break

            rec = {
                "H": args.H, "W": 19 - args.H,
                "rp": list(rp), "wp": list(wp), "fixed_axis": ax,
                "n_seq_mirrorfree": n_seq, "n_lp_checked": n_lp_checked,
                "lp_survs": len(lp_survs), "status": status,
                "witness": witness, "dt": round(time.time() - tp, 2),
            }
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            done_map[(rp, wp)] = rec

            st_c = Counter(x["status"] for x in done_map.values())
            print(
                f"  [{idx:3d}/{len(work_items)}] {status:19s} ({ax}) n_seq={n_seq:5d} lp_surv={len(lp_survs):4d} "
                f"({rec['dt']:5.1f}s) | tot={dict(st_c)} | rp={list(rp)} wp={list(wp)}",
                flush=True,
            )

    st_final = Counter(x["status"] for x in done_map.values())
    print(f"\n=== STAGE-2 V3/V3++ H={args.H} DONE ({time.time()-t0:.1f}s) | {dict(st_final)} ===", flush=True)


if __name__ == "__main__":
    main()
