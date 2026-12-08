import json
import os
import time
import itertools
import multiprocessing as mp
from collections import Counter
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import milp, LinearConstraint, Bounds


def build_rowslot_model(rp, wp, enforce_zerosplit=True, targets=None):
    """
    100% mathematically sound, ORDER-INDEPENDENT Individual-Row-Slot Path-Adjacency MILP!
    Labels each of the H rows individually (i = 0..H-1, height r[i] = rp[i]), preventing
    duplicate row heights (e.g. multiple 1-rows) from illegally pooling cells across
    non-adjacent rows!
    """
    if targets is None:
        targets = list(range(1, 50))
    max_T = max(targets)
    t_set = set(targets)

    H, W = len(rp), len(wp)
    r = list(rp)
    w_cnt = Counter(wp)
    C = sorted(w_cnt.keys())
    w_min1 = C[0]
    w_min2 = C[1] if len(C) > 1 else w_min1

    # Cell types: (i, b) for i in 0..H-1, b in C; exact count M[i, b] = w_cnt[b]!
    types = []
    type_idx = {}
    M = []
    area = []
    delta = []
    all_areas = []
    for i in range(H):
        ri = r[i]
        r_other = min(r[k] for k in range(H) if k != i)
        for b in C:
            w_other = w_min1 if (b != w_min1 or w_cnt[w_min1] > 1) else w_min2
            t = len(types)
            types.append((i, b))
            type_idx[(i, b)] = t
            cnt = w_cnt[b]
            M.append(cnt)
            ar = ri * b
            area.append(ar)
            delta.append(min(ri * w_other, r_other * b))
            all_areas.extend([ar] * cnt)
    all_areas.sort()
    min_4_area = sum(all_areas[:4]) if len(all_areas) >= 4 else max_T + 1
    n_types = len(types)

    r_pairs = [(i1, i2) for i1 in range(H) for i2 in range(i1 + 1, H)]
    c_pairs = [(C[j1], C[j2]) for j1 in range(len(C)) for j2 in range(j1, len(C)) if not (j1 == j2 and w_cnt[C[j1]] < 2)]

    def rkey(i1, i2): return (i1, i2) if i1 < i2 else (i2, i1)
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
    for t, (i, b) in enumerate(types):
        add_pat(r[i] * b, (t,), (), ())
    # Size 2 H (in row i) & V (between rows i1 < i2 in col width b)
    for i in range(H):
        ri = r[i]
        for (b1, b2) in c_pairs:
            ar = ri * (b1 + b2)
            if ar <= max_T:
                add_pat(ar, (type_idx[(i, b1)], type_idx[(i, b2)]), ((i, b1, b2),), ())
    for b in C:
        for (i1, i2) in r_pairs:
            ar = (r[i1] + r[i2]) * b
            if ar <= max_T:
                add_pat(ar, (type_idx[(i1, b)], type_idx[(i2, b)]), (), ((b, i1, i2),))
    # Size 3 H (in row i)
    for i in range(H):
        ri = r[i]
        for b2 in C:
            if ri * b2 >= max_T: continue
            for j1, b1 in enumerate(C):
                if ri * (b1 + b2) >= max_T: break
                for j3 in range(j1, len(C)):
                    b3 = C[j3]
                    ar = ri * (b1 + b2 + b3)
                    if ar > max_T: break
                    mc = Counter((b1, b2, b3))
                    if any(cnt > w_cnt[k] for k, cnt in mc.items()): continue
                    add_pat(ar, (type_idx[(i, b1)], type_idx[(i, b2)], type_idx[(i, b3)]),
                            ((i, *ckey(b1, b2)), (i, *ckey(b2, b3))), ())
    # Size 3 V (middle row i2, outer rows i1 < i3 distinct from i2)
    for b in C:
        for i2 in range(H):
            if r[i2] * b >= max_T: continue
            for i1 in range(H):
                if i1 == i2 or (r[i1] + r[i2]) * b >= max_T: continue
                for i3 in range(i1 + 1, H):
                    if i3 == i2: continue
                    ar = (r[i1] + r[i2] + r[i3]) * b
                    if ar <= max_T:
                        add_pat(ar, (type_idx[(i1, b)], type_idx[(i2, b)], type_idx[(i3, b)]),
                                (), ((b, *rkey(i1, i2)), (b, *rkey(i2, i3))))
    # Size 3 L-tromino: corner (i1, b1), horiz arm (i1, b2), vert arm (i2, b1)
    for i1 in range(H):
        r1 = r[i1]
        for b1 in C:
            v1 = r1 * b1
            if v1 >= max_T - 1: continue
            for b2 in C:
                if b2 == b1 and w_cnt[b1] < 2: continue
                v12 = v1 + r1 * b2
                if v12 >= max_T: continue
                he = (i1, *ckey(b1, b2))
                for i2 in range(H):
                    if i2 == i1: continue
                    ar = v12 + r[i2] * b1
                    if ar <= max_T:
                        ve = (b1, *rkey(i1, i2))
                        add_pat(ar, (type_idx[(i1, b1)], type_idx[(i1, b2)], type_idx[(i2, b1)]), (he,), (ve,))

    var_ub = []
    var_is_int = []
    rows, cols, vals, lbs, ubs = [], [], [], [], []

    def add_row(entries, lb, ub):
        r_idx = len(lbs)
        for c_idx, v in entries:
            rows.append(r_idx); cols.append(c_idx); vals.append(v)
        lbs.append(lb); ubs.append(ub)

    # Binary er[i1, i2] in {0, 1}
    er_var = {}
    for p in r_pairs:
        vid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
        er_var[p] = vid
    # Integer ec[b1, b2]
    ec_var = {}
    for (b1, b2) in c_pairs:
        vid = len(var_ub)
        ubv = (w_cnt[b1] - 1) if b1 == b2 else min(2 * w_cnt[b1], 2 * w_cnt[b2], w_cnt[b1] + w_cnt[b2] - 1)
        var_ub.append(float(ubv)); var_is_int.append(1)
        ec_var[(b1, b2)] = vid
    # Binary r_end[i] in {0, 1}, integer c_end[b] in {0, 1, 2}
    r_end_var = {}
    for i in range(H):
        vid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
        r_end_var[i] = vid
    c_end_var = {}
    for b in C:
        vid = len(var_ub); var_ub.append(float(min(2, w_cnt[b]))); var_is_int.append(1)
        c_end_var[b] = vid

    # Exact path constraints on individual rows 0..H-1:
    add_row([(er_var[p], 1.0) for p in r_pairs], float(H - 1), float(H - 1))
    add_row([(r_end_var[i], 1.0) for i in range(H)], 2.0, 2.0)
    for i in range(H):
        ents = [(r_end_var[i], 1.0)] + [(er_var[rkey(i, j)], 1.0) for j in range(H) if j != i]
        add_row(ents, 2.0, 2.0)
    # No-cycle (3, 4-subsets; or all subsets up to H-1 if H <= 9 -> 501 subsets max!)
    sub_lim = H if H <= 9 else 5
    for sz in range(3, sub_lim):
        for S in itertools.combinations(range(H), sz):
            ents = [(er_var[(S[a], S[b])], 1.0) for a in range(sz) for b in range(a + 1, sz)]
            add_row(ents, -np.inf, float(sz - 1))

    # Symmetry breaking among identical row heights: if r[i] == r[i+1], order their endpoint / degree?
    # Wait: NEVER break symmetry in a way that could break anything — skip symmetry breaking to guarantee 100% soundness!

    # Path constraints on ec
    add_row([(ec_var[p], 1.0) for p in c_pairs], float(W - 1), float(W - 1))
    add_row([(c_end_var[b], 1.0) for b in C], 2.0, 2.0)
    for b in C:
        ents = [(c_end_var[b], 1.0)]
        for (b1, b2) in c_pairs:
            if b1 == b and b2 == b: ents.append((ec_var[(b1, b2)], 2.0))
            elif b1 == b or b2 == b: ents.append((ec_var[(b1, b2)], 1.0))
        add_row(ents, float(2 * w_cnt[b]), float(2 * w_cnt[b]))
    for sz in range(2, len(C) if len(C) <= 9 else 5):
        for S in itertools.combinations(C, sz):
            Sset = set(S)
            ents = [(ec_var[p], 1.0) for p in c_pairs if p[0] in Sset and p[1] in Sset]
            if ents: add_row(ents, -np.inf, float(sum(w_cnt[b] for b in S) - 1))

    # x_P variables
    x_vars_by_T = {T: [] for T in targets}
    x_uses_by_type = [[] for _ in range(n_types)]
    h_edge_uses = {}
    v_edge_uses = {}
    for T in targets:
        for (cells, hedges, vedges) in pats_by_T[T]:
            vid = len(var_ub); var_ub.append(1.0); var_is_int.append(1)
            x_vars_by_T[T].append(vid)
            for t, cnt in Counter(cells).items(): x_uses_by_type[t].append((vid, cnt))
            for he, cnt in Counter(hedges).items(): h_edge_uses.setdefault(he, []).append((vid, cnt))
            for ve, cnt in Counter(vedges).items(): v_edge_uses.setdefault(ve, []).append((vid, cnt))

    # z_T and u_{T, t} (>= 4 cells)
    z_var = {}
    u_vars_by_T = {}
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

    # Total erased edges ve[i1, i2, b], ve_z, ve_bdr and he[b1, b2, i], he_z, he_bdr
    ve_var, ve_z_var, ve_bdr_var = {}, {}, {}
    for (i1, i2) in r_pairs:
        for b in C:
            if (r[i1] + r[i2]) * b > max_T: continue
            vid = len(var_ub); var_ub.append(float(w_cnt[b])); var_is_int.append(1)
            ve_var[(i1, i2, b)] = vid
            t1, t2 = type_idx[(i1, b)], type_idx[(i2, b)]
            if any((r[i1] + r[i2]) * b <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items()):
                vzid = len(var_ub); var_ub.append(float(w_cnt[b])); var_is_int.append(1)
                ve_z_var[(i1, i2, b)] = vzid
            if enforce_zerosplit:
                bid = len(var_ub); var_ub.append(float(min(2, w_cnt[b]))); var_is_int.append(1)
                ve_bdr_var[(i1, i2, b)] = bid

    he_var, he_z_var, he_bdr_var = {}, {}, {}
    for (b1, b2) in c_pairs:
        for i in range(H):
            if r[i] * (b1 + b2) > max_T: continue
            vid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
            he_var[(b1, b2, i)] = vid
            t1, t2 = type_idx[(i, b1)], type_idx[(i, b2)]
            if any(r[i] * (b1 + b2) <= T and t1 in u_map and t2 in u_map for T, u_map in u_vars_by_T.items()):
                hzid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
                he_z_var[(b1, b2, i)] = hzid
            if enforce_zerosplit:
                bid = len(var_ub); var_ub.append(float(W - 1)); var_is_int.append(1)
                he_bdr_var[(b1, b2, i)] = bid

    n_vars = len(var_ub)

    # C1: Target coverage
    for T in targets:
        ents = [(vid, 1.0) for vid in x_vars_by_T[T]]
        if T in z_var: ents.append((z_var[T], 1.0))
        if not ents: return None
        add_row(ents, 1.0, 1.0)

    # C2: Exact individual-row cell conservation!
    for t in range(n_types):
        ents = [(vid, float(cnt)) for vid, cnt in x_uses_by_type[t]]
        for uid in u_uses_by_type[t]: ents.append((uid, 1.0))
        add_row(ents, float(M[t]), float(M[t]))

    # C3: Edge accounting & capacity!
    for (i1, i2) in r_pairs:
        line_ve = []
        for b in C:
            if (i1, i2, b) not in ve_var: continue
            vid = ve_var[(i1, i2, b)]
            line_ve.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in v_edge_uses.get((b, i1, i2), []): ents.append((xid, -float(cnt)))
            if (i1, i2, b) in ve_z_var: ents.append((ve_z_var[(i1, i2, b)], -1.0))
            add_row(ents, 0.0, 0.0)
            add_row([(vid, 1.0), (er_var[(i1, i2)], -float(w_cnt[b]))], -np.inf, 0.0)
        if line_ve:
            add_row(line_ve + [(er_var[(i1, i2)], -float(W - 1))], -np.inf, 0.0)

    for (b1, b2) in c_pairs:
        line_he = []
        for i in range(H):
            if (b1, b2, i) not in he_var: continue
            vid = he_var[(b1, b2, i)]
            line_he.append((vid, 1.0))
            ents = [(vid, 1.0)]
            for xid, cnt in h_edge_uses.get((i, b1, b2), []): ents.append((xid, -float(cnt)))
            if (b1, b2, i) in he_z_var: ents.append((he_z_var[(b1, b2, i)], -1.0))
            add_row(ents, 0.0, 0.0)
            # In EACH single row i, at most ec[b1, b2] horizontal edges of type (b1, b2)!
            add_row([(vid, 1.0), (ec_var[(b1, b2)], -1.0)], -np.inf, 0.0)
        if line_he:
            add_row(line_he + [(ec_var[(b1, b2)], -float(H - 1))], -np.inf, 0.0)

    # C3b: Bound ve_z, he_z by u_{T, (i, b)} stubs AND enforce connectivity lower bound on z_T!
    for t, (i, b) in enumerate(types):
        v_ents = [(ve_z_var[(i1, i2, b)], 1.0) for (i1, i2) in r_pairs if (i1, i2, b) in ve_z_var and (i1 == i or i2 == i)]
        if v_ents:
            add_row(v_ents + [(uid, -2.0) for uid in u_uses_by_type[t]], -np.inf, 0.0)
        h_ents = []
        for (b1, b2) in c_pairs:
            if (b1, b2, i) in he_z_var:
                if b1 == b and b2 == b: h_ents.append((he_z_var[(b1, b2, i)], 2.0))
                elif b1 == b or b2 == b: h_ents.append((he_z_var[(b1, b2, i)], 1.0))
        if h_ents:
            add_row(h_ents + [(uid, -2.0) for uid in u_uses_by_type[t]], -np.inf, 0.0)
        # Every cell inside a z_T region (size >= 4, connected!) has degree >= 1!
        if u_uses_by_type[t]:
            deg_ents = list(v_ents) + list(h_ents) + [(uid, -1.0) for uid in u_uses_by_type[t]]
            add_row(deg_ents, 0.0, np.inf)

    # Global spanning-forest lower bound for z_T regions: sum(ve_z) + sum(he_z) >= sum(u) - sum(z)
    if z_var:
        z_ents = [(vid, 1.0) for vid in ve_z_var.values()] + [(vid, 1.0) for vid in he_z_var.values()]
        for T, zid in z_var.items():
            z_ents.append((zid, 1.0))
            for uid, _ in u_vars_by_T[T].values():
                z_ents.append((uid, -1.0))
        add_row(z_ents, 0.0, np.inf)

    # C4: z_T / u_{T, t} constraints
    nbrs = [[t2 for t2, (i2, b2) in enumerate(types) if t2 != t and (i2 == i or b2 == b)]
            for t, (i, b) in enumerate(types)]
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

    # C5: ZERO-SPLIT BORDER CONSTRAINTS on individual rows!
    if enforce_zerosplit:
        for (i1, i2) in r_pairs:
            bdr_list, ve_list = [], []
            for b in C:
                if (i1, i2, b) not in ve_var: continue
                bid, vid = ve_bdr_var[(i1, i2, b)], ve_var[(i1, i2, b)]
                bdr_list.append((bid, 1.0)); ve_list.append((vid, 1.0))
                add_row([(bid, 1.0), (vid, -1.0)], -np.inf, 0.0)
                add_row([(bid, 1.0), (c_end_var[b], -1.0)], -np.inf, 0.0)
            if bdr_list:
                add_row(bdr_list + [(er_var[(i1, i2)], -2.0)], -np.inf, 0.0)
                add_row(ve_list + [(bid, -float(W - 1)) for bid, _ in bdr_list], -np.inf, 0.0)
                for b in C:
                    if (i1, i2, b) in ve_var:
                        add_row([(ve_var[(i1, i2, b)], 1.0)] + [(bid, -float(w_cnt[b])) for bid, _ in bdr_list], -np.inf, 0.0)
        for (b1, b2) in c_pairs:
            bdr_list, he_list = [], []
            for i in range(H):
                if (b1, b2, i) not in he_var: continue
                bid, vid = he_bdr_var[(b1, b2, i)], he_var[(b1, b2, i)]
                bdr_list.append((bid, 1.0)); he_list.append((vid, 1.0))
                add_row([(bid, 1.0), (vid, -1.0)], -np.inf, 0.0)
                add_row([(bid, 1.0), (r_end_var[i], -float(W - 1))], -np.inf, 0.0)
            if bdr_list:
                add_row(bdr_list + [(ec_var[(b1, b2)], -2.0)], -np.inf, 0.0)
                add_row(he_list + [(bid, -float(H - 1)) for bid, _ in bdr_list], -np.inf, 0.0)
                for i in range(H):
                    if (b1, b2, i) in he_var:
                        add_row([(he_var[(b1, b2, i)], 1.0)] + [(bid, -1.0) for bid, _ in bdr_list], -np.inf, 0.0)

    A = csc_matrix((vals, (rows, cols)), shape=(len(lbs), n_vars))
    return n_vars, var_ub, var_is_int, A, np.array(lbs), np.array(ubs)


def check_slot_pair(args):
    H, W, rp, wp, enforce_zs, tl, targets = args
    model = build_rowslot_model(rp, wp, enforce_zerosplit=enforce_zs, targets=targets)
    if model is None:
        return (H, W, rp, wp, "no_pat")
    n_vars, var_ub, var_is_int, A, lbs, ubs = model
    c = np.zeros(n_vars)
    res_lp = milp(c=c, integrality=np.zeros(n_vars),
                  bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
                  constraints=LinearConstraint(A, lbs, ubs),
                  options={"presolve": True, "time_limit": 5.0})
    if res_lp.status == 2:
        return (H, W, rp, wp, "lp_infeas")
    if tl <= 0:
        return (H, W, rp, wp, "lp_ok")
    res_mip = milp(c=c, integrality=np.array(var_is_int),
                   bounds=Bounds(np.zeros(n_vars), np.array(var_ub)),
                   constraints=LinearConstraint(A, lbs, ubs),
                   options={"presolve": True, "time_limit": tl})
    if res_mip.status == 2: return (H, W, rp, wp, "mip_infeas")
    elif res_mip.status == 0: return (H, W, rp, wp, "mip_feas")
    else: return (H, W, rp, wp, f"mip_other({res_mip.status})")


if __name__ == "__main__":
    # Sanity test on synthetic 4x4 zero-split + real 35x35 (9x12) with enforce_zs=False!
    ctx = mp.get_context("spawn")
    targets_syn = [5, 6, 7, 8, 10, 12, 18, 21, 35, 72, 78]
    with open("bh_sol_26_c25.json") as f: d = json.load(f)
    stasks = [
        (4, 4, (1, 2, 6, 7), (1, 3, 5, 8), True, 10.0, targets_syn),
        (len(d["r"]), len(d["c"]), tuple(sorted(d["r"])), tuple(sorted(d["c"])), False, 20.0, None),
    ]
    with ctx.Pool(2) as pool:
        sres = pool.map(check_slot_pair, stasks)
    for i, r in enumerate(sres):
        print(f"Sanity #{i}: {r[0]}x{r[1]} -> {r[4]}", flush=True)
        assert r[4] == "mip_feas", f"SANITY FAILED: {r}"

    # Quick probe on 5 (7,12) + 12 (8,11) + 12 (9,10) survivors from surv_17_zerosplit.json!
    with open("surv_17_zerosplit.json") as f: surv = json.load(f)
    p7 = [x for x in surv if x[0] == 7][:5]
    p8 = [x for x in surv if x[0] == 8 and x[4] == "mip_feas"][:12]
    p9 = [x for x in surv if x[0] == 9 and x[4] == "mip_feas"][:12]
    sample = p7 + p8 + p9
    print(f"\nProbing {len(sample)} hardest base-17 survivors (5 of 7x12, 12 of 8x11, 12 of 9x10) with Individual-Row-Slot Zero-Split MILP (tl=15s)...", flush=True)
    t0 = time.time()
    tasks = [(x[0], x[1], tuple(x[2]), tuple(x[3]), True, 15.0, None) for x in sample]
    with ctx.Pool(28) as pool:
        res = pool.map(check_slot_pair, tasks)
    print(f"Probe done ({time.time()-t0:.1f}s): {dict(Counter(r[4] for r in res))}", flush=True)
    for r in res:
        print(f"  ({r[0]}x{r[1]}) {r[2]} x {r[3]} -> {r[4]}")
