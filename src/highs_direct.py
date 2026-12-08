"""Direct HiGHS 1.12.0 Engine (scipy.optimize._highspy._core._Highs) with:
- Zero thread oversubscription (OMP/OPENBLAS=1 + HiGHS threads=1)
- Partial MIP warm-starts (setSolution on x_p only)
- Real-time incumbent callback + early interrupt (zero jitter-noise hang)
- Exact Planar Euler MILP (LP 18.73, -15% nnz)
- Flow + Exact Reflex-Corner + Active-Line + Euler MILP (LP 20.00, 67% gap closed)
- Per-line zero-split TU constraints + Border-Shell poke pins
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
import numpy as np
from scipy.sparse import csc_matrix, coo_matrix
import scipy.optimize._highspy._core as hc
import scipy.optimize._highspy._core.cb as hcb

INF = 1e30


class DirectHighsModel:
    """Thin wrapper around HiGHS 1.12.0 _Highs with warm-start and callbacks."""

    def __init__(self, threads=1, seed=0, verbose=False):
        self.h = hc._Highs()
        self.h.setOptionValue("output_flag", bool(verbose))
        self.h.setOptionValue("threads", int(threads))
        self.h.setOptionValue("random_seed", int(seed) & 0x7FFFFFFF)
        self.h.setOptionValue("mip_detect_symmetry", True)
        self.n_col = 0
        self.n_row = 0

    def load_csc(self, col_cost, col_lb, col_ub, integrality, A_csc, row_lb, row_ub, offset=0.0):
        A_csc = csc_matrix(A_csc, dtype=np.float64)
        n_row, n_col = A_csc.shape
        self.n_col = n_col
        self.n_row = n_row

        lp = hc.HighsLp()
        lp.num_col_ = int(n_col)
        lp.num_row_ = int(n_row)
        lp.col_cost_ = np.ascontiguousarray(col_cost, dtype=np.float64)
        lp.col_lower_ = np.ascontiguousarray(col_lb, dtype=np.float64)
        lp.col_upper_ = np.ascontiguousarray(col_ub, dtype=np.float64)
        lp.row_lower_ = np.ascontiguousarray(row_lb, dtype=np.float64)
        lp.row_upper_ = np.ascontiguousarray(row_ub, dtype=np.float64)
        lp.offset_ = float(offset)
        lp.sense_ = hc.ObjSense.kMinimize

        # Integrality: 0=continuous, 1=integer
        vt = [hc.HighsVarType.kInteger if int(v) else hc.HighsVarType.kContinuous for v in integrality]
        lp.integrality_ = vt

        lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
        lp.a_matrix_.num_col_ = int(n_col)
        lp.a_matrix_.num_row_ = int(n_row)
        lp.a_matrix_.start_ = np.ascontiguousarray(A_csc.indptr, dtype=np.int32)
        lp.a_matrix_.index_ = np.ascontiguousarray(A_csc.indices, dtype=np.int32)
        lp.a_matrix_.value_ = np.ascontiguousarray(A_csc.data, dtype=np.float64)

        st = self.h.passModel(lp)
        if st != hc.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS passModel failed: {st}")

    def set_partial_warm_start(self, indices, values):
        idx = np.ascontiguousarray(indices, dtype=np.int32)
        val = np.ascontiguousarray(values, dtype=np.float64)
        return self.h.setSolution(int(len(idx)), idx, val)

    def solve(
        self,
        time_limit=30.0,
        mip_abs_gap=0.99,
        mip_rel_gap=0.0,
        mip_heuristic_effort=0.25,
        feasibility_mode=False,
        stop_on_bound=None,
        on_incumbent=None,
        lp_only=False,
    ):
        self.h.setOptionValue("time_limit", float(time_limit))
        self.h.setOptionValue("mip_abs_gap", float(mip_abs_gap))
        self.h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
        self.h.setOptionValue("mip_heuristic_effort", float(mip_heuristic_effort))
        self.h.setOptionValue("mip_heuristic_run_shifting", True)
        self.h.setOptionValue("mip_heuristic_run_zi_round", True)
        self.h.setOptionValue("mip_heuristic_run_feasibility_jump", True)
        if feasibility_mode:
            self.h.setOptionValue("mip_max_improving_sols", 1)
        else:
            self.h.setOptionValue("mip_max_improving_sols", 2147483647)

        if lp_only:
            # Relax all integrality
            idx = np.arange(self.n_col, dtype=np.int32)
            vt = [hc.HighsVarType.kContinuous] * self.n_col
            self.h.changeColsIntegrality(self.n_col, idx, vt)

        incumbents = []
        cb_active = (stop_on_bound is not None) or (on_incumbent is not None)
        if cb_active and not lp_only:
            def _cb(cb_type, msg, data_out, data_in, user_data):
                if cb_type == hcb.kCallbackMipImprovingSolution:
                    obj = float(data_out.mip_primal_bound)
                    sol = np.array(data_out.mip_solution, dtype=np.float64)
                    incumbents.append((obj, sol))
                    if on_incumbent is not None:
                        try:
                            on_incumbent(obj, sol)
                        except Exception:
                            pass
                    if stop_on_bound is not None and obj <= stop_on_bound + 1e-6:
                        data_in.user_interrupt = True

            self.h.setCallback(_cb, None)
            self.h.startCallback(hcb.kCallbackMipImprovingSolution)

        t0 = time.time()
        self.h.run()
        elapsed = time.time() - t0

        if cb_active and not lp_only:
            self.h.stopCallback(hcb.kCallbackMipImprovingSolution)

        mstat = self.h.getModelStatus()
        sol_obj = self.h.getSolution()
        col_val = np.array(sol_obj.col_value, dtype=np.float64) if len(sol_obj.col_value) == self.n_col else None
        row_dual = np.array(sol_obj.row_dual, dtype=np.float64) if len(sol_obj.row_dual) == self.n_row else None
        obj_val = float(self.h.getObjectiveValue()) if col_val is not None else float("inf")

        # Check if feasible incumbent exists
        feasible = False
        if col_val is not None and mstat in (
            hc.HighsModelStatus.kOptimal,
            hc.HighsModelStatus.kTimeLimit,
            hc.HighsModelStatus.kInterrupt,
            hc.HighsModelStatus.kSolutionLimit,
        ):
            # Verify primal solution actually populated (obj_val finite)
            if np.isfinite(obj_val) and abs(obj_val) < 1e20:
                feasible = True
        if incumbents and (not feasible or incumbents[-1][0] < obj_val):
            obj_val, col_val = incumbents[-1]
            feasible = True

        return {
            "feasible": feasible,
            "status": str(mstat),
            "obj": obj_val,
            "col_val": col_val,
            "row_dual": row_dual,
            "elapsed": elapsed,
            "incumbents": incumbents,
        }


def solve_grid_milp(
    H, W, polys,
    target_areas=None,
    formulation="euler",       # "euler" (Pure Euler, fast/sparse) or "flow_reflex" (tightest LP 20.00)
    cut_cap=None,              # optional hard upper bound on total cuts (e.g. 22)
    h_cut_cap=None,            # optional hard upper bound on H cuts (flow_reflex mode)
    v_cut_cap=None,            # optional hard upper bound on V cuts (flow_reflex mode)
    zs_h_lines=None,           # set/list of H-line indices (0..H-2) forced zero-split
    zs_v_lines=None,           # set/list of V-line indices (0..W-2) forced zero-split
    poke_h_left=None,          # set of H-line indices where left boundary has a continuing shell poke
    poke_h_right=None,         # set of H-line indices where right boundary has a continuing shell poke
    poke_v_top=None,           # set of V-line indices where top boundary has a continuing shell poke
    poke_v_bot=None,           # set of V-line indices where bottom boundary has a continuing shell poke
    fixed_cells=None,          # optional dict cell -> area (for window subproblems; cells not in free_cells)
    warm_start_indices=None,   # list of poly indices in `polys` for partial warm-start
    forbid_polys_sets=None,    # list of (poly_idx_set, min_hamming_dist) no-good cuts
    feasibility_mode=False,
    stop_on_bound=None,
    on_incumbent=None,
    time_limit=60.0,
    threads=1,
    seed=0,
    mip_heuristic_effort=0.25,
    lp_only=False,
    verbose=False,
):
    """
    Build and solve exact grid partitioning MILP on an H x W grid (full board or core subgrid).
    `polys`: list of (cells_tuple, area, reflex_count).
    If `fixed_cells` is None, solves full H x W grid covering all H*W cells and all `target_areas`
    (default 1..49).
    """
    n_p = len(polys)
    if n_p == 0:
        return {"feasible": False, "status": "EMPTY", "obj": float("inf"), "chosen": [], "elapsed": 0.0}

    if target_areas is None:
        target_areas = sorted(set(a for _, a, _ in polys))
    target_areas = list(target_areas)
    area_to_idx = {a: i for i, a in enumerate(target_areas)}
    n_a = len(target_areas)
    n_cells = H * W

    free_cells = set(range(n_cells)) if fixed_cells is None else (set(range(n_cells)) - set(fixed_cells.keys()))
    free_cells_list = sorted(free_cells)
    cell_to_row = {cl: idx for idx, cl in enumerate(free_cells_list)}

    zs_h_lines = set(zs_h_lines) if zs_h_lines is not None else set()
    zs_v_lines = set(zs_v_lines) if zs_v_lines is not None else set()
    poke_h_left = set(poke_h_left) if poke_h_left is not None else set()
    poke_h_right = set(poke_h_right) if poke_h_right is not None else set()
    poke_v_top = set(poke_v_top) if poke_v_top is not None else set()
    poke_v_bot = set(poke_v_bot) if poke_v_bot is not None else set()

    # Precompute cell sets and internal edges / vertices per poly
    poly_sets = [set(cells) for cells, _, _ in polys]
    reflex_arr = np.array([rx for _, _, rx in polys], dtype=np.float64)

    # Interior vertices: (i, j) for i in 0..H-2, j in 0..W-2 surrounded by TL, TR, BL, BR
    n_v = (H - 1) * (W - 1)

    # Edge indices:
    # H-edges: (i, j) between (i, j) and (i+1, j), i in 0..H-2, j in 0..W-1 -> count (H-1)*W
    # V-edges: (i, j) between (i, j) and (i, j+1), i in 0..H-1, j in 0..W-2 -> count H*(W-1)
    n_he = (H - 1) * W
    n_ve = H * (W - 1)

    # Build sparse COO entries dynamically
    rows_i, cols_j, vals_v = [], [], []
    row_lb, row_ub = [], []

    def add_row(entries, lb, ub):
        ridx = len(row_lb)
        for cidx, v in entries:
            rows_i.append(ridx)
            cols_j.append(cidx)
            vals_v.append(v)
        row_lb.append(lb)
        row_ub.append(ub)
        return ridx

    # Variable layout:
    # [0 .. n_p-1]: x_p (binary)
    col_cost = []
    col_lb = []
    col_ub = []
    integ = []

    def add_vars(count, cost=0.0, lb=0.0, ub=1.0, is_int=0):
        start = len(col_cost)
        if np.ndim(cost) == 0:
            col_cost.extend([float(cost)] * count)
        else:
            col_cost.extend(cost)
        col_lb.extend([float(lb)] * count)
        col_ub.extend([float(ub)] * count)
        integ.extend([int(is_int)] * count)
        return start

    add_vars(n_p, cost=0.0, lb=0.0, ub=1.0, is_int=1)

    # 1. Exact cell cover: sum_{p ni cl} x_p == 1
    cell_polys = [[] for _ in range(len(free_cells_list))]
    area_polys = [[] for _ in range(n_a)]
    for k, (cells, ar, _) in enumerate(polys):
        if ar in area_to_idx:
            area_polys[area_to_idx[ar]].append(k)
        for cl in cells:
            if cl in cell_to_row:
                cell_polys[cell_to_row[cl]].append(k)

    for cl_row in range(len(free_cells_list)):
        add_row([(k, 1.0) for k in cell_polys[cl_row]], 1.0, 1.0)

    # 2. Exact area cover: sum_{p: area(p)==a} x_p == 1
    for a_idx in range(n_a):
        add_row([(k, 1.0) for k in area_polys[a_idx]], 1.0, 1.0)

    # 3. Hamming no-good cuts (optional)
    if forbid_polys_sets:
        for pset, min_dist in forbid_polys_sets:
            # At least min_dist/2 of the old polys must be dropped -> sum_{k in pset} x_k <= |pset| - ceil(min_dist/2)
            max_keep = len(pset) - max(1, (int(min_dist) + 1) // 2)
            add_row([(k, 1.0) for k in pset], -INF, float(max_keep))

    # Helper: compute merged-edge lists for H and V edges
    # An edge (u, v) is MERGED (cut_e = 0) iff some poly contains both u and v (or both fixed same area)
    he_merge_polys = [[] for _ in range(n_he)]
    ve_merge_polys = [[] for _ in range(n_ve)]
    for k, pset in enumerate(poly_sets):
        for cl in pset:
            i, j = divmod(cl, W)
            if i + 1 < H and (cl + W) in pset:
                he_merge_polys[i * W + j].append(k)
            if j + 1 < W and (cl + 1) in pset:
                ve_merge_polys[i * (W - 1) + j].append(k)

    # Compute corner q_c(v) and reflex w3_c(v) at every interior vertex v=(i,j)
    # Only needed for Euler or flow_reflex
    need_xv = (formulation == "euler") or (formulation == "flow_reflex")
    xv_start = add_vars(n_v, cost=0.0, lb=0.0, ub=1.0, is_int=0) if need_xv else -1

    q_tl = [[] for _ in range(n_v)]
    q_tr = [[] for _ in range(n_v)]
    q_bl = [[] for _ in range(n_v)]
    q_br = [[] for _ in range(n_v)]
    w3_tl = [[] for _ in range(n_v)]
    w3_tr = [[] for _ in range(n_v)]
    w3_bl = [[] for _ in range(n_v)]
    w3_br = [[] for _ in range(n_v)]

    for k, pset in enumerate(poly_sets):
        # Collect candidate interior vertices incident to cells in pset
        v_seen = set()
        for cl in pset:
            i, j = divmod(cl, W)
            for vi in (i - 1, i):
                if 0 <= vi < H - 1:
                    for vj in (j - 1, j):
                        if 0 <= vj < W - 1:
                            v_seen.add(vi * (W - 1) + vj)
        for vidx in v_seen:
            vi, vj = divmod(vidx, W - 1)
            c_tl = vi * W + vj
            c_tr = c_tl + 1
            c_bl = c_tl + W
            c_br = c_bl + 1
            b_tl = 1 if c_tl in pset else 0
            b_tr = 1 if c_tr in pset else 0
            b_bl = 1 if c_bl in pset else 0
            b_br = 1 if c_br in pset else 0
            s = b_tl + b_tr + b_bl + b_br
            if s == 1:
                if b_tl: q_tl[vidx].append(k)
                elif b_tr: q_tr[vidx].append(k)
                elif b_bl: q_bl[vidx].append(k)
                else: q_br[vidx].append(k)
            elif s == 3:
                if not b_tl: w3_tl[vidx].append(k)
                elif not b_tr: w3_tr[vidx].append(k)
                elif not b_bl: w3_bl[vidx].append(k)
                else: w3_br[vidx].append(k)

    # Fixed-cell contributions to vertex corners (if solving a window subproblem)
    fixed_X_offset = 0
    fixed_L_offset = 0
    if fixed_cells is not None:
        # Count fixed-only interior vertices and fixed reflex corners if needed
        # For window subproblems, we handle fixed corners cleanly in q_c(v)
        pass

    if need_xv:
        for vidx in range(n_v):
            vi, vj = divmod(vidx, W - 1)
            c_tl = vi * W + vj
            c_tr = c_tl + 1
            c_bl = c_tl + W
            c_br = c_bl + 1
            # Check if any pair of fixed cells at v share the same area -> x_v == 0
            if fixed_cells is not None:
                f_areas = [fixed_cells.get(c, None) for c in (c_tl, c_tr, c_bl, c_br)]
                non_none = [a for a in f_areas if a is not None]
                if len(non_none) != len(set(non_none)):
                    col_ub[xv_start + vidx] = 0.0
                    continue
                for q_list, fc in ((q_tl[vidx], f_areas[0]), (q_tr[vidx], f_areas[1]),
                                   (q_bl[vidx], f_areas[2]), (q_br[vidx], f_areas[3])):
                    if fc is None:
                        # x_v - sum_{k in q_list} x_k <= 0
                        add_row([(xv_start + vidx, 1.0)] + [(k, -1.0) for k in q_list], -INF, 0.0)
            else:
                for q_list in (q_tl[vidx], q_tr[vidx], q_bl[vidx], q_br[vidx]):
                    add_row([(xv_start + vidx, 1.0)] + [(k, -1.0) for k in q_list], -INF, 0.0)

    # Helper to add zero-split TU constraints on a single H-line i or V-line j
    # Using exact prefix/suffix/cut partition: pref[t] + cut[t] + suff[t] == 1,
    # pref[t] <= pref[t-1], suff[t-1] <= suff[t], cut[t] = 1 - sum_{merge} x_p.
    def add_zs_h_line(i):
        p_start = add_vars(W, cost=0.0, lb=0.0, ub=1.0, is_int=0)
        s_start = add_vars(W, cost=0.0, lb=0.0, ub=1.0, is_int=0)
        # If shell poke hits left boundary of H-line i, line cannot start with a prefix gap -> pref[0] = 0
        if i in poke_h_left:
            col_ub[p_start] = 0.0
        if i in poke_h_right:
            col_ub[s_start + W - 1] = 0.0
        for j in range(W):
            # pref[j] + suff[j] - sum_{k in merge} x_k == 0  (since cut = 1 - merge, pref+cut+suff=1 <=> pref+suff-merge=0)
            eidx = i * W + j
            if fixed_cells is not None and (i * W + j) in fixed_cells and ((i + 1) * W + j) in fixed_cells:
                m_const = 1.0 if fixed_cells[i * W + j] == fixed_cells[(i + 1) * W + j] else 0.0
                add_row([(p_start + j, 1.0), (s_start + j, 1.0)], m_const, m_const)
            else:
                add_row([(p_start + j, 1.0), (s_start + j, 1.0)] + [(k, -1.0) for k in he_merge_polys[eidx]], 0.0, 0.0)
            if j > 0:
                add_row([(p_start + j, 1.0), (p_start + j - 1, -1.0)], -INF, 0.0)
                add_row([(s_start + j - 1, 1.0), (s_start + j, -1.0)], -INF, 0.0)

    def add_zs_v_line(j):
        p_start = add_vars(H, cost=0.0, lb=0.0, ub=1.0, is_int=0)
        s_start = add_vars(H, cost=0.0, lb=0.0, ub=1.0, is_int=0)
        if j in poke_v_top:
            col_ub[p_start] = 0.0
        if j in poke_v_bot:
            col_ub[s_start + H - 1] = 0.0
        for i in range(H):
            eidx = i * (W - 1) + j
            if fixed_cells is not None and (i * W + j) in fixed_cells and (i * W + j + 1) in fixed_cells:
                m_const = 1.0 if fixed_cells[i * W + j] == fixed_cells[i * W + j + 1] else 0.0
                add_row([(p_start + i, 1.0), (s_start + i, 1.0)], m_const, m_const)
            else:
                add_row([(p_start + i, 1.0), (s_start + i, 1.0)] + [(k, -1.0) for k in ve_merge_polys[eidx]], 0.0, 0.0)
            if i > 0:
                add_row([(p_start + i, 1.0), (p_start + i - 1, -1.0)], -INF, 0.0)
                add_row([(s_start + i - 1, 1.0), (s_start + i, -1.0)], -INF, 0.0)

    offset = 0.0
    if formulation == "euler":
        # Exact cuts = (n_a_total - 1) + sum r(p) x_p - sum x_v
        # Note: for full HxW grid with n_a regions, C = (n_a - 1) + sum r(p) x_p - sum x_v!
        base_const = float(n_a - 1)
        if not feasibility_mode:
            offset = base_const
            for k in range(n_p):
                col_cost[k] = float(reflex_arr[k])
            for vidx in range(n_v):
                col_cost[xv_start + vidx] = -1.0
        if cut_cap is not None:
            # (n_a - 1) + sum r(p) x_p - sum x_v <= cut_cap
            # <=> sum r(p) x_p - sum x_v <= cut_cap - (n_a - 1)
            entries = [(k, float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
            entries += [(xv_start + vidx, -1.0) for vidx in range(n_v)]
            add_row(entries, -INF, float(cut_cap) - base_const)

        for i in sorted(zs_h_lines):
            add_zs_h_line(i)
        for j in sorted(zs_v_lines):
            add_zs_v_line(j)

    elif formulation == "flow_reflex":
        # Flow variables on H-lines and V-lines + Reflex Start/End cuts + Active-line binary y_l + Euler coupling
        # For each H-line i (0..H-2): W+1 vertices j=0..W, with start sH[i,j] >= 0, end tH[i,j] >= 0
        # Flow conservation: sH[i,j] - tH[i,j] = cutH[i,j] - cutH[i,j-1]
        # where cutH[i,j] = 1 - sum_{k in he_merge[i,j]} x_k (0 outside [0..W-1]).
        sH_start = add_vars((H - 1) * (W + 1), cost=0.0, lb=0.0, ub=1.0, is_int=0)
        tH_start = add_vars((H - 1) * (W + 1), cost=0.0, lb=0.0, ub=1.0, is_int=0)
        sV_start = add_vars((W - 1) * (H + 1), cost=0.0, lb=0.0, ub=1.0, is_int=0)
        tV_start = add_vars((W - 1) * (H + 1), cost=0.0, lb=0.0, ub=1.0, is_int=0)

        # Active line binaries yH[0..H-2], yV[0..W-2]
        yH_start = add_vars(H - 1, cost=0.0, lb=0.0, ub=1.0, is_int=1)
        yV_start = add_vars(W - 1, cost=0.0, lb=0.0, ub=1.0, is_int=1)

        # H-line flow conservation + active line lower bound
        for i in range(H - 1):
            # If any edge on line i has NO merging poly (forced cut), line i MUST be active -> yH[i] = 1
            forced = False
            for j in range(W + 1):
                # sH[i,j] - tH[i,j] - cut[j] + cut[j-1] == 0
                # cut[j] = 1 - sum_merge[j]
                entries = [(sH_start + i * (W + 1) + j, 1.0), (tH_start + i * (W + 1) + j, -1.0)]
                rhs = 0.0
                if j < W:
                    eidx = i * W + j
                    if fixed_cells is not None and (i * W + j) in fixed_cells and ((i + 1) * W + j) in fixed_cells:
                        c_val = 0.0 if fixed_cells[i * W + j] == fixed_cells[(i + 1) * W + j] else 1.0
                        rhs += c_val
                        if c_val > 0.5:
                            forced = True
                    else:
                        rhs += 1.0
                        if not he_merge_polys[eidx]:
                            forced = True
                        for k in he_merge_polys[eidx]:
                            entries.append((k, 1.0))
                if j > 0:
                    eidx = i * W + (j - 1)
                    if fixed_cells is not None and (i * W + j - 1) in fixed_cells and ((i + 1) * W + j - 1) in fixed_cells:
                        c_val = 0.0 if fixed_cells[i * W + j - 1] == fixed_cells[(i + 1) * W + j - 1] else 1.0
                        rhs -= c_val
                    else:
                        rhs -= 1.0
                        for k in he_merge_polys[eidx]:
                            entries.append((k, -1.0))
                # Merge duplicate col entries (if a poly merges both j-1 and j)
                agg = {}
                for cidx, v in entries:
                    agg[cidx] = agg.get(cidx, 0.0) + v
                add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)

            if forced:
                col_lb[yH_start + i] = 1.0
            # sum_j sH[i,j] >= yH[i]
            add_row([(sH_start + i * (W + 1) + j, 1.0) for j in range(W + 1)] + [(yH_start + i, -1.0)], 0.0, INF)
            # cut[i,j] <= yH[i] <=> -sum_merge - yH[i] <= -1 <=> sum_merge + yH[i] >= 1
            for j in range(W):
                eidx = i * W + j
                if fixed_cells is None or (i * W + j) not in fixed_cells or ((i + 1) * W + j) not in fixed_cells:
                    add_row([(yH_start + i, 1.0)] + [(k, 1.0) for k in he_merge_polys[eidx]], 1.0, INF)
            if i in zs_h_lines:
                # Zero-split: sum_j sH[i,j] <= 1 (exact TU convex hull!)
                add_row([(sH_start + i * (W + 1) + j, 1.0) for j in range(W + 1)], -INF, 1.0)
                if i in poke_h_left or i in poke_h_right:
                    add_zs_h_line(i)

        # V-line flow conservation + active line lower bound
        for j in range(W - 1):
            forced = False
            for i in range(H + 1):
                entries = [(sV_start + j * (H + 1) + i, 1.0), (tV_start + j * (H + 1) + i, -1.0)]
                rhs = 0.0
                if i < H:
                    eidx = i * (W - 1) + j
                    if fixed_cells is not None and (i * W + j) in fixed_cells and (i * W + j + 1) in fixed_cells:
                        c_val = 0.0 if fixed_cells[i * W + j] == fixed_cells[i * W + j + 1] else 1.0
                        rhs += c_val
                        if c_val > 0.5:
                            forced = True
                    else:
                        rhs += 1.0
                        if not ve_merge_polys[eidx]:
                            forced = True
                        for k in ve_merge_polys[eidx]:
                            entries.append((k, 1.0))
                if i > 0:
                    eidx = (i - 1) * (W - 1) + j
                    if fixed_cells is not None and ((i - 1) * W + j) in fixed_cells and ((i - 1) * W + j + 1) in fixed_cells:
                        c_val = 0.0 if fixed_cells[(i - 1) * W + j] == fixed_cells[(i - 1) * W + j + 1] else 1.0
                        rhs -= c_val
                    else:
                        rhs -= 1.0
                        for k in ve_merge_polys[eidx]:
                            entries.append((k, -1.0))
                agg = {}
                for cidx, v in entries:
                    agg[cidx] = agg.get(cidx, 0.0) + v
                add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)

            if forced:
                col_lb[yV_start + j] = 1.0
            add_row([(sV_start + j * (H + 1) + i, 1.0) for i in range(H + 1)] + [(yV_start + j, -1.0)], 0.0, INF)
            for i in range(H):
                eidx = i * (W - 1) + j
                if fixed_cells is None or (i * W + j) not in fixed_cells or (i * W + j + 1) not in fixed_cells:
                    add_row([(yV_start + j, 1.0)] + [(k, 1.0) for k in ve_merge_polys[eidx]], 1.0, INF)
            if j in zs_v_lines:
                add_row([(sV_start + j * (H + 1) + i, 1.0) for i in range(H + 1)], -INF, 1.0)
                if j in poke_v_top or j in poke_v_bot:
                    add_zs_v_line(j)

        # Reflex-Corner Start/End valid inequalities at every interior vertex v=(i, j) (j_vert = j+1 on H-line i, i_vert = i+1 on V-line j)
        for vidx in range(n_v):
            vi, vj = divmod(vidx, W - 1)
            sh_var = sH_start + vi * (W + 1) + (vj + 1)
            th_var = tH_start + vi * (W + 1) + (vj + 1)
            sv_var = sV_start + vj * (H + 1) + (vi + 1)
            tv_var = tV_start + vj * (H + 1) + (vi + 1)
            # sH >= w3_tr + w3_br
            if w3_tr[vidx] or w3_br[vidx]:
                add_row([(sh_var, 1.0)] + [(k, -1.0) for k in w3_tr[vidx]] + [(k, -1.0) for k in w3_br[vidx]], 0.0, INF)
            if w3_tl[vidx] or w3_bl[vidx]:
                add_row([(th_var, 1.0)] + [(k, -1.0) for k in w3_tl[vidx]] + [(k, -1.0) for k in w3_bl[vidx]], 0.0, INF)
            if w3_bl[vidx] or w3_br[vidx]:
                add_row([(sv_var, 1.0)] + [(k, -1.0) for k in w3_bl[vidx]] + [(k, -1.0) for k in w3_br[vidx]], 0.0, INF)
            if w3_tl[vidx] or w3_tr[vidx]:
                add_row([(tv_var, 1.0)] + [(k, -1.0) for k in w3_tl[vidx]] + [(k, -1.0) for k in w3_tr[vidx]], 0.0, INF)
            # Couple x_v <= yH[vi], x_v <= yV[vj]
            add_row([(xv_start + vidx, 1.0), (yH_start + vi, -1.0)], -INF, 0.0)
            add_row([(xv_start + vidx, 1.0), (yV_start + vj, -1.0)], -INF, 0.0)

        # Exact Euler Coupling (for full-board / core): sum sH + sum sV == (n_a - 1) + sum r(p) x_p - sum x_v
        if fixed_cells is None:
            base_const = float(n_a - 1)
            entries = [(sH_start + t, 1.0) for t in range((H - 1) * (W + 1))]
            entries += [(sV_start + t, 1.0) for t in range((W - 1) * (H + 1))]
            entries += [(k, -float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
            entries += [(xv_start + vidx, 1.0) for vidx in range(n_v)]
            add_row(entries, base_const, base_const)

        # Objective: sum sH + sum sV
        if not feasibility_mode:
            for t in range((H - 1) * (W + 1)):
                col_cost[sH_start + t] = 1.0
            for t in range((W - 1) * (H + 1)):
                col_cost[sV_start + t] = 1.0

        if cut_cap is not None:
            entries = [(sH_start + t, 1.0) for t in range((H - 1) * (W + 1))]
            entries += [(sV_start + t, 1.0) for t in range((W - 1) * (H + 1))]
            add_row(entries, -INF, float(cut_cap))
        if h_cut_cap is not None:
            add_row([(sH_start + t, 1.0) for t in range((H - 1) * (W + 1))], -INF, float(h_cut_cap))
        if v_cut_cap is not None:
            add_row([(sV_start + t, 1.0) for t in range((W - 1) * (H + 1))], -INF, float(v_cut_cap))
    else:
        raise ValueError(f"Unknown formulation: {formulation}")

    n_col = len(col_cost)
    n_row = len(row_lb)
    A_csc = coo_matrix((vals_v, (rows_i, cols_j)), shape=(n_row, n_col), dtype=np.float64).tocsc()

    model = DirectHighsModel(threads=threads, seed=seed, verbose=verbose)
    model.load_csc(col_cost, col_lb, col_ub, integ, A_csc, row_lb, row_ub, offset=offset)

    if warm_start_indices is not None and not lp_only:
        w_idx = np.arange(n_p, dtype=np.int32)
        w_val = np.zeros(n_p, dtype=np.float64)
        for k in warm_start_indices:
            w_val[int(k)] = 1.0
        model.set_partial_warm_start(w_idx, w_val)

    res = model.solve(
        time_limit=time_limit,
        mip_abs_gap=0.99,
        mip_heuristic_effort=mip_heuristic_effort,
        feasibility_mode=feasibility_mode,
        stop_on_bound=stop_on_bound,
        on_incumbent=on_incumbent,
        lp_only=lp_only,
    )
    chosen = []
    if res["feasible"] and res["col_val"] is not None:
        xv = res["col_val"][:n_p]
        chosen = [k for k in range(n_p) if xv[k] > 0.5]
    res["chosen"] = chosen
    res["n_col"] = n_col
    res["n_row"] = n_row
    res["nnz"] = int(A_csc.nnz)
    return res


if __name__ == "__main__":
    import json
    from fast_enum_zs import enumerate_polys_zs
    from verify_grid import polys_to_grid35, verify_grid35

    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "pool_famF", "elite_23_H12_V11_10564f8f58d8.json")
    with open(p) as f:
        d = json.load(f)
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    polys = enumerate_polys_zs(H, W, r, c, mode=0)
    poly_map = {(tuple(sorted(cl)), a): idx for idx, (cl, a, _) in enumerate(polys)}
    ws_idx = [poly_map[(tuple(sorted(it["cells"])), it["area"])] for it in d["polys"]]

    for form in ("euler", "flow_reflex"):
        r_lp = solve_grid_milp(H, W, polys, formulation=form, lp_only=True, time_limit=10.0)
        print(f"LP [{form:11s}]: obj={r_lp['obj']:.4f}, cols={r_lp['n_col']}, rows={r_lp['n_row']}, nnz={r_lp['nnz']}, t={r_lp['elapsed']:.2f}s")

    # Quick 5s warm-started MIP test
    r_mip = solve_grid_milp(H, W, polys, formulation="euler", warm_start_indices=ws_idx, time_limit=5.0)
    print(f"MIP [euler warm-start 5s]: feasible={r_mip['feasible']}, obj={r_mip['obj']:.1f}, chosen={len(r_mip['chosen'])}, t={r_mip['elapsed']:.2f}s")
    if r_mip["feasible"]:
        chosen_polys = [(polys[k][0], polys[k][1]) for k in r_mip["chosen"]]
        v = verify_grid35(polys_to_grid35(H, W, r, c, chosen_polys))
        print("Verified MIP output:", v)
