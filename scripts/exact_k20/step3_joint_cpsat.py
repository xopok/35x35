"""Step 3: Joint Grid + Layout CP-SAT Model (OR-Tools 9.15) — Solves (r, c) AND the 49-piece layout simultaneously!

Key Formulation (ZERO nonlinear products, ZERO pixel grid!):
  - Variables for the induced Cartesian grid coordinates directly:
      0 = Y[0] < Y[1] < ... < Y[H-1] < Y[H] = 35
      0 = X[0] < X[1] < ... < X[W-1] < X[W] = 35
  - For each pure rectangle area a (not in NR_set):
      Grid indices (i1, i2, j1, j2) with AddElement linking y1=Y[i1], y2=Y[i2], x1=X[j1], x2=X[j2].
      Exact area via AddAllowedAssignments([(dy, dx)], factor_pairs[a]) (or fixed from cube skeleton!).
  - For each L-shape area a in NR_set:
      Canonical horizontal split into two touching rectangles T (top) and B (bottom):
        y2_T == y1_B == y_mid (i2_T == i1_B == i_mid),
        (j1_T == j1_B OR j2_T == j2_B) AND dx_T != dx_B,
        a_T + a_B == a, with AddAllowedAssignments([(a_T, dy_T, dx_T)], rect_table) and same for B!
  - Global exact tiling: ONE AddNoOverlap2D over all (49 - L) + 2*L = 49 + L rectangles!
    Since sum(areas) == 1225 == 35*35, NoOverlap2D inside [0..35]^2 guarantees 100% exact cover!
  - Exact 0-split (0H+0V) / 1-split line contiguity directly on grid-line indices:
      For each 0-split H-line i in 1..H-1, interval [L_i, R_i] (in column-index space 0..W!)
      contains every cut edge on line i and excludes every merged (crossing) edge on line i!
      For a designated 1-split line (for validation on Family N K=21 or 19-line K=20),
      the 0-split constraint is relaxed to <= 1 interior merged gap (two cut intervals)!

Validation Test (must pass first!):
  Re-find a verified K=21 (12x10, 0H+1V, L=6) solution with ONLY Family N's rigid skeleton
  fixed (NO (r, c) given — CP-SAT must discover BOTH the grid coordinates AND the layout!).
"""
import argparse
import json
import os
import sys
import time
import numpy as np
from ortools.sat.python import cp_model

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
sys.path.insert(0, os.path.join(REPO, "src"))
from verify_grid import verify_grid35, save_verified_solution


def all_factor_pairs(a, max_side=35):
    pairs = []
    for h in range(1, min(a, max_side) + 1):
        if a % h == 0:
            w = a // h
            if 1 <= w <= max_side:
                pairs.append((h, w))
    return pairs


def build_rect_area_table(max_a=46, max_side=35):
    """Table of (area, dy, dx) for sub-rectangles of L-shapes (area in 1..max_a)."""
    rows = []
    for a in range(1, max_a + 1):
        for h, w in all_factor_pairs(a, max_side=max_side):
            rows.append((a, h, w))
    return rows


def solve_joint_cpsat(
    H, W,
    nr_set,
    fixed_dims=None,        # dict: area -> list of allowed (dy, dx) pairs (overrides all_factor_pairs)
    split_line=None,        # None for strict 0H+0V (K <= H+W-2), or ("V", j_idx) / ("H", i_idx) for 1 allowed split
    max_strip=9,
    time_limit_s=120.0,
    num_workers=16,
    fix_Y=None,
    fix_X=None,
    hint_Y=None,
    hint_X=None,
    tag="joint",
    save_dir=None,
):
    """Build and solve the Joint Grid + Layout CP-SAT model."""
    t0 = time.time()
    nr_set = set(nr_set)
    fixed_dims = fixed_dims or {}
    model = cp_model.CpModel()

    # 1. Grid coordinate variables: 0 = Y[0] < Y[1] < ... < Y[H] = 35, same for X[0..W]
    if fix_Y is not None:
        Y = [model.NewConstant(int(v)) for v in fix_Y]
    else:
        Y = [model.NewConstant(0)] + [model.NewIntVar(i, 35 - (H - i), f"Y_{i}") for i in range(1, H)] + [model.NewConstant(35)]
        for i in range(H):
            d = Y[i + 1] - Y[i]
            model.Add(d >= 1)
            model.Add(d <= max_strip)
    if fix_X is not None:
        X = [model.NewConstant(int(v)) for v in fix_X]
    else:
        X = [model.NewConstant(0)] + [model.NewIntVar(j, 35 - (W - j), f"X_{j}") for j in range(1, W)] + [model.NewConstant(35)]
        for j in range(W):
            d = X[j + 1] - X[j]
            model.Add(d >= 1)
            model.Add(d <= max_strip)

    if hint_Y is not None:
        for i in range(1, H):
            model.AddHint(Y[i], hint_Y[i])
    if hint_X is not None:
        for j in range(1, W):
            model.AddHint(X[j], hint_X[j])

    x_intervals = []
    y_intervals = []
    j_intervals = []
    i_intervals = []
    dx_vars = []
    dy_vars = []
    all_boxes = []
    l_pairs = []  # list of (area, box_T, box_B, align_left_bool)

    def make_box(name, allowed_dy_dx=None, area_table=None):
        i1 = model.NewIntVar(0, H - 1, f"{name}_i1")
        i2 = model.NewIntVar(1, H, f"{name}_i2")
        j1 = model.NewIntVar(0, W - 1, f"{name}_j1")
        j2 = model.NewIntVar(1, W, f"{name}_j2")
        di = model.NewIntVar(1, H, f"{name}_di")
        dj = model.NewIntVar(1, W, f"{name}_dj")
        model.Add(i2 - i1 == di)
        model.Add(j2 - j1 == dj)

        y1 = model.NewIntVar(0, 34, f"{name}_y1")
        y2 = model.NewIntVar(1, 35, f"{name}_y2")
        x1 = model.NewIntVar(0, 34, f"{name}_x1")
        x2 = model.NewIntVar(1, 35, f"{name}_x2")
        model.AddElement(i1, Y, y1)
        model.AddElement(i2, Y, y2)
        model.AddElement(j1, X, x1)
        model.AddElement(j2, X, x2)

        dy = model.NewIntVar(1, 35, f"{name}_dy")
        dx = model.NewIntVar(1, 35, f"{name}_dx")
        model.Add(y2 - y1 == dy)
        model.Add(x2 - x1 == dx)
        # Tight span bounds linking index span (di, dj) to pixel span (dy, dx):
        model.Add(dy >= di)
        model.Add(dy <= max_strip * di)
        model.Add(dx >= dj)
        model.Add(dx <= max_strip * dj)

        a_var = None
        if allowed_dy_dx is not None:
            if len(allowed_dy_dx) == 1:
                model.Add(dy == allowed_dy_dx[0][0])
                model.Add(dx == allowed_dy_dx[0][1])
            else:
                model.AddAllowedAssignments([dy, dx], allowed_dy_dx)
        elif area_table is not None:
            a_var = model.NewIntVar(1, 46, f"{name}_ar")
            model.AddAllowedAssignments([a_var, dy, dx], area_table)

        xi = model.NewIntervalVar(x1, dx, x2, f"{name}_xi")
        yi = model.NewIntervalVar(y1, dy, y2, f"{name}_yi")
        ji = model.NewIntervalVar(j1, dj, j2, f"{name}_ji")
        ii = model.NewIntervalVar(i1, di, i2, f"{name}_ii")
        x_intervals.append(xi)
        y_intervals.append(yi)
        j_intervals.append(ji)
        i_intervals.append(ii)
        dx_vars.append(dx)
        dy_vars.append(dy)
        box = {
            "name": name, "i1": i1, "i2": i2, "j1": j1, "j2": j2, "di": di, "dj": dj,
            "x1": x1, "x2": x2, "y1": y1, "y2": y2, "dx": dx, "dy": dy, "a_var": a_var,
        }
        return box

    # 2. Pure Rectangles (49 - L pieces)
    for a in range(1, 50):
        if a in nr_set:
            continue
        pairs = fixed_dims.get(a, all_factor_pairs(a))
        b = make_box(f"R{a}", allowed_dy_dx=pairs)
        b["area"] = a
        b["kind"] = "R"
        all_boxes.append(b)

    # 3. L-Shapes (each = touching top rect T + bottom rect B, exact bijection!)
    for a in sorted(nr_set):
        tbl = build_rect_area_table(max_a=a - 1)
        bT = make_box(f"L{a}T", area_table=tbl)
        bB = make_box(f"L{a}B", area_table=tbl)
        bT["area"] = a; bT["kind"] = "LT"
        bB["area"] = a; bB["kind"] = "LB"
        all_boxes.append(bT)
        all_boxes.append(bB)

        # Touching horizontally at i2_T == i1_B, area sum == a, strictly different widths
        model.Add(bT["i2"] == bB["i1"])
        model.Add(bT["a_var"] + bB["a_var"] == a)
        model.Add(bT["dx"] != bB["dx"])
        # Flush on left OR flush on right (mutually exclusive since dx_T != dx_B!)
        al = model.NewBoolVar(f"L{a}_alignL")
        model.Add(bT["j1"] == bB["j1"]).OnlyEnforceIf(al)
        model.Add(bT["j2"] == bB["j2"]).OnlyEnforceIf(al.Not())
        l_pairs.append((a, bT, bB, al))

    # 4. Dual Exact Cover (Pixel-space NoOverlap2D + Grid-index NoOverlap2D + 1D Cumulatives!)
    model.AddNoOverlap2D(x_intervals, y_intervals)
    model.AddNoOverlap2D(j_intervals, i_intervals)
    model.AddCumulative(x_intervals, dy_vars, 35)
    model.AddCumulative(y_intervals, dx_vars, 35)

    # 5. Exact 0-split (or 1-split) line contiguity in grid-index space!
    #    For every 0-split H-line i in 1..H-1:
    #      Cut segment spans column indices [HL[i], HR[i]] with 0 <= HL[i] < HR[i] <= W.
    #      - Every rect with i1==i or i2==i has cut edge [j1, j2] => HL[i] <= j1 and j2 <= HR[i].
    #      - Every rect with i1 < i < i2 has merged edge [j1, j2] => j2 <= HL[i] OR j1 >= HR[i].
    #      - Special case for L-shape (T, B) at its internal split i2_T == i1_B == i:
    #          Its merged overlap [max(j1T, j1B), min(j2T, j2B)] is OUTSIDE (HL[i], HR[i]),
    #          and its protruding step is INSIDE [HL[i], HR[i]]!
    #    Notice: for a box of kind "LT", its bottom edge i2_T is NOT an outer cut (handled by L-pair);
    #            for a box of kind "LB", its top edge i1_B is NOT an outer cut (handled by L-pair)!
    def add_0split_hline(i):
        HL = model.NewIntVar(0, W - 1, f"HL_{i}")
        HR = model.NewIntVar(1, W, f"HR_{i}")
        model.Add(HL < HR)
        for b in all_boxes:
            # Does box b strictly cross line i? (i1 < i < i2)
            cr = model.NewBoolVar(f"hcr_{i}_{b['name']}")
            b_lt = model.NewBoolVar(f"hlt_{i}_{b['name']}")
            b_gt = model.NewBoolVar(f"hgt_{i}_{b['name']}")
            model.Add(b["i1"] < i).OnlyEnforceIf(b_lt)
            model.Add(b["i1"] >= i).OnlyEnforceIf(b_lt.Not())
            model.Add(b["i2"] > i).OnlyEnforceIf(b_gt)
            model.Add(b["i2"] <= i).OnlyEnforceIf(b_gt.Not())
            model.AddBoolAnd([b_lt, b_gt]).OnlyEnforceIf(cr)
            model.AddBoolOr([b_lt.Not(), b_gt.Not()]).OnlyEnforceIf(cr.Not())
            # If strictly crossing: j2 <= HL OR j1 >= HR
            left_of = model.NewBoolVar(f"hlo_{i}_{b['name']}")
            model.Add(b["j2"] <= HL).OnlyEnforceIf([cr, left_of])
            model.Add(b["j1"] >= HR).OnlyEnforceIf([cr, left_of.Not()])

            # Outer top edge (i1 == i) — active for kind in ("R", "LT")
            if b["kind"] in ("R", "LT"):
                eq1 = model.NewBoolVar(f"heq1_{i}_{b['name']}")
                model.Add(b["i1"] == i).OnlyEnforceIf(eq1)
                model.Add(b["i1"] != i).OnlyEnforceIf(eq1.Not())
                model.Add(HL <= b["j1"]).OnlyEnforceIf(eq1)
                model.Add(b["j2"] <= HR).OnlyEnforceIf(eq1)
            # Outer bottom edge (i2 == i) — active for kind in ("R", "LB")
            if b["kind"] in ("R", "LB"):
                eq2 = model.NewBoolVar(f"heq2_{i}_{b['name']}")
                model.Add(b["i2"] == i).OnlyEnforceIf(eq2)
                model.Add(b["i2"] != i).OnlyEnforceIf(eq2.Not())
                model.Add(HL <= b["j1"]).OnlyEnforceIf(eq2)
                model.Add(b["j2"] <= HR).OnlyEnforceIf(eq2)

        # L-shape internal split line (i2_T == i)
        for a, bT, bB, al in l_pairs:
            at_m = model.NewBoolVar(f"hmid_{i}_L{a}")
            model.Add(bT["i2"] == i).OnlyEnforceIf(at_m)
            model.Add(bT["i2"] != i).OnlyEnforceIf(at_m.Not())
            # Compute merged interval [mL, mR] and cut step [sL, sR]
            mL = model.NewIntVar(0, W, f"hmL_{i}_L{a}")
            mR = model.NewIntVar(0, W, f"hmR_{i}_L{a}")
            sL = model.NewIntVar(0, W, f"hsL_{i}_L{a}")
            sR = model.NewIntVar(0, W, f"hsR_{i}_L{a}")
            model.AddMaxEquality(mL, [bT["j1"], bB["j1"]])
            model.AddMinEquality(mR, [bT["j2"], bB["j2"]])
            # If alignL: step is [min(j2T, j2B), max(j2T, j2B)] = [mR, max(j2T, j2B)]
            # If alignR: step is [min(j1T, j1B), max(j1T, j1B)] = [min(j1T, j1B), mL]
            j2_max = model.NewIntVar(0, W, f"hj2mx_{i}_L{a}")
            j1_min = model.NewIntVar(0, W, f"hj1mn_{i}_L{a}")
            model.AddMaxEquality(j2_max, [bT["j2"], bB["j2"]])
            model.AddMinEquality(j1_min, [bT["j1"], bB["j1"]])
            model.Add(sL == mR).OnlyEnforceIf(al)
            model.Add(sR == j2_max).OnlyEnforceIf(al)
            model.Add(sL == j1_min).OnlyEnforceIf(al.Not())
            model.Add(sR == mL).OnlyEnforceIf(al.Not())
            # Cut step inside [HL, HR]
            model.Add(HL <= sL).OnlyEnforceIf(at_m)
            model.Add(sR <= HR).OnlyEnforceIf(at_m)
            # Merged overlap outside (HL, HR)
            m_left = model.NewBoolVar(f"hmlo_{i}_L{a}")
            model.Add(mR <= HL).OnlyEnforceIf([at_m, m_left])
            model.Add(mL >= HR).OnlyEnforceIf([at_m, m_left.Not()])

    def add_0split_vline(j):
        VB = model.NewIntVar(0, H - 1, f"VB_{j}")
        VT = model.NewIntVar(1, H, f"VT_{j}")
        model.Add(VB < VT)
        # Note: L-shape T and B share NO vertical merged edge, so ALL boxes act identically on V-lines!
        for b in all_boxes:
            cr = model.NewBoolVar(f"vcr_{j}_{b['name']}")
            b_lt = model.NewBoolVar(f"vlt_{j}_{b['name']}")
            b_gt = model.NewBoolVar(f"vgt_{j}_{b['name']}")
            model.Add(b["j1"] < j).OnlyEnforceIf(b_lt)
            model.Add(b["j1"] >= j).OnlyEnforceIf(b_lt.Not())
            model.Add(b["j2"] > j).OnlyEnforceIf(b_gt)
            model.Add(b["j2"] <= j).OnlyEnforceIf(b_gt.Not())
            model.AddBoolAnd([b_lt, b_gt]).OnlyEnforceIf(cr)
            model.AddBoolOr([b_lt.Not(), b_gt.Not()]).OnlyEnforceIf(cr.Not())
            below = model.NewBoolVar(f"vlo_{j}_{b['name']}")
            model.Add(b["i2"] <= VB).OnlyEnforceIf([cr, below])
            model.Add(b["i1"] >= VT).OnlyEnforceIf([cr, below.Not()])

            for side, iv in (("1", b["j1"]), ("2", b["j2"])):
                eq = model.NewBoolVar(f"veq{side}_{j}_{b['name']}")
                model.Add(iv == j).OnlyEnforceIf(eq)
                model.Add(iv != j).OnlyEnforceIf(eq.Not())
                model.Add(VB <= b["i1"]).OnlyEnforceIf(eq)
                model.Add(b["i2"] <= VT).OnlyEnforceIf(eq)

    for i in range(1, H):
        if split_line == ("H", i):
            continue  # Allow split on this 1 designated line (verified post-solve!)
        add_0split_hline(i)
    for j in range(1, W):
        if split_line == ("V", j):
            continue  # Allow split on this 1 designated line (verified post-solve!)
        add_0split_vline(j)

    # Symmetry breaking when no hints/asymmetric split_line
    if split_line is None and hint_Y is None and hint_X is None:
        model.Add(Y[1] <= 35 - Y[H - 1])
        model.Add(X[1] <= 35 - X[W - 1])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)
    solver.parameters.log_search_progress = False

    t_build = time.time() - t0
    status = solver.Solve(model)
    dt = time.time() - t0
    st_name = solver.StatusName(status)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        grid = np.zeros((35, 35), dtype=np.int32)
        for b in all_boxes:
            y1, y2 = solver.Value(b["y1"]), solver.Value(b["y2"])
            x1, x2 = solver.Value(b["x1"]), solver.Value(b["x2"])
            grid[y1:y2, x1:x2] = b["area"]
        v = verify_grid35(grid)
        Yv = [solver.Value(yv) for yv in Y]
        Xv = [solver.Value(xv) for xv in X]
        rv = [Yv[i + 1] - Yv[i] for i in range(H)]
        cv = [Xv[j + 1] - Xv[j] for j in range(W)]
        fp = None
        if v["ok"] and save_dir is not None:
            fp, _ = save_verified_solution(grid, tag=tag, out_dir=save_dir)
        return st_name, v, {"r": rv, "c": cv, "build_s": round(t_build, 2), "wall_s": round(dt, 2), "file": fp}

    return st_name, None, {"build_s": round(t_build, 2), "wall_s": round(dt, 2)}


def run_validation_famN_k21():
    """Validation check from the assessment:
    Re-find Family N at K=21 (12x10, 0H+1V at V-line 2, L=6) with ONLY Family N's rigid
    12-area skeleton fixed — NO (r, c) coordinates fixed at all!"""
    print("=== STEP 3 VALIDATION: Re-finding Family N at K=21 (12x10, 0H+1V, L=6) WITHOUT fixing (r, c)! ===", flush=True)
    famN_nr = {29, 31, 37, 41, 43, 47}
    # Fix ONLY the rigid skeleton's (dy, dx) orientations (from sol21_01!) — leave ALL 20 grid coords & remaining 31 rects FREE!
    famN_skel = {
        17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)],
        34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
        22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
    }
    out_dir = os.path.join(EX_DIR, "step3_cpsat")
    os.makedirs(out_dir, exist_ok=True)

    # First test with grid coords COMPLETELY FREE (no hint!) and split allowed at V-line 2 (120s, 24 workers)
    st, v, info = solve_joint_cpsat(
        12, 10, nr_set=famN_nr, fixed_dims=famN_skel, split_line=("V", 2),
        max_strip=8, time_limit_s=120.0, num_workers=24, tag="cpsat_val_famN_k21", save_dir=out_dir,
    )
    print(f"  [VAL-1 FREE COORDS] status={st} wall={info['wall_s']}s (build={info['build_s']}s)", flush=True)
    if v is not None:
        print(f"    VERIFIED: ok={v['ok']} cuts={v['cuts']} ({v['h_cuts']}H+{v['v_cuts']}V) splits={v['h_splits']}H+{v['v_splits']}V X={v['X']} L={v['L']}", flush=True)
        print(f"    r={info['r']} c={info['c']} saved={info['file']}", flush=True)
        return True
    return False


def run_k20_cubes():
    """Run K=20 Joint CP-SAT cubes across (12,10), (11,11), (13,9) with strict 0H+0V (split_line=None)!
    Cubes fix L in {4, 5, 6} rigid skeletons — CP-SAT searches ALL (r, c) simultaneously!"""
    print("\n=== STEP 3 K=20 CUBES: Joint Grid + Layout CP-SAT (0H+0V on 12x10, 11x11, 13x9) ===", flush=True)
    out_dir = os.path.join(EX_DIR, "step3_cpsat")
    os.makedirs(out_dir, exist_ok=True)

    cubes = [
        # Cube 1: Family-N L=6 skeleton on 12x10 strict 0H+0V (K <= 20!) — solves ALL 12x10 grids at once!
        ("C1_12x10_L6_FamNskel", 12, 10, {29, 31, 37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 2: Family-N L=6 skeleton on 11x11 strict 0H+0V (K <= 20!)
        ("C2_11x11_L6_FamNskel", 11, 11, {29, 31, 37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 3: L=5 skeleton (29 = 1x29 horizontal!) on 12x10 strict 0H+0V!
        ("C3_12x10_L5_29H", 12, 10, {31, 37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)], 29: [(1, 29)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 4: L=5 skeleton (29 = 29x1 vertical!) on 12x10 strict 0H+0V!
        ("C4_12x10_L5_29V", 12, 10, {31, 37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)], 29: [(29, 1)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 5: L=5 skeleton (31 = 1x31 horizontal!) on 12x10 strict 0H+0V!
        ("C5_12x10_L5_31H", 12, 10, {29, 37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)], 31: [(1, 31)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 6: L=4 skeleton (ALL FIVE {17,19,23,29,31} are rectangles! 3H+2V) on 12x10 strict 0H+0V!
        ("C6_12x10_L4_3H2V", 12, 10, {37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)], 29: [(1, 29)], 31: [(1, 31)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 7: L=4 skeleton (2H+3V: 29H, 23H, 17V, 19V, 31V) on 11x11 strict 0H+0V!
        ("C7_11x11_L4_2H3V", 11, 11, {37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 31: [(31, 1)], 23: [(1, 23)], 29: [(1, 29)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
        # Cube 8: L=5 (29H) on 13x9 strict 0H+0V!
        ("C8_13x9_L5_29H", 13, 9, {31, 37, 41, 43, 47}, {
            17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)], 29: [(1, 29)],
            34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
            22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
        }),
    ]
    res_list = []
    for cname, H, W, nr, sk in cubes:
        st, v, info = solve_joint_cpsat(
            H, W, nr_set=nr, fixed_dims=sk, split_line=None,
            max_strip=8, time_limit_s=120.0, num_workers=24, tag=cname, save_dir=out_dir,
        )
        print(f"  [{cname:22s}] {H}x{W} 0H+0V -> {st:10s} (wall={info['wall_s']}s, build={info['build_s']}s)", flush=True)
        if v is not None:
            print(f"    !!! VERIFIED K={v['cuts']} CHAMPION: {v} r={info['r']} c={info['c']} file={info['file']} !!!", flush=True)
            if v["cuts"] <= 20:
                return
        res_list.append({"cube": cname, "H": H, "W": W, "status": st, **info})
    with open(os.path.join(out_dir, "step3_cubes_summary.json"), "w") as f:
        json.dump(res_list, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "cubes", "both"], default="both")
    args = ap.parse_args()
    if args.mode in ("val", "both"):
        run_validation_famN_k21()
    if args.mode in ("cubes", "both"):
        run_k20_cubes()
