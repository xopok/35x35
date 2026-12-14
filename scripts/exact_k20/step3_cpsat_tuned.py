"""Step 3b: Tuned Joint & Semi-Joint CP-SAT Model (OR-Tools 9.15)!
Upgrades over the initial prototype:
  1. Exact <= 1 split encoding on a designated split line (2 disjoint cut intervals [B1,T1] and [B2,T2])
     so K = 21 validation returns EXACT K = 21 (not K = 23!).
  2. Explicit strip-width variables dr[i] = Y[i+1] - Y[i], dc[j] = X[j+1] - X[j] with
     exact unit-strip count bounds and AddAllDifferent on row/col indices of rigid >=17 prime strips!
  3. Tests BOTH:
       - Semi-Joint CP-SAT (fix c = X, leave ALL H-1=11 row coords Y FREE -> searches ALL ~10^8 r-vectors at once!)
       - Full-Joint CP-SAT (BOTH Y and X FREE!) with L=4 / L=5 / L=6 rigid skeletons!
"""
import json
import os
import sys
import time
import numpy as np
from ortools.sat.python import cp_model

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step3_cpsat")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
from verify_grid import verify_grid35, save_verified_solution


def all_factor_pairs(a, max_side=35):
    return [(h, a // h) for h in range(1, min(a, max_side) + 1) if a % h == 0 and 1 <= a // h <= max_side]


def build_rect_area_table(max_a=46, max_side=35):
    rows = []
    for a in range(1, max_a + 1):
        for h, w in all_factor_pairs(a, max_side=max_side):
            rows.append((a, h, w))
    return rows


def solve_joint_v2(
    H, W,
    nr_set,
    fixed_dims=None,
    split_line=None,    # None => strict 0H+0V (K <= H+W-2); ("V", j) => exact <= 1 split on V-line j!
    fix_Y=None,
    fix_X=None,
    max_strip=8,
    time_limit_s=90.0,
    num_workers=24,
    tag="joint2",
    save_dir=OUT_DIR,
):
    t0 = time.time()
    nr_set = set(nr_set)
    fixed_dims = fixed_dims or {}
    model = cp_model.CpModel()

    # 1. Grid coordinate variables & strip widths
    if fix_Y is not None:
        Y = [model.NewConstant(int(v)) for v in fix_Y]
        dr = [model.NewConstant(int(fix_Y[i + 1] - fix_Y[i])) for i in range(H)]
    else:
        Y = [model.NewConstant(0)] + [model.NewIntVar(i, 35 - (H - i), f"Y_{i}") for i in range(1, H)] + [model.NewConstant(35)]
        dr = [model.NewIntVar(1, max_strip, f"dr_{i}") for i in range(H)]
        for i in range(H):
            model.Add(Y[i + 1] - Y[i] == dr[i])

    if fix_X is not None:
        X = [model.NewConstant(int(v)) for v in fix_X]
        dc = [model.NewConstant(int(fix_X[j + 1] - fix_X[j])) for j in range(W)]
    else:
        X = [model.NewConstant(0)] + [model.NewIntVar(j, 35 - (W - j), f"X_{j}") for j in range(1, W)] + [model.NewConstant(35)]
        dc = [model.NewIntVar(1, max_strip, f"dc_{j}") for j in range(W)]
        for j in range(W):
            model.Add(X[j + 1] - X[j] == dc[j])

    x_intervals, y_intervals = [], []
    j_intervals, i_intervals = [], []
    dx_vars, dy_vars = [], []
    all_boxes = []
    boxes_by_area = {}
    l_pairs = []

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
        model.Add(dy >= di)
        model.Add(dy <= max_strip * di)
        model.Add(dx >= dj)
        model.Add(dx <= max_strip * dj)

        a_var = None
        if allowed_dy_dx is not None:
            if len(allowed_dy_dx) == 1:
                model.Add(dy == allowed_dy_dx[0][0])
                model.Add(dx == allowed_dy_dx[0][1])
                # If dy == 1 -> di == 1 and dr[i1] == 1!
                if allowed_dy_dx[0][0] == 1:
                    model.Add(di == 1)
                    d_i1 = model.NewIntVar(1, max_strip, f"{name}_dri1")
                    model.AddElement(i1, dr, d_i1)
                    model.Add(d_i1 == 1)
                if allowed_dy_dx[0][1] == 1:
                    model.Add(dj == 1)
                    d_j1 = model.NewIntVar(1, max_strip, f"{name}_dcj1")
                    model.AddElement(j1, dc, d_j1)
                    model.Add(d_j1 == 1)
            else:
                model.AddAllowedAssignments([dy, dx], allowed_dy_dx)
        elif area_table is not None:
            a_var = model.NewIntVar(1, 46, f"{name}_ar")
            model.AddAllowedAssignments([a_var, dy, dx], area_table)

        x_intervals.append(model.NewIntervalVar(x1, dx, x2, f"{name}_xi"))
        y_intervals.append(model.NewIntervalVar(y1, dy, y2, f"{name}_yi"))
        j_intervals.append(model.NewIntervalVar(j1, dj, j2, f"{name}_ji"))
        i_intervals.append(model.NewIntervalVar(i1, di, i2, f"{name}_ii"))
        dx_vars.append(dx)
        dy_vars.append(dy)
        return {
            "name": name, "i1": i1, "i2": i2, "j1": j1, "j2": j2, "di": di, "dj": dj,
            "x1": x1, "x2": x2, "y1": y1, "y2": y2, "dx": dx, "dy": dy, "a_var": a_var,
        }

    # 2. Pure Rectangles
    h_unit_long_i1s = []
    v_unit_long_j1s = []
    for a in range(1, 50):
        if a in nr_set:
            continue
        pairs = fixed_dims.get(a, all_factor_pairs(a))
        b = make_box(f"R{a}", allowed_dy_dx=pairs)
        b["area"] = a; b["kind"] = "R"
        all_boxes.append(b)
        boxes_by_area[a] = b
        if len(pairs) == 1:
            if pairs[0][0] == 1 and pairs[0][1] >= 18:
                h_unit_long_i1s.append(b["i1"])
            elif pairs[0][1] == 1 and pairs[0][0] >= 18:
                v_unit_long_j1s.append(b["j1"])
    # Distinct unit strips for long (>=18) prime strips! (17 + 19 = 36 > 35 too!)
    for a in (17, 19, 23, 29, 31):
        if a in boxes_by_area and a in fixed_dims and len(fixed_dims[a]) == 1:
            if fixed_dims[a][0] == (1, a) and boxes_by_area[a]["i1"] not in h_unit_long_i1s:
                h_unit_long_i1s.append(boxes_by_area[a]["i1"])
            if fixed_dims[a][0] == (a, 1) and boxes_by_area[a]["j1"] not in v_unit_long_j1s:
                v_unit_long_j1s.append(boxes_by_area[a]["j1"])
    if len(h_unit_long_i1s) >= 2:
        model.AddAllDifferent(h_unit_long_i1s)
    if len(v_unit_long_j1s) >= 2:
        model.AddAllDifferent(v_unit_long_j1s)

    # Minimum unit-strip counts directly on dr / dc!
    if fix_Y is None and len(h_unit_long_i1s) > 0:
        b1 = [model.NewBoolVar(f"dr1_{i}") for i in range(H)]
        for i in range(H):
            model.Add(dr[i] == 1).OnlyEnforceIf(b1[i])
            model.Add(dr[i] != 1).OnlyEnforceIf(b1[i].Not())
        model.Add(sum(b1) >= len(h_unit_long_i1s))
    if fix_X is None and len(v_unit_long_j1s) > 0:
        b1 = [model.NewBoolVar(f"dc1_{j}") for j in range(W)]
        for j in range(W):
            model.Add(dc[j] == 1).OnlyEnforceIf(b1[j])
            model.Add(dc[j] != 1).OnlyEnforceIf(b1[j].Not())
        model.Add(sum(b1) >= len(v_unit_long_j1s))

    # 3. L-Shapes
    for a in sorted(nr_set):
        tbl = build_rect_area_table(max_a=a - 1)
        bT = make_box(f"L{a}T", area_table=tbl)
        bB = make_box(f"L{a}B", area_table=tbl)
        bT["area"] = a; bT["kind"] = "LT"
        bB["area"] = a; bB["kind"] = "LB"
        all_boxes.append(bT); all_boxes.append(bB)
        model.Add(bT["i2"] == bB["i1"])
        model.Add(bT["a_var"] + bB["a_var"] == a)
        model.Add(bT["dx"] != bB["dx"])
        al = model.NewBoolVar(f"L{a}_alignL")
        model.Add(bT["j1"] == bB["j1"]).OnlyEnforceIf(al)
        model.Add(bT["j2"] == bB["j2"]).OnlyEnforceIf(al.Not())
        l_pairs.append((a, bT, bB, al))

    # 4. Dual NoOverlap2D + Pixel Cumulatives
    model.AddNoOverlap2D(x_intervals, y_intervals)
    model.AddNoOverlap2D(j_intervals, i_intervals)
    model.AddCumulative(x_intervals, dy_vars, 35)
    model.AddCumulative(y_intervals, dx_vars, 35)

    # 5. Exact 0-split H-lines & V-lines (plus exact <=1 split on split_line!)
    def add_0split_hline(i):
        HL = model.NewIntVar(0, W - 1, f"HL_{i}")
        HR = model.NewIntVar(1, W, f"HR_{i}")
        model.Add(HL < HR)
        for b in all_boxes:
            cr = model.NewBoolVar(f"hcr_{i}_{b['name']}")
            b_lt = model.NewBoolVar(f"hlt_{i}_{b['name']}")
            b_gt = model.NewBoolVar(f"hgt_{i}_{b['name']}")
            model.Add(b["i1"] < i).OnlyEnforceIf(b_lt)
            model.Add(b["i1"] >= i).OnlyEnforceIf(b_lt.Not())
            model.Add(b["i2"] > i).OnlyEnforceIf(b_gt)
            model.Add(b["i2"] <= i).OnlyEnforceIf(b_gt.Not())
            model.AddBoolAnd([b_lt, b_gt]).OnlyEnforceIf(cr)
            model.AddBoolOr([b_lt.Not(), b_gt.Not()]).OnlyEnforceIf(cr.Not())
            lo = model.NewBoolVar(f"hlo_{i}_{b['name']}")
            model.Add(b["j2"] <= HL).OnlyEnforceIf([cr, lo])
            model.Add(b["j1"] >= HR).OnlyEnforceIf([cr, lo.Not()])
            if b["kind"] in ("R", "LT"):
                eq1 = model.NewBoolVar(f"heq1_{i}_{b['name']}")
                model.Add(b["i1"] == i).OnlyEnforceIf(eq1)
                model.Add(b["i1"] != i).OnlyEnforceIf(eq1.Not())
                model.Add(HL <= b["j1"]).OnlyEnforceIf(eq1)
                model.Add(b["j2"] <= HR).OnlyEnforceIf(eq1)
            if b["kind"] in ("R", "LB"):
                eq2 = model.NewBoolVar(f"heq2_{i}_{b['name']}")
                model.Add(b["i2"] == i).OnlyEnforceIf(eq2)
                model.Add(b["i2"] != i).OnlyEnforceIf(eq2.Not())
                model.Add(HL <= b["j1"]).OnlyEnforceIf(eq2)
                model.Add(b["j2"] <= HR).OnlyEnforceIf(eq2)
        for a, bT, bB, al in l_pairs:
            at_m = model.NewBoolVar(f"hmid_{i}_L{a}")
            model.Add(bT["i2"] == i).OnlyEnforceIf(at_m)
            model.Add(bT["i2"] != i).OnlyEnforceIf(at_m.Not())
            mL = model.NewIntVar(0, W, f"hmL_{i}_L{a}")
            mR = model.NewIntVar(0, W, f"hmR_{i}_L{a}")
            sL = model.NewIntVar(0, W, f"hsL_{i}_L{a}")
            sR = model.NewIntVar(0, W, f"hsR_{i}_L{a}")
            j2_max = model.NewIntVar(0, W, f"hj2mx_{i}_L{a}")
            j1_min = model.NewIntVar(0, W, f"hj1mn_{i}_L{a}")
            model.AddMaxEquality(mL, [bT["j1"], bB["j1"]])
            model.AddMinEquality(mR, [bT["j2"], bB["j2"]])
            model.AddMaxEquality(j2_max, [bT["j2"], bB["j2"]])
            model.AddMinEquality(j1_min, [bT["j1"], bB["j1"]])
            model.Add(sL == mR).OnlyEnforceIf(al)
            model.Add(sR == j2_max).OnlyEnforceIf(al)
            model.Add(sL == j1_min).OnlyEnforceIf(al.Not())
            model.Add(sR == mL).OnlyEnforceIf(al.Not())
            model.Add(HL <= sL).OnlyEnforceIf(at_m)
            model.Add(sR <= HR).OnlyEnforceIf(at_m)
            ml = model.NewBoolVar(f"hmlo_{i}_L{a}")
            model.Add(mR <= HL).OnlyEnforceIf([at_m, ml])
            model.Add(mL >= HR).OnlyEnforceIf([at_m, ml.Not()])

    def add_vline(j, allow_one_split=False):
        if not allow_one_split:
            VB = model.NewIntVar(0, H - 1, f"VB_{j}")
            VT = model.NewIntVar(1, H, f"VT_{j}")
            model.Add(VB < VT)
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
                lo = model.NewBoolVar(f"vlo_{j}_{b['name']}")
                model.Add(b["i2"] <= VB).OnlyEnforceIf([cr, lo])
                model.Add(b["i1"] >= VT).OnlyEnforceIf([cr, lo.Not()])
                for side, iv in (("1", b["j1"]), ("2", b["j2"])):
                    eq = model.NewBoolVar(f"veq{side}_{j}_{b['name']}")
                    model.Add(iv == j).OnlyEnforceIf(eq)
                    model.Add(iv != j).OnlyEnforceIf(eq.Not())
                    model.Add(VB <= b["i1"]).OnlyEnforceIf(eq)
                    model.Add(b["i2"] <= VT).OnlyEnforceIf(eq)
        else:
            # EXACT <= 1 split: two cut intervals [VB1, VT1] and [VB2, VT2] with 0 <= VB1 <= VT1 <= VB2 <= VT2 <= H!
            VB1 = model.NewIntVar(0, H, f"VB1_{j}")
            VT1 = model.NewIntVar(0, H, f"VT1_{j}")
            VB2 = model.NewIntVar(0, H, f"VB2_{j}")
            VT2 = model.NewIntVar(0, H, f"VT2_{j}")
            model.Add(VB1 <= VT1)
            model.Add(VT1 <= VB2)
            model.Add(VB2 <= VT2)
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
                # If strictly crossing: in prefix [0..VB1], middle gap [VT1..VB2], or suffix [VT2..H]!
                z0 = model.NewBoolVar(f"vz0_{j}_{b['name']}")
                z1 = model.NewBoolVar(f"vz1_{j}_{b['name']}")
                z2 = model.NewBoolVar(f"vz2_{j}_{b['name']}")
                model.AddBoolOr([z0, z1, z2]).OnlyEnforceIf(cr)
                model.Add(b["i2"] <= VB1).OnlyEnforceIf([cr, z0])
                model.Add(b["i1"] >= VT1).OnlyEnforceIf([cr, z1])
                model.Add(b["i2"] <= VB2).OnlyEnforceIf([cr, z1])
                model.Add(b["i1"] >= VT2).OnlyEnforceIf([cr, z2])
                # If outer edge on j: inside [VB1..VT1] OR inside [VB2..VT2]!
                for side, iv in (("1", b["j1"]), ("2", b["j2"])):
                    eq = model.NewBoolVar(f"veq{side}_{j}_{b['name']}")
                    model.Add(iv == j).OnlyEnforceIf(eq)
                    model.Add(iv != j).OnlyEnforceIf(eq.Not())
                    in1 = model.NewBoolVar(f"vin1{side}_{j}_{b['name']}")
                    model.Add(VB1 <= b["i1"]).OnlyEnforceIf([eq, in1])
                    model.Add(b["i2"] <= VT1).OnlyEnforceIf([eq, in1])
                    model.Add(VB2 <= b["i1"]).OnlyEnforceIf([eq, in1.Not()])
                    model.Add(b["i2"] <= VT2).OnlyEnforceIf([eq, in1.Not()])

    for i in range(1, H):
        add_0split_hline(i)
    for j in range(1, W):
        add_vline(j, allow_one_split=(split_line == ("V", j)))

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
            grid[solver.Value(b["y1"]):solver.Value(b["y2"]), solver.Value(b["x1"]):solver.Value(b["x2"])] = b["area"]
        v = verify_grid35(grid)
        Yv = [solver.Value(yv) for yv in Y]
        Xv = [solver.Value(xv) for xv in X]
        rv = [Yv[i + 1] - Yv[i] for i in range(H)]
        cv = [Xv[j + 1] - Xv[j] for j in range(W)]
        fp = None
        if v["ok"] and save_dir is not None and v["cuts"] <= 21:
            fp, _ = save_verified_solution(grid, tag=tag, out_dir=save_dir)
        return st_name, v, {"r": rv, "c": cv, "build_s": round(t_build, 2), "wall_s": round(dt, 2), "file": fp}
    return st_name, None, {"build_s": round(t_build, 2), "wall_s": round(dt, 2)}


def main():
    print("=== STEP 3b: TUNED SEMI-JOINT & FULL-JOINT CP-SAT (EXACT <=1 SPLIT & 0H+0V) ===", flush=True)
    famN_nr = {29, 31, 37, 41, 43, 47}
    famN_skel = {
        17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)],
        34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
        22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
    }
    # Family N's X coordinates (10 columns): c = [1, 5, 1, 7, 6, 5, 4, 3, 2, 1]
    X_famN = [0, 1, 6, 7, 14, 20, 25, 29, 32, 34, 35]
    Y_famN = [0, 2, 5, 6, 7, 13, 14, 21, 26, 30, 32, 33, 35]

    # TEST 1: Fixed (Y, X) with EXACT <= 1 split on V-line 2 -> MUST re-find EXACT K = 21!
    st1, v1, i1 = solve_joint_v2(
        12, 10, nr_set=famN_nr, fixed_dims=famN_skel, split_line=("V", 2),
        fix_Y=Y_famN, fix_X=X_famN, time_limit_s=30.0, num_workers=24, tag="val_fixed_k21",
    )
    print(f"  [T1 FIXED Y,X EXACT s<=1] {st1} wall={i1['wall_s']}s -> "
          f"{None if not v1 else (v1['ok'], 'K='+str(v1['cuts']), 'X='+str(v1['X']), 'L='+str(v1['L']))}", flush=True)

    # TEST 2: SEMI-JOINT VALIDATION! Fix ONLY X_famN, ALL 11 Y coords COMPLETELY FREE! (K = 21, s<=1 at V-line 2)
    st2, v2, i2 = solve_joint_v2(
        12, 10, nr_set=famN_nr, fixed_dims=famN_skel, split_line=("V", 2),
        fix_Y=None, fix_X=X_famN, time_limit_s=60.0, num_workers=24, tag="val_semijoint_k21",
    )
    print(f"  [T2 SEMI-JOINT FREE Y, K=21] {st2} wall={i2['wall_s']}s -> "
          f"{None if not v2 else (v2['ok'], 'K='+str(v2['cuts']), 'X='+str(v2['X']), 'L='+str(v2['L']), 'r='+str(i2['r']))}", flush=True)

    # TEST 3: SEMI-JOINT K <= 20!! Fix ONLY X_famN, ALL 11 Y coords FREE, STRICT 0H+0V (K <= 20 across ALL ~10^8 r-vectors at once!)
    st3, v3, i3 = solve_joint_v2(
        12, 10, nr_set=famN_nr, fixed_dims=famN_skel, split_line=None,
        fix_Y=None, fix_X=X_famN, time_limit_s=90.0, num_workers=24, tag="semijoint_famN_K20_0H0V",
    )
    print(f"  [T3 SEMI-JOINT FREE Y, FamN c, 0H+0V K<=20!] {st3} wall={i3['wall_s']}s -> {v3}", flush=True)

    # TEST 4: SEMI-JOINT K <= 20 with L = 5 (29 = 1x29 horizontal!) on 12x10, X_famN_29 = [1, 5, 1, 7, 6, 5, 4, 3, 2, 1] (notice sum(1..7)=29!! Wait: 5+1+7+6+5+4+1? Check: 35-6=29 -> X[2]=6 so X[10]-X[2]=29!! ALREADY HAS 29!!)
    skel_L5_29 = dict(famN_skel); skel_L5_29[29] = [(1, 29)]
    st4, v4, i4 = solve_joint_v2(
        12, 10, nr_set={31, 37, 41, 43, 47}, fixed_dims=skel_L5_29, split_line=None,
        fix_Y=None, fix_X=X_famN, time_limit_s=90.0, num_workers=24, tag="semijoint_famN_L5_29H_K20",
    )
    print(f"  [T4 SEMI-JOINT FREE Y, FamN c, L=5 (29H) K<=20!] {st4} wall={i4['wall_s']}s -> {v4}", flush=True)

    # TEST 5: SEMI-JOINT K <= 20 with L = 4 (29 = 1x29 AND 31 = 1x31!) — notice X_famN ALSO HAS 31? Wait: X[10]-X[1]=34, X[9]-X[1]=33, X[8]-X[1]=31!! YES!! X_famN ALREADY HAS 31 = X[8] - X[1] = 32 - 1 = 31 AND 29 = X[10] - X[2] = 35 - 6 = 29!!
    skel_L4 = dict(skel_L5_29); skel_L4[31] = [(1, 31)]
    st5, v5, i5 = solve_joint_v2(
        12, 10, nr_set={37, 41, 43, 47}, fixed_dims=skel_L4, split_line=None,
        fix_Y=None, fix_X=X_famN, time_limit_s=90.0, num_workers=24, tag="semijoint_famN_L4_K20",
    )
    print(f"  [T5 SEMI-JOINT FREE Y, FamN c, L=4 (29H+31H) K<=20!] {st5} wall={i5['wall_s']}s -> {v5}", flush=True)

    # TEST 6: SEMI-JOINT K <= 20 on Family P's 13x9 X-vector (c = [1,1,5,7,6,5,4,5,1])!
    X_famP = [0, 1, 2, 7, 14, 20, 25, 29, 34, 35]  # note: 35-2=33, 34-1=33, 34-7=27, 29-0=29!
    st6, v6, i6 = solve_joint_v2(
        13, 9, nr_set={29, 31, 34, 37, 41, 43, 46, 47},
        fixed_dims={17: [(17, 1)], 19: [(1, 19)], 23: [(23, 1)], 38: [(2, 19)], 22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)]},
        split_line=None, fix_Y=None, fix_X=X_famP, time_limit_s=90.0, num_workers=24, tag="semijoint_famP_13x9_K20",
    )
    print(f"  [T6 SEMI-JOINT FREE Y, FamP 13x9 c, 0H+0V K<=20!] {st6} wall={i6['wall_s']}s -> {v6}", flush=True)


if __name__ == "__main__":
    main()
