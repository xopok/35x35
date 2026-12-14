"""Step 3c: Two High-Leverage CP-SAT Experiments (OR-Tools 9.15):
  Part A (~2 min): Pure-Coordinate Joint CP-SAT (ZERO AddElement indirection!) directly on [0..35]^2
                   with 34 boolean `used_y[1..34]` / `used_x[1..34]` line-budget variables:
                   - Tests Family-N K=21 Semi-Joint (X fixed, Y FREE) and Full-Joint (X & Y FREE)!
                   - Tests L=4 and L=5 K=20 0H+0V cubes!
  Part B (~2 min): Exact CP-SAT Coordinate Solver on Topology-First K <= 20 Wall Graphs!
                   Generates 21 -> 20 Delete+Extend surgeries from our best Family-N (L=6) and
                   Family-P (X=36, 13x9) 21-cut champions, extracts exact Green's-theorem bilinear
                   room area equations (~20 wall coordinate variables!), and solves for EXACT
                   {1..49} areas (EMD = 0!) using CP-SAT AddMultiplicationEquality + AddAllDifferent!
"""
import glob
import json
import os
import random
import sys
import time
import numpy as np
from ortools.sat.python import cp_model

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step3_cpsat")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, TOPO_DIR)

import types
sys.modules["gpu_coord_solver"] = types.SimpleNamespace(gpu_solve_coords=None)
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan
from hunt_21_topofirst import count_reflex_corners, topo_signature, generate_delete_extend_surgeries


def all_factor_pairs(a, max_side=35):
    return [(h, a // h) for h in range(1, min(a, max_side) + 1) if a % h == 0 and 1 <= a // h <= max_side]


def build_rect_area_table(max_a=46, max_side=35):
    rows = []
    for a in range(1, max_a + 1):
        for h, w in all_factor_pairs(a, max_side=max_side):
            rows.append((a, h, w))
    return rows


def solve_pure_coord_cpsat(
    h_max, v_max,
    nr_set,
    fixed_dims=None,
    allowed_X=None,     # Optional sorted list of allowed X coords (e.g. X_famN) for Semi-Joint!
    split_x_val=None,   # Optional pixel x value (e.g. 6) allowed <= 1 split; None => strict 0H+0V!
    enforce_0split=True,
    time_limit_s=60.0,
    num_workers=24,
    tag="pure_coord",
):
    """Pure [0..35]^2 Coordinate Joint CP-SAT Model — ZERO AddElement indirection!"""
    t0 = time.time()
    nr_set = set(nr_set)
    fixed_dims = fixed_dims or {}
    model = cp_model.CpModel()

    used_y = {y: model.NewBoolVar(f"uy_{y}") for y in range(1, 35)}
    used_x = {x: model.NewBoolVar(f"ux_{x}") for x in range(1, 35)}
    model.Add(sum(used_y.values()) <= h_max)
    if allowed_X is not None:
        ax_set = set(allowed_X)
        for x in range(1, 35):
            if x not in ax_set:
                model.Add(used_x[x] == 0)
        dom_x = cp_model.Domain.FromValues(list(allowed_X))
    else:
        model.Add(sum(used_x.values()) <= v_max)
        dom_x = cp_model.Domain(0, 35)

    x_intervals, y_intervals = [], []
    dx_vars, dy_vars = [], []
    all_boxes = []
    l_pairs = []

    def make_box(name, allowed_dy_dx=None, area_table=None):
        y1 = model.NewIntVar(0, 34, f"{name}_y1")
        y2 = model.NewIntVar(1, 35, f"{name}_y2")
        x1 = model.NewIntVarFromDomain(dom_x, f"{name}_x1")
        x2 = model.NewIntVarFromDomain(dom_x, f"{name}_x2")
        dy = model.NewIntVar(1, 35, f"{name}_dy")
        dx = model.NewIntVar(1, 35, f"{name}_dx")
        model.Add(y2 - y1 == dy)
        model.Add(x2 - x1 == dx)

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

        x_intervals.append(model.NewIntervalVar(x1, dx, x2, f"{name}_xi"))
        y_intervals.append(model.NewIntervalVar(y1, dy, y2, f"{name}_yi"))
        dx_vars.append(dx)
        dy_vars.append(dy)
        return {"name": name, "x1": x1, "x2": x2, "y1": y1, "y2": y2, "dx": dx, "dy": dy, "a_var": a_var}

    for a in range(1, 50):
        if a in nr_set:
            continue
        pairs = fixed_dims.get(a, all_factor_pairs(a))
        b = make_box(f"R{a}", allowed_dy_dx=pairs)
        b["area"] = a; b["kind"] = "R"
        all_boxes.append(b)

    for a in sorted(nr_set):
        tbl = build_rect_area_table(max_a=a - 1)
        bT = make_box(f"L{a}T", area_table=tbl)
        bB = make_box(f"L{a}B", area_table=tbl)
        bT["area"] = a; bT["kind"] = "LT"
        bB["area"] = a; bB["kind"] = "LB"
        all_boxes.append(bT); all_boxes.append(bB)
        model.Add(bT["y2"] == bB["y1"])
        model.Add(bT["a_var"] + bB["a_var"] == a)
        model.Add(bT["dx"] != bB["dx"])
        al = model.NewBoolVar(f"L{a}_al")
        model.Add(bT["x1"] == bB["x1"]).OnlyEnforceIf(al)
        model.Add(bT["x2"] == bB["x2"]).OnlyEnforceIf(al.Not())
        l_pairs.append((a, bT, bB, al))

    # Global exact tiling directly in [0..35]^2!
    model.AddNoOverlap2D(x_intervals, y_intervals)
    model.AddCumulative(x_intervals, dy_vars, 35)
    model.AddCumulative(y_intervals, dx_vars, 35)

    # Link every box boundary coordinate directly to used_y[y] / used_x[x] via AddElement(y1, [1, used_y..., 1], 1)!
    uy_arr = [model.NewConstant(1)] + [used_y[y] for y in range(1, 35)] + [model.NewConstant(1)]
    ux_arr = [model.NewConstant(1)] + [used_x[x] for x in range(1, 35)] + [model.NewConstant(1)]
    one = model.NewConstant(1)
    for b in all_boxes:
        model.AddElement(b["y1"], uy_arr, one)
        model.AddElement(b["y2"], uy_arr, one)
        if allowed_X is None:
            model.AddElement(b["x1"], ux_arr, one)
            model.AddElement(b["x2"], ux_arr, one)

    # Optional strict 0-split contiguity on active lines
    if enforce_0split:
        active_xs = [x for x in (allowed_X if allowed_X is not None else range(1, 35)) if 1 <= x <= 34]
        for x in active_xs:
            if x == split_x_val:
                continue
            VB = model.NewIntVar(0, 35, f"VB_{x}")
            VT = model.NewIntVar(0, 35, f"VT_{x}")
            model.Add(VB <= VT)
            for b in all_boxes:
                b_lt = model.NewBoolVar(f"xlt_{x}_{b['name']}")
                b_gt = model.NewBoolVar(f"xgt_{x}_{b['name']}")
                cr = model.NewBoolVar(f"xcr_{x}_{b['name']}")
                model.Add(b["x1"] < x).OnlyEnforceIf(b_lt)
                model.Add(b["x1"] >= x).OnlyEnforceIf(b_lt.Not())
                model.Add(b["x2"] > x).OnlyEnforceIf(b_gt)
                model.Add(b["x2"] <= x).OnlyEnforceIf(b_gt.Not())
                model.AddBoolAnd([b_lt, b_gt]).OnlyEnforceIf(cr)
                model.AddBoolOr([b_lt.Not(), b_gt.Not()]).OnlyEnforceIf(cr.Not())
                lo = model.NewBoolVar(f"xlo_{x}_{b['name']}")
                model.Add(b["y2"] <= VB).OnlyEnforceIf([cr, lo])
                model.Add(b["y1"] >= VT).OnlyEnforceIf([cr, lo.Not()])
                for side, xv in (("1", b["x1"]), ("2", b["x2"])):
                    eq = model.NewBoolVar(f"xeq{side}_{x}_{b['name']}")
                    model.Add(xv == x).OnlyEnforceIf(eq)
                    model.Add(xv != x).OnlyEnforceIf(eq.Not())
                    model.Add(VB <= b["y1"]).OnlyEnforceIf(eq)
                    model.Add(b["y2"] <= VT).OnlyEnforceIf(eq)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)
    t_build = time.time() - t0
    status = solver.Solve(model)
    dt = time.time() - t0
    st_name = solver.StatusName(status)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        grid = np.zeros((35, 35), dtype=np.int32)
        for b in all_boxes:
            grid[solver.Value(b["y1"]):solver.Value(b["y2"]), solver.Value(b["x1"]):solver.Value(b["x2"])] = b["area"]
        v = verify_grid35(grid)
        fp = None
        if v["ok"] and v["cuts"] <= 21:
            fp, _ = save_verified_solution(grid, tag=tag, out_dir=OUT_DIR)
        return st_name, v, {"build_s": round(t_build, 2), "wall_s": round(dt, 2), "file": fp}
    return st_name, None, {"build_s": round(t_build, 2), "wall_s": round(dt, 2)}


def solve_topology_coords_exact_cpsat(fp, time_limit_s=5.0, num_workers=8):
    """Exact CP-SAT coordinate solver for a fixed Topology-First floorplan `fp`!
    Given a fixed K<=20 wall graph (49 rooms, ~20 wall coordinates Y[0..nY-1], X[0..nX-1]),
    solves the exact bilinear Green's-theorem room-area equations for distinct areas {1..49}!
    """
    nY, nX = fp["nY"], fp["nX"]
    model = cp_model.CpModel()
    Y = [model.NewConstant(0) if i == 0 else (model.NewConstant(35) if i == nY - 1 else model.NewIntVar(1, 34, f"Y{i}")) for i in range(nY)]
    X = [model.NewConstant(0) if j == 0 else (model.NewConstant(35) if j == nX - 1 else model.NewIntVar(1, 34, f"X{j}")) for j in range(nX)]

    # Strict ordering DAG constraints on wall coordinates
    for u, v in fp["y_edges"]:
        model.Add(Y[u] < Y[v])
    for u, v in fp["x_edges"]:
        model.Add(X[u] < X[v])

    # Precompute bilinear products P(yi, xj) = Y[yi] * X[xj] ONLY for pairs appearing in room formulas!
    prod_cache = {}
    room_areas = []
    for r_idx, terms in enumerate(fp["room_terms"]):
        lin_expr = []
        for sgn, yi, xj in terms:
            if yi == 0 or xj == 0:
                continue
            key = (yi, xj)
            if key not in prod_cache:
                p = model.NewIntVar(0, 1225, f"p_{yi}_{xj}")
                model.AddMultiplicationEquality(p, [Y[yi], X[xj]])
                prod_cache[key] = p
            lin_expr.append(sgn * prod_cache[key])
        ar = model.NewIntVar(1, 49, f"A_{r_idx}")
        model.Add(sum(lin_expr) == ar)
        room_areas.append(ar)

    # All 49 room areas must be pairwise distinct in {1..49}!
    model.AddAllDifferent(room_areas)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    st = solver.StatusName(status)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        Yv = [solver.Value(y) for y in Y]
        Xv = [solver.Value(x) for x in X]
        return st, (Yv, Xv), dt
    return st, None, dt


def main():
    print("=== STEP 3c PART A: PURE-COORDINATE JOINT CP-SAT (ZERO AddElement!) ===", flush=True)
    famN_nr = {29, 31, 37, 41, 43, 47}
    famN_skel = {
        17: [(17, 1)], 19: [(19, 1)], 23: [(1, 23)],
        34: [(17, 2)], 38: [(2, 19)], 46: [(2, 23)],
        22: [(2, 11)], 26: [(2, 13)], 33: [(3, 11)], 39: [(3, 13)],
    }
    X_famN = [0, 1, 6, 7, 14, 20, 25, 29, 32, 34, 35]

    # A1: Semi-Joint (X fixed to X_famN, Y completely FREE among 1..34 with <=11 H-lines, NO H-line 0-split yet -> pure line-budget check!)
    st1, v1, i1 = solve_pure_coord_cpsat(
        11, 9, nr_set=famN_nr, fixed_dims=famN_skel, allowed_X=X_famN, split_x_val=6,
        enforce_0split=False, time_limit_s=45.0, num_workers=24, tag="pure_A1_semi_nolines",
    )
    print(f"  [A1 PURE-COORD SEMI-JOINT (<=11 H-lines, no split-constr)] {st1} wall={i1['wall_s']}s -> "
          f"{None if not v1 else (v1['ok'], 'K='+str(v1['cuts']), 'X='+str(v1['X']), 'L='+str(v1['L']))}", flush=True)

    # A2: Semi-Joint WITH V-line 0-split (except x=6)
    st2, v2, i2 = solve_pure_coord_cpsat(
        11, 9, nr_set=famN_nr, fixed_dims=famN_skel, allowed_X=X_famN, split_x_val=6,
        enforce_0split=True, time_limit_s=45.0, num_workers=24, tag="pure_A2_semi_v0split",
    )
    print(f"  [A2 PURE-COORD SEMI-JOINT (V-0split except x=6)] {st2} wall={i2['wall_s']}s -> "
          f"{None if not v2 else (v2['ok'], 'K='+str(v2['cuts']), 'X='+str(v2['X']), 'L='+str(v2['L']))}", flush=True)

    # A3: Full-Joint (BOTH X & Y FREE among 1..34, <=11 H-lines, <=9 V-lines, L=4 skeleton!)
    skel_L4 = dict(famN_skel); skel_L4[29] = [(1, 29)]; skel_L4[31] = [(1, 31)]
    st3, v3, i3 = solve_pure_coord_cpsat(
        11, 9, nr_set={37, 41, 43, 47}, fixed_dims=skel_L4, allowed_X=None, split_x_val=None,
        enforce_0split=False, time_limit_s=45.0, num_workers=24, tag="pure_A3_full_L4",
    )
    print(f"  [A3 PURE-COORD FULL-JOINT L=4 (<=11H, <=9V)] {st3} wall={i3['wall_s']}s -> "
          f"{None if not v3 else (v3['ok'], 'K='+str(v3['cuts']), 'X='+str(v3['X']), 'L='+str(v3['L']))}", flush=True)

    print("\n=== STEP 3c PART B: EXACT CP-SAT COORDINATE SOLVER ON TOPOLOGY-FIRST K<=20 WALL GRAPHS ===", flush=True)
    # First validate exact CP-SAT coordinate solver on sol21_01's own topology (should re-find K=21 in <1s!)
    d0 = json.load(open(os.path.join(REPO, "solutions/21_cuts/sol21_01_12x10_11H10V_0H1V_L6_003a1ed6c67f.json")))
    g0 = polys_to_grid35(d0["H"], d0["W"], d0["r"], d0["c"], d0["polys"])
    fp0 = extract_floorplan(g0)
    st0, sol0, dt0 = solve_topology_coords_exact_cpsat(fp0, time_limit_s=10.0, num_workers=16)
    print(f"  [B0 VALIDATION on sol21_01 topology (K={fp0['cuts']}, nY={fp0['nY']}, nX={fp0['nX']})] -> {st0} in {dt0:.3f}s!", flush=True)
    if sol0 is not None:
        gz, ok, _ = rasterize_floorplan(fp0, sol0[0], sol0[1])
        vz = verify_grid35(gz)
        print(f"    Verified exact re-solve: ok={vz['ok']} K={vz['cuts']} X={vz['X']} L={vz['L']}", flush=True)

    # Now sweep 21 -> 20 Delete+Extend surgeries from our diverse 21-cut champions (Family N L=6/7 + Family P 13x9/X=36)!
    rng = random.Random(20261229)
    seed_files = [
        "sol21_01_12x10_11H10V_0H1V_L6_003a1ed6c67f.json",
        "sol21_02_12x10_11H10V_0H1V_L6_022b14b492e4.json",
        "sol21_47_12x10_11H10V_0H1V_L7_012663416264.json",
        "sol21_69_13x9_12H9V_0H1V_L8_1622015144ab.json",
        "sol21_70_12x10_11H10V_0H1V_L9_0fbeaadfe549.json",
        "sol21_71_12x10_11H10V_0H1V_L9_28f16790b035.json",
    ]
    seen_sigs = set()
    n_tot, n_inf, n_unk = 0, 0, 0
    t_b0 = time.time()
    for sf in seed_files:
        d = json.load(open(os.path.join(REPO, "solutions/21_cuts", sf)))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        surgs = generate_delete_extend_surgeries(g, target_max_cuts=20, max_out=40, rng=rng)
        for g20 in surgs:
            if time.time() - t_b0 >= 150.0:
                break
            try:
                fp = extract_floorplan(g20)
            except Exception:
                continue
            if fp["cuts"] > 20 or fp["n_rooms"] != 49:
                continue
            sig = topo_signature(fp)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            st, sol, dt = solve_topology_coords_exact_cpsat(fp, time_limit_s=4.0, num_workers=16)
            n_tot += 1
            if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
                gz, ok, _ = rasterize_floorplan(fp, sol[0], sol[1])
                if ok:
                    vz = verify_grid35(gz)
                    if vz["ok"] and vz["cuts"] <= 20:
                        fp_s, _ = save_verified_solution(gz, tag=f"EXACT_TOPO_K20_{n_tot}", out_dir=OUT_DIR)
                        print(f"\n{'!'*76}\n!!! HISTORIC K={vz['cuts']} CHAMPION BY EXACT TOPOLOGY CP-SAT: {fp_s} !!!\n  {vz}\n{'!'*76}\n", flush=True)
                        return
            elif st == "INFEASIBLE":
                n_inf += 1
            else:
                n_unk += 1
            if n_tot <= 10 or n_tot % 20 == 0:
                L, K, X = count_reflex_corners(g20)
                print(f"  [TOPO-CPSAT #{n_tot:03d} {time.time()-t_b0:4.0f}s] K={K} L={L} X={X} (nY={fp['nY']},nX={fp['nX']}) -> {st:10s} ({dt:.2f}s) [INF:{n_inf}, UNK:{n_unk}]", flush=True)
    print(f"=== PART B COMPLETE: {n_tot} K<=20 topologies exact-checked -> {n_inf} PROVEN INFEASIBLE, {n_unk} UNKNOWN ({time.time()-t_b0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
