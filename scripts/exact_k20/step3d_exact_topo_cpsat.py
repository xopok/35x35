"""Step 3d: Exact CP-SAT Coordinate Solver for Fixed Topology-First K <= 20 Wall Graphs!
Uses exact finite-table area lookups (ZERO quadratic multiplication!) for every room strip:
  - Y[0]=0, Y[n_h-1]=35, Y[1..n_h-2] in [1..34] with strict DAG edges y_edges
  - X[0]=0, X[n_v-1]=35, X[1..n_v-2] in [1..34] with strict DAG edges x_edges
  - For each strip (ht, hb, vl, vr) of room r:
      dy = Y[hb] - Y[ht], dx = X[vr] - X[vl],
      AddAllowedAssignments([(sa, dy, dx)], ALL_RECT_TRIPLES_LE_49)
  - room_area[r] = sum(sa of room r's strips) in [1..49], AddAllDifferent(room_area)!
  - Solves or mathematically proves INFEASIBLE across ALL non-Cartesian integer wall coordinates!
"""
import json
import os
import random
import sys
import time
import types
import numpy as np
from ortools.sat.python import cp_model

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step3_cpsat")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, TOPO_DIR)
sys.modules["gpu_coord_solver"] = types.SimpleNamespace(gpu_solve_coords=None)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan
from hunt_21_topofirst import count_reflex_corners, topo_signature, generate_delete_extend_surgeries

RECT_TABLE_49 = [
    (h * w, h, w)
    for h in range(1, 36)
    for w in range(1, 36)
    if h * w <= 49
]


def solve_topology_exact_cpsat(fp, time_limit_s=5.0, num_workers=16):
    n_h, n_v = fp["n_h"], fp["n_v"]
    model = cp_model.CpModel()
    Y = [model.NewConstant(0)] + [model.NewIntVar(1, 34, f"Y{i}") for i in range(1, n_h - 1)] + [model.NewConstant(35)]
    X = [model.NewConstant(0)] + [model.NewIntVar(1, 34, f"X{j}") for j in range(1, n_v - 1)] + [model.NewConstant(35)]

    for u, v in fp["y_edges"]:
        model.Add(Y[u] < Y[v])
    for u, v in fp["x_edges"]:
        model.Add(X[u] < X[v])

    # Add non-overlap check on same-room strips? Already implied by DAG edges from extract_floorplan!
    # Cache dy/dx pairs so shared strip dimensions propagate instantly!
    dy_cache = {}
    dx_cache = {}
    room_areas = []
    for ridx, strips in enumerate(fp["room_strips"]):
        s_areas = []
        for si, (ht, hb, vl, vr) in enumerate(strips):
            if (ht, hb) not in dy_cache:
                dy = model.NewIntVar(1, 35, f"dy_{ht}_{hb}")
                model.Add(Y[hb] - Y[ht] == dy)
                dy_cache[(ht, hb)] = dy
            if (vl, vr) not in dx_cache:
                dx = model.NewIntVar(1, 35, f"dx_{vl}_{vr}")
                model.Add(X[vr] - X[vl] == dx)
                dx_cache[(vl, vr)] = dx
            dy = dy_cache[(ht, hb)]
            dx = dx_cache[(vl, vr)]
            sa = model.NewIntVar(1, 49, f"sa_{ridx}_{si}")
            model.AddAllowedAssignments([sa, dy, dx], RECT_TABLE_49)
            s_areas.append(sa)
        if len(s_areas) == 1:
            room_areas.append(s_areas[0])
        else:
            ra = model.NewIntVar(1, 49, f"ra_{ridx}")
            model.Add(sum(s_areas) == ra)
            room_areas.append(ra)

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
    print("=== STEP 3d: EXACT CP-SAT COORDINATE SOLVER ON TOPOLOGY-FIRST K <= 20 WALL GRAPHS ===", flush=True)
    # 1. Validation on sol21_01 AND sol21_69 (13x9) AND sol21_70 (X=36)!
    for sf in (
        "sol21_01_12x10_11H10V_0H1V_L6_003a1ed6c67f.json",
        "sol21_69_13x9_12H9V_0H1V_L8_1622015144ab.json",
        "sol21_70_12x10_11H10V_0H1V_L9_0fbeaadfe549.json",
    ):
        d = json.load(open(os.path.join(REPO, "solutions/21_cuts", sf)))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        fp = extract_floorplan(g)
        st, sol, dt = solve_topology_exact_cpsat(fp, time_limit_s=10.0, num_workers=16)
        ok_s = ""
        if sol is not None:
            gz, ok, _ = rasterize_floorplan(fp, sol[0], sol[1])
            vz = verify_grid35(gz)
            ok_s = f"ok={vz['ok']} K={vz['cuts']} X={vz['X']} L={vz['L']}"
        print(f"  [VAL {sf[:20]}] K={fp['cuts']} (n_h={fp['n_h']},n_v={fp['n_v']}) -> {st:10s} in {dt:.3f}s  {ok_s}", flush=True)

    # 2. Sweep 21 -> 20 Delete+Extend surgeries from diverse Family-N & Family-P 21-cut champions!
    rng = random.Random(20261230)
    seed_files = [
        "sol21_01_12x10_11H10V_0H1V_L6_003a1ed6c67f.json",
        "sol21_02_12x10_11H10V_0H1V_L6_022b14b492e4.json",
        "sol21_03_12x10_11H10V_0H1V_L6_0377389e5dd3.json",
        "sol21_08_12x10_11H10V_0H1V_L6_0c7ab47b36a1.json",
        "sol21_47_12x10_11H10V_0H1V_L7_012663416264.json",
        "sol21_65_12x10_11H10V_0H1V_L8_03144481cc59.json",
        "sol21_69_13x9_12H9V_0H1V_L8_1622015144ab.json",
        "sol21_70_12x10_11H10V_0H1V_L9_0fbeaadfe549.json",
        "sol21_71_12x10_11H10V_0H1V_L9_28f16790b035.json",
        "sol21_72_12x10_11H10V_0H1V_L9_391edb252b04.json",
    ]
    seen_sigs = set()
    n_tot, n_inf, n_unk = 0, 0, 0
    t0 = time.time()
    for sf in seed_files:
        d = json.load(open(os.path.join(REPO, "solutions/21_cuts", sf)))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        surgs = generate_delete_extend_surgeries(g, target_max_cuts=20, max_out=50, rng=rng)
        for g20 in surgs:
            if time.time() - t0 >= 180.0:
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
            st, sol, dt = solve_topology_exact_cpsat(fp, time_limit_s=4.0, num_workers=16)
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
            if n_tot <= 10 or st != "INFEASIBLE" or n_tot % 25 == 0:
                L, K, X = count_reflex_corners(g20)
                print(f"  [TOPO-CPSAT #{n_tot:03d} {time.time()-t0:4.0f}s] K={K} L={L} X={X} (n_h={fp['n_h']},n_v={fp['n_v']}) -> {st:10s} ({dt:.2f}s) [INF:{n_inf}, UNK:{n_unk}]", flush=True)
    print(f"=== STEP 3d COMPLETE: {n_tot} K<=20 wall graphs exact-checked -> {n_inf} PROVEN INFEASIBLE, {n_unk} UNKNOWN ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
