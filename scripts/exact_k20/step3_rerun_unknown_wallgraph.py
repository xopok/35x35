"""Step 3: Re-run the single UNKNOWN K=20 wall graph (#023 from step3d_exact_topo_cpsat.py)
with a full 10-minute (600s) exact CP-SAT time limit (24 workers)!
"""
import json
import os
import random
import sys
import time
import types

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step3_cpsat")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, TOPO_DIR)
sys.path.insert(0, EX_DIR)
sys.modules["gpu_coord_solver"] = types.SimpleNamespace(gpu_solve_coords=None)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan
from hunt_21_topofirst import count_reflex_corners, topo_signature, generate_delete_extend_surgeries
from step3d_exact_topo_cpsat import solve_topology_exact_cpsat


def main():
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
    idx = 0
    target_fp = None
    target_g = None
    for sf in seed_files:
        d = json.load(open(os.path.join(REPO, "solutions/21_cuts", sf)))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        surgs = generate_delete_extend_surgeries(g, target_max_cuts=20, max_out=50, rng=rng)
        for g20 in surgs:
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
            idx += 1
            if idx == 23:
                target_fp = fp
                target_g = g20
                break
        if target_fp is not None:
            break

    assert target_fp is not None, "Failed to reconstruct wall graph #023!"
    L, K, X = count_reflex_corners(target_g)
    print(f"=== STEP 3: Re-running UNKNOWN wall graph #023 (K={K}, L={L}, X={X}, n_h={target_fp['n_h']}, n_v={target_fp['n_v']}) with 600s limit ===", flush=True)
    st, sol, dt = solve_topology_exact_cpsat(target_fp, time_limit_s=600.0, num_workers=24)
    print(f"  RESULT: status={st} in {dt:.2f}s!", flush=True)
    if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
        gz, ok, _ = rasterize_floorplan(target_fp, sol[0], sol[1])
        vz = verify_grid35(gz)
        fp_s, _ = save_verified_solution(gz, tag="EXACT_TOPO_K20_023", out_dir=OUT_DIR)
        print(f"  !!! HISTORIC K={vz['cuts']} CHAMPION ON #023: {fp_s} !!! {vz}", flush=True)


if __name__ == "__main__":
    main()
