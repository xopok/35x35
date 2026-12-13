"""Topology-First v2 — Block 2 (90 min, Radeon 8060S GPU):
  Phase A (0..30m): Exhaustive 22 -> 21 Delete+Extend surgeries across ALL 36 verified 22-cut champions
                    (with balanced DAG init + exact 2/3-coord GPU endgame sweeps!).
  Phase B (30..90m): Deep Multi-Operator K=21 -> K=21 Ergodic Basin-Hopping across all low-EMD K<=21 elites
                     using ALL 4 K->K operators: Retract+Extend, L-Corner Flip, Del+NewSplit, I-to-H!
  Saves all K<=21 EMD<=2 elites (with full 35x35 raster & induced r,c) for Block 3/4 cross-solving!
"""
import glob
import json
import os
import random
import sys
import time
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
RES_DIR = os.path.join(TOPO_DIR, "results_v2")
HIT_DIR = os.path.join(TOPO_DIR, "hits")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(HIT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, TOPO_DIR)

from verify_grid import polys_to_grid35, verify_grid35, grid35_to_induced, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan
from hunt_21_topofirst import count_reflex_corners, topo_signature, generate_delete_extend_surgeries
from topofirst_v2_engine import (
    gpu_solve_coords_v2,
    op_retract_and_extend,
    op_l_corner_flips,
    op_delete_and_new_split,
    op_i_to_h_wall_rotations,
)

TOTAL_BUDGET_S = 5400.0   # 90 minutes
PHASE_A_END_S = 1800.0    # 0..30m: all 36 champions -> 22->21 surgeries


def save_checkpoint(elites, emd2_archive, stats):
    with open(os.path.join(RES_DIR, "block2_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(RES_DIR, "block2_emd2_archive.json"), "w") as f:
        json.dump(emd2_archive, f, indent=2)
    # Also save top 40 elite grids cleanly as npz for downstream blocks!
    if elites:
        np.savez_compressed(
            os.path.join(RES_DIR, "block2_top_elites.npz"),
            grids=np.stack([e[5] for e in elites[:40]], axis=0),
            meta=json.dumps([{"emd": e[0], "K": e[1], "L": e[2], "X": e[3], "tag": e[4]} for e in elites[:40]]),
        )


def main():
    t_start = time.time()
    rng = random.Random(20261213)
    print("=== TOPOLOGY-FIRST v2 BLOCK 2 (90m): All-36 Surgeries + Multi-Op K=21->21 Basin-Hopping ===", flush=True)

    # Warmup GPU
    champ_files = sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json")),
                         key=lambda x: int(os.path.basename(x).split("_")[1]))
    d0 = json.load(open(champ_files[0]))
    fp0 = extract_floorplan(polys_to_grid35(d0["H"], d0["W"], d0["r"], d0["c"], d0["polys"]))
    _ = gpu_solve_coords_v2(fp0, batch_size=512, n_sweeps=5, seed=0, run_endgame=False)

    seen_sigs = set()
    elites = []        # (emd, K, L, X, tag, grid35)
    emd2_archive = []  # dicts with induced (H, W, r, c) + full stats for EMD <= 2!
    stats = {
        "phaseA_topos": 0, "phaseA_best_emd": 99,
        "phaseB_topos": 0, "phaseB_best_emd": 99,
        "by_op": {}, "emd_le_4": 0, "emd_le_2": 0, "k20_emd_le_4": 0,
        "hits_21": 0, "elapsed_s": 0.0,
    }
    last_ckpt = time.time()

    def evaluate_k21(g, tag, phase_key, op_name="del_ext", warm_frac=0.40):
        try:
            fp = extract_floorplan(g)
        except Exception:
            return None
        if fp["cuts"] > 21 or fp["n_rooms"] != 49:
            return None
        sig = topo_signature(fp)
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)
        L, K, X = count_reflex_corners(g)

        # Fast screen + automatic exact 2/3-coord endgame if EMD <= 6!
        res = gpu_solve_coords_v2(
            fp, batch_size=4096, n_sweeps=180, seed=1000 + len(seen_sigs),
            warm_frac=warm_frac, run_endgame=True,
        )
        emd, bY, bX = res["best_emd"], res["best_Y"], res["best_X"]

        # Deep polish if EMD <= 4 (and not yet 0)!
        if 0 < emd <= 4:
            fp_w = dict(fp); fp_w["Y0"] = bY; fp_w["X0"] = bX
            res2 = gpu_solve_coords_v2(
                fp_w, batch_size=8192, n_sweeps=450, seed=9000 + len(seen_sigs),
                warm_frac=0.45, run_endgame=True,
            )
            if res2["best_emd"] < emd or res2["zero_hits"]:
                emd, bY, bX = res2["best_emd"], res2["best_Y"], res2["best_X"]
                res = res2

        stats[f"{phase_key}_topos"] += 1
        stats["by_op"][op_name] = stats["by_op"].get(op_name, 0) + 1
        if emd < stats[f"{phase_key}_best_emd"]:
            stats[f"{phase_key}_best_emd"] = emd
        if emd <= 4:
            stats["emd_le_4"] += 1
            if K <= 20:
                stats["k20_emd_le_4"] += 1
        if emd <= 2:
            stats["emd_le_2"] += 1

        # Verify ANY EMD == 0 hit immediately!
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                ver = verify_grid35(gz)
                if ver["ok"] and ver["cuts"] <= 21:
                    fpath, _ = save_verified_solution(gz, tag=f"tf2_{tag[:16]}", out_dir=HIT_DIR)
                    stats["hits_21"] += 1
                    print(f"\n{'!'*72}\n!!! VERIFIED {ver['cuts']}-CUT CHAMPION VIA TOPOLOGY-FIRST v2 !!!\n"
                          f"  Tag: {tag} (op={op_name}) | Saved: {fpath}\n  {ver}\n{'!'*72}\n", flush=True)
                    save_checkpoint(elites, emd2_archive, stats)
                    return "HIT21"

        gb, ok_b, _ = rasterize_floorplan(fp, bY, bX)
        if ok_b:
            elites.append((emd, K, L, X, tag, gb))
            elites.sort(key=lambda x: (x[0], -x[1] if x[0] > 4 else x[1], x[2]))
            if len(elites) > 120:
                elites[:] = elites[:120]
            if emd <= 2:
                H_i, W_i, r_i, c_i, _ = grid35_to_induced(gb)
                emd2_archive.append({
                    "tag": tag, "op": op_name, "emd": emd, "K": K, "L": L, "X": X,
                    "H": H_i, "W": W_i, "r": r_i, "c": c_i,
                    "h_cuts": fp["h_cuts"], "v_cuts": fp["v_cuts"],
                    "splits_h": fp["h_cuts"] - (H_i - 1), "splits_v": fp["v_cuts"] - (W_i - 1),
                    "sig": sig,
                })

        if emd <= 2 or (emd <= 4 and K <= 20) or stats[f"{phase_key}_topos"] % 20 == 0:
            print(f"  [{phase_key} #{stats[f'{phase_key}_topos']:03d} {time.time()-t_start:5.0f}s] "
                  f"op={op_name:10s} K={K} L={L} X={X} {tag[:22]:22s} -> EMD={emd:2d} "
                  f"(emd<=2:{stats['emd_le_2']}, emd<=4:{stats['emd_le_4']}) dt={res['elapsed']:.1f}s", flush=True)
        return emd

    # =========================================================================
    # PHASE A (0..30m): Exhaustive 22 -> 21 Surgeries across ALL 36 Champions!
    # =========================================================================
    print(f"\n--- PHASE A (0..30m): 22 -> 21 Delete+Extend Surgeries across ALL {len(champ_files)} Champions ---", flush=True)
    # Prioritize L=8 (#2,#5,#10), 13H+9V (#18,#19,#30,#31,#34), 0H+0V (#17,#20..22,#32,#33,#35,#36), 12x9 (#1), then rest!
    prio = [1, 4, 9, 17, 18, 29, 30, 33, 16, 19, 20, 21, 31, 32, 34, 35, 0, 14, 15, 25, 26]
    prio += [i for i in range(len(champ_files)) if i not in set(prio)]
    for ci in prio:
        if time.time() - t_start >= PHASE_A_END_S:
            break
        fp_c = champ_files[ci]
        d = json.load(open(fp_c))
        g22 = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        surgs = generate_delete_extend_surgeries(g22, target_max_cuts=21, max_out=30, rng=rng)
        cname = f"c{ci + 1}"
        for si, g21 in enumerate(surgs):
            if time.time() - t_start >= PHASE_A_END_S:
                break
            r_ev = evaluate_k21(g21, f"{cname}_s{si}", "phaseA", op_name="22to21", warm_frac=0.40)
            if r_ev == "HIT21":
                return
            if time.time() - last_ckpt >= 300.0:
                stats["elapsed_s"] = round(time.time() - t_start, 1)
                save_checkpoint(elites, emd2_archive, stats)
                last_ckpt = time.time()

    # Also seed elites with the existing K=21 EMD=2 topology!
    p_e2 = os.path.join(REPO, "solutions", "low_emd_21_22", "emd2_c21_11x9_evow19_r44.json")
    if os.path.exists(p_e2):
        d = json.load(open(p_e2))
        ys = [0]
        for v in d["r"]: ys.append(ys[-1] + int(v))
        xs = [0]
        for v in d["c"]: xs.append(xs[-1] + int(v))
        g_e2 = np.zeros((35, 35), dtype=np.int32)
        for rid, cells in enumerate(d["chosen_cells"], start=1):
            for cl in cells:
                i, j = divmod(int(cl), d["W"])
                g_e2[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = rid
        L, K, X = count_reflex_corners(g_e2)
        elites.insert(0, (2, K, L, X, "seed_emd2_c21", g_e2))

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    save_checkpoint(elites, emd2_archive, stats)

    # =========================================================================
    # PHASE B (30..90m): Multi-Operator K=21 -> K=21 Ergodic Basin-Hopping!
    # =========================================================================
    print(f"\n--- PHASE B (30..90m): Multi-Operator K=21->21 Basin-Hopping ({len(elites)} elites seeded) ---", flush=True)
    hop = 0
    while time.time() - t_start < TOTAL_BUDGET_S and elites:
        hop += 1
        # Keep diversity: 75% rank-biased from top 40 K=21 elites, 25% uniform from top 100
        k21_elites = [e for e in elites if e[1] == 21] or elites
        if rng.random() < 0.75:
            pool_n = min(40, len(k21_elites))
            pidx = int((rng.random() ** 1.6) * pool_n)
            par = k21_elites[pidx]
        else:
            par = rng.choice(elites[:min(100, len(elites))])
        p_emd, p_K, p_L, p_X, p_tag, p_grid = par

        # Pick among all 4 K->K (and occasional K->K-1) topological operators!
        u = rng.random()
        if u < 0.45:
            op_name = "ret_ext"
            cands = op_retract_and_extend(p_grid, target_max_cuts=21, max_out=8, rng=rng)
        elif u < 0.70:
            op_name = "l_flip"
            cands = op_l_corner_flips(p_grid, target_max_cuts=21, max_out=8, rng=rng)
        elif u < 0.85:
            op_name = "del_newsp"
            cands = op_delete_and_new_split(p_grid, target_max_cuts=21, max_out=6, rng=rng)
        elif u < 0.93:
            op_name = "i_to_h"
            cands = op_i_to_h_wall_rotations(p_grid, target_max_cuts=21, max_out=6, rng=rng)
        else:
            op_name = "del_ext"
            cands = generate_delete_extend_surgeries(p_grid, target_max_cuts=21, max_out=4, rng=rng)

        for si, gn in enumerate(cands):
            if time.time() - t_start >= TOTAL_BUDGET_S:
                break
            r_ev = evaluate_k21(gn, f"h{hop}_{op_name}_{si}", "phaseB", op_name=op_name, warm_frac=0.45)
            if r_ev == "HIT21":
                return

        if time.time() - last_ckpt >= 300.0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_checkpoint(elites, emd2_archive, stats)
            last_ckpt = time.time()

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    stats["unique_topos_tested"] = len(seen_sigs)
    stats["top15_elites"] = [
        {"emd": e[0], "K": e[1], "L": e[2], "X": e[3], "tag": e[4]} for e in elites[:15]
    ]
    save_checkpoint(elites, emd2_archive, stats)
    print("\n=== TOPOLOGY-FIRST v2 BLOCK 2 COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
