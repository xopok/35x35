"""Topology-First v2 — Block 3 (90 min, Radeon 8060S GPU):
PURE NON-FAMILY-F K<=21 FLOORPLAN DISCOVERY + MULTI-OP BASIN-HOPPING!
  Phase A (0..40m): Two completely non-Family-F K<=21 floorplan generators:
    1. Border-Monotone From-Scratch K=21 (L in 4..8) on 12x11, 13x10, 14x9, 15x8, 13x9, 12x10, 11x11.
    2. Cascaded 25 -> 24 -> 23 -> 22 -> 21 Delete+Extend Surgeries from all 7 NON-Family-F
       25-cut families (famA, famA2, famB, famC, famD, famE, famG, famH [L=7!]).
  Phase B (40..90m): Multi-Operator K=21 -> K=21 Basin-Hopping strictly inside these non-F basins
                     (Retract+Extend, L-Corner Flip, Del+NewSplit, I-to-H)!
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
    generate_border_monotone_k21_floorplan,
)

TOTAL_BUDGET_S = 5400.0   # 90 minutes
PHASE_A_END_S = 2400.0    # 0..40m: from-scratch + non-F famA..H cascades


def cascade_to_k21(g_start, rng, target_k=21, max_tries=12):
    """Cascade Delete+Extend surgeries from K=25 down to K <= target_k (49 rooms preserved!)."""
    for _ in range(max_tries):
        g = g_start
        ok = True
        for step in range(6):
            L, K, X = count_reflex_corners(g)
            if K <= target_k:
                return g, L, K, X
            cands = generate_delete_extend_surgeries(g, target_max_cuts=K - 1, max_out=4, rng=rng)
            if not cands:
                ok = False
                break
            g = rng.choice(cands)
        if ok:
            L, K, X = count_reflex_corners(g)
            if K <= target_k:
                return g, L, K, X
    return None


def save_checkpoint(elites, emd4_archive, stats):
    with open(os.path.join(RES_DIR, "block3_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(RES_DIR, "block3_emd4_archive.json"), "w") as f:
        json.dump(emd4_archive, f, indent=2)
    if elites:
        np.savez_compressed(
            os.path.join(RES_DIR, "block3_top_elites.npz"),
            grids=np.stack([e[5] for e in elites[:40]], axis=0),
            meta=json.dumps([{"emd": e[0], "K": e[1], "L": e[2], "X": e[3], "tag": e[4]} for e in elites[:40]]),
        )


def main():
    t_start = time.time()
    rng = random.Random(20261214)
    print("=== TOPOLOGY-FIRST v2 BLOCK 3 (90m): Pure Non-Family-F From-Scratch + FamA..H Cascades ===", flush=True)

    # Load all non-Family-F 25-cut families (exclude famF!)
    nonF_25 = []
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "25_cuts_families", "*.json"))):
        bn = os.path.basename(p)
        if "famF" in bn:
            continue
        d = json.load(open(p))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        nonF_25.append((bn.split("_")[0], g))
    print(f"Loaded {len(nonF_25)} non-Family-F 25-cut families: {[x[0] for x in nonF_25]}", flush=True)

    # Warmup GPU
    fp0 = extract_floorplan(nonF_25[0][1])
    _ = gpu_solve_coords_v2(fp0, batch_size=512, n_sweeps=5, seed=0, run_endgame=False)

    seen_sigs = set()
    elites = []
    emd4_archive = []
    stats = {
        "scratch_topos": 0, "scratch_best_emd": 99,
        "cascade_topos": 0, "cascade_best_emd": 99,
        "phaseB_topos": 0, "phaseB_best_emd": 99,
        "by_src": {}, "emd_le_6": 0, "emd_le_4": 0, "emd_le_2": 0,
        "hits_21": 0, "elapsed_s": 0.0,
    }
    last_ckpt = time.time()

    def evaluate_k21(g, tag, src_key, warm_frac=0.0):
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

        res = gpu_solve_coords_v2(
            fp, batch_size=4096, n_sweeps=220, seed=3000 + len(seen_sigs),
            warm_frac=warm_frac, run_endgame=True,
        )
        emd, bY, bX = res["best_emd"], res["best_Y"], res["best_X"]

        if 0 < emd <= 6:
            fp_w = dict(fp); fp_w["Y0"] = bY; fp_w["X0"] = bX
            res2 = gpu_solve_coords_v2(
                fp_w, batch_size=8192, n_sweeps=500, seed=11000 + len(seen_sigs),
                warm_frac=0.45, run_endgame=True,
            )
            if res2["best_emd"] < emd or res2["zero_hits"]:
                emd, bY, bX = res2["best_emd"], res2["best_Y"], res2["best_X"]
                res = res2

        stats[f"{src_key}_topos"] += 1
        stats["by_src"][src_key] = stats["by_src"].get(src_key, 0) + 1
        if emd < stats[f"{src_key}_best_emd"]:
            stats[f"{src_key}_best_emd"] = emd
        if emd <= 6: stats["emd_le_6"] += 1
        if emd <= 4: stats["emd_le_4"] += 1
        if emd <= 2: stats["emd_le_2"] += 1

        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                ver = verify_grid35(gz)
                if ver["ok"] and ver["cuts"] <= 21:
                    fpath, _ = save_verified_solution(gz, tag=f"tf3_nonF_{tag[:14]}", out_dir=HIT_DIR)
                    stats["hits_21"] += 1
                    print(f"\n{'!'*72}\n!!! VERIFIED NON-F {ver['cuts']}-CUT CHAMPION !!!\n"
                          f"  Tag: {tag} | Saved: {fpath}\n  {ver}\n{'!'*72}\n", flush=True)
                    save_checkpoint(elites, emd4_archive, stats)
                    return "HIT21"

        gb, ok_b, _ = rasterize_floorplan(fp, bY, bX)
        if ok_b:
            elites.append((emd, K, L, X, tag, gb))
            elites.sort(key=lambda x: (x[0], -x[1] if x[0] > 4 else x[1], x[2]))
            if len(elites) > 120:
                elites[:] = elites[:120]
            if emd <= 4:
                H_i, W_i, r_i, c_i, _ = grid35_to_induced(gb)
                emd4_archive.append({
                    "tag": tag, "src": src_key, "emd": emd, "K": K, "L": L, "X": X,
                    "H": H_i, "W": W_i, "r": r_i, "c": c_i,
                    "h_cuts": fp["h_cuts"], "v_cuts": fp["v_cuts"],
                    "splits_h": fp["h_cuts"] - (H_i - 1), "splits_v": fp["v_cuts"] - (W_i - 1),
                    "sig": sig,
                })

        tot_n = stats["scratch_topos"] + stats["cascade_topos"] + stats["phaseB_topos"]
        if emd <= 4 or tot_n % 20 == 0:
            print(f"  [{src_key:7s} #{tot_n:03d} {time.time()-t_start:5.0f}s] "
                  f"K={K} L={L} X={X} {tag[:24]:24s} -> EMD={emd:2d} "
                  f"(<=6:{stats['emd_le_6']}, <=4:{stats['emd_le_4']}, <=2:{stats['emd_le_2']}) dt={res['elapsed']:.1f}s",
                  flush=True)
        return emd

    # =========================================================================
    # PHASE A (0..40m): Alternating Border-Monotone Scratch & Non-F FamA..H Cascades!
    # =========================================================================
    print("\n--- PHASE A (0..40m): Border-Monotone From-Scratch + Non-F FamA..H Cascades ---", flush=True)
    it = 0
    while time.time() - t_start < PHASE_A_END_S:
        it += 1
        if it % 2 == 1:
            # Border-monotone from-scratch K<=21 (L in 4..8)
            g_res = generate_border_monotone_k21_floorplan(rng, target_L_range=(4, 8))
            if g_res is None:
                continue
            g21, L, K, X, tag = g_res
            r_ev = evaluate_k21(g21, f"{tag}_{it}", "scratch", warm_frac=0.0)
            if r_ev == "HIT21":
                return
        else:
            # Cascade 25 -> 21 from a random non-Family-F 25-cut family!
            fname, g25 = rng.choice(nonF_25)
            c_res = cascade_to_k21(g25, rng, target_k=21, max_tries=8)
            if c_res is None:
                continue
            g21, L, K, X = c_res
            r_ev = evaluate_k21(g21, f"casc_{fname}_L{L}_{it}", "cascade", warm_frac=0.20)
            if r_ev == "HIT21":
                return

        if time.time() - last_ckpt >= 300.0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_checkpoint(elites, emd4_archive, stats)
            last_ckpt = time.time()

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    save_checkpoint(elites, emd4_archive, stats)

    # =========================================================================
    # PHASE B (40..90m): Pure Non-Family-F Multi-Operator K=21->21 Basin-Hopping!
    # =========================================================================
    print(f"\n--- PHASE B (40..90m): Pure Non-Family-F Multi-Op K=21->21 Hopping ({len(elites)} elites) ---", flush=True)
    hop = 0
    while time.time() - t_start < TOTAL_BUDGET_S and elites:
        hop += 1
        k21_el = [e for e in elites if e[1] == 21] or elites
        if rng.random() < 0.75:
            pidx = int((rng.random() ** 1.6) * min(35, len(k21_el)))
            par = k21_el[pidx]
        else:
            par = rng.choice(elites[:min(90, len(elites))])
        p_emd, p_K, p_L, p_X, p_tag, p_grid = par

        u = rng.random()
        if u < 0.45:
            op_name = "ret_ext"
            cands = op_retract_and_extend(p_grid, target_max_cuts=21, max_out=8, rng=rng)
        elif u < 0.70:
            op_name = "l_flip"
            cands = op_l_corner_flips(p_grid, target_max_cuts=21, max_out=8, rng=rng)
        elif u < 0.88:
            op_name = "del_newsp"
            cands = op_delete_and_new_split(p_grid, target_max_cuts=21, max_out=6, rng=rng)
        else:
            op_name = "i_to_h"
            cands = op_i_to_h_wall_rotations(p_grid, target_max_cuts=21, max_out=6, rng=rng)

        for si, gn in enumerate(cands):
            if time.time() - t_start >= TOTAL_BUDGET_S:
                break
            r_ev = evaluate_k21(gn, f"nfh{hop}_{op_name}_{si}", "phaseB", warm_frac=0.45)
            if r_ev == "HIT21":
                return

        if time.time() - last_ckpt >= 300.0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_checkpoint(elites, emd4_archive, stats)
            last_ckpt = time.time()

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    stats["unique_topos_tested"] = len(seen_sigs)
    stats["top15_elites"] = [
        {"emd": e[0], "K": e[1], "L": e[2], "X": e[3], "tag": e[4]} for e in elites[:15]
    ]
    save_checkpoint(elites, emd4_archive, stats)
    print("\n=== TOPOLOGY-FIRST v2 BLOCK 3 COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
