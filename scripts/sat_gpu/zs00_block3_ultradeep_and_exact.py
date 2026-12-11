"""0H+0V Block 3 (60 min):
  Phase A (0..25m): Ultra-Deep B=8,192 x 1,000 GPU 0H+0V mode=2 (ALL Rect+L+U+Ferrers+Z+T!)
                    on the top 25 12x11 & 13x10 elites from Block 2!
  Phase B (25..60m): 32-Core Full-Board EXHAUSTIVE Recursive 3-Stage Cube-and-Conquer (mode=2)
                    to either FIND a verified K<=21 0H+0V solution OR 100% PROVE UNSAT
                    on sol22_11..16 and the top 12x11 & 13x10 elites!
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
OUT_DIR = os.path.join(SAT_DIR, "results_zs00")
CHAMP_DIR = os.path.join(SAT_DIR, "champions_zs00")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35
from zs00_gpu_engine import gpu_zs00_walksat, _cad_cube_worker
from zs00_block2_gpu_12x11_13x10_evo import (
    load_existing_d4_hashes,
    canonical_grid_key,
    check_and_record_hit,
)

TOTAL_BUDGET_S = 3600.0   # 60 minutes total
PHASE_A_END_S = 1500.0    # 0..25m: ultra-deep GPU B=8192 x 1000 in mode=2!


def recursive_prove_0H0V_mode2(H, W, r, c, tl1=12.0, tl2=20.0, tl3=50.0, max_workers=32, deadline=None):
    """
    3-Stage Recursive Full-Board EXHAUSTIVE 0H+0V Cube-and-Conquer in mode=2 (max_c2_cells=5)!
    Guarantees 0% blind spots when it returns PROVEN_UNSAT!
    """
    t0 = time.time()
    polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
    by_a = {a: [] for a in range(1, 50)}
    for k, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            by_a[ar].append(k)
    if any(len(by_a[a]) == 0 for a in range(1, 50)):
        return "PROVEN_UNSAT", None, {"s1_cubes": 0, "s2_cubes": 0, "s3_cubes": 0, "unsat": 0, "unk": 0, "wall": time.time() - t0}

    ranked = sorted(range(1, 50), key=lambda a: len(by_a[a]))
    a0, a1, a2 = ranked[0], ranked[1], ranked[2]

    # Stage 1: 2-area cubes (a0, a1) (or 1-area if a0 already >= 28 or product > 220)
    if len(by_a[a0]) >= 28 or len(by_a[a0]) * len(by_a[a1]) > 220:
        cubes1 = [(k0,) for k0 in by_a[a0]]
        branch_a = a1
    else:
        cubes1 = []
        for k0 in by_a[a0]:
            s0 = set(polys[k0][0])
            for k1 in by_a[a1]:
                if s0.isdisjoint(polys[k1][0]):
                    cubes1.append((k0, k1))
        branch_a = a2

    tasks1 = [(H, W, r, c, 2, cb, tl1, 31000 + i) for i, cb in enumerate(cubes1)]
    unk1 = []
    tot_unsat = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for st, full_idxs, dt, cb in ex.map(_cad_cube_worker, tasks1):
            if st == "SAT" and full_idxs is not None:
                sol = [(polys[k][0], polys[k][1]) for k in full_idxs]
                return "SAT", sol, {"s1_cubes": len(cubes1), "s2_cubes": 0, "s3_cubes": 0, "unsat": tot_unsat, "unk": 0, "wall": time.time() - t0}
            elif st in ("UNSAT", "TRIV_UNSAT"):
                tot_unsat += 1
            else:
                unk1.append(cb)

    if not unk1:
        return "PROVEN_UNSAT", None, {"s1_cubes": len(cubes1), "s2_cubes": 0, "s3_cubes": 0, "unsat": tot_unsat, "unk": 0, "wall": time.time() - t0}

    # Check deadline before Stage 2
    if deadline is not None and time.time() >= deadline:
        return "PARTIAL_UNSAT", None, {"s1_cubes": len(cubes1), "s2_cubes": 0, "s3_cubes": 0, "unsat": tot_unsat, "unk": len(unk1), "wall": time.time() - t0}

    # Stage 2: If unk1 is small enough, branch each unknown cube on branch_a (up to 640 sub-cubes),
    # else give each unknown cube a deeper direct solve (tl2)!
    sub_cubes = []
    if len(unk1) * len(by_a[branch_a]) <= 640:
        for cb in unk1:
            used = set()
            for k in cb:
                used.update(polys[k][0])
            for kn in by_a[branch_a]:
                if used.isdisjoint(polys[kn][0]):
                    sub_cubes.append(cb + (kn,))
    else:
        sub_cubes = list(unk1)

    tasks2 = [(H, W, r, c, 2, cb, tl2, 41000 + i) for i, cb in enumerate(sub_cubes)]
    unk2 = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for st, full_idxs, dt, cb in ex.map(_cad_cube_worker, tasks2):
            if st == "SAT" and full_idxs is not None:
                sol = [(polys[k][0], polys[k][1]) for k in full_idxs]
                return "SAT", sol, {"s1_cubes": len(cubes1), "s2_cubes": len(sub_cubes), "s3_cubes": 0, "unsat": tot_unsat, "unk": 0, "wall": time.time() - t0}
            elif st in ("UNSAT", "TRIV_UNSAT"):
                tot_unsat += 1
            else:
                unk2.append(cb)

    if not unk2:
        return "PROVEN_UNSAT", None, {"s1_cubes": len(cubes1), "s2_cubes": len(sub_cubes), "s3_cubes": 0, "unsat": tot_unsat, "unk": 0, "wall": time.time() - t0}

    # Stage 3: Final deep push on <= 32 remaining hard cubes (tl3 = 50s on 32 cores = 1 wave!)
    if len(unk2) <= 32 and (deadline is None or time.time() + tl3 < deadline):
        tasks3 = [(H, W, r, c, 2, cb, tl3, 51000 + i) for i, cb in enumerate(unk2)]
        unk3 = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for st, full_idxs, dt, cb in ex.map(_cad_cube_worker, tasks3):
                if st == "SAT" and full_idxs is not None:
                    sol = [(polys[k][0], polys[k][1]) for k in full_idxs]
                    return "SAT", sol, {"s1_cubes": len(cubes1), "s2_cubes": len(sub_cubes), "s3_cubes": len(unk2), "unsat": tot_unsat, "unk": 0, "wall": time.time() - t0}
                elif st in ("UNSAT", "TRIV_UNSAT"):
                    tot_unsat += 1
                else:
                    unk3.append(cb)
        st_final = "PROVEN_UNSAT" if not unk3 else "PARTIAL_UNSAT"
        return st_final, None, {"s1_cubes": len(cubes1), "s2_cubes": len(sub_cubes), "s3_cubes": len(unk2), "unsat": tot_unsat, "unk": len(unk3), "wall": time.time() - t0}

    return "PARTIAL_UNSAT", None, {"s1_cubes": len(cubes1), "s2_cubes": len(sub_cubes), "s3_cubes": 0, "unsat": tot_unsat, "unk": len(unk2), "wall": time.time() - t0}


def save_results(gpu_res, prove_res, stats):
    with open(os.path.join(OUT_DIR, "zs00_block3_gpu.json"), "w") as f:
        json.dump(gpu_res, f, indent=2)
    with open(os.path.join(OUT_DIR, "zs00_block3_proved.json"), "w") as f:
        json.dump(prove_res, f, indent=2)
    with open(os.path.join(OUT_DIR, "zs00_block3_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def main():
    t_start = time.time()
    seen_d4 = load_existing_d4_hashes()
    print("=== 0H+0V BLOCK 3 (60m): Ultra-Deep B=8192 mode=2 GPU + 3-Stage Exhaustive mode=2 Prover ===", flush=True)
    print(f"Loaded {len(seen_d4)} existing D4-unique champion hashes.", flush=True)

    # Load Block 2 elites + Block 2 already-proved keys + sol22_11..16 (ensure all 6 are at top!)
    elites_b2 = json.load(open(os.path.join(OUT_DIR, "zs00_block2_elites.json")))
    proved_b2 = json.load(open(os.path.join(OUT_DIR, "zs00_block2_proved.json")))
    already_proven_unsat = {
        canonical_grid_key(p["r"], p["c"]) for p in proved_b2 if p["status"] == "PROVEN_UNSAT"
    }
    b2_unk_map = {
        canonical_grid_key(p["r"], p["c"]): p["unk"] for p in proved_b2
    }

    # Build deduplicated target list prioritizing:
    #   1. All 12x11 & 13x10 22-cut champion grids (sol22_11..16 + any new Block 2 ones)
    #   2. Top Block 2 elites (lowest ov, splits, score) NOT already PROVEN_UNSAT!
    targets = []
    seen_keys = set()

    def add_target(H, W, r, c, tag, priority, b2_ov=9, b2_sp=9, b2_E=99.0):
        if len(r) < len(c):
            r, c = c, r
            H, W = W, H
        if (H, W) not in ((12, 11), (13, 10)):
            return
        k = canonical_grid_key(r, c)
        if k in seen_keys or k in already_proven_unsat:
            return
        seen_keys.add(k)
        targets.append({
            "H": H, "W": W, "r": list(r), "c": list(c), "tag": tag,
            "priority": priority, "b2_ov": b2_ov, "b2_sp": b2_sp, "b2_E": b2_E,
            "b2_unk": b2_unk_map.get(k, 999),
        })

    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json"))):
        d = json.load(open(p))
        if (d["H"], d["W"]) in ((12, 11), (13, 10)):
            add_target(d["H"], d["W"], d["r"], d["c"], os.path.basename(p).replace(".json", ""), 0, 0, 1, 7.5)

    elites_b2.sort(key=lambda x: (x["best_ov"], x["best_splits"], x["score"]))
    for e in elites_b2:
        add_target(e["H"], e["W"], e["r"], e["c"], e["tag"], 1, e["best_ov"], e["best_splits"], e["best_E"])

    print(f"Prepared {len(targets)} unresolved top 12x11 & 13x10 targets ({len(already_proven_unsat)} already PROVEN_UNSAT skipped).", flush=True)

    # Warm up ROCm GPU
    t0_grid = targets[0]
    ps0 = enumerate_polys_zs(t0_grid["H"], t0_grid["W"], t0_grid["r"], t0_grid["c"], mode=2, max_c2_cells=5)
    _ = gpu_zs00_walksat(t0_grid["H"], t0_grid["W"], t0_grid["r"], t0_grid["c"], ps0, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

    stats = {
        "phaseA_grids": 0, "phaseA_best_ov": 99, "phaseA_best_E": 999.0,
        "phaseB_grids": 0, "phaseB_proven_unsat": 0, "phaseB_partial": 0,
        "new_21": 0, "new_22": 0, "elapsed_s": 0.0,
    }
    gpu_res = []
    prove_res = []

    # =========================================================================
    # PHASE A (0..25m): Ultra-Deep B=8,192 x 800 sweeps in mode=2 on Top 25 Elites!
    # =========================================================================
    print("\n--- PHASE A (0..25m): Ultra-Deep B=8,192 x 800 mode=2 0H+0V GPU Search ---", flush=True)
    for ti, t in enumerate(targets[:30]):
        if time.time() - t_start >= PHASE_A_END_S:
            break
        H, W, r, c = t["H"], t["W"], t["r"], t["c"]
        ps2 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        res = gpu_zs00_walksat(
            H, W, r, c, ps2, target_cuts=21, batch_size=8192, n_sweeps=800,
            seed=70000 + ti, split_weight=3.5, cut_weight=6.0, swap_every=4,
        )
        stats["phaseA_grids"] += 1
        if res["best_ov"] < stats["phaseA_best_ov"]:
            stats["phaseA_best_ov"] = res["best_ov"]
        if res["best_E"] < stats["phaseA_best_E"]:
            stats["phaseA_best_E"] = res["best_E"]

        if res["zero_ov_hits"]:
            for v_cu, v_sp, v_ch in res["zero_ov_hits"]:
                sol = [(ps2[k][0], ps2[k][1]) for k in v_ch]
                res21 = check_and_record_hit(H, W, r, c, sol, f"b3_gpu_{t['tag'][:12]}", seen_d4, stats)
                if res21 is not None:
                    stats["elapsed_s"] = round(time.time() - t_start, 1)
                    save_results(gpu_res, prove_res, stats)
                    return

        gpu_res.append({
            "H": H, "W": W, "r": r, "c": c, "tag": t["tag"], "n_p_m2": len(ps2),
            "best_E": res["best_E"], "best_ov": res["best_ov"], "best_splits": res["best_splits"],
            "best_cuts": res["best_cuts"], "zero_ov_hits": len(res["zero_ov_hits"]),
            "swap_hits": res["swap_hits"], "elapsed": round(res["elapsed"], 1),
        })
        print(f"  [PA #{ti+1:02d} {time.time()-t_start:5.0f}s] {H}x{W} np2={len(ps2):5d} {t['tag'][:26]:26s} "
              f"E={res['best_E']:4.1f} (ov={res['best_ov']}, sp={res['best_splits']}, cu={res['best_cuts']}) "
              f"zero_ov={len(res['zero_ov_hits'])} dt={res['elapsed']:.1f}s", flush=True)

    save_results(gpu_res, prove_res, stats)

    # =========================================================================
    # PHASE B (25..60m): 32-Core Full-Board EXHAUSTIVE 3-Stage mode=2 Prover!
    # =========================================================================
    print("\n--- PHASE B (25..60m): 32-Core Full-Board EXHAUSTIVE 3-Stage mode=2 0H+0V Prover ---", flush=True)
    # Order: ALL 6 champion grids first, then sorted by lowest b2_unk (fastest complete proofs!) + lowest ov/sp!
    phase_b_order = sorted(
        targets,
        key=lambda x: (0 if x["priority"] == 0 else 1, x["b2_unk"] if x["b2_unk"] <= 30 else 999, x["b2_ov"], x["b2_sp"]),
    )
    deadline = t_start + TOTAL_BUDGET_S
    for pi, t in enumerate(phase_b_order):
        if time.time() >= deadline - 10.0:
            break
        H, W, r, c = t["H"], t["W"], t["r"], t["c"]
        st, sol, info = recursive_prove_0H0V_mode2(
            H, W, r, c, tl1=12.0, tl2=20.0, tl3=50.0, max_workers=32, deadline=deadline,
        )
        stats["phaseB_grids"] += 1
        if st == "SAT" and sol is not None:
            res21 = check_and_record_hit(H, W, r, c, sol, f"b3_exact_{t['tag'][:12]}", seen_d4, stats)
            if res21 is not None:
                stats["elapsed_s"] = round(time.time() - t_start, 1)
                save_results(gpu_res, prove_res, stats)
                return
        elif st == "PROVEN_UNSAT":
            stats["phaseB_proven_unsat"] += 1
        else:
            stats["phaseB_partial"] += 1

        prove_res.append({
            "H": H, "W": W, "r": r, "c": c, "tag": t["tag"], "priority": t["priority"],
            "b2_ov": t["b2_ov"], "b2_sp": t["b2_sp"], "status": st, **info,
        })
        print(f"  [PB #{pi+1:02d} {time.time()-t_start:5.0f}s] {H}x{W} {t['tag'][:28]:28s} -> {st:13s} "
              f"(s1={info['s1_cubes']}, s2={info['s2_cubes']}, s3={info['s3_cubes']}, "
              f"unsat={info['unsat']}, unk={info['unk']}, wall={info['wall']:.1f}s)", flush=True)

        if stats["phaseB_grids"] % 3 == 0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_results(gpu_res, prove_res, stats)

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    save_results(gpu_res, prove_res, stats)
    print(f"\n=== 0H+0V BLOCK 3 COMPLETE in {stats['elapsed_s']:.1f}s ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
