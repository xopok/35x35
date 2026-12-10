"""v3 Block 4 (4 hours): 32-Core CaDiCaL 3.1.0 Exact Pure-Euler Repair + Zero-Split Prime-Cubed CnC on ALL ov=2, C=21 Grids!
Since ov=1 is mathematically impossible (sum(1..49)=1225), ov=2 is literally the smallest
possible non-zero overlap — just 1 uncovered cell + 1 doubly-covered cell away from C <= 21!
  - Phase 1 (~2.5h): On all ~20 distinct ov=2, C=21 grids (from Block 1 + Block 3), harvest
    diverse ov=2..3 replicas via GPU v3 and blast 128 conflict-centered Pure-Euler SAT windows
    (freeing 27..37 shapes around the 2 violated cells!) across 32 CaDiCaL workers (time_limit=20s).
  - Phase 2 (~1.5h): Exact Zero-H-Split & Zero-V-Split Pure-Euler SAT + Prime-Cubed ({47,43})
    Cube-and-Conquer across 32 CaDiCaL workers on the top 10 ov=2, C=21 grids!
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
OUT_DIR = os.path.join(SAT_DIR, "results")
CHAMP_DIR = os.path.join(SAT_DIR, "champions")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from euler_sat_encoder import encode_window_pure_euler_sat, encode_pure_euler_sat, solve_cadical
from gpu_euler_search import extract_clean_anchors
from gpu_euler_search_v3 import gpu_euler_walksat_v3, map_parent_choice_to_child, compute_min_L


def _cadical_window_worker(args):
    H, W, polys, anchors, target_cuts, time_limit, seed = args
    cnf, fp, _, _ = encode_window_pure_euler_sat(
        H, W, polys, fixed_poly_indices=anchors, target_cuts=target_cuts
    )
    if cnf is None:
        return "UNSAT", [], 0.0, len(anchors), 0
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=time_limit, seed=seed)
    if st == "SAT":
        full = list(anchors) + [fp[i] for i in ch]
        return "SAT", full, dt, len(anchors), len(fp)
    return st, [], dt, len(anchors), len(fp)


def _cadical_zs_cube_worker(args):
    H, W, polys, fixed_primes, zs_h, zs_v, target_cuts, time_limit, seed = args
    if fixed_primes:
        cnf, fp, _, _ = encode_window_pure_euler_sat(
            H, W, polys, fixed_poly_indices=fixed_primes, target_cuts=target_cuts
        )
        if cnf is None:
            return "UNSAT", [], 0.0
        st, ch, dt = solve_cadical(cnf, len(fp), time_limit=time_limit, seed=seed)
        if st == "SAT":
            return "SAT", list(fixed_primes) + [fp[i] for i in ch], dt
        return st, [], dt
    else:
        cnf, _, _ = encode_pure_euler_sat(
            H, W, polys, target_cuts=target_cuts, zs_h_lines=zs_h, zs_v_lines=zs_v
        )
        if cnf is None:
            return "UNSAT", [], 0.0
        st, ch, dt = solve_cadical(cnf, len(polys), time_limit=time_limit, seed=seed)
        return st, ch, dt


def load_seen_hashes():
    seen = set()
    for pat in (os.path.join(CHAMP_DIR, "*.json"), os.path.join(REPO, "solutions", "22_cuts", "*.json")):
        for p in glob.glob(pat):
            try:
                d = json.load(open(p))
                if "hash" in d:
                    seen.add(d["hash"])
            except Exception:
                pass
    return seen


def save_unique_champion(H, W, r, c, polys, poly_indices, tag, seen_hashes, max_cuts=22):
    grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in poly_indices])
    ver = verify_grid35(grid)
    if ver.get("ok") and ver["cuts"] <= max_cuts:
        h = ver["hash"]
        if h not in seen_hashes:
            seen_hashes.add(h)
            safe_tag = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(tag))[:48]
            fpath, ver = save_verified_solution(grid, tag=safe_tag, out_dir=CHAMP_DIR)
            print(f"\n{'='*76}\n!!! NEW UNIQUE VERIFIED C={ver['cuts']} CHAMPION ({H}x{W}) -> {fpath} !!!\n    ver={ver}\n{'='*76}\n", flush=True)
            return ver
    return None


def load_ov2_grids():
    grids = []
    seen = set()
    # 1. Saved ov=2 replicas from Block 3
    p3 = os.path.join(OUT_DIR, "v3_ov2_replicas.json")
    if os.path.exists(p3):
        for e in json.load(open(p3)):
            k = (tuple(e["r"]), tuple(e["c"]))
            if k not in seen:
                seen.add(k)
                grids.append(e)
    # 2. All ov=2 grids from Block 1 leaderboard
    p1 = os.path.join(OUT_DIR, "v3_block1_leaderboard.json")
    if os.path.exists(p1):
        for e in json.load(open(p1)):
            if e.get("best_ov", 99) <= 2 and e.get("best_cuts", 99) <= 21:
                k = (tuple(e["r"]), tuple(e["c"]))
                if k not in seen:
                    seen.add(k)
                    grids.append(e)
    # 3. Top 4 non-Family-F ov=3 grids from Block 2
    p2 = os.path.join(OUT_DIR, "v3_block2_leaderboard.json")
    if os.path.exists(p2):
        for e in json.load(open(p2))[:4]:
            k = (tuple(e["r"]), tuple(e["c"]))
            if k not in seen:
                seen.add(k)
                grids.append(e)
    return grids


def build_conflict_centered_windows(H, W, polys, replicas, target_cuts, rng, n_jobs=128):
    """Build up to `n_jobs` diverse conflict-centered clean-anchor subsets (anc=12..24)."""
    jobs = []
    seen_anc = set()
    # Systematic radii & anchor counts around the 2 violated cells
    for ov, cu, ch in replicas[:12]:
        for rad, mk in [(1, 22), (1, 20), (1, 18), (1, 16), (2, 18), (2, 16), (2, 14), (3, 14)]:
            anc = extract_clean_anchors(H, W, polys, ch, relax_radius=rad, max_keep=mk)
            if 10 <= len(anc) <= 26:
                key = tuple(sorted(anc))
                if key not in seen_anc:
                    seen_anc.add(key)
                    jobs.append((H, W, polys, anc, target_cuts, 20.0, 1000 + len(jobs)))
                    if len(jobs) >= n_jobs:
                        return jobs
    # Random subsets of clean anchors from top replicas
    for _ in range(n_jobs * 5):
        if len(jobs) >= n_jobs:
            break
        ov, cu, ch = replicas[int(rng.integers(0, min(12, len(replicas))))]
        pool = extract_clean_anchors(H, W, polys, ch, relax_radius=1, max_keep=34)
        if len(pool) < 12:
            continue
        k_keep = int(rng.integers(12, min(23, len(pool)) + 1))
        anc = sorted(rng.choice(pool, size=k_keep, replace=False).tolist())
        key = tuple(anc)
        if key not in seen_anc:
            seen_anc.add(key)
            jobs.append((H, W, polys, anc, target_cuts, 20.0, 5000 + len(jobs)))
    return jobs


def main():
    t_start = time.time()
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    phase1_sec = int(os.environ.get("PHASE1_SECONDS", str(155 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(20261224)
    seen_hashes = load_seen_hashes()

    print(f"=== v3 Block 4 (4h): {n_workers}-Core CaDiCaL Pure-Euler Repair + Zero-Split CnC on ov=2, C<={target_cuts} ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    ov2_grids = load_ov2_grids()
    print(f"Loaded {len(ov2_grids)} elite ov<=3 (mostly ov=2!) C<=21 grids!", flush=True)

    # Load 22-cut champion for GPU warm-start
    p22 = os.path.join(REPO, "solutions", "22_cuts", "sol22_1_12x9_1H2V_ca36247c73c1.json")
    d22 = json.load(open(p22))
    ps22 = enumerate_polys_zs(d22["H"], d22["W"], d22["r"], d22["c"], mode=2, max_c2_cells=5)
    by_c22 = {tuple(sorted(p[0])): k for k, p in enumerate(ps22)}
    ch22 = [by_c22[tuple(sorted(x["cells"]))] for x in d22["polys"]]
    _ = gpu_euler_walksat_v3(d22["H"], d22["W"], d22["r"], d22["c"], ps22, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    stats = {
        "p1_grids": 0, "p1_cad_total": 0, "p1_unsat": 0, "p1_unk": 0,
        "p2_zs_total": 0, "p2_unsat": 0, "p2_unk": 0,
        "new_22": 0, "new_21": 0,
    }

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # ================= PHASE 1: Conflict-Centered 32-Core CaDiCaL Repair on ALL ov=2 Grids =================
        print(f"\n--- Phase 1 ({phase1_sec/60:.0f}m): 128-Window Conflict-Centered CaDiCaL Repair on {len(ov2_grids)} ov=2 Grids ---", flush=True)
        for gi, g in enumerate(ov2_grids):
            if time.time() - t_start >= phase1_sec:
                break
            H, W, r, c, tag = g["H"], g["W"], g["r"], g["c"], g["tag"]
            polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
            if compute_min_L(polys) >= 99 or len(polys) > 18000:
                polys = enumerate_polys_zs(H, W, r, c, mode=0)
                if compute_min_L(polys) >= 99:
                    continue

            # Harvest fresh diverse ov=2..3 replicas on GPU (2 seeds x 600 sweeps)
            warm_ch = map_parent_choice_to_child(d22["H"], d22["W"], d22["r"], d22["c"], ps22, ch22, H, W, r, c, polys)
            all_reps = []
            best_ov = 99
            for s_i in range(2):
                res = gpu_euler_walksat_v3(
                    H, W, r, c, polys, target_cuts=target_cuts, batch_size=4096,
                    n_sweeps=600, seed=gi * 101 + s_i * 500 + 7, top_k=12,
                    cut_weight=7.0, swap_every=3, beam_k=6, warm_choice=warm_ch if s_i == 0 else None
                )
                best_ov = min(best_ov, int(res["best_ov"]))
                if res["best_ov"] == 0 and res["best_cuts"] <= 22:
                    ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B4G_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                        else: stats["new_22"] += 1
                all_reps.extend(res["top_replicas"])

            all_reps.sort(key=lambda x: (x[0], x[1]))
            if not all_reps:
                continue

            jobs = build_conflict_centered_windows(H, W, polys, all_reps, target_cuts, rng, n_jobs=128)
            if not jobs:
                continue

            t0 = time.time()
            results = list(pool.map(_cadical_window_worker, jobs))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["p1_grids"] += 1
            stats["p1_cad_total"] += len(results)
            stats["p1_unsat"] += n_uns
            stats["p1_unk"] += n_unk

            print(f"[P1 {(time.time()-t_start)/60:5.1f}m | g={gi+1}/{len(ov2_grids)} {tag[:24]} ({H}x{W}, np={len(polys)}, best_ov={best_ov})] Cad x{len(results)}: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s | c21={stats['new_21']}", flush=True)
            for st, full, dt_w, n_anc, n_fp in results:
                if st == "SAT":
                    ver = save_unique_champion(H, W, r, c, polys, full, f"v3B4C_{tag[:18]}_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                        else: stats["new_22"] += 1
                        break

        # ================= PHASE 2: Exact Zero-Split + Prime-Cubed CaDiCaL CnC =================
        print(f"\n--- Phase 2: Exact Zero-H/V-Split + Prime-Cubed CaDiCaL CnC on Top ov=2 Grids (C <= {target_cuts}) ---", flush=True)
        for gi, g in enumerate(ov2_grids[:12]):
            if time.time() - t_start >= total_sec:
                break
            H, W, r, c, tag = g["H"], g["W"], g["r"], g["c"], g["tag"]
            # Use mode=0 (compact, ~4,000-6,000 polys) for exact full-board zero-split + prime-cubed CnC!
            polys = enumerate_polys_zs(H, W, r, c, mode=0)
            if compute_min_L(polys) >= 99:
                continue

            # 2A: Exact Zero-H-Split (all H-1 lines) and Zero-V-Split (all W-1 lines) across 2 seeds each
            # Plus Prime-Cubed on the rarest area (usually 47 or 43)!
            by_a = [[] for _ in range(49)]
            for k, (_, ar, _) in enumerate(polys):
                if 1 <= ar <= 49:
                    by_a[ar - 1].append(k)
            rarest = sorted(range(49), key=lambda a: len(by_a[a]))
            a_rare1 = rarest[0]  # rarest prime/area
            a_rare2 = rarest[1]

            cube_jobs = [
                # Full-board exact zero-H-split & zero-V-split
                (H, W, polys, (), list(range(H - 1)), None, target_cuts, 60.0, gi * 10 + 1),
                (H, W, polys, (), None, list(range(W - 1)), target_cuts, 60.0, gi * 10 + 2),
            ]
            # Cube on pairs of (a_rare1, a_rare2) up to 94 disjoint pairs!
            for p1 in by_a[a_rare1][:16]:
                s1 = set(polys[p1][0])
                for p2 in by_a[a_rare2][:16]:
                    if s1.isdisjoint(polys[p2][0]):
                        cube_jobs.append((H, W, polys, (p1, p2), None, None, target_cuts, 30.0, gi * 1000 + len(cube_jobs)))
                        if len(cube_jobs) >= 96:
                            break
                if len(cube_jobs) >= 96:
                    break

            t0 = time.time()
            results = list(pool.map(_cadical_zs_cube_worker, cube_jobs))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["p2_zs_total"] += len(results)
            stats["p2_unsat"] += n_uns
            stats["p2_unk"] += n_unk
            print(f"[P2 {(time.time()-t_start)/60:5.1f}m | g={gi+1}/12 {tag[:24]} ({H}x{W}, np={len(polys)}, rare=({a_rare1+1}:{len(by_a[a_rare1])},{a_rare2+1}:{len(by_a[a_rare2])}))] Cubes x{len(results)}: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s", flush=True)
            for st, full, dt_w in results:
                if st == "SAT":
                    ver = save_unique_champion(H, W, r, c, polys, full, f"v3B4CnC_{tag[:18]}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                        else: stats["new_22"] += 1
                        break

    with open(os.path.join(OUT_DIR, "v3_block4_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== v3 Block 4 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
