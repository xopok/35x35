"""Block A (90 min): GPU PAWS+PT Pure-Euler WalkSAT + 32-Core CaDiCaL Window Repair!
Targets C <= 22 across:
  1. All verified 23/24/25-cut & EMD=2 seed grids (full Pure-Euler, NO zero-split restriction!)
  2. Freshly generated diverse grids across 10x10, 11x9, 12x9, 11x10, 12x10, 11x11, 13x9, 12x11
     (biasing toward prime-friendly row/col sums & low-L geometries!).
Pipeline per grid:
  - Stage 1 (GPU Radeon 8060S): 4096 replicas x 120 sweeps (~2.3s) at target_cuts=22
  - Stage 2 (GPU Deep Polish): if best_E <= 12.0 (ov<=6, cuts<=22), 4096 x 500 sweeps (~10s)
  - Stage 3 (32-Core CaDiCaL CDCL): if best_E <= 10.0, dispatch 32 diverse clean-anchor
    Pure-Euler SAT windows in parallel across 32 CPU cores (nice -n 10)!
"""
import glob
import json
import os
import random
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
from euler_sat_encoder import encode_window_pure_euler_sat, solve_cadical
from gpu_euler_search import gpu_euler_walksat, extract_clean_anchors


def _cadical_worker(args):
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


def save_if_verified(H, W, r, c, polys, poly_indices, tag, target_cuts=22):
    grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in poly_indices])
    ver = verify_grid35(grid)
    if ver.get("ok") and ver["cuts"] <= target_cuts:
        safe_tag = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(tag))[:48]
        fpath, ver = save_verified_solution(grid, tag=safe_tag, out_dir=CHAMP_DIR)
        print(f"\n{'='*72}\n!!! NEW VERIFIED CHAMPION: C={ver['cuts']} ({H}x{W}) -> {fpath} !!!\n    ver={ver}\n{'='*72}\n", flush=True)
        return ver
    return None


def random_comp(n, k, rng, min_v=1, max_v=9):
    """Generate a random composition of n into k parts in [min_v, max_v], favoring diverse prime-friendly parts."""
    for _ in range(200):
        # Mix Dirichlet-like weights for realistic strip widths (1..8)
        w = rng.exponential(1.0, size=k)
        raw = np.maximum(min_v, np.round(w / w.sum() * n).astype(int))
        diff = n - int(raw.sum())
        while diff != 0:
            idx = int(rng.integers(0, k))
            if diff > 0 and raw[idx] < max_v:
                raw[idx] += 1; diff -= 1
            elif diff < 0 and raw[idx] > min_v:
                raw[idx] -= 1; diff += 1
        arr = raw.tolist()
        if all(min_v <= x <= max_v for x in arr):
            return arr
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def load_seed_grids():
    """Load all existing verified 23/24/25-cut & EMD=2 seed grids (deduplicated)."""
    seeds = []
    seen = set()
    patterns = [
        os.path.join(REPO, "solutions", "23_cuts", "*.json"),
        os.path.join(REPO, "solutions", "24_cuts", "*.json"),
        os.path.join(REPO, "solutions", "25_cuts_families", "*.json"),
        os.path.join(REPO, "solutions", "low_emd_21_22", "*.json"),
    ]
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            try:
                d = json.load(open(p))
                r, c = d.get("r"), d.get("c")
                if not r or not c or sum(r) != 35 or sum(c) != 35:
                    continue
                key = (tuple(r), tuple(c))
                if key not in seen:
                    seen.add(key)
                    seeds.append((len(r), len(c), list(r), list(c), os.path.basename(p)))
            except Exception:
                pass
    return seeds, seen


def mutate_grid(r, c, rng):
    """Apply 1-2 balanced ±1 strip mutations or adjacent strip swap to (r, c)."""
    r2, c2 = list(r), list(c)
    for arr in (r2, c2):
        if rng.random() < 0.65:
            op = rng.random()
            if op < 0.6 and len(arr) >= 2:
                i, j = rng.choice(len(arr), size=2, replace=False)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1; arr[j] += 1
            else:
                i = int(rng.integers(0, len(arr) - 1))
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
    return r2, c2


def build_anchor_jobs(H, W, polys, top_replicas, target_cuts, rng, n_jobs=32):
    """Generate up to `n_jobs` diverse clean-anchor subsets for 32-core CaDiCaL repair."""
    jobs = []
    seen_anc = set()
    # First: systematic (replica, radius, max_keep) combos
    for rep_idx, (ov, cu, ch) in enumerate(top_replicas[:8]):
        for rad, mk in [(1, 22), (1, 20), (1, 18), (2, 18), (2, 16)]:
            anc = extract_clean_anchors(H, W, polys, ch, relax_radius=rad, max_keep=mk)
            if 12 <= len(anc) <= 26:
                key = tuple(sorted(anc))
                if key not in seen_anc:
                    seen_anc.add(key)
                    jobs.append((H, W, polys, anc, target_cuts, 10.0, 1000 + len(jobs)))
                    if len(jobs) >= n_jobs:
                        return jobs
    # Fill remaining slots with random subsets of clean anchors from top replicas
    for _ in range(n_jobs * 4):
        if len(jobs) >= n_jobs:
            break
        ov, cu, ch = top_replicas[int(rng.integers(0, len(top_replicas)))]
        pool = extract_clean_anchors(H, W, polys, ch, relax_radius=1, max_keep=32)
        if len(pool) < 14:
            continue
        k_keep = int(rng.integers(15, min(24, len(pool)) + 1))
        anc = sorted(rng.choice(pool, size=k_keep, replace=False).tolist())
        key = tuple(anc)
        if key not in seen_anc:
            seen_anc.add(key)
            jobs.append((H, W, polys, anc, target_cuts, 10.0, 2000 + len(jobs)))
    return jobs


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(90 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "22"))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261209")))

    print(f"=== Block A: GPU PAWS+PT + {n_workers}-Core CaDiCaL Pure-Euler Sweep ===", flush=True)
    print(f"Target: C <= {target_cuts} | Duration: {duration_sec/60:.1f} min | Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}", flush=True)

    seeds, seen_grids = load_seed_grids()
    lb_path = os.path.join(OUT_DIR, "blockA_leaderboard.json")
    leaderboard = []
    if os.environ.get("RESUME_LB", "0") == "1" and os.path.exists(lb_path):
        leaderboard = json.load(open(lb_path))
        # Prioritize top 25 leaderboard grids first for multi-seed deep GPU polish, then mutate!
        seeds = [(e["H"], e["W"], e["r"], e["c"], f"top_{e['tag']}") for e in leaderboard[:25]]
        for e in leaderboard:
            seen_grids.add((tuple(e["r"]), tuple(e["c"])))
        print(f"RESUMED from {lb_path}: {len(leaderboard)} leaderboard entries, polishing top {len(seeds)} first!", flush=True)
    else:
        print(f"Loaded {len(seeds)} unique seed grids from 35x35/solutions/", flush=True)

    # Warmup GPU once
    if seeds:
        H0, W0, r0, c0, _ = seeds[0]
        p0 = enumerate_polys_zs(H0, W0, r0, c0, mode=0)
        _ = gpu_euler_walksat(H0, W0, r0, c0, p0, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    # Diverse target shapes (H, W) with H+W-2 <= 22 (strong C<=22 candidates!)
    shapes = [
        (11, 9), (12, 9), (11, 10), (12, 10), (11, 11), (13, 9),
        (10, 10), (12, 11), (13, 10), (14, 9),
    ]

    grid_idx = 0
    champions_found = 0
    cadical_runs = 0
    cadical_unsat = 0
    cadical_unk = 0

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        while time.time() - t_start < duration_sec:
            # Pick next grid: first all seeds, then 50% mutated top-leaderboard / 50% fresh diverse random
            if grid_idx < len(seeds):
                H, W, r, c, tag = seeds[grid_idx]
            else:
                if leaderboard and rng.random() < 0.55:
                    parent = leaderboard[int(rng.integers(0, min(25, len(leaderboard))))]
                    r, c = mutate_grid(parent["r"], parent["c"], rng)
                    H, W = len(r), len(c)
                    tag = f"mut_{H}x{W}_g{grid_idx}"
                else:
                    H, W = shapes[int(rng.integers(0, len(shapes)))]
                    r = random_comp(35, H, rng, min_v=1, max_v=9)
                    c = random_comp(35, W, rng, min_v=1, max_v=9)
                    tag = f"rand_{H}x{W}_g{grid_idx}"
                key = (tuple(r), tuple(c))
                if key in seen_grids:
                    grid_idx += 1
                    continue
                seen_grids.add(key)

            grid_idx += 1

            # Enumerate Pure-Euler polyomino pool (mode=2 max_c2_cells=5 on smaller grids, mode=0 on larger grids if huge)
            mode = 2 if H * W <= 115 else 0
            polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
            # Quick check: all 49 areas must have >=1 poly
            areas_present = {p[1] for p in polys}
            if len(areas_present) < 49:
                continue
            if len(polys) > 8500 and mode == 2:
                polys = enumerate_polys_zs(H, W, r, c, mode=0)
                if len({p[1] for p in polys}) < 49:
                    continue

            # Stage 1: Fast GPU PAWS+PT screen (4096 replicas x 120 sweeps)
            res = gpu_euler_walksat(
                H, W, r, c, polys,
                target_cuts=target_cuts,
                batch_size=4096,
                n_sweeps=120,
                seed=grid_idx * 17 + 3,
                top_k=8,
            )

            if res["best_ov"] == 0 and res["best_cuts"] <= target_cuts:
                ver = save_if_verified(H, W, r, c, polys, res["best_choice"], f"BlockA_GPU_Direct_{tag}", target_cuts)
                if ver:
                    champions_found += 1
                    if ver["cuts"] <= target_cuts:
                        target_cuts = ver["cuts"] - 1
                        print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)

            # Stage 2: Deep GPU Polish if promising (best_E <= 12.0 -> ov <= 6 at cuts <= target!)
            if res["best_E"] <= 12.0 and time.time() - t_start < duration_sec:
                res2 = gpu_euler_walksat(
                    H, W, r, c, polys,
                    target_cuts=target_cuts,
                    batch_size=4096,
                    n_sweeps=450,
                    seed=grid_idx * 31 + 99,
                    top_k=12,
                )
                if res2["best_E"] < res["best_E"]:
                    res = res2
                if res["best_ov"] == 0 and res["best_cuts"] <= target_cuts:
                    ver = save_if_verified(H, W, r, c, polys, res["best_choice"], f"BlockA_GPU_Deep_{tag}", target_cuts)
                    if ver:
                        champions_found += 1
                        target_cuts = ver["cuts"] - 1
                        print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)

            # Stage 3: 32-Core CaDiCaL Pure-Euler Window Repair if best_E <= 10.0 (ov <= 5!)
            if res["best_E"] <= 10.0 and res["top_replicas"] and time.time() - t_start < duration_sec:
                jobs = build_anchor_jobs(H, W, polys, res["top_replicas"], target_cuts, rng, n_jobs=n_workers)
                if jobs and os.environ.get("SKIP_CADICAL", "0") != "1":
                    t_c0 = time.time()
                    results = list(pool.map(_cadical_worker, jobs))
                    dt_c = time.time() - t_c0
                    n_sat = sum(1 for st, *_ in results if st == "SAT")
                    n_uns = sum(1 for st, *_ in results if st == "UNSAT")
                    n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
                    cadical_runs += len(results)
                    cadical_unsat += n_uns
                    cadical_unk += n_unk
                    print(f"  [CaDiCaL x{len(jobs)} on {tag} ({H}x{W}, E={res['best_E']:.1f}, ov={res['best_ov']}, cu={res['best_cuts']})] SAT={n_sat} UNSAT={n_uns} UNK={n_unk} in {dt_c:.1f}s", flush=True)
                    for st, full, dt_w, n_anc, n_fp in results:
                        if st == "SAT":
                            ver = save_if_verified(H, W, r, c, polys, full, f"BlockA_Hybrid_{tag}_anc{n_anc}", target_cuts)
                            if ver:
                                champions_found += 1
                                target_cuts = ver["cuts"] - 1
                                print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)
                                break

            # Update leaderboard
            entry = {
                "H": H, "W": W, "r": r, "c": c, "tag": tag,
                "mode": mode, "n_p": len(polys),
                "best_E": round(float(res["best_E"]), 2),
                "best_ov": int(res["best_ov"]),
                "best_cuts": int(res["best_cuts"]),
            }
            leaderboard.append(entry)
            leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
            if len(leaderboard) > 200:
                leaderboard = leaderboard[:200]

            if grid_idx % 20 == 0 or res["best_E"] <= 8.0 or grid_idx >= 505:
                elapsed_m = (time.time() - t_start) / 60.0
                top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"]) for e in leaderboard[:3]]
                print(f"[{elapsed_m:5.1f}m | grids={grid_idx} | champs={champions_found} | cad={cadical_runs}(U:{cadical_unsat}/?:{cadical_unk})] last={tag} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
                with open(os.path.join(OUT_DIR, "blockA_leaderboard.json"), "w") as f:
                    json.dump(leaderboard, f, indent=2)

    with open(os.path.join(OUT_DIR, "blockA_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    print(f"\n=== Block A Complete in {(time.time()-t_start)/60:.1f}m | grids={grid_idx} | champions={champions_found} | cadical_runs={cadical_runs} ===", flush=True)
    print("Top 10 grids:", json.dumps(leaderboard[:10], indent=2), flush=True)


if __name__ == "__main__":
    main()
