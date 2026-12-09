"""Block C (85 min): 32-Core CaDiCaL 3.1.0 Pure-Euler LNS & GPU-Guided Repair for C <= 21!
Phase 1 (~25 min): Direct 32-core CaDiCaL Pure-Euler LNS on our verified 22-cut champion
  (12x9, hash ca36247c73c1) + its 1-strip-perturbed 12x9 / 11x9 / 12x10 neighbors:
  - Freeze 14..22 shapes (leaving 27..35 FREE shapes!) -> CaDiCaL solves SAT/UNSAT in 0.5-10s!
  - Tests thousands of 27-35 shape Pure-Euler neighborhoods at target_cuts=21!
Phase 2 (~60 min): GPU-Guided Pure-Euler Window Repair on top DIVERSE (non-clone) grids
  from Block A & B + fresh 11x9 / 12x9 / 11x10 / 10x10 / 12x8 grids:
  - GPU PAWS+PT (4096 x 500 sweeps) at target_cuts=21 -> extract 64 diverse anchor windows
  - Blast all 64 across 32 CaDiCaL workers (nice -n 10, time_limit=15s)!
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


def save_unique_champion(H, W, r, c, polys, poly_indices, tag, seen_hashes, max_cuts=22):
    grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in poly_indices])
    ver = verify_grid35(grid)
    if ver.get("ok") and ver["cuts"] <= max_cuts:
        h = ver["hash"]
        if h not in seen_hashes:
            seen_hashes.add(h)
            safe_tag = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(tag))[:48]
            fpath, ver = save_verified_solution(grid, tag=safe_tag, out_dir=CHAMP_DIR)
            print(f"\n{'='*74}\n!!! NEW UNIQUE C={ver['cuts']} CHAMPION ({H}x{W}) -> {fpath} !!!\n    ver={ver}\n{'='*74}\n", flush=True)
            return ver
    return None


def load_seen_hashes():
    seen = set()
    for p in glob.glob(os.path.join(CHAMP_DIR, "*.json")):
        try:
            d = json.load(open(p))
            if "hash" in d:
                seen.add(d["hash"])
        except Exception:
            pass
    return seen


def build_diverse_top_grids():
    """Load top Block A & B grids, deduplicating near-clones so every grid is distinct."""
    cands = []
    for fn in ("blockB_leaderboard.json", "blockA_leaderboard.json"):
        p = os.path.join(OUT_DIR, fn)
        if os.path.exists(p):
            cands.extend(json.load(open(p)))

    # Sort by (ov at <=21 if cu<=21 else ov+4, best_E)
    cands.sort(key=lambda e: (e["best_ov"] if e["best_cuts"] <= 21 else e["best_ov"] + 4, e["best_E"]))

    selected = []
    seen_rc = set()
    for e in cands:
        key = (tuple(e["r"]), tuple(e["c"]))
        if key in seen_rc:
            continue
        # Keep diversity: skip if identical (r, c)
        seen_rc.add(key)
        selected.append(e)
        if len(selected) >= 60:
            break
    return selected


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(85 * 60)))
    phase1_sec = int(os.environ.get("PHASE1_SECONDS", str(22 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(20261212)
    seen_hashes = load_seen_hashes()

    print(f"=== Block C: {n_workers}-Core CaDiCaL Pure-Euler LNS + GPU-Guided Repair (C <= {target_cuts}) ===", flush=True)
    print(f"Duration: {duration_sec/60:.1f}m (Phase 1 LNS: {phase1_sec/60:.1f}m) | Known champion hashes: {len(seen_hashes)}", flush=True)

    # Load our verified 22-cut champion for Phase 1 LNS
    champ_p = os.path.join(CHAMP_DIR, "sol_22_H12_V10_BlockA_GPU_Deep_mut_12x9_g512_ca36247c73c1.json")
    dc = json.load(open(champ_p))
    Hc, Wc, rc, cc = dc["H"], dc["W"], dc["r"], dc["c"]
    polys_c = enumerate_polys_zs(Hc, Wc, rc, cc, mode=2, max_c2_cells=5)
    by_cells = {tuple(sorted(p[0])): k for k, p in enumerate(polys_c)}
    champ_idx = [by_cells[tuple(sorted(item["cells"]))] for item in dc["polys"] if tuple(sorted(item["cells"])) in by_cells]
    print(f"Loaded 22-cut champion ({Hc}x{Wc}): matched {len(champ_idx)}/49 polys in mode=2 pool (n_p={len(polys_c)})", flush=True)

    # Also precompute spatial coordinates (centroid) of each champion poly for spatial-window LNS!
    centroids = []
    for pk in champ_idx:
        cells = polys_c[pk][0]
        ys = [cl // Wc for cl in cells]
        xs = [cl % Wc for cl in cells]
        centroids.append((sum(ys) / len(ys), sum(xs) / len(xs)))

    total_cad = 0
    total_unsat = 0
    total_unk = 0
    new_champs = 0

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # ================= PHASE 1: Direct 32-Core CaDiCaL LNS on 22-cut Champion =================
        print(f"\n--- Phase 1: 32-Core CaDiCaL Pure-Euler LNS on 22-cut Champion (C <= {target_cuts}) ---", flush=True)
        batch_num = 0
        while time.time() - t_start < phase1_sec:
            batch_num += 1
            jobs = []
            for j in range(n_workers):
                mode_pick = j % 3
                if mode_pick == 0:
                    # Spatial window: keep shapes OUTSIDE a random rectangle (free 26..34 shapes!)
                    cy = rng.uniform(1.0, Hc - 2.0)
                    cx = rng.uniform(1.0, Wc - 2.0)
                    dists = [((centroids[i][0] - cy) ** 2 + (centroids[i][1] - cx) ** 2, champ_idx[i]) for i in range(len(champ_idx))]
                    dists.sort(reverse=True)
                    n_keep = int(rng.integers(15, 23))
                    anc = [pk for _, pk in dists[:n_keep]]
                elif mode_pick == 1:
                    # Half-board / band freeze: freeze top/bottom/left/right band (15..22 shapes)
                    side = int(rng.integers(0, 4))
                    if side == 0:
                        order = sorted(range(len(champ_idx)), key=lambda i: centroids[i][0])
                    elif side == 1:
                        order = sorted(range(len(champ_idx)), key=lambda i: -centroids[i][0])
                    elif side == 2:
                        order = sorted(range(len(champ_idx)), key=lambda i: centroids[i][1])
                    else:
                        order = sorted(range(len(champ_idx)), key=lambda i: -centroids[i][1])
                    n_keep = int(rng.integers(15, 23))
                    # Add slight jitter so we don't repeat identical bands
                    sub = order[:min(len(order), n_keep + 4)]
                    anc = [champ_idx[i] for i in rng.choice(sub, size=n_keep, replace=False)]
                else:
                    # Random subset of 14..21 shapes
                    n_keep = int(rng.integers(14, 22))
                    anc = rng.choice(champ_idx, size=n_keep, replace=False).tolist()
                jobs.append((Hc, Wc, polys_c, anc, target_cuts, 12.0, batch_num * 100 + j))

            t0 = time.time()
            results = list(pool.map(_cadical_worker, jobs))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            total_cad += len(results)
            total_unsat += n_uns
            total_unk += n_unk

            for st, full, dt_w, n_anc, n_fp in results:
                if st == "SAT":
                    ver = save_unique_champion(Hc, Wc, rc, cc, polys_c, full, f"BlockC_LNS_anc{n_anc}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        new_champs += 1
                        if ver["cuts"] <= target_cuts:
                            target_cuts = ver["cuts"] - 1
                            print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)

            if batch_num % 5 == 0 or n_sat > 0:
                print(f"[P1 {(time.time()-t_start)/60:5.1f}m | batch={batch_num} | cad={total_cad}(U:{total_unsat}/?:{total_unk}) | new={new_champs}] last32: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s", flush=True)

        # ================= PHASE 2: GPU-Guided 32-Core CaDiCaL Repair on Diverse Top Grids =================
        print(f"\n--- Phase 2: GPU-Guided 32-Core CaDiCaL Repair on Top Diverse Grids (C <= {target_cuts}) ---", flush=True)
        top_grids = build_diverse_top_grids()
        print(f"Loaded {len(top_grids)} distinct candidate grids for GPU + CaDiCaL C <= {target_cuts}", flush=True)

        # Warmup GPU
        _ = gpu_euler_walksat(Hc, Wc, rc, cc, polys_c, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

        for gi, g in enumerate(top_grids):
            if time.time() - t_start >= duration_sec:
                break
            H, W, r, c, tag = g["H"], g["W"], g["r"], g["c"], g["tag"]
            mode = 2 if H * W <= 115 else 0
            polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
            if len({p[1] for p in polys}) < 49:
                continue
            if len(polys) > 8500 and mode == 2:
                polys = enumerate_polys_zs(H, W, r, c, mode=0)
                if len({p[1] for p in polys}) < 49:
                    continue

            # Run 2 deep GPU PAWS+PT seeds to harvest diverse low-ov replicas at target_cuts!
            all_reps = []
            best_res = None
            for s_i in range(2):
                res = gpu_euler_walksat(
                    H, W, r, c, polys,
                    target_cuts=target_cuts,
                    batch_size=4096,
                    n_sweeps=550,
                    seed=gi * 73 + s_i * 1009 + 17,
                    top_k=12,
                )
                if best_res is None or res["best_E"] < best_res["best_E"]:
                    best_res = res
                if res["best_ov"] == 0 and res["best_cuts"] <= 22:
                    ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"BlockC_GPU_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        new_champs += 1
                        if ver["cuts"] <= target_cuts:
                            target_cuts = ver["cuts"] - 1
                            print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)
                all_reps.extend(res["top_replicas"])

            if not all_reps:
                continue

            # Build 64 diverse clean-anchor windows (anc = 14..22) and blast across 32 CaDiCaL workers!
            all_reps.sort(key=lambda x: (x[0], x[1]))
            jobs = []
            seen_anc = set()
            for ov, cu, ch in all_reps[:16]:
                for rad, mk in [(1, 20), (1, 18), (2, 18), (2, 16)]:
                    anc = extract_clean_anchors(H, W, polys, ch, relax_radius=rad, max_keep=mk)
                    if 12 <= len(anc) <= 24:
                        key = tuple(sorted(anc))
                        if key not in seen_anc:
                            seen_anc.add(key)
                            jobs.append((H, W, polys, anc, target_cuts, 14.0, gi * 1000 + len(jobs)))
            # Pad to 64 with random clean-anchor subsets
            for _ in range(200):
                if len(jobs) >= 64:
                    break
                ov, cu, ch = all_reps[int(rng.integers(0, min(16, len(all_reps))))]
                pool_a = extract_clean_anchors(H, W, polys, ch, relax_radius=1, max_keep=30)
                if len(pool_a) < 14:
                    continue
                k_keep = int(rng.integers(14, min(22, len(pool_a)) + 1))
                anc = sorted(rng.choice(pool_a, size=k_keep, replace=False).tolist())
                key = tuple(anc)
                if key not in seen_anc:
                    seen_anc.add(key)
                    jobs.append((H, W, polys, anc, target_cuts, 14.0, gi * 1000 + 500 + len(jobs)))

            if not jobs:
                continue

            t0 = time.time()
            results = list(pool.map(_cadical_worker, jobs[:64]))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            total_cad += len(results)
            total_unsat += n_uns
            total_unk += n_unk

            print(f"[P2 {(time.time()-t_start)/60:5.1f}m | g={gi+1}/{len(top_grids)} {tag[:24]} ({H}x{W}) GPU E={best_res['best_E']:.1f}(ov={best_res['best_ov']},cu={best_res['best_cuts']})] Cad x{len(results)}: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s | new={new_champs}", flush=True)

            for st, full, dt_w, n_anc, n_fp in results:
                if st == "SAT":
                    ver = save_unique_champion(H, W, r, c, polys, full, f"BlockC_Cad_{tag[:20]}_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        new_champs += 1
                        if ver["cuts"] <= target_cuts:
                            target_cuts = ver["cuts"] - 1
                            print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)
                            break

    print(f"\n=== Block C Complete in {(time.time()-t_start)/60:.1f}m | cad={total_cad} (UNSAT={total_unsat}, UNK={total_unk}) | new_unique_champs={new_champs} ===", flush=True)


if __name__ == "__main__":
    main()
