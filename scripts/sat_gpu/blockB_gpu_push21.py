"""Block B (90 min): GPU PAWS+PT Evolutionary Grid Morphing targeting C <= 21!
Starts from our verified 22-cut champion (12x9, H12+V10, hash ca36247c73c1), its
adjacent-strip-merged 11x9 / 12x8 descendants (18 gridlines!), and the top Block A
leaderboard grids, evolving (r, c) directly on GPU E_min(C <= 21)!
  - Screen: B=4096 x 150 sweeps (~2.8s/grid)
  - Deep Polish: whenever best_E <= 10.0 (ov <= 5 at cuts <= 21), run 2 seeds of
    B=4096 x 700 sweeps (~13s each = 280M area-moves!)
  - Saves EVERY verified <= 22 solution encountered along the way, and lowers
    target_cuts to 20 the instant a verified <= 21 champion is found!
"""
import glob
import json
import os
import sys
import time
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
from gpu_euler_search import gpu_euler_walksat


def save_if_verified(H, W, r, c, polys, poly_indices, tag, max_save_cuts=22):
    grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in poly_indices])
    ver = verify_grid35(grid)
    if ver.get("ok") and ver["cuts"] <= max_save_cuts:
        safe_tag = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(tag))[:48]
        fpath, ver = save_verified_solution(grid, tag=safe_tag, out_dir=CHAMP_DIR)
        print(f"\n{'='*74}\n!!! VERIFIED C={ver['cuts']} CHAMPION ({H}x{W}) -> {fpath} !!!\n    ver={ver}\n{'='*74}\n", flush=True)
        return ver
    return None


def random_comp(n, k, rng, min_v=1, max_v=9):
    for _ in range(200):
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


def mutate_grid(r, c, rng):
    """Rich grid morphing: ±1 shift, adjacent swap, or strip merge/split (keeping 8<=H,W<=13)."""
    r2, c2 = list(r), list(c)
    op = rng.random()
    if op < 0.12:
        # Merge two adjacent strips in r or c (reduces gridlines by 1 -> huge for C<=21!)
        arr = r2 if (len(r2) >= 11 and (rng.random() < 0.6 or len(c2) <= 8)) else c2
        if len(arr) >= 9:
            i = int(rng.integers(0, len(arr) - 1))
            if arr[i] + arr[i + 1] <= 9:
                arr[i] = arr[i] + arr[i + 1]
                del arr[i + 1]
                return r2, c2
    elif op < 0.22:
        # Split one strip >= 3 into two strips (if H+W <= 21)
        if len(r2) + len(c2) <= 21:
            arr = r2 if rng.random() < 0.5 else c2
            cands = [i for i, x in enumerate(arr) if x >= 3]
            if cands:
                i = int(rng.choice(cands))
                v = arr[i]
                a = int(rng.integers(1, v))
                arr[i] = a
                arr.insert(i + 1, v - a)
                return r2, c2

    # Standard 1-2 balanced ±1 or adjacent swap mutations
    for arr in (r2, c2):
        if rng.random() < 0.7:
            if rng.random() < 0.55 and len(arr) >= 2:
                i, j = rng.choice(len(arr), size=2, replace=False)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1; arr[j] += 1
            else:
                i = int(rng.integers(0, len(arr) - 1))
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
    return r2, c2


def build_initial_seeds():
    seeds = []
    seen = set()

    def add(r, c, tag):
        if sum(r) != 35 or sum(c) != 35:
            return
        key = (tuple(r), tuple(c))
        if key not in seen:
            seen.add(key)
            seeds.append((len(r), len(c), list(r), list(c), tag))

    # 1. All saved <=22 champions + ALL their 1-step adjacent-strip merges (11x9, 12x8!)
    for p in sorted(glob.glob(os.path.join(CHAMP_DIR, "*.json"))):
        d = json.load(open(p))
        r, c = d["r"], d["c"]
        add(r, c, f"champ_{os.path.basename(p)[:24]}")
        # Every adjacent row merge (12x9 -> 11x9!)
        for i in range(len(r) - 1):
            if r[i] + r[i + 1] <= 9:
                rn = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
                add(rn, c, f"champ_rmerge{i}_{len(rn)}x{len(c)}")
        # Every adjacent col merge (12x9 -> 12x8!)
        for j in range(len(c) - 1):
            if c[j] + c[j + 1] <= 9:
                cn = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
                add(r, cn, f"champ_cmerge{j}_{len(r)}x{len(cn)}")

    # 2. Top 40 grids from Block A leaderboard
    lb_path = os.path.join(OUT_DIR, "blockA_leaderboard.json")
    if os.path.exists(lb_path):
        lb = json.load(open(lb_path))
        for e in lb[:40]:
            add(e["r"], e["c"], f"lbA_{e['tag'][:24]}")

    return seeds, seen


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(90 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261211")))

    print(f"=== Block B: GPU PAWS+PT Evolutionary Grid Morphing (C <= {target_cuts}) ===", flush=True)
    print(f"Duration: {duration_sec/60:.1f} min | Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}", flush=True)

    seeds, seen_grids = build_initial_seeds()
    print(f"Loaded {len(seeds)} initial seeds (champ + strip merges + top Block A)", flush=True)

    # Warmup GPU
    H0, W0, r0, c0, _ = seeds[0]
    p0 = enumerate_polys_zs(H0, W0, r0, c0, mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat(H0, W0, r0, c0, p0, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    # Fresh diverse low-gridline shapes (H+W-2 <= 20 ideal for C<=21!)
    shapes = [
        (11, 9), (12, 9), (11, 10), (12, 8), (10, 10),
        (13, 8), (13, 9), (12, 10), (11, 11), (10, 9),
    ]

    leaderboard = []
    grid_idx = 0
    found_22 = 0
    found_21 = 0

    while time.time() - t_start < duration_sec:
        if grid_idx < len(seeds):
            H, W, r, c, tag = seeds[grid_idx]
        else:
            if leaderboard and rng.random() < 0.72:
                # Tournament / top-30 parent selection
                parent = leaderboard[int(rng.integers(0, min(30, len(leaderboard))))]
                r, c = mutate_grid(parent["r"], parent["c"], rng)
                H, W = len(r), len(c)
                tag = f"evo_{H}x{W}_g{grid_idx}"
            else:
                H, W = shapes[int(rng.integers(0, len(shapes)))]
                r = random_comp(35, H, rng, min_v=1, max_v=9)
                c = random_comp(35, W, rng, min_v=1, max_v=9)
                tag = f"fresh_{H}x{W}_g{grid_idx}"
            key = (tuple(r), tuple(c))
            if key in seen_grids:
                grid_idx += 1
                continue
            seen_grids.add(key)

        grid_idx += 1
        mode = 2 if H * W <= 115 else 0
        polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
        if len({p[1] for p in polys}) < 49:
            continue
        if len(polys) > 8500 and mode == 2:
            polys = enumerate_polys_zs(H, W, r, c, mode=0)
            if len({p[1] for p in polys}) < 49:
                continue

        # Stage 1: GPU Screen (4096 x 150 sweeps)
        res = gpu_euler_walksat(
            H, W, r, c, polys,
            target_cuts=target_cuts,
            batch_size=4096,
            n_sweeps=150,
            seed=grid_idx * 19 + 7,
            top_k=6,
        )

        # Save ANY ov=0, cuts<=22 hit immediately!
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_if_verified(H, W, r, c, polys, res["best_choice"], f"BlockB_Scr_{tag}", max_save_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    found_21 += 1
                    if ver["cuts"] <= target_cuts:
                        target_cuts = ver["cuts"] - 1
                        print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                else:
                    found_22 += 1

        # Stage 2: Deep Multi-Seed GPU Polish when best_E <= 10.0 (ov <= 5 at C<=21 OR ov=0 at C=22!)
        if res["best_E"] <= 10.0 and time.time() - t_start < duration_sec:
            for s_i in range(2):
                res2 = gpu_euler_walksat(
                    H, W, r, c, polys,
                    target_cuts=target_cuts,
                    batch_size=4096,
                    n_sweeps=650,
                    seed=grid_idx * 41 + 1000 * (s_i + 1),
                    top_k=8,
                )
                if res2["best_E"] < res["best_E"]:
                    res = res2
                if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                    ver = save_if_verified(H, W, r, c, polys, res2["best_choice"], f"BlockB_Deep{s_i}_{tag}", max_save_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21:
                            found_21 += 1
                            if ver["cuts"] <= target_cuts:
                                target_cuts = ver["cuts"] - 1
                                print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                            break
                        else:
                            found_22 += 1
                if res["best_E"] > 10.0:
                    break

        entry = {
            "H": H, "W": W, "r": r, "c": c, "tag": tag,
            "mode": mode, "n_p": len(polys),
            "best_E": round(float(res["best_E"]), 2),
            "best_ov": int(res["best_ov"]),
            "best_cuts": int(res["best_cuts"]),
        }
        leaderboard.append(entry)
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        if len(leaderboard) > 250:
            leaderboard = leaderboard[:250]

        if grid_idx % 25 == 0 or res["best_E"] <= 6.5:
            elapsed_m = (time.time() - t_start) / 60.0
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"]) for e in leaderboard[:3]]
            print(f"[{elapsed_m:5.1f}m | g={grid_idx} | c22={found_22} c21={found_21}] last={tag} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "blockB_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)

    with open(os.path.join(OUT_DIR, "blockB_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    print(f"\n=== Block B Complete in {(time.time()-t_start)/60:.1f}m | grids={grid_idx} | found_22={found_22} | found_21={found_21} ===", flush=True)
    print("Top 10 grids:", json.dumps(leaderboard[:10], indent=2), flush=True)


if __name__ == "__main__":
    main()
