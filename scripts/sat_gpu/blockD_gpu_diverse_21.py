"""Block D (120 min): Diversity-Enforced Pure-C<=21 GPU PAWS+PT Evolutionary Search!
Key upgrades over Block B:
  1. cut_weight=7.0 inside GPU PAWS+PT -> ov=0,cu=22 (E=7.0) NEVER beats ov=3,cu=21 (E=6.0)
     or ov=2,cu=21 (E=4.0), completely eliminating the C=22 clone basin trap!
  2. Strict topology-signature diversity in the parent pool (max 3 parents per sorted-(r,c)
     multiset signature) -> simultaneously evolves independent lineages across 11x9, 10x10,
     12x8, 11x10, 12x9, 13x8, 13x9, 12x10!
  3. Ultra-deep multi-seed GPU polish:
     - Screen: 4096 x 160 sweeps (~3s)
     - If best_E <= 8.5 (ov<=4 at cu<=21): 2 seeds x 750 sweeps (~300M area-moves!)
     - If best_E <= 4.5 (ov<=2 at cu<=21): 4 seeds x 1200 sweeps (~960M area-moves!)
  4. Saves EVERY new unique-hash verified <= 22 solution (building our 22-cut portfolio),
     and auto-drops target_cuts to 20 the instant a verified <= 21 champion lands!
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
    """Rich grid morphing: ±1 shift, adjacent/random swap, or strip merge/split."""
    r2, c2 = list(r), list(c)
    op = rng.random()
    if op < 0.14:
        # Merge two adjacent strips -> lowers gridlines by 1 (12x9->11x9, 11x10->10x10/11x9, etc.)
        arr = r2 if (len(r2) >= 10 and (rng.random() < 0.55 or len(c2) <= 8)) else c2
        if len(arr) >= 9:
            i = int(rng.integers(0, len(arr) - 1))
            if arr[i] + arr[i + 1] <= 9:
                arr[i] = arr[i] + arr[i + 1]
                del arr[i + 1]
                return r2, c2
    elif op < 0.24:
        # Split one strip >= 3 if H+W <= 21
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

    # 1-2 balanced ±1 shifts or strip swaps
    for arr in (r2, c2):
        if rng.random() < 0.72:
            sub_op = rng.random()
            if sub_op < 0.55 and len(arr) >= 2:
                i, j = rng.choice(len(arr), size=2, replace=False)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1; arr[j] += 1
            elif sub_op < 0.85:
                i = int(rng.integers(0, len(arr) - 1))
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
            else:
                i, j = rng.choice(len(arr), size=2, replace=False)
                arr[i], arr[j] = arr[j], arr[i]
    return r2, c2


def sig_of(r, c):
    return (len(r), len(c), tuple(sorted(r)), tuple(sorted(c)))


def select_diverse_parents(leaderboard, max_parents=40, max_per_sig=3):
    """Return up to `max_parents` top grids with at most `max_per_sig` per sorted-(r,c) signature."""
    out = []
    sig_cnt = {}
    for e in leaderboard:
        s = sig_of(e["r"], e["c"])
        cnt = sig_cnt.get(s, 0)
        if cnt < max_per_sig:
            sig_cnt[s] = cnt + 1
            out.append(e)
            if len(out) >= max_parents:
                break
    return out


def build_diverse_seeds():
    seeds = []
    seen = set()

    def add(r, c, tag):
        if sum(r) != 35 or sum(c) != 35:
            return
        key = (tuple(r), tuple(c))
        if key not in seen:
            seen.add(key)
            seeds.append((len(r), len(c), list(r), list(c), tag))

    # 1. All 25-cut families (A..H, especially Family G 11x11 & Family H 13x9 L=7!) + strip merges
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "25_cuts_families", "*.json"))):
        d = json.load(open(p))
        r, c = d["r"], d["c"]
        base = os.path.basename(p)[:22]
        add(r, c, f"fam_{base}")
        for i in range(len(r) - 1):
            if len(r) >= 11 and r[i] + r[i + 1] <= 9:
                add(r[:i] + [r[i] + r[i + 1]] + r[i + 2:], c, f"fmR_{base}_{i}")
                break
        for j in range(len(c) - 1):
            if len(c) >= 10 and c[j] + c[j + 1] <= 9:
                add(r, c[:j] + [c[j] + c[j + 1]] + c[j + 2:], f"fmC_{base}_{j}")
                break

    # 2. All EMD=2 11x9 and 11x10 grids from 35x35/solutions/low_emd_21_22/
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "low_emd_21_22", "*11x*.json"))):
        d = json.load(open(p))
        add(d["r"], d["c"], f"emd_{os.path.basename(p)[:24]}")

    # 3. Top diverse C<=21 grids from Block A & B leaderboards
    cands = []
    for fn in ("blockB_leaderboard.json", "blockA_leaderboard.json"):
        lp = os.path.join(OUT_DIR, fn)
        if os.path.exists(lp):
            cands.extend(json.load(open(lp)))
    cands.sort(key=lambda e: (e["best_ov"] if e["best_cuts"] <= 21 else e["best_ov"] + 4, e["best_E"]))
    for e in select_diverse_parents(cands, max_parents=35, max_per_sig=2):
        add(e["r"], e["c"], f"topAB_{e['tag'][:22]}")

    return seeds, seen


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(120 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    cut_weight = float(os.environ.get("CUT_WEIGHT", "7.0"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261219")))
    seen_hashes = load_seen_hashes()

    print(f"=== Block D: Diversity-Enforced GPU PAWS+PT Push for C <= {target_cuts} (cut_w={cut_weight}) ===", flush=True)
    print(f"Duration: {duration_sec/60:.1f}m | Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champ hashes: {len(seen_hashes)}", flush=True)

    seeds, seen_grids = build_diverse_seeds()
    print(f"Loaded {len(seeds)} diverse initial seeds (non-Family-F + 11x9/11x10 + top AB)", flush=True)

    # Warmup GPU
    H0, W0, r0, c0, _ = seeds[0]
    p0 = enumerate_polys_zs(H0, W0, r0, c0, mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat(H0, W0, r0, c0, p0, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0, cut_weight=cut_weight)

    # Heavy emphasis on 18-19 gridline geometries (11x9, 10x10, 12x8, 11x10, 12x9, 13x8)
    shapes = [
        (11, 9), (11, 9), (12, 9), (12, 9), (11, 10), (11, 10),
        (10, 10), (12, 8), (13, 8), (13, 9), (12, 10),
    ]

    leaderboard = []
    grid_idx = 0
    new_22 = 0
    new_21 = 0

    while time.time() - t_start < duration_sec:
        if grid_idx < len(seeds):
            H, W, r, c, tag = seeds[grid_idx]
        else:
            parents = select_diverse_parents(leaderboard, max_parents=40, max_per_sig=3)
            if parents and rng.random() < 0.70:
                parent = parents[int(rng.integers(0, len(parents)))]
                r, c = mutate_grid(parent["r"], parent["c"], rng)
                H, W = len(r), len(c)
                tag = f"div_{H}x{W}_g{grid_idx}"
            else:
                H, W = shapes[int(rng.integers(0, len(shapes)))]
                r = random_comp(35, H, rng, min_v=1, max_v=9)
                c = random_comp(35, W, rng, min_v=1, max_v=9)
                tag = f"new_{H}x{W}_g{grid_idx}"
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

        # Stage 1: GPU Screen (4096 x 160 sweeps)
        res = gpu_euler_walksat(
            H, W, r, c, polys,
            target_cuts=target_cuts,
            batch_size=4096,
            n_sweeps=160,
            seed=grid_idx * 23 + 11,
            top_k=6,
            cut_weight=cut_weight,
        )

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"BlockD_Scr_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    new_21 += 1
                    if ver["cuts"] <= target_cuts:
                        target_cuts = ver["cuts"] - 1
                        print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)
                else:
                    new_22 += 1

        # Stage 2: Deep Multi-Seed GPU Polish when best_E <= 8.5 (ov<=4 at cu<=21 OR ov=0 at cu=22)
        if res["best_E"] <= 8.5 and time.time() - t_start < duration_sec:
            n_seeds = 4 if res["best_E"] <= 4.5 else 2
            n_sw = 1100 if res["best_E"] <= 4.5 else 750
            for s_i in range(n_seeds):
                if time.time() - t_start >= duration_sec:
                    break
                res2 = gpu_euler_walksat(
                    H, W, r, c, polys,
                    target_cuts=target_cuts,
                    batch_size=4096,
                    n_sweeps=n_sw,
                    seed=grid_idx * 53 + 2000 * (s_i + 1),
                    top_k=6,
                    cut_weight=cut_weight,
                )
                if res2["best_E"] < res["best_E"]:
                    res = res2
                if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                    ver = save_unique_champion(H, W, r, c, polys, res2["best_choice"], f"BlockD_D{s_i}_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21:
                            new_21 += 1
                            if ver["cuts"] <= target_cuts:
                                target_cuts = ver["cuts"] - 1
                                print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)
                            break
                        else:
                            new_22 += 1

        entry = {
            "H": H, "W": W, "r": r, "c": c, "tag": tag,
            "mode": mode, "n_p": len(polys),
            "best_E": round(float(res["best_E"]), 2),
            "best_ov": int(res["best_ov"]),
            "best_cuts": int(res["best_cuts"]),
        }
        leaderboard.append(entry)
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        if len(leaderboard) > 300:
            leaderboard = leaderboard[:300]

        if grid_idx % 25 == 0 or res["best_E"] <= 6.0:
            elapsed_m = (time.time() - t_start) / 60.0
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"]) for e in leaderboard[:3]]
            print(f"[{elapsed_m:5.1f}m | g={grid_idx} | new22={new_22} new21={new_21}] last={tag} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "blockD_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)

    with open(os.path.join(OUT_DIR, "blockD_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    print(f"\n=== Block D Complete in {(time.time()-t_start)/60:.1f}m | grids={grid_idx} | new_unique_22={new_22} | new_unique_21={new_21} ===", flush=True)
    print("Top 10 diverse grids:", json.dumps(select_diverse_parents(leaderboard, max_parents=10, max_per_sig=1), indent=2), flush=True)


if __name__ == "__main__":
    main()
