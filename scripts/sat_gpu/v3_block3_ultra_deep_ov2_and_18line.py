"""v3 Block 3 (4 hours):
  Part 1 (1.5h): Dedicated 18-19 gridline (11x9, 10x10, 12x8, 11x10) GPU v3 warm-start evolution.
  Part 2 (2.5h): Ultra-Deep B=8,192 x 2,000-sweep (max_c2=6) GPU v3 assault on all 16 ov=2,C=21
    grids from Block 1 + top non-Family-F ov=3,C=21 grids from Block 2 + their 1-step mutations!
    Also saves best ov<=2,C=21 replica assignments to results/v3_ov2_replicas.json for Block 4 CaDiCaL!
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
from gpu_euler_search_v3 import gpu_euler_walksat_v3, map_parent_choice_to_child, compute_min_L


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


def random_comp(n, k, rng, min_v=1, max_v=9):
    for _ in range(200):
        w = rng.exponential(1.0, size=k)
        raw = np.maximum(min_v, np.round(w / w.sum() * n).astype(int))
        diff = n - int(raw.sum())
        while diff != 0:
            idx = int(rng.integers(0, k))
            if diff > 0 and raw[idx] < max_v: raw[idx] += 1; diff -= 1
            elif diff < 0 and raw[idx] > min_v: raw[idx] -= 1; diff += 1
        arr = raw.tolist()
        if all(min_v <= x <= max_v for x in arr):
            return arr
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def mutate_fixed_shape(r, c, rng):
    r2, c2 = list(r), list(c)
    for arr in (r2, c2):
        if rng.random() < 0.75:
            op = rng.random()
            if op < 0.6 and len(arr) >= 2:
                i, j = rng.choice(len(arr), size=2, replace=False)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1; arr[j] += 1
            else:
                i = int(rng.integers(0, len(arr) - 1))
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
    return r2, c2


def main():
    t_start = time.time()
    part1_sec = int(os.environ.get("PART1_SECONDS", str(90 * 60)))
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    cut_weight = float(os.environ.get("CUT_WEIGHT", "7.0"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261223")))
    seen_hashes = load_seen_hashes()

    print(f"=== v3 Block 3 (4h): Part1 18-19 Gridline (90m) + Part2 Ultra-Deep B=8192 ov=2 Assault (150m) ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Target: C <= {target_cuts} | Known champs: {len(seen_hashes)}", flush=True)

    # Warmup GPU
    p22 = os.path.join(REPO, "solutions", "22_cuts", "sol22_1_12x9_1H2V_ca36247c73c1.json")
    d22 = json.load(open(p22))
    ps22 = enumerate_polys_zs(d22["H"], d22["W"], d22["r"], d22["c"], mode=2, max_c2_cells=5)
    by_c22 = {tuple(sorted(p[0])): k for k, p in enumerate(ps22)}
    ch22 = [by_c22[tuple(sorted(x["cells"]))] for x in d22["polys"]]
    champ_parent = {"H": d22["H"], "W": d22["W"], "r": d22["r"], "c": d22["c"], "polys": ps22, "choice": ch22}
    _ = gpu_euler_walksat_v3(d22["H"], d22["W"], d22["r"], d22["c"], ps22, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    # ===================== PART 1: Dedicated 18-19 Gridline (11x9, 10x10, 12x8, 11x10) =====================
    print("\n--- Part 1 (90m): Dedicated 18-19 Gridline GPU v3 Evolution (11x9, 10x10, 12x8, 11x10) ---", flush=True)
    p1_seeds = []
    seen_p1 = set()
    # Add all EMD=2 11x9 and 11x10 grids + strip merges of 22-cut champion
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "low_emd_21_22", "*11x*.json"))):
        d = json.load(open(p))
        k = (tuple(d["r"]), tuple(d["c"]))
        if k not in seen_p1:
            seen_p1.add(k)
            p1_seeds.append((d["H"], d["W"], d["r"], d["c"], f"e18_{os.path.basename(p)[:20]}"))
    for i in range(len(d22["r"]) - 1):
        if d22["r"][i] + d22["r"][i + 1] <= 9:
            rn = d22["r"][:i] + [d22["r"][i] + d22["r"][i + 1]] + d22["r"][i + 2:]
            k = (tuple(rn), tuple(d22["c"]))
            if k not in seen_p1:
                seen_p1.add(k)
                p1_seeds.append((len(rn), len(d22["c"]), rn, d22["c"], f"m11x9_{i}"))
    for j in range(len(d22["c"]) - 1):
        if d22["c"][j] + d22["c"][j + 1] <= 9:
            cn = d22["c"][:j] + [d22["c"][j] + d22["c"][j + 1]] + d22["c"][j + 2:]
            k = (tuple(d22["r"]), tuple(cn))
            if k not in seen_p1:
                seen_p1.add(k)
                p1_seeds.append((len(d22["r"]), len(cn), d22["r"], cn, f"m12x8_{j}"))

    p1_shapes = [(11, 9), (11, 10), (10, 10), (12, 8), (11, 9), (11, 10)]
    p1_lb = []
    p1_states = {}
    p1_stats = {"grids_eval": 0, "by_shape_best_ov21": {}, "new_22": 0, "new_21": 0}
    gi = 0
    while time.time() - t_start < part1_sec:
        parent_st = None
        if gi < len(p1_seeds):
            H, W, r, c, tag = p1_seeds[gi]
            parent_st = champ_parent
        else:
            if p1_lb and rng.random() < 0.72:
                pe = p1_lb[int(rng.integers(0, min(35, len(p1_lb))))]
                r, c = mutate_fixed_shape(pe["r"], pe["c"], rng)
                H, W = len(r), len(c)
                tag = f"g18_{H}x{W}_{gi}"
                parent_st = p1_states.get((tuple(pe["r"]), tuple(pe["c"])), champ_parent)
            else:
                H, W = p1_shapes[int(rng.integers(0, len(p1_shapes)))]
                r = random_comp(35, H, rng, min_v=1, max_v=9)
                c = random_comp(35, W, rng, min_v=1, max_v=9)
                tag = f"r18_{H}x{W}_{gi}"
            k = (tuple(r), tuple(c))
            if k in seen_p1:
                gi += 1
                continue
            seen_p1.add(k)
        gi += 1

        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        L_min = compute_min_L(polys)
        if L_min >= 99 or len(polys) > 19000:
            continue

        warm_ch = None
        if parent_st is not None and parent_st.get("choice") is not None:
            warm_ch = map_parent_choice_to_child(
                parent_st["H"], parent_st["W"], parent_st["r"], parent_st["c"],
                parent_st["polys"], parent_st["choice"], H, W, r, c, polys
            )

        res = gpu_euler_walksat_v3(
            H, W, r, c, polys, target_cuts=target_cuts, batch_size=4096,
            n_sweeps=220, seed=gi * 29 + 3, top_k=6, cut_weight=cut_weight,
            swap_every=4, beam_k=6, warm_choice=warm_ch
        )
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B3P1_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: p1_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else: p1_stats["new_22"] += 1

        if res["best_E"] <= 8.5 and time.time() - t_start < part1_sec:
            p6 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=6)
            if compute_min_L(p6) < 99 and len(p6) <= 22000:
                w6 = map_parent_choice_to_child(H, W, r, c, polys, res["best_choice"], H, W, r, c, p6)
                res2 = gpu_euler_walksat_v3(
                    H, W, r, c, p6, target_cuts=target_cuts, batch_size=4096,
                    n_sweeps=800, seed=gi * 59 + 101, top_k=6, cut_weight=cut_weight,
                    swap_every=3, beam_k=6, warm_choice=w6
                )
                if res2["best_E"] < res["best_E"]:
                    res = res2; polys = p6
                if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                    ver = save_unique_champion(H, W, r, c, p6, res2["best_choice"], f"v3B3P1D_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21: p1_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                        else: p1_stats["new_22"] += 1

        p1_stats["grids_eval"] += 1
        sh = f"{H}x{W}"
        if res["best_cuts"] <= 21:
            ov = int(res["best_ov"])
            if sh not in p1_stats["by_shape_best_ov21"] or ov < p1_stats["by_shape_best_ov21"][sh]:
                p1_stats["by_shape_best_ov21"][sh] = ov
        p1_lb.append({"H": H, "W": W, "r": r, "c": c, "tag": tag, "L_min": L_min, "best_E": round(float(res["best_E"]), 2), "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"])})
        p1_lb.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        p1_lb = p1_lb[:200]
        if res["best_E"] <= 12.0 and res["best_choice"] is not None:
            p1_states[(tuple(r), tuple(c))] = {"H": H, "W": W, "r": r, "c": c, "polys": polys, "choice": res["best_choice"]}
            if len(p1_states) > 80:
                keep = {(tuple(e["r"]), tuple(e["c"])) for e in p1_lb[:60]}
                for ko in list(p1_states.keys()):
                    if ko not in keep: del p1_states[ko]

        if gi % 30 == 0 or res["best_E"] <= 6.5:
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"]) for e in p1_lb[:3]]
            print(f"[P1 {(time.time()-t_start)/60:5.1f}m | g={gi}] last={tag} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | shapes={p1_stats['by_shape_best_ov21']} | top3={top3}", flush=True)

    print(f"=== Part 1 Complete: {json.dumps(p1_stats)} ===", flush=True)

    # ===================== PART 2: Ultra-Deep B=8,192 x 2,000-sweep Assault on ov=2 Elites =====================
    print("\n--- Part 2 (150m): Ultra-Deep B=8,192 x 2,000-sweep (max_c2=6) Assault on ov=2,C=21 Elites ---", flush=True)
    elites = []
    seen_el = set()
    for fn, lim in (("v3_block1_leaderboard.json", 30), ("v3_block2_leaderboard.json", 10)):
        lp = os.path.join(OUT_DIR, fn)
        if os.path.exists(lp):
            for e in json.load(open(lp))[:lim]:
                k = (tuple(e["r"]), tuple(e["c"]))
                if k not in seen_el:
                    seen_el.add(k)
                    elites.append(e)
    # Also include top 5 from Part 1
    for e in p1_lb[:5]:
        k = (tuple(e["r"]), tuple(e["c"]))
        if k not in seen_el:
            seen_el.add(k)
            elites.append(e)

    print(f"Loaded {len(elites)} elite grids for B=8192 x 2000-sweep max_c2=6 ultra-deep assault!", flush=True)

    saved_ov2_replicas = []
    p2_stats = {"elites_done": 0, "ov1_hits": 0, "ov2_hits": 0, "new_22": 0, "new_21": 0}
    idx_e = 0
    while time.time() - t_start < total_sec:
        if idx_e < len(elites):
            e = elites[idx_e]
            H, W, r, c, tag = e["H"], e["W"], e["r"], e["c"], f"ud_{e['tag'][:22]}"
        else:
            # Mutate one of the top 16 ov=2 elites!
            pe = elites[int(rng.integers(0, min(16, len(elites))))]
            r, c = mutate_fixed_shape(pe["r"], pe["c"], rng)
            H, W = len(r), len(c)
            tag = f"udm_{H}x{W}_{idx_e}"
        idx_e += 1

        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=6)
        L_min = compute_min_L(polys)
        if L_min >= 99 or len(polys) > 22000:
            polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
            L_min = compute_min_L(polys)
            if L_min >= 99 or len(polys) > 22000:
                continue

        warm_ch = map_parent_choice_to_child(
            champ_parent["H"], champ_parent["W"], champ_parent["r"], champ_parent["c"],
            champ_parent["polys"], champ_parent["choice"], H, W, r, c, polys
        )

        # Ultra-deep B=8,192 x 2,000 sweeps = 800 MILLION area-moves per grid!
        res = gpu_euler_walksat_v3(
            H, W, r, c, polys, target_cuts=target_cuts, batch_size=8192,
            n_sweeps=2000, seed=idx_e * 97 + 777, top_k=12, cut_weight=cut_weight,
            swap_every=3, beam_k=6, warm_choice=warm_ch
        )
        p2_stats["elites_done"] += 1
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B3P2_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: p2_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else: p2_stats["new_22"] += 1

        if res["best_cuts"] <= 21 and res["best_ov"] <= 2:
            if res["best_ov"] <= 1: p2_stats["ov1_hits"] += 1
            else: p2_stats["ov2_hits"] += 1
            # Save the actual poly cells of top 4 replicas for Block 4 CaDiCaL exact repair!
            reps_cells = []
            for ov, cu, ch in res["top_replicas"][:4]:
                if ov <= 2 and cu <= 21:
                    reps_cells.append({"ov": ov, "cu": cu, "polys": [[list(polys[pk][0]), int(polys[pk][1])] for pk in ch]})
            saved_ov2_replicas.append({
                "H": H, "W": W, "r": r, "c": c, "tag": tag, "n_p": len(polys), "L_min": L_min,
                "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
                "replicas": reps_cells,
            })
            with open(os.path.join(OUT_DIR, "v3_ov2_replicas.json"), "w") as f:
                json.dump(saved_ov2_replicas, f)

        print(f"[P2 {(time.time()-t_start)/60:5.1f}m | #{idx_e} {tag} ({H}x{W}, np={len(polys)}, L={L_min})] B=8192x2000 -> E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']}) in {res['elapsed']:.1f}s (swaps={res['swap_hits']:,}) | ov1={p2_stats['ov1_hits']} ov2={p2_stats['ov2_hits']} c21={p2_stats['new_21']}", flush=True)

    with open(os.path.join(OUT_DIR, "v3_block3_stats.json"), "w") as f:
        json.dump({"part1": p1_stats, "part2": p2_stats}, f, indent=2)
    print(f"\n=== v3 Block 3 Complete in {(time.time()-t_start)/60:.1f}m | P1={p1_stats} | P2={p2_stats} ===", flush=True)


if __name__ == "__main__":
    main()
