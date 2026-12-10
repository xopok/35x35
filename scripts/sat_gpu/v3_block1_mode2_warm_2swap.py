"""v3 Block 1 (4 hours): GPU PAWS+PT v3 (#1 2-Area Beam Swaps + Parent Warm-Start + #2 Full mode=2 on 13x9/12x10)!
Targets C <= 21 (auto-drops to C <= 20 if broken; saves every unique verified <= 22 champion!).
Features:
  - Phase 1: Deep mode=2 (max_c2=5 & 6) + 2-area swap assault on top 40 Block A-D elites
    (especially 13x9 and 12x10 grids that were previously limited to mode=0!).
  - Phase 2: Warm-Start Evolutionary GPU PAWS+PT v3 across diverse grid geometries,
    propagating each parent's best 35x35 tiling to its mutated child in ~2.6ms!
  - Records rich structured learnings telemetry (L_min vs E, shape breakdown, swap_hits,
    warm-start vs fresh-grid E) to results/v3_block1_stats.json.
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
            if diff > 0 and raw[idx] < max_v:
                raw[idx] += 1; diff -= 1
            elif diff < 0 and raw[idx] > min_v:
                raw[idx] -= 1; diff += 1
        arr = raw.tolist()
        if all(min_v <= x <= max_v for x in arr):
            return arr
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def mutate_grid(r, c, rng):
    r2, c2 = list(r), list(c)
    op = rng.random()
    if op < 0.14:
        arr = r2 if (len(r2) >= 10 and (rng.random() < 0.55 or len(c2) <= 8)) else c2
        if len(arr) >= 9:
            i = int(rng.integers(0, len(arr) - 1))
            if arr[i] + arr[i + 1] <= 9:
                arr[i] = arr[i] + arr[i + 1]
                del arr[i + 1]
                return r2, c2
    elif op < 0.24:
        if len(r2) + len(c2) <= 22:
            arr = r2 if rng.random() < 0.5 else c2
            cands = [i for i, x in enumerate(arr) if x >= 3]
            if cands:
                i = int(rng.choice(cands))
                v = arr[i]
                a = int(rng.integers(1, v))
                arr[i] = a
                arr.insert(i + 1, v - a)
                return r2, c2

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


def select_diverse_parents(leaderboard, max_parents=45, max_per_sig=3):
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


def load_phase1_seeds():
    cands = []
    for fn in ("blockD_leaderboard.json", "blockB_leaderboard.json", "blockA_leaderboard.json"):
        p = os.path.join(OUT_DIR, fn)
        if os.path.exists(p):
            cands.extend(json.load(open(p)))
    cands.sort(key=lambda e: (e["best_ov"] if e["best_cuts"] <= 21 else e["best_ov"] + 4, e["best_E"]))
    seeds = []
    seen = set()
    # Always include our 22-cut champion first
    p22 = os.path.join(REPO, "solutions", "22_cuts", "sol22_1_12x9_1H2V_ca36247c73c1.json")
    d22 = json.load(open(p22))
    seen.add((tuple(d22["r"]), tuple(d22["c"])))
    seeds.append((d22["H"], d22["W"], d22["r"], d22["c"], "champ22_12x9"))

    for e in select_diverse_parents(cands, max_parents=50, max_per_sig=3):
        key = (tuple(e["r"]), tuple(e["c"]))
        if key not in seen:
            seen.add(key)
            seeds.append((e["H"], e["W"], e["r"], e["c"], f"p1_{e['tag'][:22]}"))
    return seeds, seen, d22


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    cut_weight = float(os.environ.get("CUT_WEIGHT", "7.0"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261221")))
    seen_hashes = load_seen_hashes()

    print(f"=== v3 Block 1 (4h): Full mode=2 + 2-Area Beam Swaps + Parent Warm-Start (C <= {target_cuts}) ===", flush=True)
    print(f"Duration: {duration_sec/60:.1f}m | Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    seeds, seen_grids, d22 = load_phase1_seeds()
    # Prepare 22-cut champion baseline warm-start parent
    ps_22 = enumerate_polys_zs(d22["H"], d22["W"], d22["r"], d22["c"], mode=2, max_c2_cells=5)
    by_c22 = {tuple(sorted(p[0])): k for k, p in enumerate(ps_22)}
    ch_22 = [by_c22[tuple(sorted(x["cells"]))] for x in d22["polys"]]
    champ_parent = {"H": d22["H"], "W": d22["W"], "r": d22["r"], "c": d22["c"], "polys": ps_22, "choice": ch_22}

    print(f"Loaded {len(seeds)} Phase-1 elites (all upgraded to full mode=2!)", flush=True)

    # Warmup GPU
    _ = gpu_euler_walksat_v3(d22["H"], d22["W"], d22["r"], d22["c"], ps_22, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    shapes = [
        (13, 9), (12, 10), (12, 9), (11, 10), (11, 9),
        (13, 9), (12, 9), (12, 10), (10, 10), (12, 8), (13, 8),
    ]

    # Store elite choices in memory (capped to top 120) for instant parent->child warm-starting!
    elite_states = {}  # (tuple(r), tuple(c)) -> {"H","W","r","c","polys","choice"}
    leaderboard = []
    stats = {
        "grids_eval": 0, "warm_grids": 0, "fresh_grids": 0,
        "new_22": 0, "new_21": 0, "total_swap_hits": 0,
        "by_shape_best_ov21": {}, "by_Lmin_best_ov21": {},
        "ov_hist_c21": {},
    }

    grid_idx = 0
    while time.time() - t_start < duration_sec:
        parent_state = None
        if grid_idx < len(seeds):
            H, W, r, c, tag = seeds[grid_idx]
            parent_state = champ_parent
            is_warm = True
        else:
            parents = select_diverse_parents(leaderboard, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.74:
                p_ent = parents[int(rng.integers(0, len(parents)))]
                r, c = mutate_grid(p_ent["r"], p_ent["c"], rng)
                H, W = len(r), len(c)
                tag = f"w3_{H}x{W}_g{grid_idx}"
                parent_state = elite_states.get((tuple(p_ent["r"]), tuple(p_ent["c"])), champ_parent)
                is_warm = True
            else:
                H, W = shapes[int(rng.integers(0, len(shapes)))]
                r = random_comp(35, H, rng, min_v=1, max_v=9)
                c = random_comp(35, W, rng, min_v=1, max_v=9)
                tag = f"f3_{H}x{W}_g{grid_idx}"
                is_warm = False
            key = (tuple(r), tuple(c))
            if key in seen_grids:
                grid_idx += 1
                continue
            seen_grids.add(key)

        grid_idx += 1

        # Unlock full mode=2 (reflex-2 T/Z/U up to 5 cells) even on 13x9 and 12x10!
        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        L_min = compute_min_L(polys)
        if L_min >= 99:
            continue
        if len(polys) > 19000:
            polys = enumerate_polys_zs(H, W, r, c, mode=0)
            L_min = compute_min_L(polys)
            if L_min >= 99:
                continue

        # Map parent tiling to child in ~2.6ms!
        warm_ch = None
        if parent_state is not None and parent_state.get("choice") is not None:
            warm_ch = map_parent_choice_to_child(
                parent_state["H"], parent_state["W"], parent_state["r"], parent_state["c"],
                parent_state["polys"], parent_state["choice"],
                H, W, r, c, polys,
            )

        # Stage 1: GPU v3 Screen (4096 x 180 sweeps with 2-area swaps & warm-start!)
        res = gpu_euler_walksat_v3(
            H, W, r, c, polys,
            target_cuts=target_cuts,
            batch_size=4096,
            n_sweeps=180,
            seed=grid_idx * 29 + 13,
            top_k=6,
            cut_weight=cut_weight,
            swap_every=4,
            beam_k=6,
            warm_choice=warm_ch,
        )
        stats["total_swap_hits"] += res["swap_hits"]

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B1_S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    stats["new_21"] += 1
                    if ver["cuts"] <= target_cuts:
                        target_cuts = ver["cuts"] - 1
                        print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                else:
                    stats["new_22"] += 1

        # Stage 2: Deep Multi-Seed Polish if best_E <= 8.5 (or Phase-1 elite!)
        if (res["best_E"] <= 8.5 or grid_idx <= len(seeds)) and time.time() - t_start < duration_sec:
            # If best_E <= 5.0 (ov <= 2 at C <= 21!), escalate to max_c2_cells = 6 + 3 seeds x 1000 sweeps!
            polys_deep = polys
            warm_deep = res["best_choice"]
            n_seeds = 2
            n_sw = 700
            if res["best_E"] <= 5.0:
                p6 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=6)
                if compute_min_L(p6) < 99 and len(p6) <= 22000:
                    warm_deep = map_parent_choice_to_child(H, W, r, c, polys, res["best_choice"], H, W, r, c, p6)
                    polys_deep = p6
                n_seeds = 3
                n_sw = 1000

            for s_i in range(n_seeds):
                if time.time() - t_start >= duration_sec:
                    break
                res2 = gpu_euler_walksat_v3(
                    H, W, r, c, polys_deep,
                    target_cuts=target_cuts,
                    batch_size=4096,
                    n_sweeps=n_sw,
                    seed=grid_idx * 67 + 3000 * (s_i + 1),
                    top_k=6,
                    cut_weight=cut_weight,
                    swap_every=3,
                    beam_k=6,
                    warm_choice=warm_deep if s_i == 0 else None,
                )
                stats["total_swap_hits"] += res2["swap_hits"]
                if res2["best_E"] < res["best_E"]:
                    res = res2
                    polys = polys_deep
                if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                    ver = save_unique_champion(H, W, r, c, polys_deep, res2["best_choice"], f"v3B1_D{s_i}_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21:
                            stats["new_21"] += 1
                            if ver["cuts"] <= target_cuts:
                                target_cuts = ver["cuts"] - 1
                                print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                            break
                        else:
                            stats["new_22"] += 1

        # Update telemetry
        stats["grids_eval"] += 1
        if is_warm: stats["warm_grids"] += 1
        else: stats["fresh_grids"] += 1
        sh_k = f"{H}x{W}"
        if res["best_cuts"] <= 21:
            ov = int(res["best_ov"])
            stats["ov_hist_c21"][str(ov)] = stats["ov_hist_c21"].get(str(ov), 0) + 1
            if sh_k not in stats["by_shape_best_ov21"] or ov < stats["by_shape_best_ov21"][sh_k]:
                stats["by_shape_best_ov21"][sh_k] = ov
            lk = str(L_min)
            if lk not in stats["by_Lmin_best_ov21"] or ov < stats["by_Lmin_best_ov21"][lk]:
                stats["by_Lmin_best_ov21"][lk] = ov

        entry = {
            "H": H, "W": W, "r": r, "c": c, "tag": tag,
            "n_p": len(polys), "L_min": L_min, "warm": is_warm,
            "best_E": round(float(res["best_E"]), 2),
            "best_ov": int(res["best_ov"]),
            "best_cuts": int(res["best_cuts"]),
        }
        leaderboard.append(entry)
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        if len(leaderboard) > 300:
            leaderboard = leaderboard[:300]

        # Cache parent state for top 120 grids so child warm-starts are always fresh!
        gkey = (tuple(r), tuple(c))
        if res["best_E"] <= 10.0 and res["best_choice"] is not None:
            elite_states[gkey] = {"H": H, "W": W, "r": r, "c": c, "polys": polys, "choice": res["best_choice"]}
            if len(elite_states) > 120:
                keep_keys = {(tuple(e["r"]), tuple(e["c"])) for e in leaderboard[:100]}
                for k_old in list(elite_states.keys()):
                    if k_old not in keep_keys:
                        del elite_states[k_old]

        if grid_idx % 25 == 0 or res["best_E"] <= 4.5:
            elapsed_m = (time.time() - t_start) / 60.0
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"], f"L{e['L_min']}") for e in leaderboard[:3]]
            print(f"[{elapsed_m:5.1f}m | g={grid_idx} | c22={stats['new_22']} c21={stats['new_21']}] last={tag} (np={len(polys)},L={L_min}) E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "v3_block1_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)
            with open(os.path.join(OUT_DIR, "v3_block1_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    with open(os.path.join(OUT_DIR, "v3_block1_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(OUT_DIR, "v3_block1_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== v3 Block 1 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)
    print("Top 10 diverse grids:", json.dumps(select_diverse_parents(leaderboard, max_parents=10, max_per_sig=1), indent=2), flush=True)


if __name__ == "__main__":
    main()
