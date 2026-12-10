"""v3 Block 2 (4 hours): Dedicated Non-Family-F Low-L (L_min <= 6, targeting L_min = 4..5) Prime-Harvester GPU v3 Evolution!
Block 1 proved that L_min = 4 is the key to hitting ov = 2 at C = 21, but Block 1 was seeded
from Family F's column profile c = [2,3,7,1,6,5,4,5,2].
Block 2 explicitly excludes Family F's column multiset (1,2,2,3,4,5,5,6,7) and evolves
completely independent L_min = 4..6 prime-harvester lineages seeded from:
  1. All 7 non-Family-F 25-cut families (A, B, C, D, E, G, H — esp. Family H 13x9 L=7!)
  2. 150 freshly synthesized L_min = 4..5 prime-harvester grids across 12x9, 13x9, 12x10,
     13x10, 11x10, 11x11, 14x9!
Uses full GPU PAWS+PT v3 (mode=2, 2-area beam swaps, parent warm-start, max_c2=6 escalation).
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

FAM_F_C_SORTED = (1, 2, 2, 3, 4, 5, 5, 6, 7)


def is_fam_f(r, c):
    return tuple(sorted(c)) == FAM_F_C_SORTED or tuple(sorted(r)) == FAM_F_C_SORTED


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


def contiguous_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        acc = 0
        for j in range(i, n):
            acc += arr[j]
            s.add(acc)
    return s


def fast_rect_L_floor(r, c):
    """Ultra-fast exact lower bound on L using pure-rectangle areas formed by contiguous sums of r and c."""
    sr = contiguous_sums(r)
    sc = contiguous_sums(c)
    rects = set()
    for a in sr:
        for b in sc:
            p = a * b
            if p <= 49:
                rects.add(p)
    return 49 - len(rects)


def synthesize_lowL_grid(H, W, rng, max_L_floor=5):
    """Fast synthesizer for genuinely non-Family-F grids with L_floor <= max_L_floor (rich 1-strips & 2-strips!)."""
    for _ in range(400):
        # Guarantee at least two 1-strips and one 2-strip so {17,23,29,31,46} can be pure rectangles!
        r = [1, 1, 2]
        rem_r = 35 - sum(r)
        k_r = H - len(r)
        if k_r <= 0: continue
        w = rng.exponential(1.0, size=k_r)
        raw = np.maximum(1, np.round(w / w.sum() * rem_r).astype(int))
        diff = rem_r - int(raw.sum())
        while diff != 0:
            idx = int(rng.integers(0, k_r))
            if diff > 0 and raw[idx] < 9: raw[idx] += 1; diff -= 1
            elif diff < 0 and raw[idx] > 1: raw[idx] -= 1; diff += 1
        r = r + raw.tolist()
        rng.shuffle(r)

        c = [1, 2, 2] if rng.random() < 0.7 else [1, 2]
        rem_c = 35 - sum(c)
        k_c = W - len(c)
        if k_c <= 0: continue
        wc = rng.exponential(1.0, size=k_c)
        rawc = np.maximum(1, np.round(wc / wc.sum() * rem_c).astype(int))
        diff = rem_c - int(rawc.sum())
        while diff != 0:
            idx = int(rng.integers(0, k_c))
            if diff > 0 and rawc[idx] < 9: rawc[idx] += 1; diff -= 1
            elif diff < 0 and rawc[idx] > 1: rawc[idx] -= 1; diff += 1
        c = c + rawc.tolist()
        rng.shuffle(c)

        if is_fam_f(r, c):
            continue
        if fast_rect_L_floor(r, c) <= max_L_floor:
            return r, c
    return None, None


def mutate_grid_lowL(r, c, rng):
    """Mutate (r, c) while preserving non-Family-F and L_floor <= 6."""
    for _ in range(40):
        r2, c2 = list(r), list(c)
        op = rng.random()
        if op < 0.12:
            arr = r2 if (len(r2) >= 11 and (rng.random() < 0.55 or len(c2) <= 8)) else c2
            if len(arr) >= 9:
                i = int(rng.integers(0, len(arr) - 1))
                if arr[i] + arr[i + 1] <= 9:
                    arr[i] += arr[i + 1]; del arr[i + 1]
        elif op < 0.22 and len(r2) + len(c2) <= 22:
            arr = r2 if rng.random() < 0.5 else c2
            cands = [i for i, x in enumerate(arr) if x >= 3]
            if cands:
                i = int(rng.choice(cands)); v = arr[i]; a = int(rng.integers(1, v))
                arr[i] = a; arr.insert(i + 1, v - a)
        else:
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
        if not is_fam_f(r2, c2) and fast_rect_L_floor(r2, c2) <= 6:
            return r2, c2
    return r, c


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


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    cut_weight = float(os.environ.get("CUT_WEIGHT", "7.0"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261222")))
    seen_hashes = load_seen_hashes()

    print(f"=== v3 Block 2 (4h): Dedicated Non-Family-F Low-L (L_min<=6) GPU v3 Evolution (C <= {target_cuts}) ===", flush=True)
    print(f"Duration: {duration_sec/60:.1f}m | Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    seeds = []
    seen_grids = set()
    # 1. Load all non-Family-F 25-cut families (A, B, C, D, E, G, H)
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "25_cuts_families", "*.json"))):
        d = json.load(open(p))
        r, c = d["r"], d["c"]
        if is_fam_f(r, c):
            continue
        key = (tuple(r), tuple(c))
        if key not in seen_grids:
            seen_grids.add(key)
            seeds.append((len(r), len(c), list(r), list(c), f"nf_{os.path.basename(p)[:22]}"))

    # 2. Synthesize 120 fresh non-Family-F L_floor <= 5 prime-harvester grids!
    synth_shapes = [(13, 9), (12, 9), (12, 10), (13, 10), (11, 10), (11, 9), (11, 11), (14, 9)]
    for i in range(120):
        H, W = synth_shapes[i % len(synth_shapes)]
        r, c = synthesize_lowL_grid(H, W, rng, max_L_floor=5)
        if r is not None:
            key = (tuple(r), tuple(c))
            if key not in seen_grids:
                seen_grids.add(key)
                seeds.append((H, W, r, c, f"synL_{H}x{W}_{i}"))

    print(f"Prepared {len(seeds)} non-Family-F Low-L seeds!", flush=True)

    # Warmup GPU
    H0, W0, r0, c0, _ = seeds[0]
    p0 = enumerate_polys_zs(H0, W0, r0, c0, mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(H0, W0, r0, c0, p0, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    elite_states = {}
    leaderboard = []
    stats = {
        "grids_eval": 0, "new_22": 0, "new_21": 0, "total_swap_hits": 0,
        "by_shape_best_ov21": {}, "by_Lmin_best_ov21": {}, "ov_hist_c21": {},
    }

    grid_idx = 0
    while time.time() - t_start < duration_sec:
        parent_state = None
        if grid_idx < len(seeds):
            H, W, r, c, tag = seeds[grid_idx]
        else:
            parents = select_diverse_parents(leaderboard, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.72:
                p_ent = parents[int(rng.integers(0, len(parents)))]
                r, c = mutate_grid_lowL(p_ent["r"], p_ent["c"], rng)
                H, W = len(r), len(c)
                tag = f"evoL_{H}x{W}_g{grid_idx}"
                parent_state = elite_states.get((tuple(p_ent["r"]), tuple(p_ent["c"])))
            else:
                H, W = synth_shapes[int(rng.integers(0, len(synth_shapes)))]
                r, c = synthesize_lowL_grid(H, W, rng, max_L_floor=5)
                if r is None:
                    grid_idx += 1
                    continue
                tag = f"synL_{H}x{W}_g{grid_idx}"
            key = (tuple(r), tuple(c))
            if key in seen_grids:
                grid_idx += 1
                continue
            seen_grids.add(key)

        grid_idx += 1
        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        L_min = compute_min_L(polys)
        if L_min >= 99 or L_min > 7:
            continue
        if len(polys) > 19000:
            polys = enumerate_polys_zs(H, W, r, c, mode=0)
            L_min = compute_min_L(polys)
            if L_min >= 99 or L_min > 7:
                continue

        warm_ch = None
        if parent_state is not None and parent_state.get("choice") is not None:
            warm_ch = map_parent_choice_to_child(
                parent_state["H"], parent_state["W"], parent_state["r"], parent_state["c"],
                parent_state["polys"], parent_state["choice"],
                H, W, r, c, polys,
            )

        res = gpu_euler_walksat_v3(
            H, W, r, c, polys,
            target_cuts=target_cuts,
            batch_size=4096,
            n_sweeps=180,
            seed=grid_idx * 31 + 17,
            top_k=6,
            cut_weight=cut_weight,
            swap_every=4,
            beam_k=6,
            warm_choice=warm_ch,
        )
        stats["total_swap_hits"] += res["swap_hits"]

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B2_S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    stats["new_21"] += 1
                    if ver["cuts"] <= target_cuts:
                        target_cuts = ver["cuts"] - 1
                        print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                else:
                    stats["new_22"] += 1

        if res["best_E"] <= 10.0 and time.time() - t_start < duration_sec:
            polys_deep = polys
            warm_deep = res["best_choice"]
            n_seeds = 3 if res["best_E"] <= 5.0 else 2
            n_sw = 1000 if res["best_E"] <= 5.0 else 700
            if res["best_E"] <= 5.0:
                p6 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=6)
                if compute_min_L(p6) < 99 and len(p6) <= 22000:
                    warm_deep = map_parent_choice_to_child(H, W, r, c, polys, res["best_choice"], H, W, r, c, p6)
                    polys_deep = p6
            for s_i in range(n_seeds):
                if time.time() - t_start >= duration_sec:
                    break
                res2 = gpu_euler_walksat_v3(
                    H, W, r, c, polys_deep,
                    target_cuts=target_cuts,
                    batch_size=4096,
                    n_sweeps=n_sw,
                    seed=grid_idx * 71 + 4000 * (s_i + 1),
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
                    ver = save_unique_champion(H, W, r, c, polys_deep, res2["best_choice"], f"v3B2_D{s_i}_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21:
                            stats["new_21"] += 1
                            if ver["cuts"] <= target_cuts:
                                target_cuts = ver["cuts"] - 1
                                print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                            break
                        else:
                            stats["new_22"] += 1

        stats["grids_eval"] += 1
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
            "n_p": len(polys), "L_min": L_min,
            "best_E": round(float(res["best_E"]), 2),
            "best_ov": int(res["best_ov"]),
            "best_cuts": int(res["best_cuts"]),
        }
        leaderboard.append(entry)
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        if len(leaderboard) > 300:
            leaderboard = leaderboard[:300]

        gkey = (tuple(r), tuple(c))
        if res["best_E"] <= 14.0 and res["best_choice"] is not None:
            elite_states[gkey] = {"H": H, "W": W, "r": r, "c": c, "polys": polys, "choice": res["best_choice"]}
            if len(elite_states) > 120:
                keep_keys = {(tuple(e["r"]), tuple(e["c"])) for e in leaderboard[:100]}
                for k_old in list(elite_states.keys()):
                    if k_old not in keep_keys:
                        del elite_states[k_old]

        if grid_idx % 25 == 0 or res["best_E"] <= 6.5:
            elapsed_m = (time.time() - t_start) / 60.0
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"], f"L{e['L_min']}") for e in leaderboard[:3]]
            print(f"[{elapsed_m:5.1f}m | g={grid_idx} | c22={stats['new_22']} c21={stats['new_21']}] last={tag} (np={len(polys)},L={L_min}) E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "v3_block2_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)
            with open(os.path.join(OUT_DIR, "v3_block2_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    with open(os.path.join(OUT_DIR, "v3_block2_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(OUT_DIR, "v3_block2_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== v3 Block 2 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)
    print("Top 10 diverse non-Family-F grids:", json.dumps(select_diverse_parents(leaderboard, max_parents=10, max_per_sig=1), indent=2), flush=True)


if __name__ == "__main__":
    main()
