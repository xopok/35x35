"""v3 Block 5 (5.5 hours): Multi-Family 22-Cut Champion Harvest + Instant Warm-Start C<=21 Descent!
Why this is our highest-EV move:
  - Blocks 1-3 set target_cuts=21, cut_weight=7.0, which penalized C=22 by +7.0 and prevented
    discovering new C=22 launchpads while our single C=22 champion (ca36247c73c1) proved locally
    rigid at C<=21 across 4,767 CaDiCaL LNS windows.
  - Block 5 runs GPU PAWS+PT v3 (2-area beam swaps + warm-start + full mode=2) at target_cuts=22
    across our 21 ov=2..3 C=21 elites (13x9, 13x10, 14x9, plus non-Family-F lineages!) and
    evolves genuinely distinct grids (excluding exact clones of ca36247c73c1's 12x9).
  - The INSTANT any brand-new unique-hash C=22 champion is verified:
      1. Saves it to sat_gpu/champions/
      2. Immediately launches a targeted C<=21 warm-start descent on the champion grid +
         8 of its 1-strip mutated neighbors (B=4096 x 900 sweeps, max_c2=6, target_cuts=21)!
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


def mutate_grid(r, c, rng):
    r2, c2 = list(r), list(c)
    op = rng.random()
    if op < 0.14:
        arr = r2 if (len(r2) >= 11 and (rng.random() < 0.55 or len(c2) <= 8)) else c2
        if len(arr) >= 9:
            i = int(rng.integers(0, len(arr) - 1))
            if arr[i] + arr[i + 1] <= 9:
                arr[i] += arr[i + 1]; del arr[i + 1]
                return r2, c2
    elif op < 0.24 and len(r2) + len(c2) <= 22:
        arr = r2 if rng.random() < 0.5 else c2
        cands = [i for i, x in enumerate(arr) if x >= 3]
        if cands:
            i = int(rng.choice(cands)); v = arr[i]; a = int(rng.integers(1, v))
            arr[i] = a; arr.insert(i + 1, v - a)
            return r2, c2

    for arr in (r2, c2):
        if rng.random() < 0.72:
            sub = rng.random()
            if sub < 0.55 and len(arr) >= 2:
                i, j = rng.choice(len(arr), size=2, replace=False)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1; arr[j] += 1
            elif sub < 0.85:
                i = int(rng.integers(0, len(arr) - 1))
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
            else:
                i, j = rng.choice(len(arr), size=2, replace=False)
                arr[i], arr[j] = arr[j], arr[i]
    return r2, c2


def sig_of(r, c):
    return (len(r), len(c), tuple(sorted(r)), tuple(sorted(c)))


def select_diverse_parents(leaderboard, max_parents=50, max_per_sig=3):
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


def descent_21_from_new_champ(H, W, r, c, polys, choice_22, tag, rng, seen_hashes, t_start, duration_sec, stats):
    """Immediately attack C<=21 warm-started from a brand-new verified C=22 champion + 8 mutated neighbors!"""
    print(f"  >>> Launching immediate C<=21 warm-start descent from new C=22 champion {tag} ({H}x{W})!", flush=True)
    # 1. Try the champion grid itself at C<=21 with max_c2=6!
    candidates = [(H, W, r, c, f"d21_self_{tag[:14]}")]
    for mi in range(8):
        rm, cm = mutate_grid(r, c, rng)
        candidates.append((len(rm), len(cm), rm, cm, f"d21_m{mi}_{tag[:12]}"))

    for ci, (hc, wc, rc, cc, ctag) in enumerate(candidates):
        if time.time() - t_start >= duration_sec:
            break
        ps = enumerate_polys_zs(hc, wc, rc, cc, mode=2, max_c2_cells=6)
        if compute_min_L(ps) >= 99 or len(ps) > 22000:
            ps = enumerate_polys_zs(hc, wc, rc, cc, mode=2, max_c2_cells=5)
            if compute_min_L(ps) >= 99 or len(ps) > 20000:
                continue
        wch = map_parent_choice_to_child(H, W, r, c, polys, choice_22, hc, wc, rc, cc, ps)
        res = gpu_euler_walksat_v3(
            hc, wc, rc, cc, ps, target_cuts=21, batch_size=4096,
            n_sweeps=900, seed=90000 + ci * 73 + stats["new_22"] * 1000,
            top_k=6, cut_weight=7.0, swap_every=3, beam_k=6, warm_choice=wch
        )
        stats["total_swap_hits"] += res["swap_hits"]
        print(f"      [desc21 {ci+1}/9 {ctag} ({hc}x{wc})] -> E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']})", flush=True)
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(hc, wc, rc, cc, ps, res["best_choice"], f"v3B5D21_{ctag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    stats["new_21"] += 1
                    return True
                else:
                    stats["new_22"] += 1
    return False


def load_seeds():
    seeds = []
    seen = set()
    def add(r, c, tag):
        k = (tuple(r), tuple(c))
        if k not in seen and sum(r) == 35 and sum(c) == 35:
            seen.add(k)
            seeds.append((len(r), len(c), list(r), list(c), tag))

    # Top diverse elites from Block 1 (ov=2, C=21!), Block 2 (non-Family-F!), and Block 3!
    for fn, lim in (("v3_block1_leaderboard.json", 35), ("v3_block2_leaderboard.json", 35)):
        p = os.path.join(OUT_DIR, fn)
        if os.path.exists(p):
            lb = json.load(open(p))
            for e in select_diverse_parents(lb, max_parents=lim, max_per_sig=2):
                add(e["r"], e["c"], f"s_{e['tag'][:22]}")
    # Also all 7 non-Family-F 25-cut families
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "25_cuts_families", "*.json"))):
        d = json.load(open(p))
        add(d["r"], d["c"], f"f25_{os.path.basename(p)[:20]}")
    return seeds, seen


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(int(5.5 * 3600))))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261225")))
    seen_hashes = load_seen_hashes()

    print(f"=== v3 Block 5 (5.5h): Multi-Family C<=22 Harvest + Instant Warm-Start C<=21 Descent ===", flush=True)
    print(f"Duration: {duration_sec/60:.1f}m | Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    seeds, seen_grids = load_seeds()
    print(f"Loaded {len(seeds)} diverse initial seeds (Block 1 ov=2 + Block 2 non-Family-F + 25-cut families)", flush=True)

    # Warmup GPU
    H0, W0, r0, c0, _ = seeds[0]
    p0 = enumerate_polys_zs(H0, W0, r0, c0, mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(H0, W0, r0, c0, p0, target_cuts=22, batch_size=512, n_sweeps=5, seed=0)

    shapes = [(13, 9), (12, 9), (12, 10), (13, 10), (14, 9), (11, 10), (11, 9), (11, 11)]
    elite_states = {}
    leaderboard = []
    stats = {
        "grids_eval": 0, "new_22": 0, "new_21": 0, "total_swap_hits": 0,
        "by_shape_best_ov22": {}, "ov_hist_c22": {},
    }

    target_cuts = 22
    grid_idx = 0
    while time.time() - t_start < duration_sec:
        parent_st = None
        if grid_idx < len(seeds):
            H, W, r, c, tag = seeds[grid_idx]
        else:
            parents = select_diverse_parents(leaderboard, max_parents=50, max_per_sig=2)
            if parents and rng.random() < 0.72:
                pe = parents[int(rng.integers(0, len(parents)))]
                r, c = mutate_grid(pe["r"], pe["c"], rng)
                H, W = len(r), len(c)
                tag = f"h22_{H}x{W}_g{grid_idx}"
                parent_st = elite_states.get((tuple(pe["r"]), tuple(pe["c"])))
            else:
                H, W = shapes[int(rng.integers(0, len(shapes)))]
                r = random_comp(35, H, rng, min_v=1, max_v=9)
                c = random_comp(35, W, rng, min_v=1, max_v=9)
                tag = f"r22_{H}x{W}_g{grid_idx}"
            k = (tuple(r), tuple(c))
            if k in seen_grids:
                grid_idx += 1
                continue
            seen_grids.add(k)
        grid_idx += 1

        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        L_min = compute_min_L(polys)
        if L_min >= 99 or len(polys) > 19000:
            polys = enumerate_polys_zs(H, W, r, c, mode=0)
            L_min = compute_min_L(polys)
            if L_min >= 99:
                continue

        warm_ch = None
        if parent_st is not None and parent_st.get("choice") is not None:
            warm_ch = map_parent_choice_to_child(
                parent_st["H"], parent_st["W"], parent_st["r"], parent_st["c"],
                parent_st["polys"], parent_st["choice"], H, W, r, c, polys
            )

        res = gpu_euler_walksat_v3(
            H, W, r, c, polys, target_cuts=target_cuts, batch_size=4096,
            n_sweeps=180, seed=grid_idx * 37 + 19, top_k=6, cut_weight=5.5,
            swap_every=4, beam_k=6, warm_choice=warm_ch
        )
        stats["total_swap_hits"] += res["swap_hits"]

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B5S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    stats["new_21"] += 1
                    target_cuts = min(target_cuts, ver["cuts"] - 1)
                else:
                    stats["new_22"] += 1
                    if descent_21_from_new_champ(H, W, r, c, polys, res["best_choice"], tag, rng, seen_hashes, t_start, duration_sec, stats):
                        target_cuts = 20

        # Deep polish whenever best_E <= 8.5 (ov <= 4 at C <= 22!)
        if res["best_E"] <= 8.5 and res["best_ov"] > 0 and time.time() - t_start < duration_sec:
            n_sw = 750 if res["best_E"] <= 4.5 else 550
            res2 = gpu_euler_walksat_v3(
                H, W, r, c, polys, target_cuts=target_cuts, batch_size=4096,
                n_sweeps=n_sw, seed=grid_idx * 83 + 5003, top_k=6, cut_weight=5.5,
                swap_every=3, beam_k=6, warm_choice=res["best_choice"]
            )
            stats["total_swap_hits"] += res2["swap_hits"]
            if res2["best_E"] < res["best_E"]:
                res = res2
            if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                ver = save_unique_champion(H, W, r, c, polys, res2["best_choice"], f"v3B5D_{tag}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21:
                        stats["new_21"] += 1
                        target_cuts = min(target_cuts, ver["cuts"] - 1)
                    else:
                        stats["new_22"] += 1
                        if descent_21_from_new_champ(H, W, r, c, polys, res2["best_choice"], tag, rng, seen_hashes, t_start, duration_sec, stats):
                            target_cuts = 20

        stats["grids_eval"] += 1
        sh = f"{H}x{W}"
        if res["best_cuts"] <= 22:
            ov = int(res["best_ov"])
            stats["ov_hist_c22"][str(ov)] = stats["ov_hist_c22"].get(str(ov), 0) + 1
            if sh not in stats["by_shape_best_ov22"] or ov < stats["by_shape_best_ov22"][sh]:
                stats["by_shape_best_ov22"][sh] = ov

        entry = {
            "H": H, "W": W, "r": r, "c": c, "tag": tag, "n_p": len(polys), "L_min": L_min,
            "best_E": round(float(res["best_E"]), 2), "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
        }
        leaderboard.append(entry)
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        leaderboard = leaderboard[:300]

        if res["best_E"] <= 10.0 and res["best_choice"] is not None:
            elite_states[(tuple(r), tuple(c))] = {"H": H, "W": W, "r": r, "c": c, "polys": polys, "choice": res["best_choice"]}
            if len(elite_states) > 120:
                keep = {(tuple(e["r"]), tuple(e["c"])) for e in leaderboard[:100]}
                for ko in list(elite_states.keys()):
                    if ko not in keep: del elite_states[ko]

        if grid_idx % 25 == 0 or res["best_ov"] == 0:
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"]) for e in leaderboard[:3]]
            print(f"[{(time.time()-t_start)/60:5.1f}m | g={grid_idx} | uniq22={stats['new_22']} uniq21={stats['new_21']}] last={tag} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "v3_block5_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)
            with open(os.path.join(OUT_DIR, "v3_block5_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    with open(os.path.join(OUT_DIR, "v3_block5_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(OUT_DIR, "v3_block5_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== v3 Block 5 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
