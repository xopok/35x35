"""2C Block 2 (4 hours): Broad Unbiased Non-Cartesian 2-Chamber V/H Seam GPU v3 Evolution (S in 10..25)!
Expands beyond Block 1's V24/H26 seeds into completely fresh non-Cartesian 2-chamber topologies:
  1. Synthesizes diverse fresh non-Cartesian (rA != rB) grids with S in {10..25}, 6..10 shared
     seam lines, and L_min <= 5 (placing 1-strips & 2-strips across chambers!).
  2. Seeds from ALL 7 non-Family-F 25-cut families (A..E, G, H) split at V/H seams + top
     H26/V24 non-Cartesian ov=2 elites from Block 1.
  3. Evolves with GPU v3 (2-area beam swaps + parent warm-start + max_c2=6 escalation on ov<=2).
"""
import glob
import json
import os
import sys
import time
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
OUT_DIR = os.path.join(SAT_DIR, "results_2c")
CHAMP_DIR = os.path.join(SAT_DIR, "champions_2c")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from two_chamber_engine import (
    TwoChamberGrid, enumerate_2c, tc_to_grid35,
    grid35_to_area_masks, map_masks_to_2c_choice, map_2c_parent_to_child,
    gpu_2c_walksat_v3,
)
from tc_block1_stagger_from_champs import (
    load_seen_hashes, save_unique_2c_champion, mutate_2c, mutate_arr, sig_2c, select_diverse_parents,
)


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


def synthesize_fresh_2c(rng):
    """Synthesize a fresh non-Cartesian 2-chamber grid with S in 10..25 and 6..10 shared seam y-lines."""
    transpose = bool(rng.random() < 0.5)
    S = int(rng.integers(10, 26))
    # Pick WA, WB proportional to S and 35-S so WA + WB in {9, 10, 11}
    total_W = int(rng.choice([9, 10, 10, 11]))
    WA = max(2, min(total_W - 2, int(round(total_W * S / 35.0))))
    WB = total_W - WA
    cA = random_comp(S, WA, rng, min_v=1, max_v=8)
    cB = random_comp(35 - S, WB, rng, min_v=1, max_v=8)
    # Build base rA (length 11..13) with at least two 1s and one 2 for low L_min!
    HA = int(rng.choice([11, 12, 12, 13]))
    r_base = [1, 1, 2] + random_comp(31, HA - 3, rng, min_v=1, max_v=8)
    rng.shuffle(r_base)
    # Stagger 1-3 local strips to create rB (non-Cartesian, keeping 7..10 shared seam y-lines!)
    rB = list(r_base)
    n_stag = int(rng.choice([1, 1, 2, 2, 3]))
    for _ in range(n_stag):
        rB = mutate_arr(rB, rng, min_len=9, max_len=14, allow_ms=True)
    if rB == r_base:
        rB = mutate_arr(rB, rng, min_len=9, max_len=14, allow_ms=False)
    return TwoChamberGrid(r_base, cA, rB, cB, transpose=transpose)


def build_block2_seeds(rng):
    seeds = []  # (tc, warm_masks_or_None, tag)
    seen = set()

    def add(tc, masks, tag):
        k = tc.key()
        if k not in seen:
            seen.add(k)
            seeds.append((tc, masks, tag))

    # 1. Top 20 diverse non-Cartesian ov=2 elites from Block 1 (especially H26 and V24!)
    p1 = os.path.join(OUT_DIR, "tc_block1_leaderboard.json")
    if os.path.exists(p1):
        lb1 = json.load(open(p1))
        for e in select_diverse_parents(lb1, max_parents=20, max_per_sig=2):
            tc = TwoChamberGrid(e["rA"], e["cA"], e["rB"], e["cB"], transpose=e["transpose"])
            add(tc, None, f"b1_{e['tag'][:18]}")

    # 2. All 7 non-Family-F 25-cut families split along interior V and H seams + staggered!
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "25_cuts_families", "*.json"))):
        if "famF" in os.path.basename(p):
            continue
        d = json.load(open(p))
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        g35 = polys_to_grid35(H, W, r, c, d["polys"])
        base = os.path.basename(p)[:16]
        cx = [0]
        for v in c: cx.append(cx[-1] + v)
        for j in range(2, W - 1):
            S = cx[j]
            if 10 <= S <= 25:
                tc = TwoChamberGrid(r, c[:j], r, c[j:], transpose=False)
                tc_s = mutate_2c(tc, rng, force_non_cart=True)
                add(tc_s, grid35_to_area_masks(g35, transpose=False), f"nfV{S}_{base}")
                break
        ry = [0]
        for v in r: ry.append(ry[-1] + v)
        for i in range(2, H - 1):
            S = ry[i]
            if 10 <= S <= 25:
                tc = TwoChamberGrid(c, r[:i], c, r[i:], transpose=True)
                tc_s = mutate_2c(tc, rng, force_non_cart=True)
                add(tc_s, grid35_to_area_masks(g35, transpose=True), f"nfH{S}_{base}")
                break

    # 3. 100 freshly synthesized non-Cartesian 2-chamber grids across S in 10..25!
    for i in range(100):
        tc = synthesize_fresh_2c(rng)
        add(tc, None, f"syn_{tc.shape_str()}_{i}")

    return seeds, seen


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    cut_weight = float(os.environ.get("CUT_WEIGHT", "7.0"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261232")))
    seen_hashes = load_seen_hashes()

    print(f"=== 2C Block 2 (4h): Broad Unbiased Non-Cartesian V/H Seam GPU v3 Evolution (C <= {target_cuts}) ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    seeds, seen_keys = build_block2_seeds(rng)
    print(f"Built {len(seeds)} broad 2-chamber seeds (Block 1 elites + non-FamF families + 100 fresh S=10..25)!", flush=True)

    # Warmup GPU
    tc0, _, _ = seeds[0]
    inst0 = enumerate_2c(tc0, mode=2, max_c2_cells=5)
    _ = gpu_2c_walksat_v3(inst0, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    elite_states = {}
    leaderboard = []
    stats = {
        "grids_eval": 0, "fresh_eval": 0, "ov2_hits": 0,
        "new_22": 0, "new_21": 0, "total_swap_hits": 0,
        "by_S_best_ov21": {}, "ov_hist_c21": {},
    }

    gi = 0
    while time.time() - t_start < duration_sec:
        warm_masks = None
        parent_state = None
        if gi < len(seeds):
            tc, warm_masks, tag = seeds[gi]
            is_fresh = tag.startswith("syn_")
        else:
            parents = select_diverse_parents(leaderboard, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.72:
                pe = parents[int(rng.integers(0, len(parents)))]
                tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
                tc = mutate_2c(tc_p, rng, force_non_cart=True)
                tag = f"b2_{tc.shape_str()}_g{gi}"
                parent_state = elite_states.get(tc_p.key())
                is_fresh = False
            else:
                tc = synthesize_fresh_2c(rng)
                tag = f"f2_{tc.shape_str()}_g{gi}"
                is_fresh = True
            k = tc.key()
            if k in seen_keys:
                gi += 1
                continue
            seen_keys.add(k)
        gi += 1

        inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
        if inst.L_min >= 99 or len(inst.polys) > 20000:
            continue

        warm_ch = None
        if warm_masks is not None:
            warm_ch = map_masks_to_2c_choice(warm_masks, inst)
        elif parent_state is not None:
            warm_ch = map_2c_parent_to_child(parent_state[0], parent_state[1], inst)

        res = gpu_2c_walksat_v3(
            inst, target_cuts=target_cuts, batch_size=4096,
            n_sweeps=200, seed=gi * 31 + 19, top_k=6, cut_weight=cut_weight,
            swap_every=4, beam_k=6, warm_choice=warm_ch,
        )
        stats["total_swap_hits"] += res["swap_hits"]

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB2S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else: stats["new_22"] += 1

        if res["best_E"] <= 8.5 and time.time() - t_start < duration_sec:
            inst_d = inst
            warm_d = res["best_choice"]
            n_seeds = 3 if res["best_E"] <= 4.5 else 2
            n_sw = 1000 if res["best_E"] <= 4.5 else 700
            if res["best_E"] <= 4.5:
                i6 = enumerate_2c(tc, mode=2, max_c2_cells=6)
                if i6.L_min < 99 and len(i6.polys) <= 22000:
                    warm_d = map_2c_parent_to_child(inst, res["best_choice"], i6)
                    inst_d = i6
            for s_i in range(n_seeds):
                if time.time() - t_start >= duration_sec:
                    break
                res2 = gpu_2c_walksat_v3(
                    inst_d, target_cuts=target_cuts, batch_size=4096,
                    n_sweeps=n_sw, seed=gi * 73 + 4000 * (s_i + 1), top_k=6,
                    cut_weight=cut_weight, swap_every=3, beam_k=6,
                    warm_choice=warm_d if s_i == 0 else None,
                )
                stats["total_swap_hits"] += res2["swap_hits"]
                if res2["best_E"] < res["best_E"]:
                    res = res2; inst = inst_d
                if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                    ver = save_unique_2c_champion(tc, inst_d.polys, res2["best_choice"], f"2CB2D{s_i}_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1); break
                        else: stats["new_22"] += 1

        stats["grids_eval"] += 1
        if is_fresh: stats["fresh_eval"] += 1
        if res["best_cuts"] <= 21:
            ov = int(res["best_ov"])
            stats["ov_hist_c21"][str(ov)] = stats["ov_hist_c21"].get(str(ov), 0) + 1
            if ov <= 2: stats["ov2_hits"] += 1
            sk = ("H" if tc.transpose else "V") + str(tc.S)
            if sk not in stats["by_S_best_ov21"] or ov < stats["by_S_best_ov21"][sk]:
                stats["by_S_best_ov21"][sk] = ov

        entry = {
            "transpose": tc.transpose, "S": tc.S,
            "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
            "tag": tag, "shape": tc.shape_str(),
            "non_cart": tc.is_non_cartesian(), "shared_y": tc.n_shared_seam_y(),
            "n_p": len(inst.polys), "L_min": inst.L_min,
            "best_E": round(float(res["best_E"]), 2),
            "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
            "sig": str(sig_2c(tc)),
        }
        leaderboard.append(entry)
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        leaderboard = leaderboard[:300]

        if res["best_E"] <= 12.0 and res["best_choice"] is not None:
            elite_states[tc.key()] = (inst, res["best_choice"])
            if len(elite_states) > 120:
                keep = {(e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"])) for e in leaderboard[:100]}
                for ko in list(elite_states.keys()):
                    if ko not in keep: del elite_states[ko]

        if gi % 25 == 0 or res["best_E"] <= 4.5:
            top3 = [(e["tag"][:20], e["best_E"], e["best_ov"], e["best_cuts"]) for e in leaderboard[:3]]
            print(f"[{(time.time()-t_start)/60:5.1f}m | g={gi} | ov2={stats['ov2_hits']} c22={stats['new_22']} c21={stats['new_21']}] last={tag[:24]} (shY={tc.n_shared_seam_y()},L={inst.L_min}) E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "tc_block2_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)
            with open(os.path.join(OUT_DIR, "tc_block2_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    with open(os.path.join(OUT_DIR, "tc_block2_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(OUT_DIR, "tc_block2_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== 2C Block 2 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
