"""2C Block 5 (5 hours): Dedicated L<=8 (sol22_2 & FamH L=7) + H26 Non-Cartesian 2-Chamber Search!
Explicitly excludes the V24 sol22_3/4 basin (which already produced 4 V24 champions) so 100%
of GPU compute explores two wide-open non-Cartesian frontiers:
  1. sol22_2 (13x9, L=8, 41 rectangles!) & Family H (13x9, L=7!) split along V & H seams
     and staggered independently -> targeting L <= 8 non-Cartesian 22-cut & 21-cut solutions!
  2. H26 (y=26 horizontal guillotine seam, shY=5..6) non-Cartesian lineage that hit ov=2, C=21
     over 50 times in Blocks 1-3 but never got its own C<=22 harvest!
Pipeline:
  - Part 1 (2.5h): C<=22 Multi-Family Harvest + Instant 9-Grid Warm-Start C<=21 Descent
  - Part 2 (2.5h): Pure C<=21 (cut_weight=7.0, mode=2 max_c2=5..6) Diverse GPU v3 Evolution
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

from verify_grid import polys_to_grid35
from two_chamber_engine import (
    TwoChamberGrid, enumerate_2c,
    grid35_to_area_masks, map_masks_to_2c_choice, map_2c_parent_to_child,
    gpu_2c_walksat_v3,
)
from tc_block1_stagger_from_champs import (
    load_seen_hashes, save_unique_2c_champion, mutate_2c, sig_2c, select_diverse_parents,
)
from tc_block3_asym_third_seams_and_harvest import synthesize_asym_2c, descent_21_from_2c_champ

SOL22_34_CB = (2, 2, 3, 4)
SOL22_34_CA = (1, 2, 3, 5, 6, 7)


def is_v24_34_basin(tc):
    return (not tc.transpose) and tc.S == 24 and tuple(sorted(tc.cA)) == SOL22_34_CA and tuple(sorted(tc.cB)) == SOL22_34_CB


def build_block5_seeds(rng):
    seeds = []  # (tc, warm_masks_or_None, tag)
    seen = set()

    def add(tc, masks, tag):
        if is_v24_34_basin(tc):
            return
        k = tc.key()
        if k not in seen:
            seen.add(k)
            seeds.append((tc, masks, tag))

    # 1. sol22_2 (13x9, L=8!), sol22_1 (12x9), and Family H (13x9, L=7!) across ALL V & H seams!
    key_files = [
        os.path.join(REPO, "solutions", "22_cuts", "sol22_2_13x9_0H2V_L8_c41aa60d5966.json"),
        os.path.join(REPO, "solutions", "22_cuts", "sol22_1_12x9_1H2V_ca36247c73c1.json"),
        os.path.join(REPO, "solutions", "25_cuts_families", "famH_25_13x9_H12_V13_L7.json"),
        os.path.join(REPO, "solutions", "25_cuts_families", "famG_25_11x11_H13_V12.json"),
    ]
    for p in key_files:
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        g35 = polys_to_grid35(H, W, r, c, d["polys"])
        base = os.path.basename(p)[:14]
        cx = [0]
        for v in c: cx.append(cx[-1] + v)
        for j in range(2, W - 1):
            S = cx[j]
            if 8 <= S <= 27:
                tc = TwoChamberGrid(r, c[:j], r, c[j:], transpose=False)
                add(tc, grid35_to_area_masks(g35, False), f"L8V{S}_{base}")
                for si in range(2):
                    add(mutate_2c(tc, rng, force_non_cart=True), grid35_to_area_masks(g35, False), f"L8V{S}s{si}_{base}")
        ry = [0]
        for v in r: ry.append(ry[-1] + v)
        for i in range(2, H - 1):
            S = ry[i]
            if 8 <= S <= 27:
                tc = TwoChamberGrid(c, r[:i], c, r[i:], transpose=True)
                add(tc, grid35_to_area_masks(g35, True), f"L8H{S}_{base}")
                for si in range(2):
                    add(mutate_2c(tc, rng, force_non_cart=True), grid35_to_area_masks(g35, True), f"L8H{S}s{si}_{base}")

    # 2. All top H-seam (H26!) ov=2 non-Cartesian elites from Blocks 1 & 2!
    for fn in ("tc_block2_leaderboard.json", "tc_block1_leaderboard.json"):
        lp = os.path.join(OUT_DIR, fn)
        if os.path.exists(lp):
            for e in json.load(open(lp)):
                if e.get("transpose") and e.get("best_ov", 99) <= 2:
                    tc = TwoChamberGrid(e["rA"], e["cA"], e["rB"], e["cB"], transpose=True)
                    add(tc, None, f"H26_{tc.shape_str()}")
                    if len(seeds) >= 180:
                        break
    return seeds, seen


def main():
    t_start = time.time()
    part1_sec = int(os.environ.get("PART1_SECONDS", str(150 * 60)))
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(5 * 3600)))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261235")))
    seen_hashes = load_seen_hashes()

    print(f"=== 2C Block 5 (5h): Dedicated L<=8 (sol22_2 & FamH L=7) + H26 Non-Cartesian Search ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    seeds, seen_keys = build_block5_seeds(rng)
    print(f"Built {len(seeds)} dedicated L<=8 / H26 / FamH non-Cartesian seeds (V24 sol22_3/4 excluded)!", flush=True)

    # Warmup GPU
    tc0, _, _ = seeds[0]
    inst0 = enumerate_2c(tc0, mode=2, max_c2_cells=5)
    _ = gpu_2c_walksat_v3(inst0, target_cuts=22, batch_size=512, n_sweeps=5, seed=0)

    # ================= PART 1 (2.5h): C<=22 Harvest + Instant Warm-Start C<=21 Descent =================
    print("\n--- Part 1 (2.5h): L<=8 & H26 Non-Cartesian C<=22 Harvest + Instant C<=21 Descent ---", flush=True)
    p1_stats = {"grids_eval": 0, "ov0_22_hits": 0, "new_22": 0, "new_21": 0}
    p1_lb = []
    p1_states = {}
    target_cuts = 22
    gi = 0
    while time.time() - t_start < part1_sec:
        warm_masks = None
        parent_st = None
        if gi < len(seeds):
            tc, warm_masks, tag = seeds[gi]
        else:
            parents = select_diverse_parents(p1_lb, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.76:
                pe = parents[int(rng.integers(0, len(parents)))]
                tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
                tc = mutate_2c(tc_p, rng, force_non_cart=True)
                tag = f"b5h_{tc.shape_str()}_g{gi}"
                parent_st = p1_states.get(tc_p.key())
            else:
                tc = synthesize_asym_2c(rng)
                tag = f"b5s_{tc.shape_str()}_g{gi}"
            if is_v24_34_basin(tc) or tc.key() in seen_keys:
                gi += 1
                continue
            seen_keys.add(tc.key())
        gi += 1

        inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
        if inst.L_min >= 99 or len(inst.polys) > 20000:
            continue

        wch = map_masks_to_2c_choice(warm_masks, inst) if warm_masks is not None else (
            map_2c_parent_to_child(parent_st[0], parent_st[1], inst) if parent_st is not None else None
        )
        res = gpu_2c_walksat_v3(
            inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=200,
            seed=gi * 41 + 7, top_k=6, cut_weight=5.5, swap_every=4, beam_k=6, warm_choice=wch,
        )
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            p1_stats["ov0_22_hits"] += 1
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB5S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: p1_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else:
                    p1_stats["new_22"] += 1
                    if descent_21_from_2c_champ(tc, inst, res["best_choice"], tag, rng, seen_hashes, t_start, part1_sec, p1_stats):
                        target_cuts = 20

        if res["best_E"] <= 8.5 and res["best_ov"] > 0 and time.time() - t_start < part1_sec:
            res2 = gpu_2c_walksat_v3(
                inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=650,
                seed=gi * 89 + 5007, top_k=6, cut_weight=5.5, swap_every=3, beam_k=6,
                warm_choice=res["best_choice"],
            )
            if res2["best_E"] < res["best_E"]:
                res = res2
            if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                p1_stats["ov0_22_hits"] += 1
                ver = save_unique_2c_champion(tc, inst.polys, res2["best_choice"], f"2CB5D_{tag}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21: p1_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                    else:
                        p1_stats["new_22"] += 1
                        if descent_21_from_2c_champ(tc, inst, res2["best_choice"], tag, rng, seen_hashes, t_start, part1_sec, p1_stats):
                            target_cuts = 20

        p1_stats["grids_eval"] += 1
        p1_lb.append({
            "transpose": tc.transpose, "S": tc.S, "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
            "tag": tag, "non_cart": tc.is_non_cartesian(), "shared_y": tc.n_shared_seam_y(),
            "n_p": len(inst.polys), "L_min": inst.L_min,
            "best_E": round(float(res["best_E"]), 2), "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
            "sig": str(sig_2c(tc)),
        })
        p1_lb.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        p1_lb = p1_lb[:250]
        if res["best_E"] <= 10.0 and res["best_choice"] is not None:
            p1_states[tc.key()] = (inst, res["best_choice"])
            if len(p1_states) > 100:
                keep = {(e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"])) for e in p1_lb[:80]}
                for ko in list(p1_states.keys()):
                    if ko not in keep: del p1_states[ko]

        if gi % 25 == 0 or res["best_ov"] == 0:
            top3 = [(e["tag"][:18], e["best_E"], e["best_ov"], e["best_cuts"]) for e in p1_lb[:3]]
            print(f"[P1 {(time.time()-t_start)/60:5.1f}m | g={gi} | ov0_22={p1_stats['ov0_22_hits']} uniq22={p1_stats['new_22']} uniq21={p1_stats['new_21']}] last={tag[:22]} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)

    print(f"=== Part 1 Complete: {json.dumps(p1_stats)} ===", flush=True)

    # ================= PART 2 (2.5h): Pure C<=21 Diverse GPU v3 Evolution on L<=8 & H26 =================
    print("\n--- Part 2 (2.5h): Pure C<=21 (cut_weight=7.0) GPU v3 Evolution on L<=8 & H26 Elites ---", flush=True)
    p2_stats = {"grids_eval": 0, "ov2_hits": 0, "new_22": 0, "new_21": 0}
    p2_lb = []
    p2_states = dict(p1_states)
    p2_init = select_diverse_parents(p1_lb, max_parents=50, max_per_sig=3)
    seen_p2 = set()
    target_21 = 21 if p1_stats["new_21"] == 0 else 20
    gi2 = 0
    while time.time() - t_start < total_sec:
        parent_st = None
        if gi2 < len(p2_init):
            pe = p2_init[gi2]
            tc = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
            tag = f"p2i_{tc.shape_str()}_{gi2}"
            parent_st = p2_states.get(tc.key())
            seen_p2.add(tc.key())
        else:
            parents = select_diverse_parents(p2_lb, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.80:
                pe = parents[int(rng.integers(0, len(parents)))]
                tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
                tc = mutate_2c(tc_p, rng, force_non_cart=True)
                tag = f"p2e_{tc.shape_str()}_g{gi2}"
                parent_st = p2_states.get(tc_p.key())
            else:
                tc = synthesize_asym_2c(rng)
                tag = f"p2s_{tc.shape_str()}_g{gi2}"
            if is_v24_34_basin(tc) or tc.key() in seen_p2:
                gi2 += 1
                continue
            seen_p2.add(tc.key())
        gi2 += 1

        inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
        if inst.L_min >= 99 or len(inst.polys) > 20000:
            continue
        wch = map_2c_parent_to_child(parent_st[0], parent_st[1], inst) if parent_st is not None else None
        res = gpu_2c_walksat_v3(
            inst, target_cuts=target_21, batch_size=4096, n_sweeps=220,
            seed=gi2 * 53 + 21, top_k=6, cut_weight=7.0, swap_every=4, beam_k=6, warm_choice=wch,
        )
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB5P2S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: p2_stats["new_21"] += 1; target_21 = min(target_21, ver["cuts"] - 1)
                else: p2_stats["new_22"] += 1

        if res["best_E"] <= 6.5 and time.time() - t_start < total_sec:
            inst_d = inst; warm_d = res["best_choice"]
            n_sw = 1100 if res["best_E"] <= 4.5 else 750
            if res["best_E"] <= 4.5:
                i6 = enumerate_2c(tc, mode=2, max_c2_cells=6)
                if i6.L_min < 99 and len(i6.polys) <= 22000:
                    warm_d = map_2c_parent_to_child(inst, res["best_choice"], i6)
                    inst_d = i6
            res2 = gpu_2c_walksat_v3(
                inst_d, target_cuts=target_21, batch_size=4096, n_sweeps=n_sw,
                seed=gi2 * 97 + 7001, top_k=6, cut_weight=7.0, swap_every=3, beam_k=6, warm_choice=warm_d,
            )
            if res2["best_E"] < res["best_E"]:
                res = res2; inst = inst_d
            if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                ver = save_unique_2c_champion(tc, inst_d.polys, res2["best_choice"], f"2CB5P2D_{tag}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21: p2_stats["new_21"] += 1; target_21 = min(target_21, ver["cuts"] - 1)
                    else: p2_stats["new_22"] += 1

        p2_stats["grids_eval"] += 1
        if res["best_cuts"] <= 21 and res["best_ov"] <= 2:
            p2_stats["ov2_hits"] += 1
        p2_lb.append({
            "transpose": tc.transpose, "S": tc.S, "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
            "tag": tag, "non_cart": tc.is_non_cartesian(), "shared_y": tc.n_shared_seam_y(),
            "n_p": len(inst.polys), "L_min": inst.L_min,
            "best_E": round(float(res["best_E"]), 2), "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
            "sig": str(sig_2c(tc)),
        })
        p2_lb.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        p2_lb = p2_lb[:250]
        if res["best_E"] <= 10.0 and res["best_choice"] is not None:
            p2_states[tc.key()] = (inst, res["best_choice"])
            if len(p2_states) > 100:
                keep = {(e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"])) for e in p2_lb[:80]}
                for ko in list(p2_states.keys()):
                    if ko not in keep: del p2_states[ko]

        if gi2 % 25 == 0 or res["best_E"] <= 4.5:
            top3 = [(e["tag"][:18], e["best_E"], e["best_ov"], e["best_cuts"]) for e in p2_lb[:3]]
            print(f"[P2 {(time.time()-t_start)/60:5.1f}m | g={gi2} | ov2={p2_stats['ov2_hits']} c22={p2_stats['new_22']} c21={p2_stats['new_21']}] last={tag[:22]} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "tc_block5_leaderboard.json"), "w") as f:
                json.dump(p2_lb, f, indent=2)

    with open(os.path.join(OUT_DIR, "tc_block5_leaderboard.json"), "w") as f:
        json.dump(p2_lb, f, indent=2)
    with open(os.path.join(OUT_DIR, "tc_block5_stats.json"), "w") as f:
        json.dump({"part1": p1_stats, "part2": p2_stats}, f, indent=2)
    print(f"\n=== 2C Block 5 Complete in {(time.time()-t_start)/60:.1f}m | P1={p1_stats} | P2={p2_stats} ===", flush=True)


if __name__ == "__main__":
    main()
