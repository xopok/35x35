"""2C Block 1 (4 hours): Non-Cartesian 2-Chamber GPU v3 Evolution Warm-Started from Verified 22/23-Cut Guillotine Seams!
Unlocks independent row coordinates (rA != rB) across V-seams (x = S) and H-seams (y = S):
  - Seeds from ALL exact & near-exact guillotine seams of our 4 verified 22-cut champions
    (e.g., sol22_3 & sol22_4 at x=24, y=15, y=4; sol22_1 at x=19, x=24, y=18, y=26;
    sol22_2 L=8 at x=13, x=24, y=18, y=21) and all 8 verified 23-cut champions!
  - Mutates rA and rB INDEPENDENTLY (staggering 1..5 lines across the seam, sliding seam S,
    asymmetric row merge/split HA != HB!), warm-starting every child from its parent's
    exact 35x35 tiling in ~2.5ms!
  - Enforces non-Cartesian exploration (rA != rB) and tracks detailed telemetry comparing
    staggered (non-Cartesian) vs Cartesian energy, shared_y count, and asymmetric HA != HB!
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


def load_seen_hashes():
    seen = set()
    for pat in (
        os.path.join(CHAMP_DIR, "*.json"),
        os.path.join(SAT_DIR, "champions", "*.json"),
        os.path.join(REPO, "solutions", "22_cuts", "*.json"),
    ):
        for p in glob.glob(pat):
            try:
                d = json.load(open(p))
                if "hash" in d:
                    seen.add(d["hash"])
            except Exception:
                pass
    return seen


def save_unique_2c_champion(tc, polys, poly_indices, tag, seen_hashes, max_cuts=22):
    grid = tc_to_grid35(tc, polys, poly_indices)
    ver = verify_grid35(grid)
    if ver.get("ok") and ver["cuts"] <= max_cuts:
        h = ver["hash"]
        if h not in seen_hashes:
            seen_hashes.add(h)
            safe_tag = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(tag))[:44]
            fpath, ver = save_verified_solution(grid, tag=f"2C_{safe_tag}", out_dir=CHAMP_DIR)
            # Also save exact 2-chamber metadata sidecar
            meta = {
                "hash": h, "tag": tag, "cuts": ver["cuts"], "ver": ver,
                "transpose": tc.transpose, "S": tc.S,
                "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
                "non_cartesian": tc.is_non_cartesian(),
                "shared_seam_y": tc.n_shared_seam_y(),
            }
            with open(os.path.join(CHAMP_DIR, f"meta_{h}.json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"\n{'='*78}\n!!! NEW UNIQUE 2-CHAMBER C={ver['cuts']} CHAMPION ({tc.shape_str()}, nonCart={tc.is_non_cartesian()}) -> {fpath} !!!\n    ver={ver}\n{'='*78}\n", flush=True)
            return ver
    return None


def mutate_arr(arr, rng, min_len=3, max_len=14, allow_ms=True):
    a = list(arr)
    op = rng.random()
    if allow_ms and op < 0.14 and len(a) > min_len:
        i = int(rng.integers(0, len(a) - 1))
        if a[i] + a[i + 1] <= 9:
            a[i] += a[i + 1]; del a[i + 1]
            return a
    elif allow_ms and op < 0.24 and len(a) < max_len:
        cands = [i for i, x in enumerate(a) if x >= 3]
        if cands:
            i = int(rng.choice(cands)); v = a[i]; p = int(rng.integers(1, v))
            a[i] = p; a.insert(i + 1, v - p)
            return a
    if len(a) >= 2:
        sub = rng.random()
        if sub < 0.55:
            i, j = rng.choice(len(a), size=2, replace=False)
            if a[i] > 1 and a[j] < 9:
                a[i] -= 1; a[j] += 1
        elif sub < 0.85:
            i = int(rng.integers(0, len(a) - 1))
            a[i], a[i + 1] = a[i + 1], a[i]
        else:
            i, j = rng.choice(len(a), size=2, replace=False)
            a[i], a[j] = a[j], a[i]
    return a


def mutate_2c(tc, rng, force_non_cart=True):
    """Rich Non-Cartesian 2-chamber mutation: independent rA/rB stagger, seam slide S±1, or cA/cB morph."""
    for _ in range(30):
        rA, cA, rB, cB = list(tc.rA), list(tc.cA), list(tc.rB), list(tc.cB)
        op = rng.random()
        if op < 0.35:
            # Independent stagger in Chamber A rows ONLY (breaks Cartesian!)
            rA = mutate_arr(rA, rng, min_len=8, max_len=14, allow_ms=True)
        elif op < 0.70:
            # Independent stagger in Chamber B rows ONLY (breaks Cartesian!)
            rB = mutate_arr(rB, rng, min_len=8, max_len=14, allow_ms=True)
        elif op < 0.82:
            # Simultaneous stagger in BOTH rA and rB (independent!)
            rA = mutate_arr(rA, rng, min_len=8, max_len=14, allow_ms=False)
            rB = mutate_arr(rB, rng, min_len=8, max_len=14, allow_ms=False)
        elif op < 0.91:
            # Slide the guillotine seam x=S by ±1 (move 1 unit between cA and cB!)
            if rng.random() < 0.5 and sum(cA) > 8:
                i = int(rng.integers(0, len(cA)))
                j = int(rng.integers(0, len(cB)))
                if cA[i] > 1 and cB[j] < 9:
                    cA[i] -= 1; cB[j] += 1
            elif sum(cB) > 8:
                i = int(rng.integers(0, len(cB)))
                j = int(rng.integers(0, len(cA)))
                if cB[i] > 1 and cA[j] < 9:
                    cB[i] -= 1; cA[j] += 1
        else:
            # Morph columns inside Chamber A or Chamber B (keeping S fixed)
            if rng.random() < 0.5:
                cA = mutate_arr(cA, rng, min_len=2, max_len=8, allow_ms=True)
            else:
                cB = mutate_arr(cB, rng, min_len=2, max_len=8, allow_ms=True)

        # Keep total cell count in sweet spot [90, 155]
        nc = len(rA) * len(cA) + len(rB) * len(cB)
        if not (90 <= nc <= 155):
            continue
        cand = TwoChamberGrid(rA, cA, rB, cB, transpose=tc.transpose)
        if force_non_cart and not cand.is_non_cartesian():
            continue
        return cand
    return tc


def build_champion_seam_seeds(rng):
    """Extract ALL guillotine seams (V and H) from verified 22-cut & 23-cut champions + initial staggered variants."""
    seeds = []  # list of (tc, area_masks, tag)
    seen = set()

    def add_seed(tc, g35, tag):
        k = tc.key()
        if k not in seen:
            seen.add(k)
            seeds.append((tc, grid35_to_area_masks(g35, transpose=tc.transpose), tag))

    sol_files = sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json"))) + \
                sorted(glob.glob(os.path.join(REPO, "solutions", "23_cuts", "*.json")))[:4]

    for p in sol_files:
        d = json.load(open(p))
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        g35 = polys_to_grid35(H, W, r, c, d["polys"])
        base = os.path.basename(p)[:18]

        # Find all V-seams where 0 or <=2 polys cross (especially exact 0-crossing guillotine cuts!)
        cx = [0]
        for v in c: cx.append(cx[-1] + v)
        for j in range(2, W - 1):
            S = cx[j]
            if not (9 <= S <= 26): continue
            cross = int(np.sum(g35[:, S - 1] == g35[:, S]))
            if cross <= 8:
                tc_base = TwoChamberGrid(r, c[:j], r, c[j:], transpose=False)
                add_seed(tc_base, g35, f"V{S}c{cross}_{base}")
                # Add 3 immediate non-Cartesian staggered variants of this seam!
                for si in range(3):
                    tc_st = mutate_2c(tc_base, rng, force_non_cart=True)
                    add_seed(tc_st, g35, f"V{S}s{si}_{base}")

        # Find all H-seams (transpose=True) where 0 or <=2 polys cross!
        ry = [0]
        for v in r: ry.append(ry[-1] + v)
        for i in range(2, H - 1):
            S = ry[i]
            if not (9 <= S <= 26): continue
            cross = int(np.sum(g35[S - 1, :] == g35[S, :]))
            if cross <= 8:
                tc_base = TwoChamberGrid(c, r[:i], c, r[i:], transpose=True)
                add_seed(tc_base, g35, f"H{S}c{cross}_{base}")
                for si in range(3):
                    tc_st = mutate_2c(tc_base, rng, force_non_cart=True)
                    add_seed(tc_st, g35, f"H{S}s{si}_{base}")

    return seeds, seen


def sig_2c(tc):
    return (tc.transpose, tc.S, tc.HA, tc.WA, tc.HB, tc.WB, tuple(sorted(tc.rA)), tuple(sorted(tc.rB)))


def select_diverse_parents(lb, max_parents=45, max_per_sig=3):
    out = []
    cnt = {}
    for e in lb:
        s = e["sig"]
        c = cnt.get(s, 0)
        if c < max_per_sig:
            cnt[s] = c + 1
            out.append(e)
            if len(out) >= max_parents:
                break
    return out


def main():
    t_start = time.time()
    duration_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    cut_weight = float(os.environ.get("CUT_WEIGHT", "7.0"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261231")))
    seen_hashes = load_seen_hashes()

    print(f"=== 2C Block 1 (4h): Non-Cartesian 2-Chamber GPU v3 Evolution from Verified 22/23-Cut Seams (C <= {target_cuts}) ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    seeds, seen_keys = build_champion_seam_seeds(rng)
    print(f"Built {len(seeds)} initial 2-chamber V/H seam & staggered seeds!", flush=True)

    # Warmup GPU
    tc0, masks0, _ = seeds[0]
    inst0 = enumerate_2c(tc0, mode=2, max_c2_cells=5)
    _ = gpu_2c_walksat_v3(inst0, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    elite_states = {}  # tc.key() -> (inst, choice_49)
    leaderboard = []
    stats = {
        "grids_eval": 0, "non_cart_eval": 0, "asym_H_eval": 0,
        "ov2_non_cart": 0, "ov2_cart": 0, "new_22": 0, "new_21": 0,
        "total_swap_hits": 0, "by_ori_best_ov21": {}, "ov_hist_c21": {},
    }

    gi = 0
    while time.time() - t_start < duration_sec:
        warm_masks = None
        parent_state = None
        if gi < len(seeds):
            tc, warm_masks, tag = seeds[gi]
        else:
            parents = select_diverse_parents(leaderboard, max_parents=45, max_per_sig=3)
            if not parents:
                break
            pe = parents[int(rng.integers(0, len(parents)))]
            tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
            # Force 80% strictly non-Cartesian (rA != rB) mutations!
            tc = mutate_2c(tc_p, rng, force_non_cart=(rng.random() < 0.85))
            k = tc.key()
            if k in seen_keys:
                gi += 1
                continue
            seen_keys.add(k)
            tag = f"nc_{tc.shape_str()}_g{gi}"
            parent_state = elite_states.get(tc_p.key())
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
            n_sweeps=200, seed=gi * 29 + 11, top_k=6, cut_weight=cut_weight,
            swap_every=4, beam_k=6, warm_choice=warm_ch,
        )
        stats["total_swap_hits"] += res["swap_hits"]

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB1S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    stats["new_21"] += 1
                    target_cuts = min(target_cuts, ver["cuts"] - 1)
                    print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                else:
                    stats["new_22"] += 1

        # Deep polish when best_E <= 8.5 (escalate to max_c2=6 + 3 seeds x 1000 sweeps on ov<=2!)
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
                    n_sweeps=n_sw, seed=gi * 71 + 3000 * (s_i + 1), top_k=6,
                    cut_weight=cut_weight, swap_every=3, beam_k=6,
                    warm_choice=warm_d if s_i == 0 else None,
                )
                stats["total_swap_hits"] += res2["swap_hits"]
                if res2["best_E"] < res["best_E"]:
                    res = res2; inst = inst_d
                if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                    ver = save_unique_2c_champion(tc, inst_d.polys, res2["best_choice"], f"2CB1D{s_i}_{tag}", seen_hashes, max_cuts=22)
                    if ver:
                        if ver["cuts"] <= 21:
                            stats["new_21"] += 1
                            target_cuts = min(target_cuts, ver["cuts"] - 1)
                            print(f">>> NEW TARGET: C <= {target_cuts}!", flush=True)
                            break
                        else:
                            stats["new_22"] += 1

        stats["grids_eval"] += 1
        nc_flag = tc.is_non_cartesian()
        if nc_flag: stats["non_cart_eval"] += 1
        if tc.HA != tc.HB: stats["asym_H_eval"] += 1

        if res["best_cuts"] <= 21:
            ov = int(res["best_ov"])
            stats["ov_hist_c21"][str(ov)] = stats["ov_hist_c21"].get(str(ov), 0) + 1
            if ov <= 2:
                if nc_flag: stats["ov2_non_cart"] += 1
                else: stats["ov2_cart"] += 1
            ok_key = ("H_" if tc.transpose else "V_") + ("nonCart" if nc_flag else "Cart")
            if ok_key not in stats["by_ori_best_ov21"] or ov < stats["by_ori_best_ov21"][ok_key]:
                stats["by_ori_best_ov21"][ok_key] = ov

        entry = {
            "transpose": tc.transpose, "S": tc.S,
            "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
            "tag": tag, "shape": tc.shape_str(),
            "non_cart": nc_flag, "shared_y": tc.n_shared_seam_y(),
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
            top3 = [(e["tag"][:20], e["best_E"], e["best_ov"], e["best_cuts"], "NC" if e["non_cart"] else "C") for e in leaderboard[:3]]
            print(f"[{(time.time()-t_start)/60:5.1f}m | g={gi} | ov2_NC={stats['ov2_non_cart']} c22={stats['new_22']} c21={stats['new_21']}] last={tag[:24]} (shY={tc.n_shared_seam_y()},L={inst.L_min}) E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "tc_block1_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)
            with open(os.path.join(OUT_DIR, "tc_block1_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    with open(os.path.join(OUT_DIR, "tc_block1_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(OUT_DIR, "tc_block1_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== 2C Block 1 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
