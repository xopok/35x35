"""Block 4 (2 hours): Sinz-Free Exact s <= 1 SAT (13x9, 12x10, 11x11) + Exact 0H+0V SAT (14x9, 15x8)!
  Part A (0..40m): Full-board mode=2 s <= 1 exact search & proof on all 13x9 L=8 champions,
                   12x10 champions, 1-strip neighbors of sol22_2, and top v3 13x9/12x10/11x11 elites!
  Part B (40..80m): Full-board mode=2 0H+0V exact search & proof on 14x9 & 15x8 (h'+v'=21!):
                    all 1-row splits of sol22_2 (13x9 -> 14x9), top v3 14x9 elites, and Axial non-F 14x9 grids!
  Part C (80..120m): Dedicated Radeon 8060S GPU evolution on 14x9, 15x8, 13x9 (50% L=8-seeded, 50% non-F)
                     feeding every ov<=3 hit straight to 32-core Sinz-free exact mode=2 CaDiCaL!
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
OUT_DIR = os.path.join(SAT_DIR, "results_s1")
CHAMP_DIR = os.path.join(SAT_DIR, "champions_s1")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L
from zs00_gpu_engine import prove_or_solve_0H0V_grid
from s1_sinzfree_sat import solve_s1_full_grid

TOTAL_BUDGET_S = 7200.0   # 2 hours
PART_A_END_S = 2400.0     # 0..40m: s<=1 on 13x9, 12x10, 11x11
PART_B_END_S = 4800.0     # 40..80m: 0H+0V on 14x9, 15x8
# 80..120m: Part C GPU evolution + instant Sinz-free CaDiCaL!


def d4_hash(grid):
    best = None
    g = np.asarray(grid, dtype=np.int32)
    for k in range(4):
        gr = np.rot90(g, k)
        for cand in (gr, np.fliplr(gr)):
            h = hashlib.sha1(np.ascontiguousarray(cand).tobytes()).hexdigest()[:12]
            if best is None or h < best:
                best = h
    return best


def load_existing_d4():
    s = set()
    for p in glob.glob(os.path.join(REPO, "solutions/22_cuts/*.json")) + glob.glob(os.path.join(CHAMP_DIR, "*.json")):
        try:
            d = json.load(open(p))
            s.add(d4_hash(polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])))
        except Exception:
            pass
    return s


def norm_grid(r, c):
    r, c = list(r), list(c)
    if len(r) < len(c):
        r, c = c, r
    return len(r), len(c), r, c


def grid_key(r, c):
    _, _, r, c = norm_grid(r, c)
    return tuple(min(r, r[::-1])), tuple(min(c, c[::-1]))


def check_hit(H, W, r, c, sol, tag, seen_d4, stats):
    g = polys_to_grid35(H, W, r, c, sol)
    v = verify_grid35(g)
    if not v["ok"]:
        return None
    if v["cuts"] <= 22:
        dh = d4_hash(g)
        if dh not in seen_d4:
            seen_d4.add(dh)
            fp, _ = save_verified_solution(g, tag=tag, out_dir=CHAMP_DIR)
            if v["cuts"] <= 21:
                stats["new_21"] += 1
                print(f"\n{'!'*72}\n!!! NEW VERIFIED {v['cuts']}-CUT CHAMPION ({H}x{W}, {v['h_splits']}H+{v['v_splits']}V, L={v['L']}) !!!\n"
                      f"  Saved: {fp}\n  {v}\n{'!'*72}\n", flush=True)
                return v["cuts"]
            else:
                stats["new_22"] += 1
                print(f"  [NEW D4-UNIQUE 22-CUT!] {tag} ({H}x{W}, {v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, L={v['L']})", flush=True)
    return None


def collect_s1_targets():
    """Collect deduplicated 13x9, 12x10, 11x11 grids (h'+v'=20 -> s<=1 guarantees K<=21!)."""
    out = []
    seen = set()

    def add(r, c, tag, prio):
        H, W, r, c = norm_grid(r, c)
        if (H, W) not in ((13, 9), (12, 10), (11, 11)):
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
            return
        k = grid_key(r, c)
        if k in seen:
            return
        seen.add(k)
        out.append({"H": H, "W": W, "r": r, "c": c, "tag": tag, "prio": prio})

    # 1. Champions on 13x9 (L=8!) and 12x10
    for p in sorted(glob.glob(os.path.join(REPO, "solutions/22_cuts/*.json"))):
        d = json.load(open(p))
        bn = os.path.basename(p).replace(".json", "")
        if (d["H"], d["W"]) == (13, 9):
            add(d["r"], d["c"], f"champ_{bn[:18]}", 0)
            # Also add all 1-strip adjacent swaps & +-1 shifts of L=8 13x9 champions!
            r, c = d["r"], d["c"]
            for i in range(len(r) - 1):
                if r[i] != r[i + 1]:
                    rr = list(r); rr[i], rr[i + 1] = rr[i + 1], rr[i]
                    add(rr, c, f"L8_rsw{i}", 1)
                if r[i] > 1 and r[i + 1] < 9:
                    rr = list(r); rr[i] -= 1; rr[i + 1] += 1
                    add(rr, c, f"L8_rsh{i}p", 1)
                if r[i] < 9 and r[i + 1] > 1:
                    rr = list(r); rr[i] += 1; rr[i + 1] -= 1
                    add(rr, c, f"L8_rsh{i}m", 1)
            for j in range(len(c) - 1):
                if c[j] != c[j + 1]:
                    cc = list(c); cc[j], cc[j + 1] = cc[j + 1], cc[j]
                    add(r, cc, f"L8_csw{j}", 1)
        elif (d["H"], d["W"]) == (12, 10):
            add(d["r"], d["c"], f"champ_{bn[:18]}", 0)

    # 2. All top ov<=3 13x9, 12x10, 11x11 elites from v3_block1/2/5/6 & blockA/B/D!
    prior = []
    for fp in sorted(glob.glob(os.path.join(SAT_DIR, "results", "*leaderboard.json"))):
        try:
            for item in json.load(open(fp)):
                H, W = item.get("H", 0), item.get("W", 0)
                if (max(H, W), min(H, W)) in ((13, 9), (12, 10), (11, 11)) and item.get("best_ov", 99) <= 4:
                    prior.append(item)
        except Exception:
            pass
    prior.sort(key=lambda x: (x.get("best_ov", 99), x.get("best_E", 999)))
    for item in prior[:180]:
        add(item["r"], item["c"], f"v3_{item.get('tag', '')[:16]}", 2)

    out.sort(key=lambda x: x["prio"])
    return out


def collect_14x9_15x8_targets():
    """Collect deduplicated 14x9 & 15x8 grids (h'+v'=21 -> 0H+0V guarantees K<=21!)."""
    out = []
    seen = set()

    def add(r, c, tag, prio):
        H, W, r, c = norm_grid(r, c)
        if (H, W) not in ((14, 9), (15, 8)):
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
            return
        k = grid_key(r, c)
        if k in seen:
            return
        seen.add(k)
        out.append({"H": H, "W": W, "r": r, "c": c, "tag": tag, "prio": prio})

    # 1. ALL 1-row splits of 13x9 L=8 champions (13x9 -> 14x9!)
    for p in sorted(glob.glob(os.path.join(REPO, "solutions/22_cuts/*13x9*.json"))):
        d = json.load(open(p))
        r, c = d["r"], d["c"]
        for i in range(len(r)):
            if r[i] >= 2:
                for a in range(1, r[i]):
                    rr = r[:i] + [a, r[i] - a] + r[i + 1:]
                    add(rr, c, f"L8_rsplit_{i}_{a}", 0)

    # 2. All 1-row splits of 13x9 famH (L=7!) -> 14x9
    fh = os.path.join(REPO, "solutions/25_cuts_families/famH_25_13x9_H12_V13_L7.json")
    if os.path.exists(fh):
        d = json.load(open(fh))
        r, c = d["r"], d["c"]
        for i in range(len(r)):
            if r[i] >= 2:
                for a in (1, r[i] // 2):
                    if 1 <= a < r[i]:
                        rr = r[:i] + [a, r[i] - a] + r[i + 1:]
                        add(rr, c, f"famH_rs_{i}_{a}", 1)

    # 3. Prior v3_block1/2/5/6 14x9 & 15x8 elites!
    prior = []
    for fp in sorted(glob.glob(os.path.join(SAT_DIR, "results", "*leaderboard.json"))):
        try:
            for item in json.load(open(fp)):
                H, W = item.get("H", 0), item.get("W", 0)
                if (max(H, W), min(H, W)) in ((14, 9), (15, 8)):
                    prior.append(item)
        except Exception:
            pass
    prior.sort(key=lambda x: (x.get("best_ov", 99), x.get("best_E", 999)))
    for item in prior[:180]:
        add(item["r"], item["c"], f"v3_{item.get('tag', '')[:16]}", 1)

    # 4. Axial Transformer discovered non-Family-F 14x9 grids!
    p3 = os.path.join(NEURAL_DIR, "phase3_top_details.json")
    if os.path.exists(p3):
        for item in json.load(open(p3)):
            if {item["H"], item["W"]} == {14, 9}:
                add(item["r"], item["c"], f"axial_nonF_ov{item['deep_ov']}", 2)

    out.sort(key=lambda x: x["prio"])
    return out


def save_stats(stats, pA_log, pB_log):
    with open(os.path.join(OUT_DIR, "block4_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(OUT_DIR, "block4_partA_s1.json"), "w") as f:
        json.dump(pA_log, f, indent=2)
    with open(os.path.join(OUT_DIR, "block4_partB_14x9.json"), "w") as f:
        json.dump(pB_log, f, indent=2)


def main():
    t_start = time.time()
    rng = random.Random(20261215)
    seen_d4 = load_existing_d4()
    print(f"=== BLOCK 4 (2h): Sinz-Free s<=1 (13x9/12x10/11x11) + 0H+0V (14x9/15x8) + GPU Evo ===", flush=True)
    print(f"Loaded {len(seen_d4)} existing D4-unique champion hashes.", flush=True)

    stats = {
        "partA_grids": 0, "partA_proven_unsat": 0, "partA_partial": 0,
        "partB_grids": 0, "partB_proven_unsat": 0, "partB_partial": 0,
        "partC_gpu_grids": 0, "partC_sat_checks": 0, "partC_proven_unsat": 0,
        "new_21": 0, "new_22": 0, "elapsed_s": 0.0,
    }
    pA_log, pB_log = [], []

    # =========================================================================
    # PART A (0..40m): 32-Core Sinz-Free s <= 1 Exact mode=2 on 13x9, 12x10, 11x11!
    # =========================================================================
    s1_targets = collect_s1_targets()
    print(f"\n--- PART A (0..40m): Sinz-Free s<=1 mode=2 on {len(s1_targets)} 13x9/12x10/11x11 Targets ---", flush=True)
    for ti, t in enumerate(s1_targets):
        if time.time() - t_start >= PART_A_END_S:
            break
        H, W, r, c = t["H"], t["W"], t["r"], t["c"]
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min > 7:
            continue
        st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=8.0, tl_cube=10.0, max_workers=32)
        stats["partA_grids"] += 1
        if st == "SAT" and sol is not None:
            if check_hit(H, W, r, c, sol, f"b4_s1_{t['tag'][:12]}", seen_d4, stats) is not None:
                stats["elapsed_s"] = round(time.time() - t_start, 1)
                save_stats(stats, pA_log, pB_log)
                return
        elif st == "PROVEN_UNSAT":
            stats["partA_proven_unsat"] += 1
        else:
            stats["partA_partial"] += 1
        pA_log.append({"H": H, "W": W, "r": r, "c": c, "tag": t["tag"], "L_min": L_min, "status": st, **info})
        if ti < 15 or st == "PROVEN_UNSAT" or stats["partA_grids"] % 10 == 0:
            print(f"  [PA #{stats['partA_grids']:03d} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} {t['tag'][:20]:20s} -> "
                  f"{st:13s} (unsat={info.get('unsat',0)}, unk_l={info.get('unk_lines',0)}, wall={info['wall']:.1f}s)", flush=True)
        if stats["partA_grids"] % 15 == 0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_stats(stats, pA_log, pB_log)

    # =========================================================================
    # PART B (40..80m): 32-Core Full-Board mode=2 0H+0V on 14x9 & 15x8!
    # =========================================================================
    t14 = collect_14x9_15x8_targets()
    print(f"\n--- PART B (40..80m): Sinz-Free 0H+0V mode=2 on {len(t14)} 14x9 & 15x8 Targets ---", flush=True)
    for ti, t in enumerate(t14):
        if time.time() - t_start >= PART_B_END_S:
            break
        H, W, r, c = t["H"], t["W"], t["r"], t["c"]
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min > 7:
            continue
        st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=8.0, max_workers=32, max_cubes=192)
        stats["partB_grids"] += 1
        if st == "SAT" and sol is not None:
            if check_hit(H, W, r, c, sol, f"b4_14x9_{t['tag'][:12]}", seen_d4, stats) is not None:
                stats["elapsed_s"] = round(time.time() - t_start, 1)
                save_stats(stats, pA_log, pB_log)
                return
        elif st == "PROVEN_UNSAT":
            stats["partB_proven_unsat"] += 1
        else:
            stats["partB_partial"] += 1
        pB_log.append({"H": H, "W": W, "r": r, "c": c, "tag": t["tag"], "L_min": L_min, "status": st, **info})
        if ti < 15 or st == "PROVEN_UNSAT" or stats["partB_grids"] % 10 == 0:
            print(f"  [PB #{stats['partB_grids']:03d} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} {t['tag'][:20]:20s} -> "
                  f"{st:13s} (cubes={info['cubes']}, unsat={info['unsat']}, unk={info['unk']}, wall={info['wall']:.1f}s)", flush=True)
        if stats["partB_grids"] % 15 == 0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_stats(stats, pA_log, pB_log)

    # =========================================================================
    # PART C (80..120m): GPU Evolution on 14x9, 15x8, 13x9 -> Instant Sinz-Free CaDiCaL!
    # =========================================================================
    print("\n--- PART C (80..120m): GPU Evo on 14x9/15x8/13x9 -> Instant Sinz-Free mode=2 CaDiCaL ---", flush=True)
    # Seed parents from top L=8 13x9 + 14x9 splits + famH
    parents = []
    for t in (s1_targets[:15] + t14[:25]):
        parents.append((t["H"], t["W"], list(t["r"]), list(t["c"]), t["tag"]))
    seen_c = {grid_key(x[2], x[3]) for x in parents}

    # Warmup GPU
    p0 = parents[0]
    ps0 = enumerate_polys_zs(p0[0], p0[1], p0[2], p0[3], mode=1, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(p0[0], p0[1], p0[2], p0[3], ps0, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

    it = 0
    while time.time() - t_start < TOTAL_BUDGET_S:
        it += 1
        par = rng.choice(parents[:min(40, len(parents))])
        H, W, r, c = par[0], par[1], list(par[2]), list(par[3])
        # Mutate strip shift or swap
        arr = r if rng.random() < 0.6 else c
        op = rng.random()
        if op < 0.55:
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < 9:
                arr[i] -= 1; arr[j] += 1
        elif op < 0.85:
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
        else:
            # 13x9 <-> 14x9 or 14x9 <-> 15x8
            if (H, W) == (13, 9):
                spl = [i for i, v in enumerate(r) if v >= 2]
                if spl:
                    ri = rng.choice(spl); a = rng.randint(1, r[ri] - 1)
                    r = r[:ri] + [a, r[ri] - a] + r[ri + 1:]; H += 1
            elif (H, W) == (14, 9):
                if rng.random() < 0.5:
                    ri = rng.randrange(H - 1)
                    if r[ri] + r[ri + 1] <= 9:
                        r = r[:ri] + [r[ri] + r[ri + 1]] + r[ri + 2:]; H -= 1
                else:
                    cj = rng.randrange(W - 1)
                    spl = [i for i, v in enumerate(r) if v >= 2]
                    if c[cj] + c[cj + 1] <= 9 and spl:
                        ri = rng.choice(spl); a = rng.randint(1, r[ri] - 1)
                        c = c[:cj] + [c[cj] + c[cj + 1]] + c[cj + 2:]; W -= 1
                        r = r[:ri] + [a, r[ri] - a] + r[ri + 1:]; H += 1

        if (H, W) not in ((13, 9), (14, 9), (15, 8)):
            continue
        k = grid_key(r, c)
        if k in seen_c:
            continue
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min > 6:
            continue
        seen_c.add(k)

        res = gpu_euler_walksat_v3(H, W, r, c, ps, target_cuts=21, batch_size=4096, n_sweeps=160,
                                   seed=7000 + it, cut_weight=7.0, swap_every=4)
        stats["partC_gpu_grids"] += 1
        if res["best_ov"] == 0 and res["best_choice"] is not None:
            sol = [(ps[idx][0], ps[idx][1]) for idx in res["best_choice"]]
            if check_hit(H, W, r, c, sol, f"b4_gpu_{H}x{W}_{it}", seen_d4, stats) is not None:
                stats["elapsed_s"] = round(time.time() - t_start, 1)
                save_stats(stats, pA_log, pB_log)
                return

        if res["best_ov"] <= 4:
            parents.insert(0, (H, W, r, c, f"evo_{H}x{W}_{it}"))
            if len(parents) > 60:
                parents = parents[:60]

        if res["best_ov"] <= 3 and res["best_cuts"] <= 21:
            stats["partC_sat_checks"] += 1
            if (H, W) == (13, 9):
                st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=7.0, tl_cube=8.0, max_workers=32)
            else:
                st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=0.0, max_workers=32, max_cubes=192)
            if st == "SAT" and sol is not None:
                if check_hit(H, W, r, c, sol, f"b4_pc_{H}x{W}_{it}", seen_d4, stats) is not None:
                    stats["elapsed_s"] = round(time.time() - t_start, 1)
                    save_stats(stats, pA_log, pB_log)
                    return
            elif st == "PROVEN_UNSAT":
                stats["partC_proven_unsat"] += 1
            print(f"  [PC HIT ov={res['best_ov']} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} -> {st} ({info.get('wall',0):.1f}s)", flush=True)
        elif stats["partC_gpu_grids"] % 40 == 0:
            print(f"  [PC status {time.time()-t_start:5.0f}s] gpu_grids={stats['partC_gpu_grids']}, "
                  f"sat_checks={stats['partC_sat_checks']}, proven_unsat={stats['partC_proven_unsat']}, new22={stats['new_22']}", flush=True)

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    save_stats(stats, pA_log, pB_log)
    print("\n=== BLOCK 4 COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
