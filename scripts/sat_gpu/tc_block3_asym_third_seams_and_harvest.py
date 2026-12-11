"""2C Block 3 (4 hours): Asymmetric 2/3:1/3 Guillotine-Seam (S in 8..13, 22..27) Non-Cartesian Harvest + Ultra-Deep B=8192 ov=2 Assault!
Block 2 discovered a dramatic structural law:
  - 50:50 center seams (S=15..20) stall at ov=12..15 because splitting the center breaks large areas.
  - Asymmetric 2/3:1/3 seams (V24 -> ov=2, H26 -> ov=2, H11/H27 -> ov=5) keep a 35x(24..27)
    main chamber intact while letting the 35x(8..11) side chamber use independent coordinates!
Pipeline:
  - Part 1 (2h): Multi-family Non-Cartesian C<=22 Harvest across H26, V24, and fresh S in
    {8..13, 22..27} seams + immediate 9-grid warm-start C<=21 descent from every new champion!
  - Part 2 (2h): Ultra-Deep B=8,192 x 1,800-sweep (max_c2=6) GPU v3 assault on the top
    H26 and V24 non-Cartesian ov=2, C=21 elites, saving exact ov=2 replica states for Block 4 CaDiCaL!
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

from two_chamber_engine import (
    TwoChamberGrid, enumerate_2c, tc_to_grid35,
    map_2c_parent_to_child, gpu_2c_walksat_v3,
)
from tc_block1_stagger_from_champs import (
    load_seen_hashes, save_unique_2c_champion, mutate_2c, mutate_arr, sig_2c, select_diverse_parents,
)
from tc_block2_broad_noncart_vh import random_comp


def synthesize_asym_2c(rng):
    """Synthesize a fresh asymmetric 2/3:1/3 seam (S in {8..12, 23..27}) non-Cartesian grid."""
    transpose = bool(rng.random() < 0.5)
    S = int(rng.choice([8, 9, 10, 11, 12, 23, 24, 25, 26, 27]))
    if S >= 20:
        WA = int(rng.choice([6, 7, 8]))
        WB = int(rng.choice([3, 4]))
    else:
        WA = int(rng.choice([3, 4]))
        WB = int(rng.choice([6, 7, 8]))
    cA = random_comp(S, WA, rng, min_v=1, max_v=8)
    cB = random_comp(35 - S, WB, rng, min_v=1, max_v=8)
    HA = int(rng.choice([10, 11, 12, 13]))
    rA = [1, 1, 2] + random_comp(31, HA - 3, rng, min_v=1, max_v=8)
    rng.shuffle(rA)
    rB = list(rA)
    for _ in range(int(rng.choice([1, 2, 2, 3]))):
        rB = mutate_arr(rB, rng, min_len=8, max_len=14, allow_ms=True)
    if rB == rA:
        rB = mutate_arr(rB, rng, min_len=8, max_len=14, allow_ms=False)
    return TwoChamberGrid(rA, cA, rB, cB, transpose=transpose)


def load_top_noncart_elites(max_n=50):
    cands = []
    for fn in ("tc_block2_leaderboard.json", "tc_block1_leaderboard.json"):
        p = os.path.join(OUT_DIR, fn)
        if os.path.exists(p):
            cands.extend(json.load(open(p)))
    cands.sort(key=lambda e: (e["best_ov"] if e["best_cuts"] <= 21 else e["best_ov"] + 4, e["best_E"]))
    out = []
    seen = set()
    for e in cands:
        if not e.get("non_cart", True):
            continue
        k = (e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"]))
        if k not in seen:
            seen.add(k)
            out.append(e)
            if len(out) >= max_n:
                break
    return out


def descent_21_from_2c_champ(tc, inst, ch22, tag, rng, seen_hashes, t_start, end_t, stats):
    print(f"  >>> Launching immediate C<=21 2-chamber descent from new C=22 champion {tag} ({tc.shape_str()})!", flush=True)
    cands = [(tc, f"d21_self_{tag[:12]}")]
    for mi in range(8):
        tm = mutate_2c(tc, rng, force_non_cart=True)
        cands.append((tm, f"d21_m{mi}_{tag[:10]}"))
    for ci, (tcc, ctag) in enumerate(cands):
        if time.time() - t_start >= end_t:
            break
        ins = enumerate_2c(tcc, mode=2, max_c2_cells=6)
        if ins.L_min >= 99 or len(ins.polys) > 22000:
            ins = enumerate_2c(tcc, mode=2, max_c2_cells=5)
            if ins.L_min >= 99 or len(ins.polys) > 20000:
                continue
        wch = map_2c_parent_to_child(inst, ch22, ins)
        res = gpu_2c_walksat_v3(
            ins, target_cuts=21, batch_size=4096, n_sweeps=900,
            seed=80000 + ci * 79 + stats["new_22"] * 1000, top_k=6,
            cut_weight=7.0, swap_every=3, beam_k=6, warm_choice=wch,
        )
        print(f"      [desc21 {ci+1}/9 {ctag} ({tcc.shape_str()})] -> E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']})", flush=True)
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tcc, ins.polys, res["best_choice"], f"2CB3D21_{ctag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    stats["new_21"] += 1
                    return True
                else:
                    stats["new_22"] += 1
    return False


def main():
    t_start = time.time()
    part1_sec = int(os.environ.get("PART1_SECONDS", str(120 * 60)))
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    rng = np.random.default_rng(int(os.environ.get("SEED", "20261233")))
    seen_hashes = load_seen_hashes()

    print(f"=== 2C Block 3 (4h): Part1 Asymmetric 2/3:1/3 C<=22 Harvest (2h) + Part2 Ultra-Deep B=8192 ov=2 Assault (2h) ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    elites = load_top_noncart_elites(max_n=60)
    print(f"Loaded {len(elites)} top non-Cartesian ov=2 elites from Blocks 1-2!", flush=True)

    # Warmup GPU
    e0 = elites[0]
    tc0 = TwoChamberGrid(e0["rA"], e0["cA"], e0["rB"], e0["cB"], transpose=e0["transpose"])
    inst0 = enumerate_2c(tc0, mode=2, max_c2_cells=5)
    _ = gpu_2c_walksat_v3(inst0, target_cuts=22, batch_size=512, n_sweeps=5, seed=0)

    # ================= PART 1 (2h): Asymmetric 2/3:1/3 Non-Cartesian C<=22 Harvest + C<=21 Descent =================
    print("\n--- Part 1 (2h): Asymmetric 2/3:1/3 Non-Cartesian C<=22 Harvest + Instant C<=21 Descent ---", flush=True)
    p1_stats = {"grids_eval": 0, "new_22": 0, "new_21": 0, "ov0_22_hits": 0}
    p1_lb = []
    p1_states = {}
    seen_p1 = set()
    target_cuts = 22
    gi = 0
    while time.time() - t_start < part1_sec:
        parent_st = None
        if gi < len(elites):
            e = elites[gi]
            tc = TwoChamberGrid(e["rA"], e["cA"], e["rB"], e["cB"], transpose=e["transpose"])
            tag = f"el_{tc.shape_str()}_{gi}"
            seen_p1.add(tc.key())
        else:
            parents = select_diverse_parents(p1_lb, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.72:
                pe = parents[int(rng.integers(0, len(parents)))]
                tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
                tc = mutate_2c(tc_p, rng, force_non_cart=True)
                tag = f"h3_{tc.shape_str()}_g{gi}"
                parent_st = p1_states.get(tc_p.key())
            else:
                tc = synthesize_asym_2c(rng)
                tag = f"a3_{tc.shape_str()}_g{gi}"
            if tc.key() in seen_p1:
                gi += 1
                continue
            seen_p1.add(tc.key())
        gi += 1

        inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
        if inst.L_min >= 99 or len(inst.polys) > 20000:
            continue

        wch = map_2c_parent_to_child(parent_st[0], parent_st[1], inst) if parent_st is not None else None
        res = gpu_2c_walksat_v3(
            inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=200,
            seed=gi * 37 + 13, top_k=6, cut_weight=5.5, swap_every=4, beam_k=6, warm_choice=wch,
        )
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            p1_stats["ov0_22_hits"] += 1
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB3S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21:
                    p1_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else:
                    p1_stats["new_22"] += 1
                    if descent_21_from_2c_champ(tc, inst, res["best_choice"], tag, rng, seen_hashes, t_start, part1_sec, p1_stats):
                        target_cuts = 20

        if res["best_E"] <= 8.5 and res["best_ov"] > 0 and time.time() - t_start < part1_sec:
            res2 = gpu_2c_walksat_v3(
                inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=650,
                seed=gi * 83 + 5001, top_k=6, cut_weight=5.5, swap_every=3, beam_k=6,
                warm_choice=res["best_choice"],
            )
            if res2["best_E"] < res["best_E"]:
                res = res2
            if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                p1_stats["ov0_22_hits"] += 1
                ver = save_unique_2c_champion(tc, inst.polys, res2["best_choice"], f"2CB3D_{tag}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21:
                        p1_stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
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
            print(f"[P1 {(time.time()-t_start)/60:5.1f}m | g={gi} | ov0_22={p1_stats['ov0_22_hits']} uniq22={p1_stats['new_22']} uniq21={p1_stats['new_21']}] last={tag[:24]} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']})", flush=True)

    print(f"=== Part 1 Complete: {json.dumps(p1_stats)} ===", flush=True)

    # ================= PART 2 (2h): Ultra-Deep B=8,192 x 1,800-sweep (max_c2=6) on Top ov=2 Non-Cartesian Elites =================
    print("\n--- Part 2 (2h): Ultra-Deep B=8,192 x 1,800-sweep (max_c2=6) on Top H26/V24 Non-Cartesian Elites ---", flush=True)
    # Balance H26 and V24 elites!
    h_el = [e for e in elites if e["transpose"]][:25]
    v_el = [e for e in elites if not e["transpose"]][:25]
    p2_list = []
    for i in range(max(len(h_el), len(v_el))):
        if i < len(h_el): p2_list.append(h_el[i])
        if i < len(v_el): p2_list.append(v_el[i])

    saved_reps = []
    p2_stats = {"elites_done": 0, "ov2_hits": 0, "new_22": 0, "new_21": 0}
    target_21 = 21 if p1_stats["new_21"] == 0 else 20
    idx = 0
    while time.time() - t_start < total_sec:
        if idx < len(p2_list):
            e = p2_list[idx]
            tc = TwoChamberGrid(e["rA"], e["cA"], e["rB"], e["cB"], transpose=e["transpose"])
            tag = f"ud_{tc.shape_str()}_{idx}"
        else:
            pe = p2_list[int(rng.integers(0, min(20, len(p2_list))))]
            tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
            tc = mutate_2c(tc_p, rng, force_non_cart=True)
            tag = f"udm_{tc.shape_str()}_{idx}"
        idx += 1

        inst = enumerate_2c(tc, mode=2, max_c2_cells=6)
        if inst.L_min >= 99 or len(inst.polys) > 22000:
            inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
            if inst.L_min >= 99 or len(inst.polys) > 22000:
                continue

        res = gpu_2c_walksat_v3(
            inst, target_cuts=target_21, batch_size=8192, n_sweeps=1800,
            seed=idx * 101 + 999, top_k=12, cut_weight=7.0, swap_every=3, beam_k=6,
        )
        p2_stats["elites_done"] += 1
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB3P2_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: p2_stats["new_21"] += 1; target_21 = min(target_21, ver["cuts"] - 1)
                else: p2_stats["new_22"] += 1

        if res["best_cuts"] <= 21 and res["best_ov"] <= 2:
            p2_stats["ov2_hits"] += 1
            reps_out = []
            for ov, cu, ch in res["top_replicas"][:6]:
                if ov <= 2 and cu <= 21:
                    reps_out.append({"ov": ov, "cu": cu, "choice": ch})
            saved_reps.append({
                "transpose": tc.transpose, "S": tc.S,
                "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
                "tag": tag, "shape": tc.shape_str(), "n_p": len(inst.polys),
                "L_min": inst.L_min, "shared_y": tc.n_shared_seam_y(),
                "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
                "replicas": reps_out,
            })
            with open(os.path.join(OUT_DIR, "tc_ov2_replicas.json"), "w") as f:
                json.dump(saved_reps, f)

        print(f"[P2 {(time.time()-t_start)/60:5.1f}m | #{idx} {tag} (np={len(inst.polys)}, shY={tc.n_shared_seam_y()}, L={inst.L_min})] B=8192x1800 -> E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']}) in {res['elapsed']:.1f}s | ov2={p2_stats['ov2_hits']} c22={p2_stats['new_22']} c21={p2_stats['new_21']}", flush=True)

    with open(os.path.join(OUT_DIR, "tc_block3_stats.json"), "w") as f:
        json.dump({"part1": p1_stats, "part2": p2_stats}, f, indent=2)
    print(f"\n=== 2C Block 3 Complete in {(time.time()-t_start)/60:.1f}m | P1={p1_stats} | P2={p2_stats} ===", flush=True)


if __name__ == "__main__":
    main()
