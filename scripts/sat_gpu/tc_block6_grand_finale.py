"""2C Block 6 (5 hours — Grand Finale of 24h Non-Cartesian 2-Chamber Campaign):
  Phase 1 (90m):
    - 45m: 32-core CaDiCaL 3.1.0 2-Chamber LNS (C <= 21) directly on our brand-new L=8 H18
           22-cut champion (c1cefb3960a4, 0H+2V splits, X=34, L=8, 41 rectangles!).
    - 45m: GPU-harvested + 32-core CaDiCaL 64-window conflict-centered repair on top 35 brand-new
           H26 non-Cartesian ov=2, C=21 elites from Block 5 Part 2!
  Phase 2 (3.5h):
    - 1.5h: Dedicated non-Cartesian H18 staggered evolution warm-started from c1cefb3960a4 (L=8!)
            and sol22_2 (L=8!), staggering vertical coordinates across y=18 to break X=34 -> 35!
    - 2.0h: Grand Finale Ultra-Deep B=8,192 x 2,500-sweep (~1.0 BILLION area-moves/grid, max_c2=6)
            GPU v3 assault on the single best ov=2, C=21 non-Cartesian elites across H26, V24, H18!
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
OUT_DIR = os.path.join(SAT_DIR, "results_2c")
CHAMP_DIR = os.path.join(SAT_DIR, "champions_2c")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from verify_grid import polys_to_grid35, verify_grid35
from euler_sat_encoder import solve_cadical
from two_chamber_engine import (
    TwoChamberGrid, enumerate_2c, tc_to_grid35,
    grid35_to_area_masks, map_masks_to_2c_choice, map_2c_parent_to_child,
    gpu_2c_walksat_v3, encode_window_2c_sat, extract_2c_clean_anchors,
)
from tc_block1_stagger_from_champs import (
    load_seen_hashes, save_unique_2c_champion, mutate_2c, sig_2c, select_diverse_parents,
)


def _cadical_2c_worker(args):
    inst, anchors, target_cuts, time_limit, seed = args
    cnf, fp = encode_window_2c_sat(inst, fixed_poly_indices=anchors, target_cuts=target_cuts)
    if cnf is None:
        return "UNSAT", [], 0.0, len(anchors), 0
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=time_limit, seed=seed)
    if st == "SAT":
        return "SAT", list(anchors) + [fp[i] for i in ch], dt, len(anchors), len(fp)
    return st, [], dt, len(anchors), len(fp)


def main():
    t_start = time.time()
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(5 * 3600)))
    p1a_sec = int(os.environ.get("P1A_SECONDS", str(45 * 60)))
    p1b_sec = int(os.environ.get("P1B_SECONDS", str(90 * 60)))
    p2a_sec = int(os.environ.get("P2A_SECONDS", str(180 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(20261236)
    seen_hashes = load_seen_hashes()

    print(f"=== 2C Block 6 (5h — Grand Finale): L=8 H18 LNS + H26 Repair + H18 Stagger + B=8192x2500 Assault ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    stats = {
        "p1a_cad": 0, "p1a_unsat": 0, "p1a_unk": 0,
        "p1b_grids": 0, "p1b_cad": 0, "p1b_unsat": 0, "p1b_unk": 0,
        "p2a_grids": 0, "p2a_ov2": 0,
        "p2b_elites": 0, "p2b_ov2": 0,
        "new_22": 0, "new_21": 0,
    }

    # Load new L=8 H18 champion c1cefb3960a4
    meta_l8 = json.load(open(os.path.join(CHAMP_DIR, "meta_c1cefb3960a4.json")))
    tc_l8 = TwoChamberGrid(meta_l8["rA"], meta_l8["cA"], meta_l8["rB"], meta_l8["cB"], transpose=meta_l8["transpose"])
    inst_l8 = enumerate_2c(tc_l8, mode=2, max_c2_cells=5)
    sol_l8_p = glob.glob(os.path.join(CHAMP_DIR, "sol_*_c1cefb3960a4.json"))[0]
    d_l8 = json.load(open(sol_l8_p))
    g35_l8 = polys_to_grid35(d_l8["H"], d_l8["W"], d_l8["r"], d_l8["c"], d_l8["polys"])
    ch49_l8 = map_masks_to_2c_choice(grid35_to_area_masks(g35_l8, transpose=tc_l8.transpose), inst_l8)
    print(f"Loaded new L=8 H18 champion c1cefb3960a4 ({tc_l8.shape_str()}, np={len(inst_l8.polys)})", flush=True)

    # Warmup GPU once
    _ = gpu_2c_walksat_v3(inst_l8, target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # ================= PHASE 1A (45m): 32-Core CaDiCaL LNS on New L=8 H18 Champion =================
        print(f"\n--- Phase 1A (45m): 32-Core CaDiCaL LNS on New L=8 H18 Champion c1cefb3960a4 (C <= {target_cuts}) ---", flush=True)
        info_p = []
        for pk in ch49_l8:
            cells = inst_l8.polys[pk][0]
            in_B = 1 if cells[0] >= tc_l8.n_cells_A else 0
            if in_B == 0:
                ys = [cl // tc_l8.WA for cl in cells]; xs = [cl % tc_l8.WA for cl in cells]
                info_p.append((sum(ys) / len(ys) / tc_l8.HA, sum(xs) / len(xs) / (tc_l8.WA + tc_l8.WB), pk))
            else:
                ys = [(cl - tc_l8.n_cells_A) // tc_l8.WB for cl in cells]; xs = [tc_l8.WA + ((cl - tc_l8.n_cells_A) % tc_l8.WB) for cl in cells]
                info_p.append((sum(ys) / len(ys) / tc_l8.HB, sum(xs) / len(xs) / (tc_l8.WA + tc_l8.WB), pk))

        bn = 0
        while time.time() - t_start < p1a_sec:
            bn += 1
            jobs = []
            for j in range(n_workers):
                mp = j % 3
                if mp == 0:
                    cy, cx = rng.uniform(0.1, 0.9), rng.uniform(0.2, 0.8)
                    dists = [((p[0] - cy) ** 2 + (p[1] - cx) ** 2, p[2]) for p in info_p]
                    dists.sort(reverse=True)
                    nk = int(rng.integers(15, 24))
                    anc = [pk for _, pk in dists[:nk]]
                elif mp == 1:
                    side = int(rng.integers(0, 4))
                    order = sorted(info_p, key=lambda p: p[0] if side == 0 else (-p[0] if side == 1 else (p[1] if side == 2 else -p[1])))
                    nk = int(rng.integers(15, 24))
                    sub = order[:min(49, nk + 4)]
                    anc = [sub[i][2] for i in rng.choice(len(sub), size=nk, replace=False)]
                else:
                    nk = int(rng.integers(14, 22))
                    anc = rng.choice(ch49_l8, size=nk, replace=False).tolist()
                jobs.append((inst_l8, anc, target_cuts, 14.0, bn * 100 + j))

            t0 = time.time()
            results = list(pool.map(_cadical_2c_worker, jobs))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["p1a_cad"] += len(results); stats["p1a_unsat"] += n_uns; stats["p1a_unk"] += n_unk
            for st, full, dt_w, n_anc, n_fp in results:
                if st == "SAT":
                    ver = save_unique_2c_champion(tc_l8, inst_l8.polys, full, f"2CB6LNS_L8_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
            if bn % 15 == 0 or n_sat > 0:
                print(f"  [P1A {(time.time()-t_start)/60:4.1f}m | b={bn} | cad={stats['p1a_cad']}(U:{stats['p1a_unsat']}/?:{stats['p1a_unk']})] last32: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s", flush=True)

        # ================= PHASE 1B (45m): CaDiCaL Repair on Top Brand-New Block 5 H26 ov=2 Elites =================
        print(f"\n--- Phase 1B (45m): GPU + 32-Core CaDiCaL 64-Window Repair on Top Block 5 H26 ov=2 Elites ---", flush=True)
        b5_lb = json.load(open(os.path.join(OUT_DIR, "tc_block5_leaderboard.json")))
        b5_ov2 = select_diverse_parents([e for e in b5_lb if e.get("best_ov", 99) <= 2], max_parents=40, max_per_sig=2)
        for gi, g in enumerate(b5_ov2):
            if time.time() - t_start >= p1b_sec:
                break
            tc = TwoChamberGrid(g["rA"], g["cA"], g["rB"], g["cB"], transpose=g["transpose"])
            inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
            if inst.L_min >= 99 or len(inst.polys) > 19000:
                continue
            res = gpu_2c_walksat_v3(inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=450, seed=gi * 53 + 11, top_k=10, cut_weight=7.0, swap_every=3)
            if res["best_ov"] == 0 and res["best_cuts"] <= 22:
                ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB6G_{g['tag'][:16]}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                    else: stats["new_22"] += 1
            if not res["top_replicas"]:
                continue
            jobs = []
            seen_a = set()
            for ov, cu, ch in res["top_replicas"][:8]:
                for rad, mk in [(1, 20), (1, 18), (1, 16), (2, 18), (2, 16)]:
                    anc = extract_2c_clean_anchors(inst, ch, relax_steps=rad, max_keep=mk)
                    if 10 <= len(anc) <= 25:
                        k = tuple(sorted(anc))
                        if k not in seen_a:
                            seen_a.add(k)
                            jobs.append((inst, anc, target_cuts, 16.0, gi * 1000 + len(jobs)))
            for _ in range(250):
                if len(jobs) >= 64: break
                ov, cu, ch = res["top_replicas"][int(rng.integers(0, len(res["top_replicas"])))]
                pa = extract_2c_clean_anchors(inst, ch, relax_steps=1, max_keep=32)
                if len(pa) < 12: continue
                nk = int(rng.integers(12, min(22, len(pa)) + 1))
                anc = sorted(rng.choice(pa, size=nk, replace=False).tolist())
                k = tuple(anc)
                if k not in seen_a:
                    seen_a.add(k)
                    jobs.append((inst, anc, target_cuts, 16.0, gi * 1000 + 500 + len(jobs)))
            if not jobs: continue
            t0 = time.time()
            results = list(pool.map(_cadical_2c_worker, jobs[:64]))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["p1b_grids"] += 1; stats["p1b_cad"] += len(results); stats["p1b_unsat"] += n_uns; stats["p1b_unk"] += n_unk
            print(f"  [P1B {(time.time()-t_start)/60:5.1f}m | g={gi+1}/{len(b5_ov2)} {tc.shape_str()} (ov={res['best_ov']})] Cad x{len(results)}: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s", flush=True)
            for st, full, dt_w, n_anc, n_fp in results:
                if st == "SAT":
                    ver = save_unique_2c_champion(tc, inst.polys, full, f"2CB6R_{tc.shape_str()}_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1); break

    # ================= PHASE 2A (90m): Dedicated Non-Cartesian H18 Stagger Evolution from L=8 c1cefb3960a4 =================
    print(f"\n--- Phase 2A (90m): Non-Cartesian H18 Stagger Evolution from L=8 c1cefb3960a4 (C <= {target_cuts}) ---", flush=True)
    p2a_lb = []
    p2a_states = {tc_l8.key(): (inst_l8, ch49_l8)}
    seen_2a = {tc_l8.key()}
    gi2a = 0
    while time.time() - t_start < p2a_sec:
        if gi2a < 30 or not p2a_lb or rng.random() < 0.30:
            tc_p = tc_l8; parent_st = (inst_l8, ch49_l8)
        else:
            parents = select_diverse_parents(p2a_lb, max_parents=35, max_per_sig=3)
            pe = parents[int(rng.integers(0, len(parents)))]
            tc_p = TwoChamberGrid(pe["rA"], pe["cA"], pe["rB"], pe["cB"], transpose=pe["transpose"])
            parent_st = p2a_states.get(tc_p.key(), (inst_l8, ch49_l8))
        tc = mutate_2c(tc_p, rng, force_non_cart=True)
        if tc.key() in seen_2a:
            gi2a += 1; continue
        seen_2a.add(tc.key()); gi2a += 1

        inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
        if inst.L_min >= 99 or len(inst.polys) > 20000:
            continue
        wch = map_2c_parent_to_child(parent_st[0], parent_st[1], inst)
        res = gpu_2c_walksat_v3(inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=220, seed=gi2a * 47 + 9, top_k=6, cut_weight=7.0, swap_every=4, warm_choice=wch)
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB6H18S_{tc.shape_str()}_{gi2a}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else: stats["new_22"] += 1
        if res["best_E"] <= 6.5 and time.time() - t_start < p2a_sec:
            res2 = gpu_2c_walksat_v3(inst, target_cuts=target_cuts, batch_size=4096, n_sweeps=850, seed=gi2a * 97 + 1003, top_k=6, cut_weight=7.0, swap_every=3, warm_choice=res["best_choice"])
            if res2["best_E"] < res["best_E"]: res = res2
            if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                ver = save_unique_2c_champion(tc, inst.polys, res2["best_choice"], f"2CB6H18D_{tc.shape_str()}_{gi2a}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                    else: stats["new_22"] += 1

        stats["p2a_grids"] += 1
        if res["best_cuts"] <= 21 and res["best_ov"] <= 2: stats["p2a_ov2"] += 1
        p2a_lb.append({
            "transpose": tc.transpose, "S": tc.S, "rA": tc.rA, "cA": tc.cA, "rB": tc.rB, "cB": tc.cB,
            "tag": f"h18_{tc.shape_str()}_{gi2a}", "non_cart": True, "shared_y": tc.n_shared_seam_y(),
            "n_p": len(inst.polys), "L_min": inst.L_min,
            "best_E": round(float(res["best_E"]), 2), "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
            "sig": str(sig_2c(tc)),
        })
        p2a_lb.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        p2a_lb = p2a_lb[:200]
        if res["best_E"] <= 10.0 and res["best_choice"] is not None:
            p2a_states[tc.key()] = (inst, res["best_choice"])
            if len(p2a_states) > 90:
                keep = {tc_l8.key()} | {(e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"])) for e in p2a_lb[:70]}
                for ko in list(p2a_states.keys()):
                    if ko not in keep: del p2a_states[ko]
        if gi2a % 25 == 0 or res["best_E"] <= 4.5:
            top3 = [(e["tag"][:18], e["best_E"], e["best_ov"], e["best_cuts"]) for e in p2a_lb[:3]]
            print(f"  [P2A {(time.time()-t_start)/60:5.1f}m | g={gi2a} | ov2={stats['p2a_ov2']} c22={stats['new_22']} c21={stats['new_21']}] last={tc.shape_str()} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)

    # ================= PHASE 2B (2h): Grand Finale B=8,192 x 2,500 (~1.0B area-moves/grid, max_c2=6) =================
    print(f"\n--- Phase 2B (2h): Grand Finale B=8,192 x 2,500-sweep (~1.0B moves/grid, max_c2=6) across Top H26 / V24 / H18 ---", flush=True)
    finale_pool = []
    seen_f = set()
    for src in (p2a_lb[:12], b5_ov2[:15]):
        for e in src:
            k = (e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"]))
            if k not in seen_f:
                seen_f.add(k); finale_pool.append(e)
    for fn in ("tc_block1_leaderboard.json", "tc_block2_leaderboard.json"):
        lp = os.path.join(OUT_DIR, fn)
        if os.path.exists(lp):
            for e in json.load(open(lp))[:15]:
                k = (e["transpose"], tuple(e["rA"]), tuple(e["cA"]), tuple(e["rB"]), tuple(e["cB"]))
                if k not in seen_f:
                    seen_f.add(k); finale_pool.append(e)

    fi = 0
    while time.time() - t_start < total_sec and finale_pool:
        e = finale_pool[fi % len(finale_pool)]
        tc = TwoChamberGrid(e["rA"], e["cA"], e["rB"], e["cB"], transpose=e["transpose"])
        fi += 1
        inst = enumerate_2c(tc, mode=2, max_c2_cells=6)
        if inst.L_min >= 99 or len(inst.polys) > 22000:
            inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
            if inst.L_min >= 99: continue
        res = gpu_2c_walksat_v3(
            inst, target_cuts=target_cuts, batch_size=8192, n_sweeps=2500,
            seed=fi * 131 + 2026, top_k=6, cut_weight=7.0, swap_every=3, beam_k=6,
        )
        stats["p2b_elites"] += 1
        if res["best_cuts"] <= 21 and res["best_ov"] <= 2: stats["p2b_ov2"] += 1
        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_2c_champion(tc, inst.polys, res["best_choice"], f"2CB6FIN_{tc.shape_str()}_{fi}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else: stats["new_22"] += 1
        print(f"  [P2B {(time.time()-t_start)/60:5.1f}m | #{fi} {tc.shape_str()} (np={len(inst.polys)}, shY={tc.n_shared_seam_y()})] B=8192x2500 -> E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']}) in {res['elapsed']:.1f}s | c22={stats['new_22']} c21={stats['new_21']}", flush=True)

    with open(os.path.join(OUT_DIR, "tc_block6_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== 2C Block 6 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
