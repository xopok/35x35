"""2C Block 4 (4 hours): 32-Core CaDiCaL 3.1.0 Exact 2-Chamber LNS + Conflict-Centered Repair for C <= 21!
  - Phase 1 (100m): Direct 32-core CaDiCaL Pure-Euler 2-Chamber LNS (C <= 21) on ALL 4 brand-new
    non-Cartesian 22-cut champions (8ac125dea6eb, d40ce85728a7, e33bc0cdb5bd, f7ebf526943f),
    freeing 26-35 shape spatial/seam-straddling/random windows!
  - Phase 2 (140m): 32-core CaDiCaL Conflict-Centered Repair (128 windows/grid, time_limit=18s)
    on ALL 39 ultra-deep B=8,192 ov=2, C=21 non-Cartesian elites saved in tc_ov2_replicas.json
    (including both H26 and V24 non-Cartesian topologies!).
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
    grid35_to_area_masks, map_masks_to_2c_choice,
    encode_window_2c_sat, extract_2c_clean_anchors,
)
from tc_block1_stagger_from_champs import load_seen_hashes, save_unique_2c_champion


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
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(4 * 3600)))
    phase1_sec = int(os.environ.get("PHASE1_SECONDS", str(100 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(20261234)
    seen_hashes = load_seen_hashes()

    print(f"=== 2C Block 4 (4h): {n_workers}-Core CaDiCaL 2-Chamber LNS (100m) + ov=2 Repair (140m) [C <= {target_cuts}] ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known champs: {len(seen_hashes)}", flush=True)

    stats = {
        "p1_cad_total": 0, "p1_unsat": 0, "p1_unk": 0,
        "p2_grids": 0, "p2_cad_total": 0, "p2_unsat": 0, "p2_unk": 0,
        "new_22": 0, "new_21": 0,
    }

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # ================= PHASE 1: Direct 2-Chamber CaDiCaL LNS on 4 Non-Cartesian 22-Cut Champions =================
        metas = sorted(glob.glob(os.path.join(CHAMP_DIR, "meta_*.json")))
        print(f"\n--- Phase 1 ({phase1_sec/60:.0f}m): 32-Core CaDiCaL LNS on {len(metas)} Non-Cartesian 22-Cut Champions ---", flush=True)
        if metas:
            per_c = phase1_sec / len(metas)
            for mi, mp in enumerate(metas):
                meta = json.load(open(mp))
                h = meta["hash"]
                tc = TwoChamberGrid(meta["rA"], meta["cA"], meta["rB"], meta["cB"], transpose=meta["transpose"])
                inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
                # Recover the exact 49-poly choice in `inst` from the verified champion JSON!
                sol_glob = glob.glob(os.path.join(CHAMP_DIR, f"sol_*_{h}.json"))
                if not sol_glob:
                    continue
                d_sol = json.load(open(sol_glob[0]))
                g35 = polys_to_grid35(d_sol["H"], d_sol["W"], d_sol["r"], d_sol["c"], d_sol["polys"])
                ch49 = map_masks_to_2c_choice(grid35_to_area_masks(g35, transpose=tc.transpose), inst)
                ver_chk = verify_grid35(tc_to_grid35(tc, inst.polys, ch49))
                print(f"  [LNS #{mi+1}/{len(metas)}] {h} ({tc.shape_str()}, np={len(inst.polys)}, shY={tc.n_shared_seam_y()}, ver={ver_chk['cuts']})", flush=True)
                if not (ver_chk["ok"] and ver_chk["cuts"] == 22):
                    continue

                # Compute chamber membership (0=A, 1=B) and row centroid for smart seam-straddling windows!
                info_p = []
                for pk in ch49:
                    cells = inst.polys[pk][0]
                    in_B = 1 if cells[0] >= tc.n_cells_A else 0
                    if in_B == 0:
                        ys = [cl // tc.WA for cl in cells]
                        xs = [cl % tc.WA for cl in cells]
                        info_p.append((sum(ys) / len(ys) / tc.HA, sum(xs) / len(xs) / (tc.WA + tc.WB), in_B, pk))
                    else:
                        ys = [(cl - tc.n_cells_A) // tc.WB for cl in cells]
                        xs = [tc.WA + ((cl - tc.n_cells_A) % tc.WB) for cl in cells]
                        info_p.append((sum(ys) / len(ys) / tc.HB, sum(xs) / len(xs) / (tc.WA + tc.WB), in_B, pk))

                t_c0 = time.time()
                bn = 0; cu = 0; ck = 0
                while time.time() - t_c0 < per_c and time.time() - t_start < phase1_sec:
                    bn += 1
                    jobs = []
                    for j in range(n_workers):
                        mpick = j % 3
                        if mpick == 0:
                            # Free a spatial region (straddling the seam!)
                            cy, cx = rng.uniform(0.1, 0.9), rng.uniform(0.2, 0.8)
                            dists = [((p[0] - cy) ** 2 + (p[1] - cx) ** 2, p[3]) for p in info_p]
                            dists.sort(reverse=True)
                            nk = int(rng.integers(15, 24))
                            anc = [pk for _, pk in dists[:nk]]
                        elif mpick == 1:
                            # Freeze one chamber's far edge + top/bottom band (seam stays 100% free!)
                            side = int(rng.integers(0, 4))
                            order = sorted(info_p, key=lambda p: p[0] if side == 0 else (-p[0] if side == 1 else (p[1] if side == 2 else -p[1])))
                            nk = int(rng.integers(15, 24))
                            sub = order[:min(49, nk + 4)]
                            anc = [sub[i][3] for i in rng.choice(len(sub), size=nk, replace=False)]
                        else:
                            nk = int(rng.integers(14, 22))
                            anc = rng.choice(ch49, size=nk, replace=False).tolist()
                        jobs.append((inst, anc, target_cuts, 14.0, mi * 100000 + bn * 100 + j))

                    t0 = time.time()
                    results = list(pool.map(_cadical_2c_worker, jobs))
                    dt = time.time() - t0
                    n_sat = sum(1 for st, *_ in results if st == "SAT")
                    n_uns = sum(1 for st, *_ in results if st == "UNSAT")
                    n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
                    stats["p1_cad_total"] += len(results); stats["p1_unsat"] += n_uns; stats["p1_unk"] += n_unk
                    cu += n_uns; ck += n_unk

                    for st, full, dt_w, n_anc, n_fp in results:
                        if st == "SAT":
                            ver = save_unique_2c_champion(tc, inst.polys, full, f"2CB4LNS_{h[:6]}_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                            if ver:
                                stats["new_21"] += 1
                                target_cuts = min(target_cuts, ver["cuts"] - 1)
                                print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)

                    if bn % 10 == 0 or n_sat > 0:
                        print(f"    [LNS {h[:6]} {(time.time()-t_c0)/60:4.1f}m | b={bn} | U={cu} ?={ck}] last32: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s", flush=True)

        # ================= PHASE 2: Conflict-Centered CaDiCaL Repair on ALL 39 Saved ov=2 Non-Cartesian Elites =================
        rep_path = os.path.join(OUT_DIR, "tc_ov2_replicas.json")
        reps_data = json.load(open(rep_path)) if os.path.exists(rep_path) else []
        print(f"\n--- Phase 2: 32-Core CaDiCaL Conflict-Centered Repair on {len(reps_data)} Saved ov=2 Non-Cartesian Elites ---", flush=True)

        for gi, g in enumerate(reps_data):
            if time.time() - t_start >= total_sec:
                break
            tc = TwoChamberGrid(g["rA"], g["cA"], g["rB"], g["cB"], transpose=g["transpose"])
            # Match exact max_c2 used when saving replicas (try 6 first, check len == g["n_p"])
            inst = enumerate_2c(tc, mode=2, max_c2_cells=6)
            if len(inst.polys) != g["n_p"]:
                inst = enumerate_2c(tc, mode=2, max_c2_cells=5)
            if len(inst.polys) != g["n_p"]:
                continue

            reps = g.get("replicas", [])
            if not reps:
                continue

            jobs = []
            seen_anc = set()
            for rep in reps:
                ch = rep["choice"]
                for rad, mk in [(1, 22), (1, 20), (1, 18), (1, 16), (2, 18), (2, 16), (2, 14)]:
                    anc = extract_2c_clean_anchors(inst, ch, relax_steps=rad, max_keep=mk)
                    if 10 <= len(anc) <= 26:
                        key = tuple(sorted(anc))
                        if key not in seen_anc:
                            seen_anc.add(key)
                            jobs.append((inst, anc, target_cuts, 18.0, gi * 10000 + len(jobs)))
            # Pad up to 128 windows with random clean-anchor subsets around the 2 violated cells
            for _ in range(500):
                if len(jobs) >= 128:
                    break
                ch = reps[int(rng.integers(0, len(reps)))]["choice"]
                pool_a = extract_2c_clean_anchors(inst, ch, relax_steps=1, max_keep=34)
                if len(pool_a) < 12:
                    continue
                nk = int(rng.integers(12, min(23, len(pool_a)) + 1))
                anc = sorted(rng.choice(pool_a, size=nk, replace=False).tolist())
                key = tuple(anc)
                if key not in seen_anc:
                    seen_anc.add(key)
                    jobs.append((inst, anc, target_cuts, 18.0, gi * 10000 + 500 + len(jobs)))

            if not jobs:
                continue
            t0 = time.time()
            results = list(pool.map(_cadical_2c_worker, jobs[:128]))
            dt = time.time() - t0
            n_sat = sum(1 for st, *_ in results if st == "SAT")
            n_uns = sum(1 for st, *_ in results if st == "UNSAT")
            n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["p2_grids"] += 1; stats["p2_cad_total"] += len(results)
            stats["p2_unsat"] += n_uns; stats["p2_unk"] += n_unk

            print(f"[P2 {(time.time()-t_start)/60:5.1f}m | g={gi+1}/{len(reps_data)} {g['tag'][:22]} ({tc.shape_str()}, np={len(inst.polys)}, shY={tc.n_shared_seam_y()})] Cad x{len(results)}: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s | c21={stats['new_21']}", flush=True)
            for st, full, dt_w, n_anc, n_fp in results:
                if st == "SAT":
                    ver = save_unique_2c_champion(tc, inst.polys, full, f"2CB4R_{g['tag'][:14]}_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                    if ver:
                        stats["new_21"] += 1
                        target_cuts = min(target_cuts, ver["cuts"] - 1)
                        print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)
                        break

    with open(os.path.join(OUT_DIR, "tc_block4_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== 2C Block 4 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
