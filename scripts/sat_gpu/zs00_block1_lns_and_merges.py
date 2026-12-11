"""0H+0V Block 1 (90 min): Sinz-Free 0H+0V Zero-Split 32-Core CaDiCaL (free=35..41 shapes!) on 12x11 & 13x10!
Because (H-1)+(W-1) = 21 on 12x11 and 13x10, exact 0H+0V zero-split CNF needs ZERO Sinz
cardinality counter -> solves 35..39 FREE shapes in 1..5 seconds in CaDiCaL 3.1.0!
  - Part A (45m):
      1. Direct 32-core CaDiCaL 0H+0V LNS (free=35..40 shapes!) on our 6 new 1-split 22-cut
         champions on 12x11 (sol22_15, sol22_16) & 13x10 (sol22_11..14) to eliminate the 1 split!
      2. All 1-row merges (13x11 -> 12x11) & 1-col merges (13x11 -> 13x10) of our 0H+0V
         zero-split 13x11 champion sol22_17 (warm-mapped, freeing 35..39 shapes around the merge!).
  - Part B (45m):
      GPU v3 harvest (4096 x 500 sweeps) + 64-window Sinz-Free 0H+0V CaDiCaL repair (free=35..40!)
      on ALL top 45 12x11 & 13x10 ov=2, C=21 elites from v3_block6 and v3_block1!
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
OUT_DIR = os.path.join(SAT_DIR, "results_zs00")
CHAMP_DIR = os.path.join(SAT_DIR, "champions_zs00")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from euler_sat_encoder import solve_cadical
from gpu_euler_search import extract_clean_anchors
from gpu_euler_search_v3 import gpu_euler_walksat_v3, map_parent_choice_to_child, compute_min_L
from zs00_sat_solver import encode_exact_0H0V_sat


def _zs00_worker(args):
    H, W, polys, anchors, time_limit, seed = args
    cnf, fp = encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=anchors)
    if cnf is None:
        return "UNSAT", [], 0.0, len(anchors), 0
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=time_limit, seed=seed)
    if st == "SAT":
        return "SAT", list(anchors) + [fp[i] for i in ch], dt, len(anchors), len(fp)
    return st, [], dt, len(anchors), len(fp)


def load_seen_hashes():
    seen = set()
    for pat in (
        os.path.join(CHAMP_DIR, "*.json"),
        os.path.join(REPO, "solutions", "22_cuts", "*.json"),
    ):
        for p in glob.glob(pat):
            try:
                d = json.load(open(p))
                if "hash" in d: seen.add(d["hash"])
            except Exception:
                pass
    return seen


def save_verified_hit(H, W, r, c, polys, poly_indices, tag, seen_hashes, max_cuts=21):
    grid = polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in poly_indices])
    ver = verify_grid35(grid)
    if ver.get("ok") and ver["cuts"] <= max_cuts:
        h = ver["hash"]
        if h not in seen_hashes:
            seen_hashes.add(h)
            safe_tag = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(tag))[:44]
            fpath, ver = save_verified_solution(grid, tag=f"ZS00_{safe_tag}", out_dir=CHAMP_DIR)
            print(f"\n{'='*78}\n!!! BREAKTHROUGH VERIFIED C={ver['cuts']} CHAMPION ({H}x{W}, splits={ver['h_splits']}H+{ver['v_splits']}V) -> {fpath} !!!\n    ver={ver}\n{'='*78}\n", flush=True)
            return ver
    return None


def main():
    t_start = time.time()
    partA_sec = int(os.environ.get("PARTA_SECONDS", str(45 * 60)))
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(90 * 60)))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(20261241)
    seen_hashes = load_seen_hashes()

    print(f"=== 0H+0V Block 1 (90m): Sinz-Free {n_workers}-Core CaDiCaL (free=35..41!) on 12x11 & 13x10 (C <= 21) ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Known 22-cut hashes: {len(seen_hashes)}", flush=True)

    stats = {
        "pA_cad": 0, "pA_unsat": 0, "pA_unk": 0,
        "pB_grids": 0, "pB_cad": 0, "pB_unsat": 0, "pB_unk": 0,
        "new_21": 0, "new_22": 0,
    }

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # ================= PART A (45m): Sinz-Free 0H+0V LNS on sol22_11..16 + sol22_17 Merges =================
        print("\n--- Part A1 (25m): Sinz-Free 0H+0V LNS (free=35..40!) on 12x11 (sol22_15,16) & 13x10 (sol22_11..14) ---", flush=True)
        lns_files = [
            "sol22_16_12x11_1H0V_166a8f1b11a5.json",
            "sol22_15_12x11_1H0V_95b5d992b409.json",
            "sol22_14_13x10_0H1V_5dddfa086f00.json",
            "sol22_11_13x10_0H1V_af6472f50d83.json",
            "sol22_12_13x10_0H1V_7796dfea93c9.json",
            "sol22_13_13x10_0H1V_29d38b0d38d8.json",
        ]
        per_f = (25 * 60) / len(lns_files)
        for fi, fn in enumerate(lns_files):
            d = json.load(open(os.path.join(REPO, "solutions", "22_cuts", fn)))
            H, W, r, c = d["H"], d["W"], d["r"], d["c"]
            # Use mode=1 (ZS_Pool: all shapes legal in 0-split!)
            polys = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            by_c = {tuple(sorted(p[0])): k for k, p in enumerate(polys)}
            ch_idx = [by_c[tuple(sorted(x["cells"]))] for x in d["polys"] if tuple(sorted(x["cells"])) in by_c]
            centroids = [(sum(cl // W for cl in polys[pk][0]) / len(polys[pk][0]),
                          sum(cl % W for cl in polys[pk][0]) / len(polys[pk][0])) for pk in ch_idx]
            print(f"  [A1 #{fi+1}/6] {fn[:32]} ({H}x{W}, np={len(polys)}, matched={len(ch_idx)}/49)", flush=True)
            t_f0 = time.time(); bn = 0; fu = 0; fk = 0
            while time.time() - t_f0 < per_f and time.time() - t_start < partA_sec:
                bn += 1
                jobs = []
                for j in range(n_workers):
                    mp = j % 3
                    # HUGE FREE WINDOWS: only fix 9..15 shapes -> FREE 34..40 SHAPES!
                    nk = int(rng.integers(9, 16))
                    if mp == 0:
                        cy, cx = rng.uniform(1.0, H - 2.0), rng.uniform(1.0, W - 2.0)
                        dists = [((centroids[i][0] - cy) ** 2 + (centroids[i][1] - cx) ** 2, ch_idx[i]) for i in range(49)]
                        dists.sort(reverse=True)
                        anc = [pk for _, pk in dists[:nk]]
                    elif mp == 1:
                        side = int(rng.integers(0, 4))
                        order = sorted(range(49), key=lambda i: centroids[i][0] if side == 0 else (-centroids[i][0] if side == 1 else (centroids[i][1] if side == 2 else -centroids[i][1])))
                        sub = order[:min(49, nk + 4)]
                        anc = [ch_idx[i] for i in rng.choice(sub, size=nk, replace=False)]
                    else:
                        anc = rng.choice(ch_idx, size=nk, replace=False).tolist()
                    jobs.append((H, W, polys, anc, 14.0, fi * 100000 + bn * 100 + j))
                t0 = time.time()
                results = list(pool.map(_zs00_worker, jobs))
                dt = time.time() - t0
                ns = sum(1 for st, *_ in results if st == "SAT")
                nu = sum(1 for st, *_ in results if st == "UNSAT")
                nk_u = sum(1 for st, *_ in results if st == "UNKNOWN")
                stats["pA_cad"] += len(results); stats["pA_unsat"] += nu; stats["pA_unk"] += nk_u
                fu += nu; fk += nk_u
                for st, full, dtw, na, nfp in results:
                    if st == "SAT":
                        ver = save_verified_hit(H, W, r, c, polys, full, f"B1A1_{fn[:12]}_a{na}", seen_hashes, max_cuts=21)
                        if ver: stats["new_21"] += 1
                if bn % 10 == 0 or ns > 0:
                    print(f"    [A1 {fn[:16]} {(time.time()-t_f0)/60:4.1f}m | b={bn} | U={fu} ?={fk}] last32: SAT={ns} U={nu} ?={nk_u} in {dt:.1f}s", flush=True)

        # Part A2 (20m): All 1-row merges (13x11 -> 12x11) & 1-col merges (13x11 -> 13x10) of sol22_17 (0H+0V!)
        print("\n--- Part A2 (20m): All 1-Row & 1-Col Merges of 0H+0V sol22_17 (13x11 -> 12x11 & 13x10, C <= 21!) ---", flush=True)
        d17 = json.load(open(os.path.join(REPO, "solutions", "22_cuts", "sol22_17_13x11_0H0V_def7c383990b.json")))
        H17, W17, r17, c17 = d17["H"], d17["W"], d17["r"], d17["c"]
        ps17 = enumerate_polys_zs(H17, W17, r17, c17, mode=1, max_c2_cells=5)
        by_c17 = {tuple(sorted(p[0])): k for k, p in enumerate(ps17)}
        ch17 = [by_c17[tuple(sorted(x["cells"]))] for x in d17["polys"]]

        merges = []
        for i in range(H17 - 1):
            if r17[i] + r17[i + 1] <= 9:
                rm = r17[:i] + [r17[i] + r17[i + 1]] + r17[i + 2:]
                merges.append((len(rm), W17, rm, c17, f"rm{i}_12x11"))
        for j in range(W17 - 1):
            if c17[j] + c17[j + 1] <= 9:
                cm = c17[:j] + [c17[j] + c17[j + 1]] + c17[j + 2:]
                merges.append((H17, len(cm), r17, cm, f"cm{j}_13x10"))

        print(f"Generated {len(merges)} 1-strip merges of sol22_17 (12x11 & 13x10)!", flush=True)
        # Warmup GPU
        _ = gpu_euler_walksat_v3(H17, W17, r17, c17, ps17, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

        for mi, (Hm, Wm, rm, cm, mtag) in enumerate(merges):
            if time.time() - t_start >= partA_sec:
                break
            psm = enumerate_polys_zs(Hm, Wm, rm, cm, mode=1, max_c2_cells=5)
            if compute_min_L(psm) >= 99:
                continue
            # First run 1 quick full-board exact 0H+0V CaDiCaL check (10s) + GPU v3 warm-started harvest!
            wch = map_parent_choice_to_child(H17, W17, r17, c17, ps17, ch17, Hm, Wm, rm, cm, psm)
            res = gpu_euler_walksat_v3(Hm, Wm, rm, cm, psm, target_cuts=21, batch_size=4096, n_sweeps=350, seed=mi * 37 + 5, top_k=10, cut_weight=7.0, swap_every=3, warm_choice=wch)
            if res["best_ov"] == 0 and res["best_cuts"] <= 21:
                ver = save_verified_hit(Hm, Wm, rm, cm, psm, res["best_choice"], f"B1A2G_{mtag}", seen_hashes, max_cuts=21)
                if ver: stats["new_21"] += 1
            if not res["top_replicas"]:
                continue
            jobs = [(Hm, Wm, psm, (), 15.0, mi * 1000)]  # full-board check too!
            seen_a = set()
            for ov, cu, ch in res["top_replicas"][:8]:
                for rad, mk in [(1, 16), (1, 14), (1, 12), (2, 14), (2, 12), (2, 10)]:
                    anc = extract_clean_anchors(Hm, Wm, psm, ch, relax_radius=rad, max_keep=mk)
                    if 8 <= len(anc) <= 18:
                        k = tuple(sorted(anc))
                        if k not in seen_a:
                            seen_a.add(k)
                            jobs.append((Hm, Wm, psm, anc, 15.0, mi * 1000 + len(jobs)))
            for _ in range(300):
                if len(jobs) >= 64: break
                ov, cu, ch = res["top_replicas"][int(rng.integers(0, len(res["top_replicas"])))]
                pa = extract_clean_anchors(Hm, Wm, psm, ch, relax_radius=1, max_keep=28)
                if len(pa) < 9: continue
                nk = int(rng.integers(9, min(16, len(pa)) + 1))
                anc = sorted(rng.choice(pa, size=nk, replace=False).tolist())
                k = tuple(anc)
                if k not in seen_a:
                    seen_a.add(k)
                    jobs.append((Hm, Wm, psm, anc, 15.0, mi * 1000 + 500 + len(jobs)))
            t0 = time.time()
            results = list(pool.map(_zs00_worker, jobs[:64]))
            dt = time.time() - t0
            ns = sum(1 for st, *_ in results if st == "SAT")
            nu = sum(1 for st, *_ in results if st == "UNSAT")
            nk_u = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["pA_cad"] += len(results); stats["pA_unsat"] += nu; stats["pA_unk"] += nk_u
            print(f"  [A2 {mi+1}/{len(merges)} {mtag} (np={len(psm)}, GPU ov={res['best_ov']}, cu={res['best_cuts']})] 0H0V Cad x{len(results)}: SAT={ns} U={nu} ?={nk_u} in {dt:.1f}s", flush=True)
            for st, full, dtw, na, nfp in results:
                if st == "SAT":
                    ver = save_verified_hit(Hm, Wm, rm, cm, psm, full, f"B1A2C_{mtag}_a{na}", seen_hashes, max_cuts=21)
                    if ver: stats["new_21"] += 1

        # ================= PART B (45m): GPU v3 + Sinz-Free 0H+0V CaDiCaL on Top 12x11 & 13x10 ov=2 Elites =================
        print("\n--- Part B (45m): GPU v3 + Sinz-Free 0H+0V CaDiCaL (free=34..40!) on Top 12x11 & 13x10 Elites ---", flush=True)
        elites = []
        seen_rc = set()
        for fn in ("v3_block6_leaderboard.json", "v3_block1_leaderboard.json", "v3_block2_leaderboard.json"):
            lp = os.path.join(SAT_DIR, "results", fn)
            if os.path.exists(lp):
                for e in json.load(open(lp)):
                    if (e["H"], e["W"]) in ((12, 11), (13, 10), (11, 12), (10, 13)):
                        k = (tuple(e["r"]), tuple(e["c"]))
                        if k not in seen_rc:
                            seen_rc.add(k)
                            elites.append(e)
        elites.sort(key=lambda e: (e["best_ov"] if e["best_cuts"] <= 21 else e["best_ov"] + 4, e["best_E"]))
        print(f"Loaded {len(elites)} distinct 12x11/13x10 elites (top ov={elites[0]['best_ov'] if elites else None})!", flush=True)

        for ei, e in enumerate(elites[:50]):
            if time.time() - t_start >= total_sec:
                break
            H, W, r, c = e["H"], e["W"], e["r"], e["c"]
            polys = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            if compute_min_L(polys) >= 99 or len(polys) > 20000:
                continue
            res = gpu_euler_walksat_v3(H, W, r, c, polys, target_cuts=21, batch_size=4096, n_sweeps=500, seed=ei * 53 + 19, top_k=10, cut_weight=7.0, swap_every=3)
            if res["best_ov"] == 0 and res["best_cuts"] <= 21:
                ver = save_verified_hit(H, W, r, c, polys, res["best_choice"], f"B1BG_{H}x{W}_{ei}", seen_hashes, max_cuts=21)
                if ver: stats["new_21"] += 1
            if not res["top_replicas"]:
                continue
            jobs = []
            seen_a = set()
            for ov, cu, ch in res["top_replicas"][:8]:
                for rad, mk in [(1, 16), (1, 14), (1, 12), (2, 14), (2, 12), (2, 10)]:
                    anc = extract_clean_anchors(H, W, polys, ch, relax_radius=rad, max_keep=mk)
                    if 8 <= len(anc) <= 18:
                        k = tuple(sorted(anc))
                        if k not in seen_a:
                            seen_a.add(k)
                            jobs.append((H, W, polys, anc, 15.0, ei * 1000 + len(jobs)))
            for _ in range(300):
                if len(jobs) >= 64: break
                ov, cu, ch = res["top_replicas"][int(rng.integers(0, len(res["top_replicas"])))]
                pa = extract_clean_anchors(H, W, polys, ch, relax_radius=1, max_keep=28)
                if len(pa) < 9: continue
                nk = int(rng.integers(9, min(16, len(pa)) + 1))
                anc = sorted(rng.choice(pa, size=nk, replace=False).tolist())
                k = tuple(anc)
                if k not in seen_a:
                    seen_a.add(k)
                    jobs.append((H, W, polys, anc, 15.0, ei * 1000 + 500 + len(jobs)))
            if not jobs: continue
            t0 = time.time()
            results = list(pool.map(_zs00_worker, jobs[:64]))
            dt = time.time() - t0
            ns = sum(1 for st, *_ in results if st == "SAT")
            nu = sum(1 for st, *_ in results if st == "UNSAT")
            nk_u = sum(1 for st, *_ in results if st == "UNKNOWN")
            stats["pB_grids"] += 1; stats["pB_cad"] += len(results); stats["pB_unsat"] += nu; stats["pB_unk"] += nk_u
            print(f"  [B {(time.time()-t_start)/60:5.1f}m | {ei+1}/50 {H}x{W} (np={len(polys)}, GPU ov={res['best_ov']}, cu={res['best_cuts']})] 0H0V Cad x{len(results)}: SAT={ns} U={nu} ?={nk_u} in {dt:.1f}s | c21={stats['new_21']}", flush=True)
            for st, full, dtw, na, nfp in results:
                if st == "SAT":
                    ver = save_verified_hit(H, W, r, c, polys, full, f"B1BC_{H}x{W}_{ei}_a{na}", seen_hashes, max_cuts=21)
                    if ver: stats["new_21"] += 1

    with open(os.path.join(OUT_DIR, "zs00_block1_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== 0H+0V Block 1 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
