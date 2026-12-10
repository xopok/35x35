"""v3 Block 6 (5.5 hours — Final 24h Block):
  Phase 1 (90m): 32-Core CaDiCaL 3.1.0 Pure-Euler LNS (C <= 21) directly on our 3 BRAND-NEW
    verified 22-cut champions from Block 5:
      - c41aa60d5966 (13x9, 0H+2V splits, X=34, L=8 — broke L=9!)
      - 5f24aa4636cd (12x10, 1H+1V splits, X=35, L=9)
      - a3b4b78df9d1 (12x10, 1H+1V splits, X=35, L=9)
  Phase 2 (4h): Warm-Start GPU PAWS+PT v3 (C <= 21, cut_weight=7.0, mode=2 max_c2=5..6)
    evolving from ALL 4 unique 22-cut champions (especially the new L=8 13x9 and 1H+1V 12x10
    families!), warm-starting mutated children directly from their exact ov=0 C=22 tilings!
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
OUT_DIR = os.path.join(SAT_DIR, "results")
CHAMP_DIR = os.path.join(SAT_DIR, "champions")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from euler_sat_encoder import encode_window_pure_euler_sat, solve_cadical
from gpu_euler_search_v3 import gpu_euler_walksat_v3, map_parent_choice_to_child, compute_min_L


def _cadical_worker(args):
    H, W, polys, anchors, target_cuts, time_limit, seed = args
    cnf, fp, _, _ = encode_window_pure_euler_sat(
        H, W, polys, fixed_poly_indices=anchors, target_cuts=target_cuts
    )
    if cnf is None:
        return "UNSAT", [], 0.0, len(anchors), 0
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=time_limit, seed=seed)
    if st == "SAT":
        full = list(anchors) + [fp[i] for i in ch]
        return "SAT", full, dt, len(anchors), len(fp)
    return st, [], dt, len(anchors), len(fp)


def load_unique_champions():
    by_hash = {}
    for p in sorted(glob.glob(os.path.join(CHAMP_DIR, "*.json"))):
        try:
            d = json.load(open(p))
            h = d.get("hash")
            if h and h not in by_hash:
                by_hash[h] = (p, d)
        except Exception:
            pass
    return by_hash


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
    elif op < 0.24 and len(r2) + len(c2) <= 23:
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
    total_sec = int(os.environ.get("BLOCK_SECONDS", str(int(5.5 * 3600))))
    phase1_sec = int(os.environ.get("PHASE1_SECONDS", str(90 * 60)))
    target_cuts = int(os.environ.get("TARGET_CUTS", "21"))
    n_workers = int(os.environ.get("N_WORKERS", "32"))
    rng = np.random.default_rng(20261226)

    champs_map = load_unique_champions()
    seen_hashes = set(champs_map.keys())
    print(f"=== v3 Block 6 (5.5h): Phase1 CaDiCaL LNS on New 22-Cut Families (90m) + Phase2 Warm-Start GPU v3 C<={target_cuts} (4h) ===", flush=True)
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | Unique 22-cut champions loaded: {len(champs_map)}", flush=True)

    # Focus Phase 1 LNS on the 3 NEW champions (not ca36247c73c1 which already had 4,800 LNS windows in Block C!)
    new_champs = [(h, p, d) for h, (p, d) in champs_map.items() if h != "ca36247c73c1"]
    all_champ_states = []
    for h, (p, d) in champs_map.items():
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        ps = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        by_c = {tuple(sorted(x[0])): k for k, x in enumerate(ps)}
        ch = [by_c[tuple(sorted(item["cells"]))] for item in d["polys"] if tuple(sorted(item["cells"])) in by_c]
        if len(ch) == 49:
            all_champ_states.append({"hash": h, "H": H, "W": W, "r": r, "c": c, "polys": ps, "choice": ch, "L": d.get("L", 9)})

    stats = {
        "p1_cad_total": 0, "p1_unsat": 0, "p1_unk": 0,
        "p2_grids": 0, "p2_ov2_hits": 0, "p2_swap_hits": 0,
        "new_22": 0, "new_21": 0, "p2_by_shape_best_ov21": {},
    }

    # ================= PHASE 1: 32-Core CaDiCaL Pure-Euler LNS on the 3 NEW 22-Cut Champions =================
    if new_champs:
        per_champ_sec = phase1_sec / len(new_champs)
        print(f"\n--- Phase 1 ({phase1_sec/60:.0f}m): 32-Core CaDiCaL LNS on {len(new_champs)} NEW 22-Cut Champions ({per_champ_sec/60:.0f}m each) ---", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for ci, (h, p, d) in enumerate(new_champs):
                H, W, r, c = d["H"], d["W"], d["r"], d["c"]
                polys_c = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
                by_cells = {tuple(sorted(x[0])): k for k, x in enumerate(polys_c)}
                champ_idx = [by_cells[tuple(sorted(item["cells"]))] for item in d["polys"] if tuple(sorted(item["cells"])) in by_cells]
                print(f"  [LNS #{ci+1}/{len(new_champs)}] hash={h} ({H}x{W}, L={d.get('L')}, np={len(polys_c)}, matched={len(champ_idx)}/49)", flush=True)
                if len(champ_idx) < 49:
                    continue

                centroids = []
                for pk in champ_idx:
                    cells = polys_c[pk][0]
                    centroids.append((sum(cl // W for cl in cells) / len(cells), sum(cl % W for cl in cells) / len(cells)))

                t_c0 = time.time()
                batch_n = 0
                c_uns = 0; c_unk = 0
                while time.time() - t_c0 < per_champ_sec and time.time() - t_start < phase1_sec:
                    batch_n += 1
                    jobs = []
                    for j in range(n_workers):
                        mp = j % 3
                        if mp == 0:
                            cy, cx = rng.uniform(1.0, H - 2.0), rng.uniform(1.0, W - 2.0)
                            dists = [((centroids[i][0] - cy) ** 2 + (centroids[i][1] - cx) ** 2, champ_idx[i]) for i in range(49)]
                            dists.sort(reverse=True)
                            nk = int(rng.integers(15, 24))
                            anc = [pk for _, pk in dists[:nk]]
                        elif mp == 1:
                            side = int(rng.integers(0, 4))
                            order = sorted(range(49), key=lambda i: centroids[i][0] if side == 0 else (-centroids[i][0] if side == 1 else (centroids[i][1] if side == 2 else -centroids[i][1])))
                            nk = int(rng.integers(15, 24))
                            sub = order[:min(49, nk + 4)]
                            anc = [champ_idx[i] for i in rng.choice(sub, size=nk, replace=False)]
                        else:
                            nk = int(rng.integers(14, 22))
                            anc = rng.choice(champ_idx, size=nk, replace=False).tolist()
                        jobs.append((H, W, polys_c, anc, target_cuts, 14.0, ci * 100000 + batch_n * 100 + j))

                    t0 = time.time()
                    results = list(pool.map(_cadical_worker, jobs))
                    dt = time.time() - t0
                    n_sat = sum(1 for st, *_ in results if st == "SAT")
                    n_uns = sum(1 for st, *_ in results if st == "UNSAT")
                    n_unk = sum(1 for st, *_ in results if st == "UNKNOWN")
                    stats["p1_cad_total"] += len(results)
                    stats["p1_unsat"] += n_uns
                    stats["p1_unk"] += n_unk
                    c_uns += n_uns; c_unk += n_unk

                    for st, full, dt_w, n_anc, n_fp in results:
                        if st == "SAT":
                            ver = save_unique_champion(H, W, r, c, polys_c, full, f"v3B6LNS_{h[:6]}_a{n_anc}", seen_hashes, max_cuts=target_cuts)
                            if ver:
                                stats["new_21"] += 1
                                target_cuts = min(target_cuts, ver["cuts"] - 1)
                                print(f">>> LOWERING TARGET TO C <= {target_cuts}!", flush=True)

                    if batch_n % 10 == 0 or n_sat > 0:
                        print(f"    [LNS {h[:6]} {(time.time()-t_c0)/60:4.1f}m | b={batch_n} | U={c_uns} ?={c_unk}] last32: SAT={n_sat} U={n_uns} ?={n_unk} in {dt:.1f}s", flush=True)

    # ================= PHASE 2: Warm-Start GPU PAWS+PT v3 (C <= 21) from ALL 4 22-Cut Champions =================
    print(f"\n--- Phase 2 ({(total_sec-(time.time()-t_start))/60:.0f}m): Warm-Start GPU v3 Push (C <= {target_cuts}) from All {len(all_champ_states)} 22-Cut Champions ---", flush=True)
    # Warmup GPU
    st0 = all_champ_states[0]
    _ = gpu_euler_walksat_v3(st0["H"], st0["W"], st0["r"], st0["c"], st0["polys"], target_cuts=target_cuts, batch_size=512, n_sweeps=5, seed=0)

    seen_grids = set()
    leaderboard = []
    elite_states = {}
    for st in all_champ_states:
        k = (tuple(st["r"]), tuple(st["c"]))
        elite_states[k] = st

    # Build initial queue: all 4 champions + 40 1-step mutations of the new L=8 13x9 and 12x10 champions!
    init_queue = []
    for st in all_champ_states:
        init_queue.append((st["H"], st["W"], st["r"], st["c"], f"c22_{st['hash'][:6]}_L{st['L']}", st))
        seen_grids.add((tuple(st["r"]), tuple(st["c"])))
    for st in all_champ_states:
        n_m = 16 if st["hash"] != "ca36247c73c1" else 6
        for mi in range(n_m):
            rm, cm = mutate_grid(st["r"], st["c"], rng)
            k = (tuple(rm), tuple(cm))
            if k not in seen_grids:
                seen_grids.add(k)
                init_queue.append((len(rm), len(cm), rm, cm, f"m_{st['hash'][:6]}_{mi}", st))

    gi = 0
    while time.time() - t_start < total_sec:
        if gi < len(init_queue):
            H, W, r, c, tag, parent_st = init_queue[gi]
        else:
            parents = select_diverse_parents(leaderboard, max_parents=45, max_per_sig=3)
            if parents and rng.random() < 0.80:
                pe = parents[int(rng.integers(0, len(parents)))]
                r, c = mutate_grid(pe["r"], pe["c"], rng)
                H, W = len(r), len(c)
                tag = f"f6_{H}x{W}_g{gi}"
                parent_st = elite_states.get((tuple(pe["r"]), tuple(pe["c"])), all_champ_states[int(rng.integers(0, len(all_champ_states)))])
            else:
                st = all_champ_states[int(rng.integers(0, len(all_champ_states)))]
                r, c = mutate_grid(st["r"], st["c"], rng)
                r, c = mutate_grid(r, c, rng)
                H, W = len(r), len(c)
                tag = f"j6_{H}x{W}_g{gi}"
                parent_st = st
            k = (tuple(r), tuple(c))
            if k in seen_grids:
                gi += 1
                continue
            seen_grids.add(k)
        gi += 1

        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        L_min = compute_min_L(polys)
        if L_min >= 99 or len(polys) > 20000:
            continue

        wch = map_parent_choice_to_child(
            parent_st["H"], parent_st["W"], parent_st["r"], parent_st["c"],
            parent_st["polys"], parent_st["choice"], H, W, r, c, polys
        )

        res = gpu_euler_walksat_v3(
            H, W, r, c, polys, target_cuts=target_cuts, batch_size=4096,
            n_sweeps=220, seed=gi * 43 + 17, top_k=6, cut_weight=7.0,
            swap_every=4, beam_k=6, warm_choice=wch
        )
        stats["p2_swap_hits"] += res["swap_hits"]

        if res["best_ov"] == 0 and res["best_cuts"] <= 22:
            ver = save_unique_champion(H, W, r, c, polys, res["best_choice"], f"v3B6S_{tag}", seen_hashes, max_cuts=22)
            if ver:
                if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                else: stats["new_22"] += 1

        if res["best_E"] <= 6.5 and time.time() - t_start < total_sec:
            p_deep = polys
            w_deep = res["best_choice"]
            n_sw = 1100 if res["best_E"] <= 4.5 else 700
            if res["best_E"] <= 4.5:
                p6 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=6)
                if compute_min_L(p6) < 99 and len(p6) <= 22000:
                    w_deep = map_parent_choice_to_child(H, W, r, c, polys, res["best_choice"], H, W, r, c, p6)
                    p_deep = p6
            res2 = gpu_euler_walksat_v3(
                H, W, r, c, p_deep, target_cuts=target_cuts, batch_size=4096,
                n_sweeps=n_sw, seed=gi * 89 + 6001, top_k=6, cut_weight=7.0,
                swap_every=3, beam_k=6, warm_choice=w_deep
            )
            stats["p2_swap_hits"] += res2["swap_hits"]
            if res2["best_E"] < res["best_E"]:
                res = res2; polys = p_deep
            if res2["best_ov"] == 0 and res2["best_cuts"] <= 22:
                ver = save_unique_champion(H, W, r, c, p_deep, res2["best_choice"], f"v3B6D_{tag}", seen_hashes, max_cuts=22)
                if ver:
                    if ver["cuts"] <= 21: stats["new_21"] += 1; target_cuts = min(target_cuts, ver["cuts"] - 1)
                    else: stats["new_22"] += 1

        stats["p2_grids"] += 1
        sh = f"{H}x{W}"
        if res["best_cuts"] <= 21:
            ov = int(res["best_ov"])
            if ov <= 2: stats["p2_ov2_hits"] += 1
            if sh not in stats["p2_by_shape_best_ov21"] or ov < stats["p2_by_shape_best_ov21"][sh]:
                stats["p2_by_shape_best_ov21"][sh] = ov

        leaderboard.append({
            "H": H, "W": W, "r": r, "c": c, "tag": tag, "n_p": len(polys), "L_min": L_min,
            "best_E": round(float(res["best_E"]), 2), "best_ov": int(res["best_ov"]), "best_cuts": int(res["best_cuts"]),
        })
        leaderboard.sort(key=lambda x: (x["best_E"], x["best_ov"], x["best_cuts"]))
        leaderboard = leaderboard[:250]

        if res["best_E"] <= 10.0 and res["best_choice"] is not None:
            elite_states[(tuple(r), tuple(c))] = {"H": H, "W": W, "r": r, "c": c, "polys": polys, "choice": res["best_choice"]}
            if len(elite_states) > 120:
                keep = {(tuple(e["r"]), tuple(e["c"])) for e in leaderboard[:100]}
                for ko in list(elite_states.keys()):
                    if ko not in keep: del elite_states[ko]

        if gi % 25 == 0 or res["best_E"] <= 4.5:
            top3 = [(e["tag"], e["best_E"], e["best_ov"], e["best_cuts"]) for e in leaderboard[:3]]
            print(f"[P2 {(time.time()-t_start)/60:5.1f}m | g={gi} | ov2={stats['p2_ov2_hits']} c22={stats['new_22']} c21={stats['new_21']}] last={tag} E={res['best_E']:.1f}(ov={res['best_ov']},cu={res['best_cuts']}) | top3={top3}", flush=True)
            with open(os.path.join(OUT_DIR, "v3_block6_leaderboard.json"), "w") as f:
                json.dump(leaderboard, f, indent=2)
            with open(os.path.join(OUT_DIR, "v3_block6_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    with open(os.path.join(OUT_DIR, "v3_block6_leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(OUT_DIR, "v3_block6_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== v3 Block 6 Complete in {(time.time()-t_start)/60:.1f}m | stats={json.dumps(stats)} ===", flush=True)


if __name__ == "__main__":
    main()
