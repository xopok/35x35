"""Hard-Cut (<=22 / <=21) EMD-to-Zero Two-Stage Polish Engine!
1. Runs Stage 1 Hard-Cut Pure Euler EMD MILP (C <= 22 or C <= 21) for 45-90s with warm-start
   to find ultra-low-EMD topologies (EMD <= 10, where ~42-46 of 49 areas already match {1..49}!).
2. Immediately runs Stage 2A (Topology-Preserving Grid-Width Repair) AND Stage 2B
   (Targeted Local Exact-Area LNS Polish around the 2-5 mismatched regions, freezing the
   distant exact regions and using General_Pool mode=2 to snap EMD -> 0 while keeping C <= target!).
3. Also saves every EMD <= 8 topology to v2/low_emd/ for cross-pollination!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import random
import time
from collections import Counter, deque
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from emd_repair import solve_hardcut_emd, repair_grid_widths
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution, V2_DIR, grid35_to_induced
from alns_basin_hop import load_all_diverse_seeds

LOW_EMD_DIR = os.path.join(V2_DIR, "low_emd")
os.makedirs(LOW_EMD_DIR, exist_ok=True)


def local_emd_to_zero_polish(H, W, r, c, chosen_cells, target_cuts, rng, n_tries=4):
    """
    Given a 49-face topology with C <= target_cuts and small EMD (>0):
    Find the mismatched faces (duplicate areas or >49), grow a neighborhood of 18-28 faces
    around them so that the FROZEN faces all have DISTINCT valid areas in 1..49,
    and solve the exact-area MILP on the neighborhood with General_Pool (mode=2) & C <= target_cuts!
    """
    # Compute face areas and cell->face map
    c2f = {}
    face_areas = []
    for f, cells in enumerate(chosen_cells):
        ar = sum(r[cl // W] * c[cl % W] for cl in cells)
        face_areas.append(ar)
        for cl in cells:
            c2f[cl] = f

    # Build face adjacency graph
    adj = [set() for _ in range(49)]
    for cl, f in c2f.items():
        i, j = divmod(cl, W)
        for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= ni < H and 0 <= nj < W:
                f2 = c2f[ni * W + nj]
                if f2 != f:
                    adj[f].add(f2)

    # Identify bad faces: any area > 49, or any duplicate area (keep 0 copies frozen, or keep 1 copy frozen)
    acnt = Counter(face_areas)
    bad_faces = set()
    for f, ar in enumerate(face_areas):
        if ar < 1 or ar > 49 or acnt[ar] > 1:
            bad_faces.add(f)
    if not bad_faces:
        return None  # Already exact!

    for attempt in range(n_tries):
        # For duplicate areas, optionally freeze 1 random copy if it's far from other bad faces
        must_free = set()
        by_a = {}
        for f, ar in enumerate(face_areas):
            by_a.setdefault(ar, []).append(f)
        for ar, flist in by_a.items():
            if ar < 1 or ar > 49:
                must_free.update(flist)
            elif len(flist) > 1:
                # Must free at least len(flist)-1 copies; pick which to keep frozen
                keep = rng.choice(flist) if attempt > 0 else None
                for f in flist:
                    if f != keep:
                        must_free.add(f)

        # BFS expand from must_free to target_size in [18..28]
        target_sz = rng.randint(18, 28)
        free_f = set(must_free)
        q = deque(list(must_free))
        while q and len(free_f) < target_sz:
            u = q.popleft()
            nbs = list(adj[u])
            rng.shuffle(nbs)
            for v in nbs:
                if v not in free_f:
                    free_f.add(v)
                    q.append(v)
                    if len(free_f) >= target_sz:
                        break
        if len(free_f) > 34:
            continue

        # Frozen faces all have distinct valid areas in 1..49!
        frozen_areas = {face_areas[f] for f in range(49) if f not in free_f}
        assert len(frozen_areas) == 49 - len(free_f), "Duplicate area in frozen set!"
        free_areas = sorted(set(range(1, 50)) - frozen_areas)

        fixed_cells = {}
        fixed_polys = []
        for f in range(49):
            if f not in free_f:
                ar = face_areas[f]
                fixed_polys.append((chosen_cells[f], ar))
                for cl in chosen_cells[f]:
                    fixed_cells[cl] = ar

        free_cells = set(range(H * W)) - set(fixed_cells.keys())
        cands = enumerate_polys_zs(H, W, r, c, free_cells=free_cells, free_areas=free_areas,
                                   mode=2, max_l_span=20, max_c2_cells=5)
        if len(set(a for _, a, _ in cands)) < len(free_areas):
            continue

        res = solve_grid_milp(
            H, W, cands, target_areas=free_areas,
            formulation="flow_reflex", cut_cap=target_cuts,
            fixed_cells=fixed_cells, feasibility_mode=True,
            stop_on_bound=target_cuts, time_limit=20.0,
            threads=1, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.40,
        )
        if res["feasible"] and len(res["chosen"]) == len(free_areas):
            full_polys = fixed_polys + [(cands[k][0], cands[k][1]) for k in res["chosen"]]
            grid = polys_to_grid35(H, W, r, c, full_polys)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= target_cuts:
                return grid, ver
    return None


def emd_polish_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    seeds = load_all_diverse_seeds()
    rnd = 0
    while time.time() < t_end:
        rnd += 1
        _, g, _, name = seeds[(wid + rnd) % len(seeds)]
        H, W, r, c, _ = grid35_to_induced(g)
        # Optionally mutate 1-2 strip widths to explore neighboring grids
        if rnd > 1 and rng.random() < 0.7:
            for _ in range(rng.choice([1, 2])):
                vec = r if rng.random() < 0.5 else c
                i = rng.randrange(len(vec)); j = rng.randrange(len(vec))
                if i != j and vec[i] > 1 and vec[j] < 7:
                    vec[i] -= 1; vec[j] += 1
        target_c = 22 if (wid % 3 != 2) else 21
        mode = 1 if (rnd % 2 == 0) else 0
        s1 = solve_hardcut_emd(H, W, r, c, target_cuts=target_c, mode=mode,
                               time_limit=60.0, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.40)
        if not s1["feasible"]:
            continue
        emd1 = int(round(s1["emd"]))
        chosen = s1["chosen_cells"]
        print(f"[EMD-P w{wid} r{rnd}] {H}x{W} target<={target_c} m={mode} EMD={emd1} ({s1['elapsed']:.1f}s)", flush=True)

        if emd1 == 0:
            polys_out = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in chosen]
            grid = polys_to_grid35(H, W, r, c, polys_out)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= target_c:
                fpath, _ = save_verified_solution(grid, tag=f"emdp_w{wid}")
                print(f"!!! EMD-P DIRECT BREAKTHROUGH [w{wid}]: {ver['cuts']} cuts -> {fpath}", flush=True)
                continue

        # Stage 2A: Grid-width repair
        emd2, r2, c2 = repair_grid_widths(H, W, r, c, chosen, n_steps=40000, seed=rng.randint(1, 10**9))
        if emd2 == 0:
            polys_out = [(cl, sum(r2[x // W] * c2[x % W] for x in cl)) for cl in chosen]
            grid = polys_to_grid35(H, W, r2, c2, polys_out)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= target_c:
                fpath, _ = save_verified_solution(grid, tag=f"emdp_rep_w{wid}")
                print(f"!!! EMD-P REPAIR BREAKTHROUGH [w{wid}]: {ver['cuts']} cuts -> {fpath}", flush=True)
                continue

        # Stage 2B: Targeted Local Exact-Area LNS Polish around the mismatched faces!
        if min(emd1, emd2) <= 12:
            r_use, c_use = (r2, c2) if emd2 < emd1 else (r, c)
            best_e = min(emd1, emd2)
            if best_e <= 8:
                fn = os.path.join(LOW_EMD_DIR, f"emd{best_e}_c{target_c}_{H}x{W}_w{wid}_r{rnd}.json")
                with open(fn, "w") as f:
                    json.dump({"H": H, "W": W, "r": r_use, "c": c_use, "emd": best_e,
                               "target_cuts": target_c, "chosen_cells": [list(cl) for cl in chosen]}, f)
            pol = local_emd_to_zero_polish(H, W, r_use, c_use, chosen, target_c, rng, n_tries=5)
            if pol is not None:
                grid, ver = pol
                fpath, _ = save_verified_solution(grid, tag=f"emdp_lns_w{wid}")
                print(f"!!! EMD-P LOCAL-LNS BREAKTHROUGH [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)


if __name__ == "__main__":
    dur = float(os.sys.argv[1]) if len(os.sys.argv) > 1 else 3600.0
    n_w = int(os.sys.argv[2]) if len(os.sys.argv) > 2 else 4
    seed0 = int(os.sys.argv[3]) if len(os.sys.argv) > 3 else 7700
    print(f"Launching EMD-to-Zero Polish ({n_w} workers, {dur/3600:.2f}h)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(emd_polish_worker, [(i, dur, seed0 + i) for i in range(n_w)])
