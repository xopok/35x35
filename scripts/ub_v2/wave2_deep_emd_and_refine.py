"""Wave 2 Heavy-Artillery Engine:
Warm-Started Deep Hard-Cut EMD (4 -> 2 -> 0) with 1-Unit Surgical Grid Refinement!

Takes every low-EMD (EMD <= 6) C <= 21/22 topology in v2/low_emd/, and attacks it with:
  1. Direct warm-started Deep Hard-Cut EMD (General_Pool mode=2, 180-300s, threads=1 or 4)
     starting at primal EMD = 4 at node 0!
  2. 1-Unit Surgical Grid Refinement: splits ONE row or column touching the mismatched faces
     (e.g., w -> [1, w-1] or [w-1, 1]), lifting the exact same 49-face topology into the refined
     grid as a valid warm-start (STILL C <= 22, STILL EMD = 4!), giving HiGHS exact +/-1 unit
     surgical slivers right through the mismatched faces!
  3. Focused Semi-Local EMD-to-Zero on the refined grid (unfreezing 26-36 faces around the
     mismatched regions, keeping C <= target_cuts HARD, driving EMD 4 -> 0 in 30-90s!).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import json
import multiprocessing as mp
import random
import time
from collections import Counter, deque
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from emd_repair import solve_hardcut_emd
from highs_direct import solve_grid_milp
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution, V2_DIR

LOW_EMD_DIR = os.path.join(V2_DIR, "low_emd")


def refine_grid_and_lift_topology(H, W, r, c, chosen_cells, is_row, idx, split_a):
    """
    Split row `idx` (or col `idx`) of width `w = vec[idx]` into `(split_a, w - split_a)`,
    and lift every face's cell list cleanly into the refined (H+1)xW or Hx(W+1) grid!
    Preserves ALL 49 face areas AND the exact cut count 100% identically!
    """
    if is_row:
        w = r[idx]
        assert 1 <= split_a < w
        r_new = r[:idx] + [split_a, w - split_a] + r[idx + 1:]
        c_new = list(c)
        Hn, Wn = H + 1, W
        new_cells = []
        for cells in chosen_cells:
            nc = []
            for cl in cells:
                i, j = divmod(cl, W)
                if i < idx:
                    nc.append(i * Wn + j)
                elif i == idx:
                    nc.append(i * Wn + j)
                    nc.append((i + 1) * Wn + j)
                else:
                    nc.append((i + 1) * Wn + j)
            new_cells.append(tuple(sorted(nc)))
        return Hn, Wn, r_new, c_new, new_cells
    else:
        w = c[idx]
        assert 1 <= split_a < w
        r_new = list(r)
        c_new = c[:idx] + [split_a, w - split_a] + c[idx + 1:]
        Hn, Wn = H, W + 1
        new_cells = []
        for cells in chosen_cells:
            nc = []
            for cl in cells:
                i, j = divmod(cl, W)
                if j < idx:
                    nc.append(i * Wn + j)
                elif j == idx:
                    nc.append(i * Wn + j)
                    nc.append(i * Wn + (j + 1))
                else:
                    nc.append(i * Wn + (j + 1))
            new_cells.append(tuple(sorted(nc)))
        return Hn, Wn, r_new, c_new, new_cells


def find_mismatched_rows_cols(H, W, r, c, chosen_cells):
    """Return lists of rows and cols (with width >= 2) touched by duplicate or >49 faces."""
    areas = [sum(r[cl // W] * c[cl % W] for cl in cells) for cells in chosen_cells]
    cnt = Counter(areas)
    bad_rows, bad_cols = set(), set()
    for cells, ar in zip(chosen_cells, areas):
        if ar > 49 or cnt[ar] > 1:
            for cl in cells:
                i, j = divmod(cl, W)
                if r[i] >= 2: bad_rows.add(i)
                if c[j] >= 2: bad_cols.add(j)
    return sorted(bad_rows), sorted(bad_cols)


def semi_local_exact_on_refined(H, W, r, c, chosen_cells, target_cuts, rng, n_free_target=28, tlim=45.0):
    """
    On a refined grid holding a valid C <= target_cuts topology with small EMD:
    Freeze 49 - n_free_target distant exact faces, and solve EXACT {1..49} cover
    on the remaining faces with General_Pool (mode=2) and C <= target_cuts HARD!
    """
    c2f = {}
    face_areas = []
    for f, cells in enumerate(chosen_cells):
        ar = sum(r[cl // W] * c[cl % W] for cl in cells)
        face_areas.append(ar)
        for cl in cells:
            c2f[cl] = f

    adj = [set() for _ in range(49)]
    for cl, f in c2f.items():
        i, j = divmod(cl, W)
        for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= ni < H and 0 <= nj < W:
                f2 = c2f[ni * W + nj]
                if f2 != f:
                    adj[f].add(f2)

    by_a = {}
    for f, ar in enumerate(face_areas):
        by_a.setdefault(ar, []).append(f)
    must_free = set()
    for ar, flist in by_a.items():
        if ar < 1 or ar > 49:
            must_free.update(flist)
        elif len(flist) > 1:
            keep = rng.choice(flist)
            for f in flist:
                if f != keep:
                    must_free.add(f)

    free_f = set(must_free)
    q = deque(list(must_free))
    while q and len(free_f) < n_free_target:
        u = q.popleft()
        nbs = list(adj[u])
        rng.shuffle(nbs)
        for v in nbs:
            if v not in free_f:
                free_f.add(v)
                q.append(v)
                if len(free_f) >= n_free_target:
                    break

    frozen_areas = {face_areas[f] for f in range(49) if f not in free_f}
    if len(frozen_areas) != 49 - len(free_f):
        return None
    free_areas = sorted(set(range(1, 50)) - frozen_areas)

    fixed_cells, fixed_polys = {}, []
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
        return None

    res = solve_grid_milp(
        H, W, cands, target_areas=free_areas,
        formulation="flow_reflex", cut_cap=target_cuts,
        fixed_cells=fixed_cells, feasibility_mode=True,
        stop_on_bound=target_cuts, time_limit=tlim,
        threads=1, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.40,
    )
    if res["feasible"] and len(res["chosen"]) == len(free_areas):
        full_polys = fixed_polys + [(cands[k][0], cands[k][1]) for k in res["chosen"]]
        grid = polys_to_grid35(H, W, r, c, full_polys)
        ver = verify_grid35(grid)
        if ver["ok"] and ver["cuts"] <= target_cuts:
            return grid, ver
    return None


def deep_emd_refine_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    rnd = 0

    while time.time() < t_end:
        rnd += 1
        # Reload best low_emd files (prioritize emd4, then emd6)
        files4 = sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd4_*.json")))
        files6 = sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd6_*.json")))
        pool = files4 * 4 + files6
        if not pool:
            time.sleep(5.0)
            continue
        fp = rng.choice(pool)
        with open(fp) as f:
            d = json.load(f)
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        tc = int(d["target_cuts"])
        chosen = [tuple(cl) for cl in d["chosen_cells"]]
        e0 = int(d["emd"])

        # Decide: 1-unit surgical grid refinement (70%) vs direct full-board warm-start (30%)
        if rng.random() < 0.70 and H * W <= 125:
            bad_r, bad_c = find_mismatched_rows_cols(H, W, r, c, chosen)
            opts = [(True, i) for i in bad_r] + [(False, j) for j in bad_c]
            if not opts:
                continue
            is_row, idx = rng.choice(opts)
            w = r[idx] if is_row else c[idx]
            split_a = rng.choice([1, w - 1]) if w >= 2 else 1
            Hn, Wn, rn, cn, lifted = refine_grid_and_lift_topology(H, W, r, c, chosen, is_row, idx, split_a)

            # First try fast semi-local exact-area solve on the refined grid (24-32 free faces, 35s!)
            pol = semi_local_exact_on_refined(Hn, Wn, rn, cn, lifted, tc, rng,
                                              n_free_target=rng.randint(24, 32), tlim=35.0)
            if pol is not None:
                grid, ver = pol
                fpath, _ = save_verified_solution(grid, tag=f"ref_lns_c{ver['cuts']}_w{wid}")
                print(f"!!! REFINED-LNS BREAKTHROUGH [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                continue

            # Second: full-board warm-started Hard-Cut EMD on refined grid (mode=1, 90s)!
            s1 = solve_hardcut_emd(Hn, Wn, rn, cn, target_cuts=tc, mode=1,
                                   warm_start_cells=lifted, time_limit=90.0,
                                   seed=rng.randint(1, 10**9), mip_heuristic_effort=0.45)
            if s1["feasible"]:
                ne = int(round(s1["emd"]))
                if ne < e0:
                    print(f"[RefEMD w{wid}] {os.path.basename(fp)} -> {Hn}x{Wn} c<={tc}: EMD {e0} -> {ne} ({s1['elapsed']:.1f}s)!", flush=True)
                    if ne == 0:
                        po = [(cl, sum(rn[x // Wn] * cn[x % Wn] for x in cl)) for cl in s1["chosen_cells"]]
                        grid = polys_to_grid35(Hn, Wn, rn, cn, po)
                        ver = verify_grid35(grid)
                        if ver["ok"] and ver["cuts"] <= tc:
                            fpath, _ = save_verified_solution(grid, tag=f"ref_emd_c{ver['cuts']}_w{wid}")
                            print(f"!!! REFINED-EMD BREAKTHROUGH [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) -> {fpath}", flush=True)
                    elif ne <= 4:
                        fn = os.path.join(LOW_EMD_DIR, f"emd{ne}_c{tc}_{Hn}x{Wn}_refw{wid}_r{rnd}.json")
                        with open(fn, "w") as f:
                            json.dump({"H": Hn, "W": Wn, "r": rn, "c": cn, "emd": ne,
                                       "target_cuts": tc, "chosen_cells": [list(cl) for cl in s1["chosen_cells"]]}, f)
        else:
            # Direct full-board warm-started Deep Hard-Cut EMD with General_Pool (mode=2, 150s)!
            s1 = solve_hardcut_emd(H, W, r, c, target_cuts=tc, mode=2,
                                   warm_start_cells=chosen, time_limit=150.0,
                                   seed=rng.randint(1, 10**9), mip_heuristic_effort=0.45)
            if s1["feasible"]:
                ne = int(round(s1["emd"]))
                if ne < e0:
                    print(f"[DeepEMD w{wid}] {os.path.basename(fp)} c<={tc} mode=2: EMD {e0} -> {ne} ({s1['elapsed']:.1f}s)!", flush=True)
                    if ne == 0:
                        po = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in s1["chosen_cells"]]
                        grid = polys_to_grid35(H, W, r, c, po)
                        ver = verify_grid35(grid)
                        if ver["ok"] and ver["cuts"] <= tc:
                            fpath, _ = save_verified_solution(grid, tag=f"deep_emd_c{ver['cuts']}_w{wid}")
                            print(f"!!! DEEP-EMD BREAKTHROUGH [w{wid}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V) -> {fpath}", flush=True)
                    elif ne <= 4:
                        fn = os.path.join(LOW_EMD_DIR, f"emd{ne}_c{tc}_{H}x{W}_dw{wid}_r{rnd}.json")
                        with open(fn, "w") as f:
                            json.dump({"H": H, "W": W, "r": r, "c": c, "emd": ne,
                                       "target_cuts": tc, "chosen_cells": [list(cl) for cl in s1["chosen_cells"]]}, f)


if __name__ == "__main__":
    dur = float(os.sys.argv[1]) if len(os.sys.argv) > 1 else 14400.0
    n_w = int(os.sys.argv[2]) if len(os.sys.argv) > 2 else 12
    seed0 = int(os.sys.argv[3]) if len(os.sys.argv) > 3 else 9100
    print(f"Launching Wave 2 Deep-EMD + 1-Unit Surgical Refinement ({n_w} workers, {dur/3600:.2f}h)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(deep_emd_refine_worker, [(i, dur, seed0 + i) for i in range(n_w)])
