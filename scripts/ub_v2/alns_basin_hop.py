"""Track 1/4 Engine: Anti-Stagnation ALNS + Tabu Cut-Killing + Hamming No-Good Basin-Hopping
+ Non-Cartesian Sub-Band Morphing (built on DirectHighsModel HiGHS 1.12 + General_Pool).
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
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from verify_grid import polys_to_grid35, grid35_to_induced, verify_grid35, save_verified_solution, POOL_DIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_all_diverse_seeds():
    """Load diverse elites across all 6 families (A-F) plus any new v2/pool solutions."""
    paths = []
    for pat in [
        os.path.join(POOL_DIR, "sol_*.json"),
        os.path.join(os.path.dirname(POOL_DIR), "new_families", "sol_*.json"),
        os.path.join(ROOT, "pool_famF", "elite_23_*.json"),
        os.path.join(ROOT, "pool_famF", "elite_24_*.json"),
        os.path.join(ROOT, "elite_pool", "elite_25_*.json"),
        os.path.join(ROOT, "elite_pool_dblpeak", "elite_25_*.json"),
        os.path.join(ROOT, "pool_evov3_fam4", "elite_25_*.json"),
        os.path.join(ROOT, "pool_evov3_28f0", "elite_25_*.json"),
        os.path.join(ROOT, "bh_sol_25_c13.json"),
    ]:
        paths.extend(glob.glob(pat))
    seeds = []
    seen_h = set()
    for p in sorted(paths):
        try:
            with open(p) as f:
                d = json.load(f)
            g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
            v = verify_grid35(g)
            if v["ok"] and v["hash"] not in seen_h:
                seen_h.add(v["hash"])
                seeds.append((v["cuts"], g, v["hash"], os.path.basename(p)))
        except Exception:
            continue
    seeds.sort(key=lambda x: x[0])
    return seeds


def grid_lns_step(grid, free_areas, rng, cut_cap=None, mode=2, forbid_prev=False, tlim=25.0):
    """Run one warm-started DirectHighs LNS move on `free_areas` of `grid`."""
    H, W, r, c, polys_cur = grid35_to_induced(grid)
    free_set = set(free_areas)
    fixed_cells = {}
    fixed_polys = []
    cur_free_polys = []
    for it in polys_cur:
        cl = tuple(sorted(it["cells"]))
        ar = it["area"]
        if ar in free_set:
            cur_free_polys.append((cl, ar))
        else:
            fixed_polys.append((cl, ar))
            for x in cl:
                fixed_cells[x] = ar

    free_cells = set(range(H * W)) - set(fixed_cells.keys())
    cands = enumerate_polys_zs(H, W, r, c, free_cells=free_cells, free_areas=sorted(free_set),
                               mode=mode, max_l_span=20, max_c2_cells=5)
    if not cands:
        return None
    pmap = {(tuple(sorted(cl)), a): idx for idx, (cl, a, _) in enumerate(cands)}
    ws_idx = [pmap[it] for it in cur_free_polys if it in pmap]
    if len(ws_idx) != len(cur_free_polys):
        ws_idx = None

    forbid = [(set(ws_idx), 4)] if (forbid_prev and ws_idx is not None) else None
    res = solve_grid_milp(
        H, W, cands,
        target_areas=sorted(free_set),
        formulation="flow_reflex",
        cut_cap=cut_cap,
        fixed_cells=fixed_cells,
        warm_start_indices=None if forbid_prev else ws_idx,
        forbid_polys_sets=forbid,
        feasibility_mode=False,
        stop_on_bound=cut_cap,
        time_limit=tlim,
        threads=1,
        seed=rng.randint(1, 10**9),
        mip_heuristic_effort=0.35,
    )
    if not res["feasible"] or len(res["chosen"]) != len(free_set):
        return None
    new_polys = fixed_polys + [(cands[k][0], cands[k][1]) for k in res["chosen"]]
    new_grid = polys_to_grid35(H, W, r, c, new_polys)
    ver = verify_grid35(new_grid)
    if not ver["ok"]:
        return None
    return new_grid, ver


def grid_morph_step(grid, rng, mode=2, tlim=30.0):
    """
    Morph a random interior grid coordinate by +/-1 (or merge/split two adjacent strips)
    and re-tile ONLY the affected regions with DirectHighs + General_Pool!
    """
    H, W, r, c, polys_cur = grid35_to_induced(grid)
    is_row = (rng.random() < 0.5)
    vec = list(r) if is_row else list(c)
    n = len(vec)
    op = rng.choice(["shift", "shift", "merge_band", "split_band"])

    if op == "shift" and n >= 3:
        idx = rng.randrange(n - 1)
        delta = rng.choice([-1, 1])
        if vec[idx] + delta < 1 or vec[idx + 1] - delta < 1:
            return None
        new_vec = list(vec)
        new_vec[idx] += delta
        new_vec[idx + 1] -= delta
        if is_row:
            r_new, c_new = new_vec, list(c)
            # Affected rows: idx, idx+1 (plus 1-2 neighbors for flexibility)
            lo = max(0, idx - 1); hi = min(H - 1, idx + 2)
            aff_rows = set(range(lo, hi + 1))
            # Unfreeze all regions touching aff_rows
            free_areas = {it["area"] for it in polys_cur if any((cl // W) in aff_rows for cl in it["cells"])}
        else:
            r_new, c_new = list(r), new_vec
            lo = max(0, idx - 1); hi = min(W - 1, idx + 2)
            aff_cols = set(range(lo, hi + 1))
            free_areas = {it["area"] for it in polys_cur if any((cl % W) in aff_cols for cl in it["cells"])}

        if len(free_areas) < 4 or len(free_areas) > 36:
            return None
        # Fixed polys stay at the exact same (i, j) macro-cell indices because r_new/c_new only changed inside aff!
        fixed_cells = {}
        fixed_polys = []
        for it in polys_cur:
            if it["area"] not in free_areas:
                fixed_polys.append((tuple(it["cells"]), it["area"]))
                for cl in it["cells"]:
                    fixed_cells[cl] = it["area"]
        # Sanity check: fixed polys must not touch changed indices (guaranteed since aff includes idx, idx+1)
        free_cells = set(range(H * W)) - set(fixed_cells.keys())
        cands = enumerate_polys_zs(H, W, r_new, c_new, free_cells=free_cells, free_areas=sorted(free_areas),
                                   mode=mode, max_l_span=20, max_c2_cells=5)
        if not cands:
            return None
        cur_cuts = verify_grid35(grid)["cuts"]
        res = solve_grid_milp(
            H, W, cands, target_areas=sorted(free_areas), formulation="flow_reflex",
            cut_cap=cur_cuts + 1, fixed_cells=fixed_cells,
            stop_on_bound=cur_cuts - 1, time_limit=tlim, threads=1,
            seed=rng.randint(1, 10**9), mip_heuristic_effort=0.35,
        )
        if not res["feasible"] or len(res["chosen"]) != len(free_areas):
            return None
        new_grid = polys_to_grid35(H, W, r_new, c_new, fixed_polys + [(cands[k][0], cands[k][1]) for k in res["chosen"]])
        ver = verify_grid35(new_grid)
        return (new_grid, ver) if ver["ok"] else None

    elif op == "merge_band" and n >= 9:
        # Merge two adjacent thin strips (sum <= 7) to reduce base = H+W-2 by 1!
        cands_idx = [i for i in range(n - 1) if vec[i] + vec[i + 1] <= 7]
        if not cands_idx:
            return None
        idx = rng.choice(cands_idx)
        new_vec = vec[:idx] + [vec[idx] + vec[idx + 1]] + vec[idx + 2:]
        if is_row:
            r_new, c_new = new_vec, list(c)
            Hn, Wn = len(r_new), len(c_new)
            lo = max(0, idx - 1); hi = min(H - 1, idx + 2)
            aff = set(range(lo, hi + 1))
            free_areas = {it["area"] for it in polys_cur if any((cl // W) in aff for cl in it["cells"])}
            if len(free_areas) > 36: return None
            # Remap fixed polys to new (Hn, Wn) cell indices
            fixed_cells, fixed_polys = {}, []
            for it in polys_cur:
                if it["area"] not in free_areas:
                    nc = []
                    for cl in it["cells"]:
                        i, j = divmod(cl, W)
                        ni = i if i < idx else i - 1
                        nc.append(ni * Wn + j)
                    fixed_polys.append((tuple(nc), it["area"]))
                    for x in nc: fixed_cells[x] = it["area"]
        else:
            r_new, c_new = list(r), new_vec
            Hn, Wn = len(r_new), len(c_new)
            lo = max(0, idx - 1); hi = min(W - 1, idx + 2)
            aff = set(range(lo, hi + 1))
            free_areas = {it["area"] for it in polys_cur if any((cl % W) in aff for cl in it["cells"])}
            if len(free_areas) > 36: return None
            fixed_cells, fixed_polys = {}, []
            for it in polys_cur:
                if it["area"] not in free_areas:
                    nc = []
                    for cl in it["cells"]:
                        i, j = divmod(cl, W)
                        nj = j if j < idx else j - 1
                        nc.append(i * Wn + nj)
                    fixed_polys.append((tuple(nc), it["area"]))
                    for x in nc: fixed_cells[x] = it["area"]
        free_cells = set(range(Hn * Wn)) - set(fixed_cells.keys())
        cands = enumerate_polys_zs(Hn, Wn, r_new, c_new, free_cells=free_cells, free_areas=sorted(free_areas),
                                   mode=mode, max_l_span=20, max_c2_cells=5)
        if not cands: return None
        cur_cuts = verify_grid35(grid)["cuts"]
        res = solve_grid_milp(
            Hn, Wn, cands, target_areas=sorted(free_areas), formulation="flow_reflex",
            cut_cap=cur_cuts + 1, fixed_cells=fixed_cells,
            stop_on_bound=cur_cuts - 1, time_limit=tlim, threads=1,
            seed=rng.randint(1, 10**9), mip_heuristic_effort=0.35,
        )
        if not res["feasible"] or len(res["chosen"]) != len(free_areas):
            return None
        new_grid = polys_to_grid35(Hn, Wn, r_new, c_new, fixed_polys + [(cands[k][0], cands[k][1]) for k in res["chosen"]])
        ver = verify_grid35(new_grid)
        return (new_grid, ver) if ver["ok"] else None
    return None


def alns_worker(args):
    worker_id, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    seeds = load_all_diverse_seeds()
    if not seeds:
        return
    # Workers 0..15 start on brand-new Family G (11x11) & Family H (13x9, L=7); workers 16..31 on A-F!
    new_fams = [s for s in seeds if "ff_c25_" in s[3]]
    if worker_id < 16 and new_fams:
        cur_cuts, cur_grid, cur_hash, cur_name = new_fams[worker_id % len(new_fams)]
    else:
        cur_cuts, cur_grid, cur_hash, cur_name = seeds[worker_id % len(seeds)]
    best_cuts = cur_cuts
    iters = 0

    while time.time() < t_end:
        iters += 1
        # Periodically reload pool to pick up any global breakthrough!
        if iters % 8 == 0:
            fresh = load_all_diverse_seeds()
            if fresh and fresh[0][0] < best_cuts:
                cur_cuts, cur_grid, cur_hash, cur_name = fresh[0]
                best_cuts = cur_cuts

        r_op = rng.random()
        out = None
        if r_op < 0.45:
            # Spatial box LNS (18..32 free regions) with General_Pool + Hamming escape
            y0 = rng.randrange(0, 22); y1 = min(35, y0 + rng.randint(12, 22))
            x0 = rng.randrange(0, 22); x1 = min(35, x0 + rng.randint(12, 22))
            free_a = sorted(set(int(v) for v in np.unique(cur_grid[y0:y1, x0:x1])))
            if 10 <= len(free_a) <= 32:
                out = grid_lns_step(cur_grid, free_a, rng, cut_cap=cur_cuts, mode=2,
                                    forbid_prev=(rng.random() < 0.5), tlim=25.0)
        elif r_op < 0.85:
            # Grid coordinate shift / band merge morph (escapes fixed-grid local optimum!)
            out = grid_morph_step(cur_grid, rng, mode=2, tlim=25.0)
        else:
            # Barrier-crossing Hamming kick (+1 cut slack, mandatory Delta >= 4)
            y0 = rng.randrange(0, 20); y1 = min(35, y0 + rng.randint(14, 24))
            x0 = rng.randrange(0, 20); x1 = min(35, x0 + rng.randint(14, 24))
            free_a = sorted(set(int(v) for v in np.unique(cur_grid[y0:y1, x0:x1])))
            if 12 <= len(free_a) <= 30:
                out = grid_lns_step(cur_grid, free_a, rng, cut_cap=cur_cuts + 1, mode=2,
                                    forbid_prev=True, tlim=20.0)

        if out is None:
            continue
        ng, nv = out
        nc = nv["cuts"]
        if nc <= 23:
            fpath, _ = save_verified_solution(ng, tag=f"alns_w{worker_id}")
            if nc <= 22:
                print(f"!!! ALNS CHAMPION BREAKTHROUGH [w{worker_id}]: {nc} cuts ({nv['h_cuts']}H+{nv['v_cuts']}V, X={nv['X']}, L={nv['L']}) -> {fpath}", flush=True)
            elif nc < best_cuts:
                print(f"[ALNS w{worker_id}] NEW 23-CUT ELITE ({nv['h_cuts']}H+{nv['v_cuts']}V, X={nv['X']}, L={nv['L']}) -> {os.path.basename(fpath)}", flush=True)
            cur_grid, cur_cuts, cur_hash = ng, nc, nv["hash"]
            best_cuts = min(best_cuts, nc)
        elif nc < cur_cuts or (nc == cur_cuts and nv["hash"] != cur_hash):
            if nc < best_cuts:
                best_cuts = nc
                print(f"[ALNS w{worker_id}] improved -> {nc} cuts ({nv['h_cuts']}H+{nv['v_cuts']}V)", flush=True)
            cur_grid, cur_cuts, cur_hash = ng, nc, nv["hash"]
        elif nc == cur_cuts + 1 and cur_cuts <= 24 and rng.random() < 0.25:
            # Accept +1 barrier kick to escape basin!
            cur_grid, cur_cuts, cur_hash = ng, nc, nv["hash"]


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 2700.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 13001
    seeds = load_all_diverse_seeds()
    print(f"Launching Block 3 ALNS + Grid-Morph + Band-Merge ({n_w} workers, {dur/60:.1f}m, {len(seeds)} seeds across A-F)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(alns_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    print("Block 3 ALNS done.", flush=True)
