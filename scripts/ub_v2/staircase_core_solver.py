"""Track 4 Engine B: Asymmetric Zero-Duplicate Staircase Core + Decoupled 23-Region Remainder!
Locks R = (1, 7, 8, 9, 10) x C = (1, 2, 3, 4, 5, 6) -> 26 distinct rectangles, 0 duplicates,
10 cuts (4H+6V), X=18 crossings already locked!
Discretizes ONLY the 694-area staircase remainder (x in [6..35], y in [0..35] minus locked core)
with independent (r_rem, c_rem) pinned to the 2 shared H-steps (y=16, 25) and 2 shared V-steps
(x=15, 21), so those 4 lines merge with the core at 0 extra cuts!
Targets K = 20, 21, 22 directly on a tiny ~45-60 cell exact MILP!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import random
import time
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from verify_grid import verify_grid35, save_verified_solution


def build_staircase_core_1():
    """R = [1, 7, 8, 9, 10], C = [1, 2, 3, 4, 5, 6]. 26 locked rectangles, 23 rem areas."""
    R = [1, 7, 8, 9, 10]
    C = [1, 2, 3, 4, 5, 6]
    ys = [0] + np.cumsum(R).tolist()  # [0, 1, 8, 16, 25, 35]
    xs = [0] + np.cumsum(C).tolist()  # [0, 1, 3, 6, 10, 15, 21]
    grid = np.zeros((35, 35), dtype=np.int32)
    used = set()
    # Keep: row 0 (all 6), row 1 (all 6), row 2 (all 6), row 3 (cols 0..4), row 4 (cols 0..2)
    keep_cols = [6, 6, 6, 5, 3]
    for i, kc in enumerate(keep_cols):
        for j in range(kc):
            ar = R[i] * C[j]
            assert ar not in used and ar <= 49
            used.add(ar)
            grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = ar
    rem_areas = sorted(set(range(1, 50)) - used)
    # Remainder lies inside x in [6, 35] (width 29), y in [0, 35] (height 35)
    # Shared step coordinates inside [6, 35] x [0, 35]:
    #   y pins: 16, 25 (plus optionally 1, 8 for free extensions!)
    #   x pins (relative to x0=6): 15-6=9, 21-6=15 (plus optionally 10-6=4)
    return {
        "name": "sc1_178910",
        "grid": grid,
        "x0": 6, "x1": 35, "y0": 0, "y1": 35,
        "req_y": [16, 25],
        "free_y": [1, 8, 16, 25],
        "req_x": [9, 15],      # x=15, x=21 relative to x0=6
        "free_x": [4, 9, 15],  # x=10, x=15, x=21 relative to x0=6
        "rem_areas": rem_areas,
    }


def sample_rem_partition(tot, n_parts, req_pins, free_pins, rng, max_p=9):
    """Sample partition of `tot` into `n_parts` including all `req_pins` (and preferring `free_pins`)."""
    req = sorted(set(p for p in req_pins if 0 < p < tot))
    opt_free = [p for p in free_pins if p not in req and 0 < p < tot]
    n_cuts = n_parts - 1
    rem_k = n_cuts - len(req)
    if rem_k < 0:
        return None
    avail = [x for x in range(1, tot) if x not in req]
    for _ in range(80):
        # Include 0..len(opt_free) free pins to maximize zero-cost alignment with core!
        use_free = [p for p in opt_free if rng.random() < 0.65]
        if len(use_free) > rem_k:
            use_free = rng.sample(use_free, rem_k)
        need = rem_k - len(use_free)
        pool = [x for x in avail if x not in use_free]
        if need > len(pool):
            continue
        extra = rng.sample(pool, need)
        coords = [0] + sorted(req + use_free + extra) + [tot]
        diffs = [coords[i + 1] - coords[i] for i in range(n_parts)]
        if max(diffs) <= max_p and diffs.count(1) <= 3:
            return diffs
    return None


def staircase_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    core = build_staircase_core_1()
    base_grid = core["grid"]
    x0, y0 = core["x0"], core["y0"]
    rem_areas = core["rem_areas"]

    # Target (H_rem, W_rem) combinations:
    # Core has 4 H-cuts + 6 V-cuts = 10 cuts; any core free_y/free_x included in remainder costs 0!
    dims_list = [
        (8, 6), (8, 7), (9, 6), (9, 7), (10, 6), (10, 7), (9, 8), (10, 8),
    ]
    tested = 0
    lp_ok = 0
    found = 0

    while time.time() < t_end:
        Hr, Wr = rng.choice(dims_list)
        r = sample_rem_partition(35, Hr, core["req_y"], core["free_y"], rng, max_p=8)
        c = sample_rem_partition(29, Wr, core["req_x"], core["free_x"], rng, max_p=7)
        if r is None or c is None:
            continue
        ys = [y0] + [y0 + v for v in np.cumsum(r).tolist()]
        xs = [x0] + [x0 + v for v in np.cumsum(c).tolist()]

        # Determine free_cells inside [y0..35] x [x0..35] (cells where base_grid == 0)
        free_cells = set()
        fixed_cells = {}
        ok_grid = True
        for i in range(Hr):
            for j in range(Wr):
                sub = base_grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
                cl = i * Wr + j
                if np.all(sub == 0):
                    if r[i] * c[j] > 49:
                        ok_grid = False; break
                    free_cells.add(cl)
                else:
                    # Locked core cell — assign its exact area (or -1 if mixed)
                    vals = np.unique(sub)
                    fixed_cells[cl] = int(vals[0]) if len(vals) == 1 else -(cl + 100)
            if not ok_grid:
                break
        if not ok_grid:
            continue

        # Count how many NEW lines this remainder adds beyond the 10 core cuts
        new_h = sum(1 for y in ys[1:-1] if y not in core["free_y"])
        new_v = sum(1 for x in xs[1:-1] if (x - x0) not in core["free_x"])
        base_total = 10 + new_h + new_v
        if base_total > 22:
            continue

        polys = enumerate_polys_zs(Hr, Wr, r, c, free_cells=free_cells, free_areas=rem_areas,
                                   mode=2, max_l_span=20, max_c2_cells=5)
        if len(set(a for _, a, _ in polys)) < len(rem_areas):
            continue
        cov_c = set()
        for cl_t, _, _ in polys:
            cov_c.update(cl_t)
        if len(cov_c) < len(free_cells):
            continue

        tested += 1
        # LP screen first!
        r_lp = solve_grid_milp(
            Hr, Wr, polys, target_areas=rem_areas,
            formulation="flow_reflex", fixed_cells=fixed_cells,
            lp_only=True, time_limit=1.0, threads=1,
        )
        if not r_lp["feasible"]:
            continue
        lp_ok += 1

        # Exact MIP solve!
        res = solve_grid_milp(
            Hr, Wr, polys, target_areas=rem_areas,
            formulation="flow_reflex", fixed_cells=fixed_cells,
            zs_h_lines=set(range(Hr - 1)) if base_total >= 21 else set(),
            feasibility_mode=False, time_limit=10.0,
            threads=1, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.35,
        )
        if res["feasible"] and len(res["chosen"]) == len(rem_areas):
            grid = base_grid.copy()
            for k in res["chosen"]:
                cells, ar, _ = polys[k]
                for cl in cells:
                    i, j = divmod(cl, Wr)
                    grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = ar
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= 23:
                tag = f"stair_c{ver['cuts']}_{Hr}x{Wr}_w{wid}"
                fpath, _ = save_verified_solution(grid, tag=tag)
                found += 1
                print(f"!!! STAIRCASE HIT [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
        if tested % 100 == 0:
            print(f"[Stair w{wid}] tested={tested}, lp_ok={lp_ok}, found={found}", flush=True)
    return wid, tested, lp_ok, found


if __name__ == "__main__":
    dur = float(os.sys.argv[1]) if len(os.sys.argv) > 1 else 14400.0
    n_w = int(os.sys.argv[2]) if len(os.sys.argv) > 2 else 4
    seed0 = int(os.sys.argv[3]) if len(os.sys.argv) > 3 else 5500
    print(f"Launching Staircase Core + Decoupled Remainder ({n_w} workers, {dur/3600:.2f}h)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        pool.map(staircase_worker, [(i, dur, seed0 + i) for i in range(n_w)])
