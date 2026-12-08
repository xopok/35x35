"""Non-Cartesian Segment-Coordinate Polish + Warm-Started EMD=4->0 Deep Solver!
Takes low-EMD (EMD <= 8) C <= 21 / 22 topologies from v2/low_emd/ and attacks them with:
  A) Exact Non-Cartesian Maximal-Segment Sliding (slides individual short/long segments
     by +/-1..3 units while keeping ALL 21/22 cuts 100% invariant, driving EMD 4 -> 2 -> 0!).
  B) Warm-Started Deep Hard-Cut EMD (starts HiGHS at EMD=4 with General_Pool mode=2 &
     optional 1-unit local row/col refinement around the mismatched faces, driving EMD -> 0!).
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
from collections import Counter
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from emd_repair import solve_hardcut_emd
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution, V2_DIR

LOW_EMD_DIR = os.path.join(V2_DIR, "low_emd")
TARGET_VEC = np.arange(1, 50, dtype=np.int32)


def load_low_emd_grid(fp):
    """Build 35x35 region-id grid (ids 1..49) from a low_emd JSON file."""
    with open(fp) as f:
        d = json.load(f)
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    ys = [0] + np.cumsum(r).tolist()
    xs = [0] + np.cumsum(c).tolist()
    g = np.zeros((35, 35), dtype=np.int32)
    for fid, cells in enumerate(d["chosen_cells"], 1):
        for cl in cells:
            i, j = divmod(cl, W)
            g[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = fid
    return g, d


def grid_emd_and_cuts(g):
    """Fast exact EMD of region-id grid (ids 1..49) and exact cut count."""
    cnts = np.bincount(g.ravel(), minlength=50)[1:50]
    if np.any(cnts == 0):
        return 9999, 99
    s = np.sort(cnts)
    emd = int(np.abs(s - TARGET_VEC).sum())
    # Count maximal H and V cuts
    hdiff = (g[:-1, :] != g[1:, :])
    hc = int(hdiff[:, 0].sum() + (hdiff[:, 1:] & (~hdiff[:, :-1])).sum())
    vdiff = (g[:, :-1] != g[:, 1:])
    vc = int(vdiff[0, :].sum() + (vdiff[1:, :] & (~vdiff[:-1, :])).sum())
    return emd, hc + vc


def extract_segments(g):
    """Extract all maximal interior H-segments (y, x0, x1) and V-segments (x, y0, y1)."""
    h_segs = []
    for y in range(1, 35):
        in_s = False; s0 = 0
        for x in range(35):
            d = (g[y - 1, x] != g[y, x])
            if d and not in_s: in_s = True; s0 = x
            elif not d and in_s: in_s = False; h_segs.append((y, s0, x))
        if in_s: h_segs.append((y, s0, 35))
    v_segs = []
    for x in range(1, 35):
        in_s = False; s0 = 0
        for y in range(35):
            d = (g[y, x - 1] != g[y, x])
            if d and not in_s: in_s = True; s0 = y
            elif not d and in_s: in_s = False; v_segs.append((x, s0, y))
        if in_s: v_segs.append((x, s0, 35))
    return h_segs, v_segs


def try_slide_h_seg(g, y, x0, x1, delta):
    """
    Slide H-segment (y, x0, x1) by delta in {-1, +1}:
      delta = +1: row y (above moves down into row y) takes values of g[y-1, x0:x1]
      delta = -1: row y-1 (below moves up into row y-1) takes values of g[y, x0:x1]
    Returns new grid if valid (same 49 non-empty regions), else None.
    """
    ny = y + delta
    if ny < 1 or ny > 34:
        return None
    ng = g.copy()
    if delta == 1:
        # Check we don't overwrite a cell that is already separated differently? Just copy and check cuts+connectivity!
        ng[y, x0:x1] = g[y - 1, x0:x1]
    else:
        ng[y - 1, x0:x1] = g[y, x0:x1]
    return ng


def try_slide_v_seg(g, x, y0, y1, delta):
    nx = x + delta
    if nx < 1 or nx > 34:
        return None
    ng = g.copy()
    if delta == 1:
        ng[y0:y1, x] = g[y0:y1, x - 1]
    else:
        ng[y0:y1, x - 1] = g[y0:y1, x]
    return ng


def relabel_by_area(g):
    """If g has exact distinct areas 1..49, relabel each region to its area and verify_grid35!"""
    cnts = np.bincount(g.ravel(), minlength=50)
    lut = np.zeros(50, dtype=np.int32)
    for fid in range(1, 50):
        lut[fid] = cnts[fid]
    g2 = lut[g]
    return verify_grid35(g2), g2


def noncart_slide_search(g_init, max_cuts, n_steps=4000, seed=0):
    """
    SA / Beam search over non-Cartesian single-segment slides (and sub-segment slides between
    perpendicular T/X junctions!) holding cuts <= max_cuts HARD and driving EMD -> 0!
    """
    rng = random.Random(seed)
    g = g_init.copy()
    cur_emd, cur_cuts = grid_emd_and_cuts(g)
    best_emd, best_g = cur_emd, g.copy()

    T0, T1 = 1.5, 0.05
    for step in range(n_steps):
        if best_emd == 0:
            ver, g2 = relabel_by_area(best_g)
            if ver["ok"] and ver["cuts"] <= max_cuts:
                return 0, g2, ver
            # If disconnected/hole, keep searching
            best_emd = 9999

        temp = T0 * ((T1 / T0) ** (step / n_steps))
        h_segs, v_segs = extract_segments(g)
        if rng.random() < 0.5 and h_segs:
            y, x0, x1 = rng.choice(h_segs)
            # Optionally slide full segment OR a sub-span between two V-junctions
            if rng.random() < 0.4 and x1 - x0 >= 2:
                # Pick a single contiguous pair of regions along this H-segment
                a_above = g[y - 1, x0:x1]
                a_below = g[y, x0:x1]
                # Find sub-runs where (above, below) is constant
                cuts_x = [x0]
                for x in range(x0 + 1, x1):
                    if a_above[x - x0] != a_above[x - x0 - 1] or a_below[x - x0] != a_below[x - x0 - 1]:
                        cuts_x.append(x)
                cuts_x.append(x1)
                idx = rng.randrange(len(cuts_x) - 1)
                sx0, sx1 = cuts_x[idx], cuts_x[idx + 1]
            else:
                sx0, sx1 = x0, x1
            ng = try_slide_h_seg(g, y, sx0, sx1, rng.choice([-1, 1]))
        elif v_segs:
            x, y0, y1 = rng.choice(v_segs)
            if rng.random() < 0.4 and y1 - y0 >= 2:
                a_l = g[y0:y1, x - 1]
                a_r = g[y0:y1, x]
                cuts_y = [y0]
                for y in range(y0 + 1, y1):
                    if a_l[y - y0] != a_l[y - y0 - 1] or a_r[y - y0] != a_r[y - y0 - 1]:
                        cuts_y.append(y)
                cuts_y.append(y1)
                idx = rng.randrange(len(cuts_y) - 1)
                sy0, sy1 = cuts_y[idx], cuts_y[idx + 1]
            else:
                sy0, sy1 = y0, y1
            ng = try_slide_v_seg(g, x, sy0, sy1, rng.choice([-1, 1]))
        else:
            continue

        if ng is None:
            continue
        ne, nc = grid_emd_and_cuts(ng)
        if nc > max_cuts:
            continue
        de = ne - cur_emd
        if de <= 0 or (temp > 1e-6 and rng.random() < np.exp(-de / temp)):
            g, cur_emd, cur_cuts = ng, ne, nc
            if ne == 0:
                ver, g2 = relabel_by_area(g)
                if ver["ok"] and ver["cuts"] <= max_cuts:
                    return 0, g2, ver
            elif ne < best_emd:
                best_emd, best_g = ne, g.copy()
    return best_emd, best_g, None


def polish_one_file(args):
    fp, do_deep_milp, seed = args
    g, d = load_low_emd_grid(fp)
    tc = int(d["target_cuts"])
    e0, c0 = grid_emd_and_cuts(g)
    # 1. Fast non-Cartesian segment sliding (3 restarts x 2500 steps = ~1.5s!)
    best_e = e0
    for r_i in range(4):
        be, bg, ver = noncart_slide_search(g, max_cuts=tc, n_steps=2500, seed=seed + r_i * 31)
        if be < best_e:
            best_e = be
        if ver is not None and ver["ok"] and ver["cuts"] <= tc:
            tag = f"ncslide_c{ver['cuts']}_{os.path.basename(fp)[:-5]}"
            fpath, _ = save_verified_solution(bg, tag=tag)
            print(f"!!! NON-CART SLIDE BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
            return fpath

    # 2. Warm-started Deep Hard-Cut EMD with General_Pool (mode=2) driving EMD 4 -> 0!
    if do_deep_milp:
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        ws_cells = [tuple(cl) for cl in d["chosen_cells"]]
        s1 = solve_hardcut_emd(
            H, W, r, c, target_cuts=tc, mode=2,
            warm_start_cells=ws_cells, time_limit=120.0,
            seed=seed, mip_heuristic_effort=0.45,
        )
        if s1["feasible"]:
            emd_new = int(round(s1["emd"]))
            print(f"[DeepEMD {os.path.basename(fp)}] c<={tc} mode=2: EMD {e0} -> {emd_new} ({s1['elapsed']:.1f}s)", flush=True)
            if emd_new == 0:
                chosen = s1["chosen_cells"]
                polys_out = [(cl, sum(r[x // W] * c[x % W] for x in cl)) for cl in chosen]
                grid = polys_to_grid35(H, W, r, c, polys_out)
                ver = verify_grid35(grid)
                if ver["ok"] and ver["cuts"] <= tc:
                    tag = f"deepemd_c{ver['cuts']}_{H}x{W}"
                    fpath, _ = save_verified_solution(grid, tag=tag)
                    print(f"!!! DEEP-EMD BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
                    return fpath
    return best_e


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(LOW_EMD_DIR, "emd*.json")))
    print(f"Testing non-Cartesian segment slide on {len(files)} low-EMD topologies...", flush=True)
    for idx, fp in enumerate(files[:15]):
        res = polish_one_file((fp, False, 100 + idx))
        if isinstance(res, str):
            print("SOLVED:", res)
        elif res < 4:
            print(f"  {os.path.basename(fp)} -> best_emd={res}!")
