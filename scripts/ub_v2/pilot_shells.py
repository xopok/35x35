"""Phase 0 Pilot 2 (v2 - Anti-Duplication & Cut-Cap Fixed):
Prime-Double Border Shell (6-cut & 8-cut) + Tiny Exact Inner Cores (K=19..22).
Fixes:
  1. Enforces max(r)*max(c) <= 49 (no >49 un-coverable cells!).
  2. Enforces exact unmergeable-cell anti-duplication (no two forced-49 cells, etc.)
     and checks every cell & every rem_area is coverable BEFORE calling HiGHS!
  3. Tests BOTH pure zero-split cores (K=20..22) AND bounded 1-split/2-split cores
     (e.g. 6-cut shell + 8x8 core with <=2 splits -> K <= 22, or 6-cut + 8x9 with <=1 split -> K <= 22)!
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


def make_shell_8cut_variants():
    shells = []
    top_opts = [
        (23, 11), (11, 23), (19, 15), (15, 19),
        (23, 9, 2), (19, 13, 2), (13, 19, 2), (23, 7, 4), (17, 15, 2),
    ]
    bot_opts = [
        (19, 13, 2), (13, 19, 2), (2, 13, 19),
        (23, 11), (11, 23), (17, 13, 4), (19, 11, 4), (23, 8, 3),
    ]
    inleft_opts = [
        (17, 12), (12, 17), (17, 10, 2), (19, 10),
        (17, 9, 3), (23, 6), (13, 16), (15, 14),
    ]
    seen_sig = set()
    for t_lens in top_opts:
        for b_lens in bot_opts:
            for il_lens in inleft_opts:
                used = [3, 31, 1, 29]
                for v in t_lens: used.extend([v, 2 * v])
                for v in b_lens: used.extend([v, 2 * v])
                for v in il_lens: used.extend([v, 2 * v])
                if len(used) != len(set(used)) or max(used) > 49 or min(used) < 1:
                    continue
                grid = np.zeros((35, 35), dtype=np.int32)
                grid[0:3, 0:1] = 3; grid[3:34, 0:1] = 31; grid[34:35, 0:1] = 1
                grid[3:32, 34:35] = 29
                cx = 1; pokes_top = []
                for idx, L in enumerate(t_lens):
                    grid[0:1, cx:cx + L] = L; grid[1:3, cx:cx + L] = 2 * L
                    cx += L
                    if idx < len(t_lens) - 1: pokes_top.append(cx)
                cx = 1; pokes_bot = []
                for idx, L in enumerate(b_lens):
                    grid[32:34, cx:cx + L] = 2 * L; grid[34:35, cx:cx + L] = L
                    cx += L
                    if idx < len(b_lens) - 1: pokes_bot.append(cx)
                cy = 3; pokes_left = []
                for idx, L in enumerate(il_lens):
                    grid[cy:cy + L, 1:2] = L; grid[cy:cy + L, 2:4] = 2 * L
                    cy += L
                    if idx < len(il_lens) - 1: pokes_left.append(cy)
                if any(px <= 4 for px in pokes_top + pokes_bot):
                    continue
                sig = (t_lens, b_lens, il_lens)
                if sig in seen_sig: continue
                seen_sig.add(sig)
                shells.append({
                    "name": f"sh8_T{'-'.join(map(str,t_lens))}_B{'-'.join(map(str,b_lens))}_L{'-'.join(map(str,il_lens))}",
                    "shell_cuts": 8, "grid": grid,
                    "y0": 3, "y1": 32, "x0": 4, "x1": 34,
                    "pokes_top": [px - 4 for px in pokes_top],
                    "pokes_bot": [px - 4 for px in pokes_bot],
                    "pokes_left": [py - 3 for py in pokes_left],
                    "pokes_right": [],
                    "rem_areas": sorted(set(range(1, 50)) - set(used)),
                })
    return shells


def make_shell_6cut_variants():
    shells = []
    tb_opts = [
        (19, 13, 1), (17, 11, 5), (23, 10), (10, 23),
        (19, 14), (17, 16), (23, 9, 1), (13, 19, 1),
        (11, 17, 5), (17, 13, 3), (19, 11, 3), (23, 7, 3),
    ]
    lr_opts = [
        ((31, 4), (29, 6)), ((4, 31), (29, 6)), ((31, 4), (6, 29)),
        ((29, 6), (23, 12)), ((31, 4), (19, 16)), ((31, 4), (17, 18)),
        ((29, 6), (17, 18)), ((23, 12), (19, 16)),
    ]
    seen_sig = set()
    for t_lens in tb_opts:
        for b_lens in tb_opts:
            for (l_lens, r_lens) in lr_opts:
                used = list(l_lens) + list(r_lens)
                for v in t_lens: used.extend([v, 2 * v])
                for v in b_lens: used.extend([v, 2 * v])
                if len(used) != len(set(used)) or max(used) > 49 or min(used) < 1:
                    continue
                py_l, py_r = l_lens[0], r_lens[0]
                if not (3 < py_l < 32 and 3 < py_r < 32):
                    continue
                sig = (t_lens, b_lens, l_lens, r_lens)
                if sig in seen_sig: continue
                seen_sig.add(sig)
                grid = np.zeros((35, 35), dtype=np.int32)
                grid[0:py_l, 0:1] = l_lens[0]; grid[py_l:35, 0:1] = l_lens[1]
                grid[0:py_r, 34:35] = r_lens[0]; grid[py_r:35, 34:35] = r_lens[1]
                cx = 1; pokes_top = []
                for idx, L in enumerate(t_lens):
                    grid[0:1, cx:cx + L] = L; grid[1:3, cx:cx + L] = 2 * L
                    cx += L
                    if idx < len(t_lens) - 1: pokes_top.append(cx)
                cx = 1; pokes_bot = []
                for idx, L in enumerate(b_lens):
                    grid[32:34, cx:cx + L] = 2 * L; grid[34:35, cx:cx + L] = L
                    cx += L
                    if idx < len(b_lens) - 1: pokes_bot.append(cx)
                shells.append({
                    "name": f"sh6_T{'-'.join(map(str,t_lens))}_B{'-'.join(map(str,b_lens))}_L{l_lens[0]}_R{r_lens[0]}",
                    "shell_cuts": 6, "grid": grid,
                    "y0": 3, "y1": 32, "x0": 1, "x1": 34,
                    "pokes_top": [px - 1 for px in pokes_top],
                    "pokes_bot": [px - 1 for px in pokes_bot],
                    "pokes_left": [py_l - 3],
                    "pokes_right": [py_r - 3],
                    "rem_areas": sorted(set(range(1, 50)) - set(used)),
                })
    return shells


def sample_clean_partition(total_len, n_parts, pins, rng, max_piece=7):
    pins_sorted = sorted(set(p for p in pins if 0 < p < total_len))
    n_cuts = n_parts - 1
    if len(pins_sorted) > n_cuts:
        return None
    rem_k = n_cuts - len(pins_sorted)
    avail = [x for x in range(1, total_len) if x not in pins_sorted]
    if rem_k > len(avail):
        return None
    for _ in range(80):
        extra = rng.sample(avail, rem_k)
        coords = [0] + sorted(pins_sorted + extra) + [total_len]
        diffs = [coords[i + 1] - coords[i] for i in range(n_parts)]
        if max(diffs) <= max_piece and diffs.count(7) <= 1 and diffs.count(1) <= 2:
            return diffs
    return None


def fast_grid_screen(r, c, rem_set):
    """Exact O(HW) necessary feasibility check + score. Returns -1 if provably infeasible."""
    H, W = len(r), len(c)
    if max(r) * max(c) > 49:
        return -1
    # Check forced singleton cells (cannot merge with any neighbor without exceeding 49)
    forced_single = set()
    for i in range(H):
        for j in range(W):
            a = r[i] * c[j]
            min_nb = 999
            if i > 0: min_nb = min(min_nb, r[i - 1] * c[j])
            if i + 1 < H: min_nb = min(min_nb, r[i + 1] * c[j])
            if j > 0: min_nb = min(min_nb, r[i] * c[j - 1])
            if j + 1 < W: min_nb = min(min_nb, r[i] * c[j + 1])
            if a + min_nb > 49:
                if a not in rem_set or a in forced_single:
                    return -1
                forced_single.add(a)
    # Score: distinct rem_set hits as 1x1, 1-row, 1-col rects
    hits = set()
    for i in range(H):
        for j1 in range(W):
            s = 0
            for j2 in range(j1, W):
                s += c[j2]
                a = r[i] * s
                if a > 49: break
                if a in rem_set: hits.add(a)
    for j in range(W):
        for i1 in range(H):
            s = 0
            for i2 in range(i1, H):
                s += r[i2]
                a = s * c[j]
                if a > 49: break
                if a in rem_set: hits.add(a)
    return len(hits)


def worker_shell_sweep(args):
    shell, core_specs, n_trials, tlim_per_core, seed = args
    rng = random.Random(seed)
    core_H_len = shell["y1"] - shell["y0"]
    core_W_len = shell["x1"] - shell["x0"]
    rem_areas = shell["rem_areas"]
    rem_set = set(rem_areas)
    pins_y = sorted(set(shell["pokes_left"] + shell["pokes_right"]))
    pins_x = sorted(set(shell["pokes_top"] + shell["pokes_bot"]))

    tested = 0
    lp_ok_cnt = 0
    found = []
    for (Hc, Wc, allow_splits) in core_specs:
        # Target core cuts <= 22 - shell_cuts
        core_cut_cap = 22 - shell["shell_cuts"]
        base_core = (Hc - 1) + (Wc - 1)
        if base_core > core_cut_cap:
            continue
        cands = []
        for _ in range(n_trials * 20):
            r = sample_clean_partition(core_H_len, Hc, pins_y, rng, max_piece=7)
            c = sample_clean_partition(core_W_len, Wc, pins_x, rng, max_piece=7)
            if r is None or c is None:
                continue
            sc = fast_grid_screen(r, c, rem_set)
            if sc < 0:
                continue
            cands.append((sc, r, c))
        cands.sort(key=lambda x: -x[0])
        seen_rc = set()
        top_cands = []
        for sc, r, c in cands:
            k = (tuple(r), tuple(c))
            if k not in seen_rc:
                seen_rc.add(k)
                top_cands.append((sc, r, c))
            if len(top_cands) >= n_trials:
                break

        for sc, r, c in top_cands:
            ry = np.cumsum(r)[:-1].tolist()
            cx = np.cumsum(c)[:-1].tolist()
            poke_h_l = {ry.index(p) for p in shell["pokes_left"] if p in ry}
            poke_h_r = {ry.index(p) for p in shell["pokes_right"] if p in ry}
            poke_v_t = {cx.index(p) for p in shell["pokes_top"] if p in cx}
            poke_v_b = {cx.index(p) for p in shell["pokes_bot"] if p in cx}

            mode = 1 if allow_splits == 0 else 2
            polys = enumerate_polys_zs(Hc, Wc, r, c, free_areas=rem_areas, mode=mode, max_l_span=20, max_c2_cells=5)
            # Check all areas AND all cells covered
            ar_present = set(a for _, a, _ in polys)
            if len(ar_present) < len(rem_areas):
                continue
            cl_present = set()
            for cells, _, _ in polys:
                cl_present.update(cells)
            if len(cl_present) < Hc * Wc:
                continue

            tested += 1
            zs_h = set(range(Hc - 1)) if allow_splits == 0 else set()
            zs_v = set(range(Wc - 1)) if allow_splits == 0 else set()
            # Fast LP screen first!
            r_lp = solve_grid_milp(
                Hc, Wc, polys, target_areas=rem_areas, formulation="euler",
                cut_cap=core_cut_cap, zs_h_lines=zs_h, zs_v_lines=zs_v,
                poke_h_left=poke_h_l, poke_h_right=poke_h_r,
                poke_v_top=poke_v_t, poke_v_bot=poke_v_b,
                lp_only=True, time_limit=1.0, threads=1,
            )
            if not r_lp["feasible"] or r_lp["obj"] > core_cut_cap + 1e-4:
                continue
            lp_ok_cnt += 1

            res = solve_grid_milp(
                Hc, Wc, polys, target_areas=rem_areas, formulation="euler",
                cut_cap=core_cut_cap, zs_h_lines=zs_h, zs_v_lines=zs_v,
                poke_h_left=poke_h_l, poke_h_right=poke_h_r,
                poke_v_top=poke_v_t, poke_v_bot=poke_v_b,
                feasibility_mode=True, time_limit=tlim_per_core,
                threads=1, seed=rng.randint(1, 10**9), mip_heuristic_effort=0.35,
            )
            if res["feasible"] and len(res["chosen"]) == len(rem_areas):
                grid = shell["grid"].copy()
                ys = [shell["y0"]] + [shell["y0"] + v for v in np.cumsum(r).tolist()]
                xs = [shell["x0"]] + [shell["x0"] + v for v in np.cumsum(c).tolist()]
                for k in res["chosen"]:
                    cells, ar, _ = polys[k]
                    for cl in cells:
                        i, j = divmod(cl, Wc)
                        grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = ar
                ver = verify_grid35(grid)
                if ver["ok"] and ver["cuts"] <= 22:
                    tag = f"shell_{shell['name']}_{Hc}x{Wc}_s{allow_splits}"
                    fpath, _ = save_verified_solution(grid, tag=tag)
                    found.append((ver["cuts"], fpath))
                    print(f"!!! SHELL BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) -> {fpath}", flush=True)
    return shell["name"], tested, lp_ok_cnt, found


def main():
    sh8 = make_shell_8cut_variants()
    sh6 = make_shell_6cut_variants()
    print(f"Generated {len(sh8)} 8-cut shells and {len(sh6)} 6-cut shells.", flush=True)
    rng = random.Random(101)
    rng.shuffle(sh8)
    rng.shuffle(sh6)

    tasks = []
    # 6-cut shells have core_cut_cap = 16! So 8x8 (base 14 -> 2 splits!), 9x8 (base 15 -> 1 split!), 9x9 (base 16 -> 0 splits!)
    for idx, sh in enumerate(sh6[:32]):
        tasks.append((sh, [(9, 9, 0), (9, 8, 1), (8, 9, 1), (8, 8, 2)], 25, 4.0, 3000 + idx))
    # 8-cut shells have core_cut_cap = 14! So 8x8 (base 14 -> 0 splits), 8x7 (base 13 -> 1 split), 7x8 (base 13 -> 1 split)
    for idx, sh in enumerate(sh8[:16]):
        tasks.append((sh, [(8, 8, 0), (8, 7, 1), (7, 8, 1)], 25, 4.0, 4000 + idx))

    print(f"Launching Pilot 2 v2 (Anti-Dup + LP-Screened Shells): {len(tasks)} tasks across 16 workers...", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(16) as pool:
        results = pool.map(worker_shell_sweep, tasks)
    tot_t = sum(r[1] for r in results)
    tot_lp = sum(r[2] for r in results)
    tot_f = [x for r in results for x in r[3]]
    print(f"Pilot 2 v2 done in {time.time()-t0:.1f}s: tested={tot_t}, lp_ok={tot_lp}, found={len(tot_f)} verified <=22 solutions!", flush=True)


if __name__ == "__main__":
    main()
