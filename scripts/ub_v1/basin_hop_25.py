import os, sys, time, random, json
from multiprocessing import Pool
import numpy as np
from refine_35x35 import (
    json_to_grid35, verify_grid35, extract_coords,
    solve_refined_subproblem, save_grid35_json
)
from smash_25 import get_adj_and_segs, bfs_patch, shapes_on_seg

def pick_window_and_splits(grid, adj, h_segs, v_segs, ys, xs, rng, allow_extra=True):
    h_by_y = {}
    for s in h_segs: h_by_y.setdefault(s[0], []).append(s)
    v_by_x = {}
    for s in v_segs: v_by_x.setdefault(s[0], []).append(s)

    all_segs = [('H', s[0], s[1], s[2], s[2] - s[1], len(h_by_y[s[0]])) for s in h_segs] + \
               [('V', s[0], s[1], s[2], s[2] - s[1], len(v_by_x[s[0]])) for s in v_segs]
    weights = [(2.8 if s[5] >= 2 else 1.0) / (s[4] ** 1.15) for s in all_segs]

    op = rng.randint(0, 9)
    extra_ys, extra_xs = [], []

    if op < 4:
        # Single local patch (14..24 shapes) around a short/fragmented cut + 1..2 local line splits
        seg = rng.choices(all_segs, weights=weights, k=1)[0]
        unfreeze = bfs_patch(shapes_on_seg(grid, seg), adj, rng.randint(14, 24), rng)
        if allow_extra and rng.random() < 0.85:
            pts = np.argwhere(np.isin(grid, list(unfreeze)))
            ymin, ymax = int(pts[:, 0].min()), int(pts[:, 0].max()) + 1
            xmin, xmax = int(pts[:, 1].min()), int(pts[:, 1].max()) + 1
            cy = [y for y in range(ymin + 1, ymax) if y not in ys]
            cx = [x for x in range(xmin + 1, xmax) if x not in xs]
            sm = rng.randint(0, 3)
            if sm == 0 and cy: extra_ys = [rng.choice(cy)]
            elif sm == 1 and cx: extra_xs = [rng.choice(cx)]
            elif sm == 2:
                if cy: extra_ys = [rng.choice(cy)]
                if cx: extra_xs = [rng.choice(cx)]
            else:
                # Near-segment +-1 or +-2 shift!
                if seg[0] == 'H':
                    ny = [seg[1] + d for d in (-2, -1, 1, 2) if ymin < seg[1] + d < ymax and (seg[1] + d) not in ys]
                    nx = [seg[2] + d for d in (-1, 1) if xmin < seg[2] + d < xmax and (seg[2] + d) not in xs] + \
                         [seg[3] + d for d in (-1, 1) if xmin < seg[3] + d < xmax and (seg[3] + d) not in xs]
                    if ny: extra_ys = [rng.choice(ny)]
                    if nx and rng.random() < 0.6: extra_xs = [rng.choice(nx)]
                else:
                    nx = [seg[1] + d for d in (-2, -1, 1, 2) if xmin < seg[1] + d < xmax and (seg[1] + d) not in xs]
                    ny = [seg[2] + d for d in (-1, 1) if ymin < seg[2] + d < ymax and (seg[2] + d) not in ys] + \
                         [seg[3] + d for d in (-1, 1) if ymin < seg[3] + d < ymax and (seg[3] + d) not in ys]
                    if nx: extra_xs = [rng.choice(nx)]
                    if ny and rng.random() < 0.6: extra_ys = [rng.choice(ny)]

    elif op < 8:
        # FAST TWO-PATCH AREA-TRADING (10..15 + 6..10 = 16..25 shapes!) + optional 1 local split!
        s1 = rng.choices(all_segs, weights=weights, k=1)[0]
        p1 = bfs_patch(shapes_on_seg(grid, s1), adj, rng.randint(10, 16), rng)
        # Second patch: either another short/frag segment OR area-neighbor shapes!
        if rng.random() < 0.55:
            s2 = rng.choices(all_segs, weights=weights, k=1)[0]
            p2 = bfs_patch(shapes_on_seg(grid, s2), adj, rng.randint(6, 11), rng, forbid=p1)
        else:
            near_a = [a for a in range(1, 50) if a not in p1 and any(abs(a - b) <= 2 for b in p1)]
            if near_a:
                p2 = bfs_patch({rng.choice(near_a)}, adj, rng.randint(6, 10), rng, forbid=p1)
            else:
                p2 = set()
        unfreeze = p1 | p2
        if allow_extra and rng.random() < 0.6:
            pts = np.argwhere(np.isin(grid, list(p1)))
            ymin, ymax = int(pts[:, 0].min()), int(pts[:, 0].max()) + 1
            xmin, xmax = int(pts[:, 1].min()), int(pts[:, 1].max()) + 1
            cy = [y for y in range(ymin + 1, ymax) if y not in ys]
            cx = [x for x in range(xmin + 1, xmax) if x not in xs]
            if rng.random() < 0.5 and cy: extra_ys = [rng.choice(cy)]
            elif cx: extra_xs = [rng.choice(cx)]

    else:
        # Pure re-tiling on current grid (22..30 shapes, 0 extra lines!)
        seg = rng.choices(all_segs, weights=weights, k=1)[0]
        unfreeze = bfs_patch(shapes_on_seg(grid, seg), adj, rng.randint(22, 30), rng)

    return sorted(unfreeze), extra_ys, extra_xs

def basin_worker(args):
    cid, seed_file, max_sec, rng_seed = args
    rng = random.Random(rng_seed)
    grid = json_to_grid35(seed_file)
    best_cuts, best_hc, best_vc, _, _ = verify_grid35(grid)
    best_grid = grid.copy()
    cur_cuts = best_cuts
    ys0, xs0 = extract_coords(grid)
    print(f"[BH-{cid:2d}] Start {os.path.basename(seed_file)} ({len(ys0)-1}x{len(xs0)-1}): cuts={best_cuts} (H={best_hc},V={best_vc})", flush=True)

    t0 = time.time()
    it = 0
    no_imp_cur = 0
    kicks_done = 0

    while time.time() - t0 < max_sec:
        it += 1
        cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
        ys, xs = extract_coords(grid)

        # TRUE BASIN-HOPPING PERTURBATION when stuck at a local minimum!
        if no_imp_cur >= 14:
            kicks_done += 1
            # Restart from best_grid every 3rd kick, else jump further from current grid!
            if kicks_done % 3 == 0:
                grid = best_grid.copy()
                cur_cuts = best_cuts
                cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
                ys, xs = extract_coords(grid)

            # Apply 1-2 genuine random kicks (allowing +1 or +2 cuts) to move into a DIFFERENT basin!
            n_kicks = 2 if (kicks_done % 2 == 0) else 1
            for _ in range(n_kicks):
                unfreeze, eys, exs = pick_window_and_splits(grid, adj, h_segs, v_segs, ys, xs, rng, allow_extra=(rng.random() < 0.5))
                out = solve_refined_subproblem(grid, unfreeze, eys, exs,
                                               max_total_cuts=min(best_cuts + 2, cur_cuts + 1),
                                               time_limit=4.0, jitter_rng=rng, feas_only=True)
                if out is not None:
                    ncuts, nhc, nvc, ngrid = out
                    grid = ngrid; cur_cuts = ncuts
                    if ncuts < best_cuts:
                        best_cuts, best_hc, best_vc = ncuts, nhc, nvc
                        best_grid = ngrid.copy()
                        out_path = f"bh_sol_{best_cuts}_c{cid}.json"
                        save_grid35_json(best_grid, out_path)
                        nys, nxs = extract_coords(best_grid)
                        print(f"*** [BH-{cid:2d}] KICK RECORD!! cuts={best_cuts} (H={best_hc},V={best_vc}) grid={len(nys)-1}x{len(nxs)-1} it={it} ({time.time()-t0:.1f}s) -> {out_path}", flush=True)
                    cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
                    ys, xs = extract_coords(grid)
            no_imp_cur = 0
            continue

        # GREEDY DESCENT STEP: ALWAYS target cur_cuts - 1 (NOT best_cuts - 1!) so 28 -> 27 -> 26 (NEW BASIN!) -> 25!!
        unfreeze, eys, exs = pick_window_and_splits(grid, adj, h_segs, v_segs, ys, xs, rng, allow_extra=True)
        # 75% strict descent (cur_cuts - 1), 25% sideways diversification (cur_cuts)
        strict = (rng.random() < 0.78)
        cap = (cur_cuts - 1) if strict else cur_cuts
        tl = 4.5 if len(unfreeze) <= 20 else 7.0

        out = solve_refined_subproblem(grid, unfreeze, eys, exs,
                                       max_total_cuts=cap, time_limit=tl, jitter_rng=rng, feas_only=strict)
        if out is not None:
            ncuts, nhc, nvc, ngrid = out
            if ncuts < cur_cuts:
                grid = ngrid
                cur_cuts = ncuts
                no_imp_cur = 0
                if ncuts < best_cuts:
                    best_cuts, best_hc, best_vc = ncuts, nhc, nvc
                    best_grid = ngrid.copy()
                    out_path = f"bh_sol_{best_cuts}_c{cid}.json"
                    save_grid35_json(best_grid, out_path)
                    nys, nxs = extract_coords(best_grid)
                    print(f"*** [BH-{cid:2d}] NEW RECORD!! cuts={best_cuts} (H={best_hc},V={best_vc}) grid={len(nys)-1}x{len(nxs)-1} it={it} ({time.time()-t0:.1f}s) -> {out_path}", flush=True)
            elif ncuts == cur_cuts:
                # Accept sideways move to drift across plateau!
                grid = ngrid
                no_imp_cur += 1
            else:
                no_imp_cur += 1
        else:
            no_imp_cur += 1

    print(f"[BH-{cid:2d}] Done it={it} kicks={kicks_done}: best_cuts={best_cuts} (H={best_hc},V={best_vc})", flush=True)
    return (best_cuts, cid, best_hc, best_vc)

if __name__ == "__main__":
    seeds = [
        # All 4 distinct 26-cut champions (x4 each = 16 chains)
        "ref35r2_sol_26_c19.json", "ref35r2_sol_26_c19.json", "ref35r2_sol_26_c19.json", "ref35r2_sol_26_c19.json",
        "ref35r2_sol_26_c26.json", "ref35r2_sol_26_c26.json", "ref35r2_sol_26_c26.json", "ref35r2_sol_26_c26.json",
        "ref35r2_sol_26_c16.json", "ref35r2_sol_26_c16.json", "ref35r2_sol_26_c16.json", "ref35r2_sol_26_c16.json",
        "ref35r2_sol_26_c24.json", "ref35r2_sol_26_c24.json", "ref35r2_sol_26_c24.json", "ref35r2_sol_26_c24.json",
        # Distinct 27-cut champions (4 chains)
        "ref35_sol_27_c1.json", "ref35_sol_27_c11.json", "ref35_sol_27_c15.json", "ref35_sol_27_c21.json",
        # Fresh base=18 seeds (10x10 and 9x11) -> totally different basins! (8 chains)
        "c89_sol_29_H9W11_b18_t167.json", "c89_sol_29_H9W11_b18_t167.json",
        "c89_sol_30_H9W11_b18_t160.json", "c89_sol_30_H9W11_b18_t160.json",
        "lns3_sol_29_H10W10_c8.json",     "lns3_sol_29_H10W10_c8.json",
        "lns3_sol_29_H10W11_c12.json",    "deep_sol_28_H11W9_c2.json",
    ]
    tasks = [(i, sf, 210.0, 202625 + i * 3137) for i, sf in enumerate(seeds)]
    print("Launching 28 TRUE Basin-Hopping (kick -> cur_cuts-1 descent + 2-patch) workers (210s)...", flush=True)
    with Pool(28) as pool:
        res = pool.map(basin_worker, tasks)
    res.sort()
    print("\n=== BASIN-HOPPING SUMMARY ===")
    for x in res[:15]:
        print(" ", x)
