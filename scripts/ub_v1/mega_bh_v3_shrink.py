import os
import sys
import time
import random
import json
import glob
import hashlib
import multiprocessing as mp
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from refine_35x35 import json_to_grid35, verify_grid35, extract_coords, save_grid35_json
from smash_25 import get_adj_and_segs, bfs_patch, shapes_on_seg
from fast_enum_py import enumerate_free_polys_fast
from mega_bh import pick_rich_move, load_elite_pool, save_to_pool
from mega_bh_v2 import try_grid_morph_move


def solve_subproblem_shrink(grid, free_areas, extra_ys, extra_xs, max_total_cuts,
                            split_ys, split_xs, time_limit=7.0, jitter_rng=None,
                            shrink_mode=True, max_polys_keep=16000, max_free_cells=120):
    """
    Exact-cut subproblem MILP with STUB-SHRINKING GRADIENT objective:
      minimize sum(s_e) + 0.002 * sum_{e on split lines} len(e)*cut_e + 0.00015 * sum_{all e} len(e)*cut_e
    Cut count strictly dominates (tie-breaker < 0.5), so among equal-cut solutions HiGHS
    actively squeezes split stubs shorter and shorter until they vanish (-1 cut)!
    """
    ys0, xs0 = extract_coords(grid)
    ys = sorted(set(ys0) | set(extra_ys))
    xs = sorted(set(xs0) | set(extra_xs))
    H, W = len(ys) - 1, len(xs) - 1
    r = [ys[i + 1] - ys[i] for i in range(H)]
    c = [xs[j + 1] - xs[j] for j in range(W)]

    free_areas_set = set(free_areas)
    free_cells = []
    frozen_owner = {}
    cur_free_shapes = {a: [] for a in free_areas}
    for i in range(H):
        y = ys[i]
        for j in range(W):
            x = xs[j]
            a = int(grid[y, x])
            cl = i * W + j
            if a in free_areas_set:
                free_cells.append(cl); cur_free_shapes[a].append(cl)
            else:
                frozen_owner[cl] = a

    if len(free_cells) > max_free_cells or len(free_cells) == 0:
        return None
    free_cells_set = set(free_cells)
    max_psz = 6 if len(free_cells) <= 38 else (5 if len(free_cells) <= 70 else 4)

    cand_polys = enumerate_free_polys_fast(
        H, W, r, c, free_cells_set, free_areas_set,
        max_poly_size=max_psz, max_l_span=7, max_polys_keep=max_polys_keep
    )
    cand_seen = {p[0] for p in cand_polys}
    for a, cls in cur_free_shapes.items():
        tcls = tuple(sorted(cls))
        if tcls not in cand_seen:
            cand_polys.append((tcls, a)); cand_seen.add(tcls)

    n_p = len(cand_polys)
    if n_p == 0:
        return None

    n_he = (H - 1) * W
    n_ve = H * (W - 1)
    n_e = n_he + n_ve
    n_vars = n_p + 2 * n_e
    off_e, off_s = n_p, n_p + n_e

    def he_idx(i, j): return i * W + j
    def ve_idx(i, j): return n_he + j * H + i

    obj = np.zeros(n_vars, dtype=np.float64)
    if shrink_mode:
        obj[off_s:off_s + n_e] = 1.0
        # Add stub-shrinking gradient on cut_e!
        for i in range(H - 1):
            w_mult = 0.0018 if ys[i + 1] in split_ys else 0.00012
            for j in range(W):
                obj[off_e + he_idx(i, j)] = w_mult * c[j]
        for j in range(W - 1):
            w_mult = 0.0018 if xs[j + 1] in split_xs else 0.00012
            for i in range(H):
                obj[off_e + ve_idx(i, j)] = w_mult * r[i]
        if jitter_rng is not None:
            for k in range(n_p):
                obj[k] = jitter_rng.uniform(-0.0004, 0.0004)
    else:
        if jitter_rng is not None:
            for k in range(n_p):
                obj[k] = jitter_rng.uniform(-0.005, 0.005)

    rows, cols, vals, lb, ub = [], [], [], [], []
    row_id = 0
    cell_row = {}
    for cl in free_cells: cell_row[cl] = row_id; lb.append(1.0); ub.append(1.0); row_id += 1
    area_row = {}
    for a in sorted(free_areas_set): area_row[a] = row_id; lb.append(1.0); ub.append(1.0); row_id += 1

    e_lb = np.zeros(n_vars, dtype=np.float64)
    e_ub = np.ones(n_vars, dtype=np.float64)
    edge_row = {}
    for i in range(H - 1):
        for j in range(W):
            u, v, e = i * W + j, (i + 1) * W + j, he_idx(i, j)
            uf, vf = (u in frozen_owner), (v in frozen_owner)
            if uf and vf:
                val = 0.0 if frozen_owner[u] == frozen_owner[v] else 1.0
                e_lb[off_e + e] = val; e_ub[off_e + e] = val
            elif uf or vf:
                e_lb[off_e + e] = 1.0; e_ub[off_e + e] = 1.0
            else:
                edge_row[e] = row_id
                rows.append(row_id); cols.append(off_e + e); vals.append(1.0)
                lb.append(1.0); ub.append(1.0); row_id += 1
    for i in range(H):
        for j in range(W - 1):
            u, v, e = i * W + j, i * W + (j + 1), ve_idx(i, j)
            uf, vf = (u in frozen_owner), (v in frozen_owner)
            if uf and vf:
                val = 0.0 if frozen_owner[u] == frozen_owner[v] else 1.0
                e_lb[off_e + e] = val; e_ub[off_e + e] = val
            elif uf or vf:
                e_lb[off_e + e] = 1.0; e_ub[off_e + e] = 1.0
            else:
                edge_row[e] = row_id
                rows.append(row_id); cols.append(off_e + e); vals.append(1.0)
                lb.append(1.0); ub.append(1.0); row_id += 1

    for pk, (cells, area) in enumerate(cand_polys):
        for cl in cells: rows.append(cell_row[cl]); cols.append(pk); vals.append(1.0)
        rows.append(area_row[area]); cols.append(pk); vals.append(1.0)
        if len(cells) > 1:
            cset = set(cells)
            for cl in cells:
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in cset and he_idx(i, j) in edge_row:
                    rows.append(edge_row[he_idx(i, j)]); cols.append(pk); vals.append(1.0)
                if j + 1 < W and (cl + 1) in cset and ve_idx(i, j) in edge_row:
                    rows.append(edge_row[ve_idx(i, j)]); cols.append(pk); vals.append(1.0)

    for i in range(H - 1):
        for j in range(W):
            e = he_idx(i, j)
            rows.append(row_id); cols.append(off_s + e); vals.append(1.0)
            rows.append(row_id); cols.append(off_e + e); vals.append(-1.0)
            if j > 0: rows.append(row_id); cols.append(off_e + he_idx(i, j - 1)); vals.append(1.0)
            lb.append(0.0); ub.append(np.inf); row_id += 1
    for j in range(W - 1):
        for i in range(H):
            e = ve_idx(i, j)
            rows.append(row_id); cols.append(off_s + e); vals.append(1.0)
            rows.append(row_id); cols.append(off_e + e); vals.append(-1.0)
            if i > 0: rows.append(row_id); cols.append(off_e + ve_idx(i - 1, j)); vals.append(1.0)
            lb.append(0.0); ub.append(np.inf); row_id += 1

    if max_total_cuts is not None:
        for e in range(n_e): rows.append(row_id); cols.append(off_s + e); vals.append(1.0)
        lb.append(-np.inf); ub.append(float(max_total_cuts)); row_id += 1

    A = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    integ = np.zeros(n_vars, dtype=np.int8); integ[:n_p] = 1
    res = milp(c=obj, integrality=integ, bounds=Bounds(e_lb, e_ub),
               constraints=LinearConstraint(A, lb, ub),
               options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        return None
    new_grid = grid.copy()
    for k in range(n_p):
        if res.x[k] > 0.5:
            cells, area = cand_polys[k]
            for cl in cells:
                i, j = divmod(cl, W)
                new_grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = area
    cuts, hc, vc, _, _ = verify_grid35(new_grid)
    return cuts, hc, vc, new_grid


def get_split_lines(h_segs, v_segs):
    hc, vc = {}, {}
    for s in h_segs: hc[s[0]] = hc.get(s[0], 0) + 1
    for s in v_segs: vc[s[0]] = vc.get(s[0], 0) + 1
    return {y for y, k in hc.items() if k >= 2}, {x for x, k in vc.items() if k >= 2}


def shrink_bh_worker(args):
    cid, fam_name, init_file, pool_dir, max_sec, rng_seed, isolated = args
    rng = random.Random(rng_seed)
    grid = json_to_grid35(init_file)
    best_cuts, best_hc, best_vc, _, _ = verify_grid35(grid)
    best_grid = grid.copy()
    cur_cuts = best_cuts
    save_to_pool(grid, best_cuts, best_hc, best_vc, pool_dir)

    t0 = time.time()
    it = 0
    no_imp = 0
    kicks = 0

    while time.time() - t0 < max_sec:
        it += 1
        cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
        ys, xs = extract_coords(grid)
        split_ys, split_xs = get_split_lines(h_segs, v_segs)

        if no_imp >= 15:
            kicks += 1
            if kicks % 3 == 0:
                if not isolated:
                    gmin, elist = load_elite_pool(pool_dir)
                    if elist:
                        top = [f for c, f in elist if c == gmin]
                        near = [f for c, f in elist if c == gmin + 1]
                        sf = rng.choice(top) if (top and (not near or rng.random() < 0.65)) else rng.choice(near or top)
                        try:
                            grid = json_to_grid35(sf)
                            cur_cuts, _, _, _, _ = verify_grid35(grid)
                        except Exception:
                            grid = best_grid.copy(); cur_cuts = best_cuts
                else:
                    grid = best_grid.copy(); cur_cuts = best_cuts
                cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
                ys, xs = extract_coords(grid)
                split_ys, split_xs = get_split_lines(h_segs, v_segs)

            # High-diversity kick (+1..+3 cuts)
            for _ in range(rng.choice([1, 2])):
                kick_cap = min(best_cuts + 3, cur_cuts + 2)
                if rng.random() < 0.50:
                    out = try_grid_morph_move(grid, adj, ys, xs, kick_cap, rng, feas_only=True)
                else:
                    unfreeze, eys, exs = pick_rich_move(grid, adj, h_segs, v_segs, ys, xs, rng, allow_extra=True)
                    out = solve_subproblem_shrink(grid, unfreeze, eys, exs, max_total_cuts=kick_cap,
                                                  split_ys=split_ys, split_xs=split_xs,
                                                  time_limit=4.5, jitter_rng=rng, shrink_mode=False)
                if out is not None:
                    nc, nh, nv, ng = out
                    grid = ng; cur_cuts = nc
                    if nc < best_cuts:
                        best_cuts, best_hc, best_vc = nc, nh, nv
                        best_grid = ng.copy()
                        saved = save_to_pool(grid, nc, nh, nv, pool_dir)
                        nys, nxs = extract_coords(grid)
                        print(f"*** [SHK-{cid:2d} {fam_name}] KICK RECORD!! cuts={nc} ({nh}H+{nv}V) {len(nys)-1}x{len(nxs)-1} it={it} ({time.time()-t0:.0f}s) -> {os.path.basename(saved or '')}", flush=True)
                    cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
                    ys, xs = extract_coords(grid)
                    split_ys, split_xs = get_split_lines(h_segs, v_segs)
            no_imp = 0
            continue

        # 25% atomic grid morph, 40% strict descent (cur-1), 35% STUB-SHRINKING GRADIENT (<= cur)!
        r_op = rng.random()
        if r_op < 0.25:
            strict = (rng.random() < 0.70)
            cap = (cur_cuts - 1) if strict else cur_cuts
            out = try_grid_morph_move(grid, adj, ys, xs, cap, rng, feas_only=strict)
        elif r_op < 0.65:
            unfreeze, eys, exs = pick_rich_move(grid, adj, h_segs, v_segs, ys, xs, rng, allow_extra=True)
            tl = 5.0 if len(unfreeze) <= 20 else (8.5 if len(unfreeze) <= 28 else 12.0)
            out = solve_subproblem_shrink(grid, unfreeze, eys, exs, max_total_cuts=cur_cuts - 1,
                                          split_ys=split_ys, split_xs=split_xs,
                                          time_limit=tl, jitter_rng=rng, shrink_mode=False)
        else:
            # STUB-SHRINKING GRADIENT MOVE (allows <= cur_cuts, actively shrinks split stubs -> 0!)
            unfreeze, eys, exs = pick_rich_move(grid, adj, h_segs, v_segs, ys, xs, rng, allow_extra=True)
            tl = 6.0 if len(unfreeze) <= 22 else 10.0
            out = solve_subproblem_shrink(grid, unfreeze, eys, exs, max_total_cuts=cur_cuts,
                                          split_ys=split_ys, split_xs=split_xs,
                                          time_limit=tl, jitter_rng=rng, shrink_mode=True)

        if out is not None:
            nc, nh, nv, ng = out
            if nc < cur_cuts:
                grid = ng; cur_cuts = nc; no_imp = 0
                gmin, _ = load_elite_pool(pool_dir)
                if gmin is None or nc <= gmin:
                    saved = save_to_pool(grid, nc, nh, nv, pool_dir)
                    if saved:
                        nys, nxs = extract_coords(grid)
                        if gmin is None or nc < gmin:
                            print(f"*** [SHK-{cid:2d} {fam_name}] NEW GLOBAL RECORD!! cuts={nc} ({nh}H+{nv}V) {len(nys)-1}x{len(nxs)-1} it={it} ({time.time()-t0:.0f}s) -> {os.path.basename(saved)}", flush=True)
                        else:
                            print(f"  + [SHK-{cid:2d} {fam_name}] New {nc}-cut sol ({nh}H+{nv}V) {len(nys)-1}x{len(nxs)-1} it={it} ({time.time()-t0:.0f}s) -> {os.path.basename(saved)}", flush=True)
                if nc < best_cuts:
                    best_cuts, best_hc, best_vc = nc, nh, nv
                    best_grid = ng.copy()
            elif nc == cur_cuts:
                grid = ng
                no_imp += 1
            else:
                no_imp += 1
        else:
            no_imp += 1

    print(f"[SHK-{cid:2d} {fam_name}] Done it={it} kicks={kicks}: best={best_cuts}", flush=True)
    return (best_cuts, fam_name, cid)


if __name__ == "__main__":
    max_sec = float(sys.argv[1]) if len(sys.argv) > 1 else 1500.0
    pool_main = os.path.abspath("elite_pool")
    os.makedirs(pool_main, exist_ok=True)

    # Spread 28 Stub-Shrinking + Grid-Morphing workers across ALL 4 25-cut families + 5 fresh 26-cut Evo V3 families!
    specs = [
        # Family D (11x10 & 12x9, 25 cuts) — 6 workers
        ("FamD_11x10", "pool_evov3_fam4/elite_25_H13_V12_71ec2c3e63d0.json", "pool_evov3_fam4"),
        ("FamD_11x10", "pool_evov3_fam4/elite_25_H13_V12_869ff3ff428b.json", "pool_evov3_fam4"),
        ("FamD_12x9",  "pool_evov3_fam4/elite_25_H15_V10_0d15403447f9.json", "pool_evov3_fam4"),
        ("FamD_12x9",  "pool_evov3_fam4/elite_25_H15_V10_5cb5ea806356.json", "pool_evov3_fam4"),
        ("FamD_12x9",  "pool_evov3_fam4/elite_25_H15_V10_dfeda9724d23.json", "pool_evov3_fam4"),
        ("FamD_11x10", "pool_evov3_fam4/elite_25_H13_V12_71ec2c3e63d0.json", "pool_evov3_fam4"),
        # Family C (DblPeak 12x10, 12H+13V=25) — 5 workers
        ("DblPeak_25", "elite_pool_dblpeak/elite_25_H12_V13_da7ed61c0ec3.json", "elite_pool_dblpeak"),
        ("DblPeak_25", "elite_pool_dblpeak/elite_25_H12_V13_da7ed61c0ec3.json", "elite_pool_dblpeak"),
        ("DblPeak_25", "elite_pool_dblpeak/elite_25_H12_V13_da7ed61c0ec3.json", "elite_pool_dblpeak"),
        ("DblPeak_25", "elite_pool_dblpeak/elite_25_H12_V13_da7ed61c0ec3.json", "elite_pool_dblpeak"),
        ("DblPeak_25", "elite_pool_dblpeak/elite_25_H12_V13_da7ed61c0ec3.json", "elite_pool_dblpeak"),
        # Family B (9x13, 11H+14V=25) — 4 workers
        ("H11V14_25",  "elite_pool/elite_25_H11_V14_cbb78e6c2aae.json", "elite_pool"),
        ("H11V14_25",  "elite_pool/elite_25_H11_V14_cf3deb2513b1.json", "elite_pool"),
        ("H11V14_25",  "elite_pool/elite_25_H11_V14_1ed8d68dd614.json", "elite_pool"),
        ("H11V14_25",  "elite_pool/elite_25_H11_V14_e7515a78892b.json", "elite_pool"),
        # Family A (12x10 V=9 & H=14, 25 cuts) — 4 workers
        ("FamA_V9",    "elite_pool/elite_25_H16_V9_514c81a41a93.json", "elite_pool"),
        ("FamA_H14",   "elite_pool/elite_25_H14_V11_ee3e2dd65304.json", "elite_pool"),
        ("FamA_c13",   "bh_sol_25_c13.json", "elite_pool"),
        ("FamA_V9b",   "elite_pool/elite_25_H16_V9_0add30da42de.json", "elite_pool"),
        # Brand-new Evo V3 26-cut families (fam0, fam1, fam2, 28f0, 28f2) — 9 workers!
        ("Evo3_fam0",  "pool_evov3_fam0/elite_26_H15_V11_1177e7a6a1f8.json", "pool_evov3_fam0"),
        ("Evo3_fam0",  "pool_evov3_fam0/elite_26_H15_V11_7202f0ca79c6.json", "pool_evov3_fam0"),
        ("Evo3_fam1",  "pool_evov3_fam1/elite_26_H14_V12_f29226212425.json", "pool_evov3_fam1"),
        ("Evo3_fam1",  "pool_evov3_fam1/elite_26_H14_V12_f29226212425.json", "pool_evov3_fam1"),
        ("Evo3_fam2",  "pool_evov3_fam2/elite_26_H13_V13_82d3faee2872.json", "pool_evov3_fam2"),
        ("Evo3_fam2",  "pool_evov3_fam2/elite_26_H13_V13_a48afa1ba0ce.json", "pool_evov3_fam2"),
        ("Evo3_28f0",  "pool_evov3_28f0/elite_26_H15_V11_105b03e093d5.json", "pool_evov3_28f0"),
        ("Evo3_28f2",  "pool_evov3_28f2/elite_26_H14_V12_0a6705919552.json", "pool_evov3_28f2"),
        ("Evo3_28f2",  "pool_evov3_28f2/elite_26_H14_V12_0a6705919552.json", "pool_evov3_28f2"),
    ]

    ctx = mp.get_context("spawn")
    tasks = []
    for i, (nm, sf, pd) in enumerate(specs):
        if not os.path.exists(sf):
            sf = "bh_sol_25_c13.json"
        pdir = os.path.abspath(pd)
        os.makedirs(pdir, exist_ok=True)
        tasks.append((i, nm, sf, pdir, max_sec, 515151 + int(time.time()) % 10000 + i * 6553, (i % 3 == 2)))

    print(f"Launching 28 STUB-SHRINKING GRADIENT + GRID-MORPHING BH v3 workers across ALL 9 elite families ({max_sec:.0f}s)...", flush=True)
    with ctx.Pool(28) as pool:
        res = pool.map(shrink_bh_worker, tasks)
    res.sort()
    print("\n=== STUB-SHRINKING BH V3 SUMMARY ===", flush=True)
    for x in res[:15]:
        print(" ", x)
