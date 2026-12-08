import os
import sys
import time
import random
import glob
import multiprocessing as mp

from refine_35x35 import json_to_grid35, verify_grid35, extract_coords
from smash_25 import get_adj_and_segs
from mega_bh import load_elite_pool, save_to_pool
from mega_bh_v3_shrink import shrink_bh_worker
from deep_window_24 import pick_large_window
from assault_24_all3 import solve_exact_rl_subproblem
from zerosplit_22_24 import solve_tu_zerosplit


def lw_famF_worker(args):
    cid, seed_file, pool_dir, max_sec, rng_seed = args
    rng = random.Random(rng_seed)
    t0 = time.time()
    it = 0
    hits = 0
    while time.time() - t0 < max_sec:
        it += 1
        gmin, elist = load_elite_pool(pool_dir)
        if elist and gmin <= 25:
            sf = rng.choice([f for c, f in elist if c == gmin])
            target = gmin - 1
        else:
            sf = seed_file
            target = 24
        grid = json_to_grid35(sf)
        cuts, hc, vc, h_segs, v_segs, adj = get_adj_and_segs(grid)
        ys, xs = extract_coords(grid)
        free, eys, exs = pick_large_window(grid, adj, h_segs, v_segs, ys, xs, rng)
        rem = max_sec - (time.time() - t0)
        if rem < 12.0: break
        tl = min(rem, rng.uniform(45.0, 90.0))
        mpl = 2 if rng.random() < 0.45 else None
        out = solve_exact_rl_subproblem(grid, free, eys, exs, max_total_cuts=target,
                                        time_limit=tl, jitter_rng=rng, max_per_line=mpl)
        if out is not None:
            nc, nh, nv, ng = out
            hits += 1
            saved = save_to_pool(ng, nc, nh, nv, pool_dir)
            nys, nxs = extract_coords(ng)
            print(f"*** [LW-FamF-{cid:2d}] JACKPOT!! cuts={nc} ({nh}H+{nv}V) {len(nys)-1}x{len(nxs)-1} free={len(free)} it={it} ({time.time()-t0:.0f}s) -> {os.path.basename(saved or '')}", flush=True)
    print(f"[LW-FamF-{cid:2d}] Done it={it} hits={hits}", flush=True)
    return ("LW", cid, it, hits)


def dispatch(args):
    tag = args[0]
    if tag == "SHK":
        return shrink_bh_worker(args[1:])
    elif tag == "LW":
        return lw_famF_worker(args[1:])
    else:
        return solve_tu_zerosplit(args[1:])


if __name__ == "__main__":
    max_sec = float(sys.argv[1]) if len(sys.argv) > 1 else 2700.0
    pool_F = os.path.abspath("pool_famF")
    os.makedirs(pool_F, exist_ok=True)
    famF_25 = "evo_v4_sols/evov3_c25_H12W9_b19_4290e677f712.json"

    rF = [1, 3, 1, 4, 2, 7, 3, 5, 4, 2, 1, 2]
    cF = [2, 3, 7, 1, 6, 5, 4, 5, 2]

    tasks = []
    # 16 Stub-Shrinking + Grid-Morphing BH v3 workers dedicated to brand-new Family F (12x9, 13H+12V=25)!
    for i in range(16):
        isolated = (i >= 12)
        tasks.append(("SHK", i, "FamF_12x9", famF_25, pool_F, max_sec, 919191 + int(time.time()) % 10000 + i * 7919, isolated))

    # 6 Pure-Rect+L Large-Window (34..42 free shapes, 45..90s HiGHS) workers on Family F!
    for j in range(6):
        cid = 16 + j
        tasks.append(("LW", cid, famF_25, pool_F, max_sec, 929292 + int(time.time()) % 10000 + cid * 7919))

    # 4 Full-Board Exact Pure-Rect+L / TU-Zero-Split solves on Family F (12x9, base=19!)
    exact_specs = [
        ("FamF_12x9_m2",   rF, cF, False, False, 24, 2),
        ("FamF_12x9_free", rF, cF, False, False, 24, None),
        ("FamF_12x9_zsH",  rF, cF, True,  False, 24, None),
        ("FamF_12x9_zsV",  rF, cF, False, True,  24, None),
    ]
    for k, (nm, r, c, zh, zv, tgt, mpl) in enumerate(exact_specs):
        cid = 22 + k
        tasks.append(("ZS", cid, nm, r, c, zh, zv, tgt, mpl, min(1200.0, max_sec), 939393 + k * 997, pool_F))

    # 2 extra Stub-Shrinking workers on Evo V4's new 12x9 max=(6,7) hybrid & Family E's 12x12 zero-V-split!
    tasks.append(("SHK", 26, "Evo4_max6", "evo_v4_sols/evov3_c28_H12W9_b19_971b07ca960a.json", pool_F, max_sec, 949494, True))
    tasks.append(("SHK", 27, "FamE_12x12", "pool_evov3_28f0/elite_25_H14_V11_c54045699924.json", os.path.abspath("pool_evov3_28f0"), max_sec, 959595, True))

    ctx = mp.get_context("spawn")
    print(f"Launching 28 GRAND FINALE workers ({max_sec:.0f}s): swarming brand-new Evo-V4 Family F (12x9, 13H+12V=25, 40 rects)!", flush=True)
    with ctx.Pool(28) as pool:
        pool.map(dispatch, tasks)

    gmin, elist = load_elite_pool(pool_F)
    print(f"\n=== GRAND FINALE DONE === Family F Best: {gmin}, pool size: {len(elist)}", flush=True)
    elist.sort()
    for c, f in elist[:15]:
        print(f"  {c:2d} cuts: {os.path.basename(f)}")
