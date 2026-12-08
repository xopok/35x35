"""Phase 0 Pilot 1: Surgical Champion-A Attacks for Immediate <=22 Cuts.
1A) Champion A 13x10 Exact Bounded 1-Split: zsH=all 12 H-lines, 8 of 9 V-lines zero-split (loop over all 9 split V-lines).
1B) Champion A 12x10 Exact Bounded 2-Split: zsH=all 11 H-lines + 7 of 9 V-lines zero-split, OR 10 H + 8 V.
1C) Band 4+5 Joint Repack (y=18..35) with General_Pool (including U-shape 37 + free x=19) & Band 3+4+5 x=24 escape.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import time
import numpy as np

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAMP_13x10 = os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_07173021cb22.json")
CHAMP_12x10 = os.path.join(ROOT, "pool_famF", "elite_23_H12_V11_10564f8f58d8.json")
CHAMP_12x9 = os.path.join(ROOT, "pool_famF", "elite_24_H13_V11_2bb82fc2abb5.json")


def run_job(job):
    kind = job["kind"]
    tag = job["tag"]
    H, W, r, c = job["H"], job["W"], job["r"], job["c"]
    mode = job["mode"]
    cut_cap = job["cut_cap"]
    zs_h = job["zs_h"]
    zs_v = job["zs_v"]
    tlim = job["time_limit"]
    seed = job["seed"]
    form = job.get("formulation", "euler")
    fixed_cells = job.get("fixed_cells", None)
    free_areas = job.get("free_areas", None)
    ws_polys = job.get("ws_polys", None)

    free_cells = None if fixed_cells is None else (set(range(H * W)) - set(fixed_cells.keys()))
    polys = enumerate_polys_zs(H, W, r, c, free_cells=free_cells, free_areas=free_areas,
                               mode=mode, max_l_span=20, max_c2_cells=5)

    # Filter out polys that would directly violate a zero-split line? (HiGHS handles via constraints)
    ws_idx = None
    if ws_polys is not None:
        pmap = {(tuple(sorted(cl)), a): idx for idx, (cl, a, _) in enumerate(polys)}
        ws_idx = [pmap[(tuple(sorted(cl)), a)] for cl, a in ws_polys if (tuple(sorted(cl)), a) in pmap]
        if len(ws_idx) != len(ws_polys):
            ws_idx = None

    t0 = time.time()
    res = solve_grid_milp(
        H, W, polys,
        target_areas=free_areas if free_areas is not None else list(range(1, 50)),
        formulation=form,
        cut_cap=cut_cap,
        zs_h_lines=zs_h,
        zs_v_lines=zs_v,
        fixed_cells=fixed_cells,
        warm_start_indices=ws_idx,
        feasibility_mode=(cut_cap is not None and ws_idx is None),
        stop_on_bound=cut_cap,
        time_limit=tlim,
        threads=1,
        seed=seed,
        mip_heuristic_effort=0.35,
    )
    dt = time.time() - t0
    out = {"tag": tag, "feasible": res["feasible"], "status": res["status"],
           "obj": res["obj"], "elapsed": dt, "n_p": len(polys), "saved": None}

    if res["feasible"] and len(res["chosen"]) > 0:
        chosen_polys = [(polys[k][0], polys[k][1]) for k in res["chosen"]]
        if fixed_cells is not None:
            # Reconstruct full 35x35 grid from fixed_polys + chosen_polys
            full_polys = list(job["fixed_polys"]) + chosen_polys
        else:
            full_polys = chosen_polys
        grid = polys_to_grid35(H, W, r, c, full_polys)
        ver = verify_grid35(grid)
        out["verified"] = ver
        if ver["ok"] and ver["cuts"] <= 22:
            fpath, _ = save_verified_solution(grid, tag=tag)
            out["saved"] = fpath
            print(f"!!! BREAKTHROUGH [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) saved -> {fpath}", flush=True)
        else:
            print(f"[{tag}] feasible cuts={ver.get('cuts','?')} ok={ver.get('ok')} ({dt:.1f}s, {res['status']})", flush=True)
    else:
        print(f"[{tag}] {res['status']} np={len(polys)} ({dt:.1f}s)", flush=True)
    return out


def build_window_job(champ_path, free_row_range, free_col_range, tag, mode=2, tlim=90.0, seed=1, c_perm=None):
    with open(champ_path) as f:
        d = json.load(f)
    H, W, r, c = d["H"], d["W"], list(d["r"]), list(d["c"])
    if c_perm is not None:
        # Only valid if we unfreeze all polys touching permuted columns
        c = list(c_perm)
    fixed_cells = {}
    fixed_polys = []
    free_areas = []
    for it in d["polys"]:
        cells = it["cells"]
        ar = it["area"]
        in_win = any((cl // W) in free_row_range and (cl % W) in free_col_range for cl in cells)
        if in_win:
            free_areas.append(ar)
        else:
            fixed_polys.append((tuple(cells), ar))
            for cl in cells:
                fixed_cells[cl] = ar
    return {
        "kind": "window",
        "tag": tag,
        "H": H, "W": W, "r": r, "c": c,
        "mode": mode,
        "cut_cap": 22,
        "zs_h": set(),
        "zs_v": set(),
        "fixed_cells": fixed_cells,
        "fixed_polys": fixed_polys,
        "free_areas": sorted(free_areas),
        "time_limit": tlim,
        "seed": seed,
        "formulation": "flow_reflex",
    }


def main():
    with open(CHAMP_13x10) as f:
        d13 = json.load(f)
    with open(CHAMP_12x10) as f:
        d12 = json.load(f)
    with open(CHAMP_12x9) as f:
        d129 = json.load(f)

    jobs = []
    seed = 100

    # 1A. Champion A 13x10: zsH=all 12 H-lines, allow AT MOST 1 V-line to split (loop over all 9 V-lines!)
    all_h13 = set(range(d13["H"] - 1))
    all_v13 = set(range(d13["W"] - 1))
    for split_v in [4, 2, 5, 1, 3, 6, 7, 0, 8]:  # prioritize x=12 (idx 4), x=6 (idx 2), x=24 (idx 6)
        zs_v = all_v13 - {split_v}
        jobs.append({
            "kind": "13x10_1split",
            "tag": f"p0_13x10_zsH_sv{split_v}_m1",
            "H": d13["H"], "W": d13["W"], "r": d13["r"], "c": d13["c"],
            "mode": 1, "cut_cap": 22, "zs_h": all_h13, "zs_v": zs_v,
            "time_limit": 90.0, "seed": seed, "formulation": "euler",
        })
        seed += 1

    # 1B. Champion A 12x10: zsH=all 11 H-lines + 7 V-lines zero-split (2 split V-lines -> <=22!)
    all_h12 = set(range(d12["H"] - 1))
    all_v12 = set(range(d12["W"] - 1))
    for sv1, sv2 in [(4, 6), (2, 6), (2, 4), (5, 6), (3, 6), (4, 7)]:
        jobs.append({
            "kind": "12x10_0H2V",
            "tag": f"p0_12x10_0H_sv{sv1}_{sv2}_m1",
            "H": d12["H"], "W": d12["W"], "r": d12["r"], "c": d12["c"],
            "mode": 1, "cut_cap": 22, "zs_h": all_h12, "zs_v": all_v12 - {sv1, sv2},
            "time_limit": 90.0, "seed": seed, "formulation": "euler",
        })
        seed += 1

    # 1C. FamF 12x9 (base=19!): zsH=all 11 H-lines, target <=22 (allows up to 3 V-splits!)
    jobs.append({
        "kind": "12x9_zsH",
        "tag": "p0_12x9_zsH_m1",
        "H": d129["H"], "W": d129["W"], "r": d129["r"], "c": d129["c"],
        "mode": 1, "cut_cap": 22, "zs_h": set(range(d129["H"] - 1)), "zs_v": set(),
        "time_limit": 120.0, "seed": seed, "formulation": "euler",
    })
    seed += 1
    jobs.append({
        "kind": "12x9_zsV",
        "tag": "p0_12x9_zsV_m1",
        "H": d129["H"], "W": d129["W"], "r": d129["r"], "c": d129["c"],
        "mode": 1, "cut_cap": 22, "zs_h": set(), "zs_v": set(range(d129["W"] - 1)),
        "time_limit": 120.0, "seed": seed, "formulation": "euler",
    })
    seed += 1

    # 1D. Surgical Windows on 13x10 & 12x10 with General_Pool (mode=2, includes U-shape 37 & T/Z!)
    # Band 4+5 (rows 6..12 on 13x10, rows 6..11 on 12x10)
    jobs.append(build_window_job(CHAMP_13x10, set(range(6, 13)), set(range(10)), "p0_winA_13x10_b45_m2", mode=2, tlim=90.0, seed=seed))
    seed += 1
    jobs.append(build_window_job(CHAMP_12x10, set(range(6, 12)), set(range(10)), "p0_winA_12x10_b45_m2", mode=2, tlim=90.0, seed=seed))
    seed += 1
    # Band 3+4+5 right side (rows 4..12, cols 2..9)
    jobs.append(build_window_job(CHAMP_13x10, set(range(4, 13)), set(range(2, 10)), "p0_winB_13x10_b345r_m2", mode=2, tlim=120.0, seed=seed))
    seed += 1
    jobs.append(build_window_job(CHAMP_12x10, set(range(4, 12)), set(range(2, 10)), "p0_winB_12x10_b345r_m2", mode=2, tlim=120.0, seed=seed))
    seed += 1
    # Band 3+4+5 with permuted c5..c8 ([6,5,4,5] -> [5,6,5,4] and [6,5,5,4])
    for pname, c_new in [("5654", [2,3,1,6,1,5,6,5,4,2]), ("6554", [2,3,1,6,1,6,5,5,4,2])]:
        jobs.append(build_window_job(CHAMP_12x10, set(range(4, 12)), set(range(5, 10)),
                                     f"p0_winB_12x10_c{pname}_m2", mode=2, tlim=90.0, seed=seed, c_perm=c_new))
        seed += 1

    print(f"Launching Pilot 1 (Champion-A Surgery): {len(jobs)} jobs across 12 workers...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(12) as pool:
        results = pool.map(run_job, jobs)
    hits = [r for r in results if r.get("saved")]
    print(f"Pilot 1 finished: {len(hits)} verified <=22 solutions!", flush=True)


if __name__ == "__main__":
    main()
