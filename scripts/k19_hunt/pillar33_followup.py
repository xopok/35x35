"""Pillar 33 Follow-up: Close all 28 Stage-2 UNKNOWN topologies (120s free-(r,c) CP-SAT) +
audit ALL 30 Pillar-33 PAWS-discovered grids & topologies (complete_mc49 CaDiCaL + 120s free-(r,c) CP-SAT)!"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
K19_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"
GOAL_DIR = os.path.join(K19_DIR, "goal_k19")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, K19_DIR)
sys.path.insert(0, GOAL_DIR)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from dir1_constructive_and_compact_cpsat import intervals_to_rooms, solve_0h0v_interval_free_rc_cpsat
from pillar17_deep_68_77_lp_ok_burst import _mc49_worker


def parse_p33_seeds():
    recs = []
    for l in open(os.path.join(GOAL_DIR, "p33_verified_paws_seeds.txt")):
        v = [int(x) for x in l.split()]
        if not v:
            continue
        H, W, s1 = v[0], v[1], v[2]
        idx = 3
        r = v[idx:idx + H]; idx += H
        c = v[idx:idx + W]; idx += W
        h_iv = [[v[idx + 2 * i], v[idx + 2 * i + 1]] for i in range(H - 1)]; idx += 2 * (H - 1)
        v_iv = [[v[idx + 2 * j], v[idx + 2 * j + 1]] for j in range(W - 1)]
        recs.append({"H": H, "W": W, "r": r, "c": c, "h_iv": h_iv, "v_iv": v_iv})
    return recs


def solve_frc_120(args):
    idx, tag, H, W, h_iv, v_iv, tl = args
    ret = intervals_to_rooms(H, W, [tuple(x) for x in h_iv], [tuple(x) for x in v_iv])
    if ret is None:
        return {"idx": idx, "tag": tag, "status": "BAD"}
    rooms, K_v, X_v, L_v, sig = ret
    st, payload, dt = solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=tl, num_workers=1)
    if st in ("OPTIMAL", "FEASIBLE") and payload is not None:
        r_sol, c_sol, _ = payload
        polys = [(tuple(i * W + j for i, j in cells), sum(r_sol[i] * c_sol[j] for i, j in cells), 0) for cells in rooms]
        g35 = polys_to_grid35(H, W, r_sol, c_sol, polys)
        ok, info = verify_grid35(g35)
        if ok and info["K"] <= 19:
            fn = save_verified_solution(
                g35, info, r_sol, c_sol, polys,
                os.path.join(GOAL_DIR, f"FOUND_K{info['K']}_p33fu_{tag}_{idx}.json"),
            )
            return {"idx": idx, "tag": tag, "status": "SAT", "file": fn, "dt": round(dt, 2)}
    return {"idx": idx, "tag": tag, "status": st, "dt": round(dt, 2), "L": L_v, "X": X_v}


def main():
    t0 = time.time()
    # 1. Collect all PAWS hit grids & topologies
    paws_grids = []
    seen_g = set()
    paws_topos = []
    seen_t = set()
    for fn in sorted(glob.glob(os.path.join(GOAL_DIR, "p33_paws_*_hits.jsonl"))):
        for l in open(fn):
            if not l.strip():
                continue
            d = json.loads(l)
            r, c = d["r"], d["c"]
            gk = (tuple(r), tuple(c))
            if gk not in seen_g:
                seen_g.add(gk)
                paws_grids.append((os.path.basename(fn), d["energy"], d["n_dist"], d["emd"], r, c))
            if "h_iv" in d and "v_iv" in d:
                tk = (d["H"], d["W"], tuple(tuple(x) for x in d["h_iv"]), tuple(tuple(x) for x in d["v_iv"]))
                if tk not in seen_t:
                    seen_t.add(tk)
                    paws_topos.append((f"paws_E{d['energy']}", d["H"], d["W"], d["h_iv"], d["v_iv"]))

    paws_grids.sort(key=lambda x: (x[1], -x[2], x[3]))
    print(f"=== PILLAR 33 FOLLOW-UP: {len(paws_grids)} unique PAWS grids + {len(paws_topos)} PAWS topos ===", flush=True)
    for g in paws_grids[:8]:
        print(f"  PAWS grid E={g[1]} dist={g[2]}/49 emd={g[3]} r={g[4]} c={g[5]}", flush=True)

    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        # Run 2M-conf complete_mc49 on all unique PAWS grids
        mc_tasks = [(i, r, c, 2000000) for i, (_, _, _, _, r, c) in enumerate(paws_grids)]
        mc_res = list(ex.map(_mc49_worker, mc_tasks, chunksize=1))
        mc_c = Counter(x["status"] for x in mc_res)
        mc_mx = max((x["conf"] for x in mc_res), default=0)
        print(f"PAWS grids complete_mc49 (2M): {dict(mc_c)} | max_conf={mc_mx}", flush=True)
        for x in mc_res:
            if x["status"] == "SAT":
                print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (P33 PAWS mc49): {x['file']} !!!\n", flush=True)
                return

        # Re-check all 187 Stage-2 seeds quickly at tl=15s? No, re-check only the ones that took >=14s?
        # Even better: we know 159 closed in <15s (avg 0.3s!), so running all 187 + paws_topos at tl=90s takes ~90s!
        seeds = parse_p33_seeds()
        frc_tasks = [(i, "s2", s["H"], s["W"], s["h_iv"], s["v_iv"], 90.0) for i, s in enumerate(seeds)]
        for j, (tag, H, W, h_iv, v_iv) in enumerate(paws_topos):
            frc_tasks.append((len(seeds) + j, tag, H, W, h_iv, v_iv, 90.0))
        print(f"Running 90s Exact Free-(r, c) AllDifferent CP-SAT on {len(frc_tasks)} topologies (187 Stage-2 + {len(paws_topos)} PAWS)...", flush=True)
        t2 = time.time()
        frc_res = list(ex.map(solve_frc_120, frc_tasks, chunksize=1))
        st_s2 = Counter(x["status"] for x in frc_res if x["tag"] == "s2")
        st_pw = Counter(x["status"] for x in frc_res if x["tag"] != "s2")
        print(f"Free-(r, c) 90s done ({time.time()-t2:.1f}s): Stage-2={dict(st_s2)} | PAWS={dict(st_pw)}", flush=True)
        for x in frc_res:
            if x["status"] == "SAT":
                print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (P33 FREE-RC 90s): {x['file']} !!!\n", flush=True)
                return

    json.dump({
        "paws_grids": len(paws_grids),
        "paws_mc49": dict(mc_c),
        "paws_mc49_max_conf": mc_mx,
        "frc90_s2": dict(st_s2),
        "frc90_paws": dict(st_pw),
        "elapsed_s": round(time.time() - t0, 1),
    }, open(os.path.join(GOAL_DIR, "pillar33_followup_summary.json"), "w"), indent=2)
    print(f"=== PILLAR 33 FOLLOW-UP DONE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
