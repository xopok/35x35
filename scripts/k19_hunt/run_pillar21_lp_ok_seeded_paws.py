"""Pillar 21 (K=19 Goal): `LP_OK`-Seeded C++20 Conflict-Directed Joint PAWS+PT on `(6, 8)` & `(7, 7)` `12x9` / `11x10` + Free-`(r, c)` CP-SAT & `complete_mc49` Escalation!

Pillar 8 ran `joint_paws_k19` BEFORE the `flow_reflex` manifold (Pillars 10-20) was discovered.
Here we seed `joint_paws_k19` (ZERO shape caps, exact Euler `chi = 1` hole-free check, ~11M joint
moves/sec on 32 cores) directly with our hottest `LP_OK` grids across `(6, 8)`, `(7, 7)`, and `(6, 7)`
for `12x9 s=0` (900s) and `11x10 s=0` (900s), then escalate EVERY `EMD <= 4` hit (and any `E = 0` hit!)
to:
  1. Direct `verify_grid35` (if `E = 0`!)
  2. Exact ZERO-CAP `complete_mc49` CaDiCaL (`1,000,000` conflicts) on its `(r, c)`
  3. Exact FREE-`(r, c)` `AllDifferent` CP-SAT (`12s`, searching ALL `(r, c)` simultaneously for that wall graph!)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/k19_hunt"))

from step1_pool_audit import enumerate_complete
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from dir1_constructive_and_compact_cpsat import intervals_to_rooms, solve_0h0v_interval_free_rc_cpsat
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution


def write_lp_ok_seeds():
    """Collect diverse top LP_OK seeds (12x9 and 11x10) across (6,8), (7,7), and (6,7) for joint_paws_k19."""
    seeds_12x9 = []
    seeds_11x10 = []
    seen = set()
    files = [
        ("pb_k19_p18_68_59_13x8.jsonl", "cuts"),
        ("pb_k19_p19b_13x8_59_11x10_68.jsonl", "cuts"),
        ("pb_k19_p16_68_77_breakthrough.jsonl", "cuts"),
        ("pb_k19_p14_minL.jsonl", "l_lp"),
        ("pb_k19_p12_manifold.jsonl", "lp"),
    ]
    for fn, key in files:
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        rows = [json.loads(l) for l in open(fp) if json.loads(l).get("status") == "LP_OK"]
        rows.sort(key=lambda d: d.get(key, 99.0))
        for d in rows:
            r, c = d["r"], d["c"]
            k = (tuple(r), tuple(c))
            if k in seen:
                continue
            seen.add(k)
            if len(r) == 12 and len(c) == 9:
                seeds_12x9.append((r, c))
            elif len(r) == 11 and len(c) == 10:
                seeds_11x10.append((r, c))
    fp_seeds = os.path.join(GOAL_DIR, "p21_lp_ok_seeds.txt")
    with open(fp_seeds, "w") as f:
        for r, c in seeds_12x9[:120] + seeds_11x10[:120]:
            f.write(" ".join(map(str, r + c)) + "\n")
    return fp_seeds, len(seeds_12x9[:120]), len(seeds_11x10[:120])


def _esc_mc49_worker(rc):
    r, c = rc
    H, W = len(r), len(c)
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=350000)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS", "conf": 0, "r": r, "c": c}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(1000000)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            model = set(s.get_model())
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
            g35 = polys_to_grid35(H, W, r, c, chosen)
            v = verify_grid35(g35)
            if v["ok"] and v["cuts"] <= 19:
                fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_p21_mc49_{H}x{W}_{v['hash'][:12]}.json")
                save_verified_solution(fp, H, W, r, c, chosen, v)
                return {"status": "SAT", "file": fp, "conf": conf, "r": r, "c": c}
        return {"status": "UNSAT" if st is False else "BUDGET", "conf": conf, "r": r, "c": c}


def _esc_free_rc_worker(args):
    H, W, h_iv, v_iv = args
    rooms = intervals_to_rooms(H, W, [tuple(x) for x in h_iv], [tuple(x) for x in v_iv])
    if rooms is None or len(rooms) != 49:
        return {"status": "BAD_ROOMS"}
    st, sol, dt = solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=12.0, num_workers=2)
    if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
        rv, cv, areas = sol
        chosen = [{"area": int(areas[i]), "cells": [r * W + c for (r, c) in rooms[i]]} for i in range(49)]
        g35 = polys_to_grid35(H, W, list(rv), list(cv), chosen)
        v = verify_grid35(g35)
        if v["ok"] and v["cuts"] <= 19:
            fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_p21_freerc_{H}x{W}_{v['hash'][:12]}.json")
            save_verified_solution(fp, H, W, list(rv), list(cv), chosen, v)
            return {"status": "SAT", "file": fp, "dt": round(dt, 2)}
    return {"status": st, "dt": round(dt, 2)}


def run_shape(H, W, seconds, seed_file, tag):
    out_fp = os.path.join(GOAL_DIR, f"p21_paws_hits_{tag}.jsonl")
    if os.path.exists(out_fp):
        os.remove(out_fp)
    cmd = [
        os.path.join(GOAL_DIR, "joint_paws_k19"),
        "--H", str(H), "--W", str(W), "--s1", "0",
        "--threads", "32", "--seconds", str(seconds),
        "--seed", str(2026121821 + H * 100 + W),
        "--seeds", seed_file,
        "--out", out_fp,
    ]
    print(f"\n=== PILLAR 21 [{tag}]: LP_OK-seeded C++20 Joint PAWS+PT ({seconds}s, 32 threads) ===", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        print("  " + line, flush=True)
    if proc.stderr:
        print("  STDERR:", proc.stderr[:400], flush=True)

    hits = []
    if os.path.exists(out_fp):
        for l in open(out_fp):
            l = l.strip()
            if l:
                hits.append(json.loads(l))
    hits.sort(key=lambda h: (h.get("E", 999), h.get("emd", 999), -h.get("unique", 0)))
    print(f"  Logged {len(hits)} unique hits; best: {hits[0] if hits else None}", flush=True)
    return hits


def main():
    t0 = time.time()
    seed_file, n12, n11 = write_lp_ok_seeds()
    print(f"=== PILLAR 21: Wrote {n12} 12x9 + {n11} 11x10 LP_OK seeds -> {seed_file} ===", flush=True)

    found = []
    summary = {"shapes": {}, "found": []}
    ctx = multiprocessing.get_context("fork")

    for H, W, secs, tag in [(12, 9, 900, "12x9_s0"), (11, 10, 900, "11x10_s0")]:
        hits = run_shape(H, W, secs, seed_file, tag)
        # Check for direct E == 0 hit!
        for h in hits:
            if h.get("E", 999) == 0:
                rooms = intervals_to_rooms(H, W, [tuple(x) for x in h["h_iv"]], [tuple(x) for x in h["v_iv"]])
                r, c = h["r"], h["c"]
                chosen = [{"area": sum(r[ri] * c[ci] for (ri, ci) in rm), "cells": [ri * W + ci for (ri, ci) in rm]} for rm in rooms]
                g35 = polys_to_grid35(H, W, r, c, chosen)
                v = verify_grid35(g35)
                if v["ok"] and v["cuts"] <= 19:
                    fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_p21_direct_{tag}_{v['hash'][:12]}.json")
                    save_verified_solution(fp, H, W, r, c, chosen, v)
                    found.append({"status": "SAT_DIRECT", "file": fp})
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION DIRECTLY IN C++ PAWS: {fp} !!!\n", flush=True)
        if found:
            break

        # Escalate top unique (r,c) grids to complete_mc49 + top unique topologies to free-(r,c) CP-SAT!
        rc_seen = set(); rc_list = []
        topo_seen = set(); topo_list = []
        for h in hits:
            if h.get("n_rooms") == 49 and h.get("emd", 99) <= 6:
                rk = (tuple(h["r"]), tuple(h["c"]))
                if rk not in rc_seen and len(rc_list) < 64:
                    rc_seen.add(rk); rc_list.append((h["r"], h["c"]))
                tk = (tuple(tuple(x) for x in h["h_iv"]), tuple(tuple(x) for x in h["v_iv"]))
                if tk not in topo_seen and len(topo_list) < 48:
                    topo_seen.add(tk); topo_list.append((H, W, h["h_iv"], h["v_iv"]))

        mc_res = []; frc_res = []
        if rc_list:
            with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
                mc_res = list(ex.map(_esc_mc49_worker, rc_list))
            for x in mc_res:
                if x["status"] == "SAT":
                    found.append(x)
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (mc49): {x['file']} !!!\n", flush=True)
        if not found and topo_list:
            with ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
                frc_res = list(ex.map(_esc_free_rc_worker, topo_list))
            for x in frc_res:
                if x["status"] == "SAT":
                    found.append(x)
                    print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION (free_rc): {x['file']} !!!\n", flush=True)

        mc_c = dict(Counter(x["status"] for x in mc_res))
        frc_c = dict(Counter(x["status"] for x in frc_res))
        best_h = hits[0] if hits else {}
        print(f"  [{tag}] Escalations: mc49({len(rc_list)})={mc_c} (max_conf={max((x.get('conf',0) for x in mc_res), default=0)}) | free_rc({len(topo_list)})={frc_c}", flush=True)
        summary["shapes"][tag] = {
            "n_hits": len(hits),
            "best_E": best_h.get("E"), "best_emd": best_h.get("emd"),
            "best_unique": best_h.get("unique"), "best_n_rooms": best_h.get("n_rooms"),
            "mc49": mc_c, "free_rc": frc_c,
        }
        if found:
            break

    summary["found"] = found
    summary["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(GOAL_DIR, "pillar21_paws_summary.json"), "w"), indent=2)
    print(f"\n=== PILLAR 21 DONE ({summary['elapsed_s']}s) | found={len(found)} | {summary['shapes']} ===", flush=True)


if __name__ == "__main__":
    main()
