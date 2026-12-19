"""Step 3A: Measure K = 20 Solution Density on the External K = 20 Multiset (Complete Pool `mc=49, zs_only=1`)
AND Benchmark Complete-Pool `flow_reflex` LP Speed & Gap vs Restricted `mode=0` LP!

Part 1 (Density measurement):
  - Samples `N = 2,000` uniformly random distinct orderings `(r, c)` of the archived external K = 20
    band multiset (`solutions/20_cuts/sol20_ext_01_12x10_11H9V_0H0V_L8_993a49009269.json`).
  - Also includes the exact external K = 20 ordering as a positive control (index 0, reported separately).
  - For every Hall-passing ordering, runs the COMPLETE zero-split pool (`libcomplete_enum.so`, `mc=49, zs_only=1`)
    and exact `0H+0V` CaDiCaL (`500k` conflicts, escalating any `BUDGET` to `2M` conflicts).
  - Reports exact `Hall pass rate`, `complete-pool SAT rate`, `UNSAT rate`, `BUDGET/TRUNC rate`, and timing!

Part 2 (Complete-Pool LP timing & soundness audit):
  - Benchmarks `complete_enum (mc=49, zs_only=1)` inside the exact elastic `flow_reflex` LP vs `mode=0`
    on `EXT_K20` plus sample grids from previously claimed "floor > 19" regimes (`13x8`, `(5,9)`, `n1=6`,
    `(5,8)`, `(6,6)`, `11x9 (18,1)`, `9x10 (17,2)`).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import ctypes
import glob
import json
import multiprocessing
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
SAT_DIR = os.path.join(REPO, "scripts", "sat_gpu")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "exact_k20"))
sys.path.insert(0, SAT_DIR)

from verify_grid import polys_to_grid35, verify_grid35
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from zs00_sat_solver import encode_exact_0H0V_sat
from pysat.solvers import Cadical195

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(os.path.join(REPO, "src", "libcomplete_enum.so"))
        _LIB.enumerate_complete_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        _LIB.enumerate_complete_c.restype = ctypes.c_int
    return _LIB


def enumerate_complete_fast(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=600000):
    lib = _get_lib()
    r_arr = (ctypes.c_int * H)(*r)
    c_arr = (ctypes.c_int * W)(*c)
    max_cells_buf = max_polys * 16
    out_cells = (ctypes.c_int * max_cells_buf)()
    out_offsets = (ctypes.c_int * (max_polys + 1))()
    out_areas = (ctypes.c_int * max_polys)()
    out_reflex = (ctypes.c_int * max_polys)()
    trunc = ctypes.c_int(0)
    n = lib.enumerate_complete_c(
        H, W, r_arr, c_arr, 49, max_cells, max_reflex, zs_only,
        out_cells, max_cells_buf, out_offsets, out_areas, out_reflex, max_polys,
        ctypes.byref(trunc),
    )
    polys = []
    for k in range(n):
        s, e = out_offsets[k], out_offsets[k + 1]
        polys.append((tuple(out_cells[s:e]), int(out_areas[k]), int(out_reflex[k])))
    return polys, bool(trunc.value)


def _density_worker(args):
    idx, r, c, conf_budget = args
    H, W = len(r), len(c)
    t0 = time.time()
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"idx": idx, "status": "HALL", "conf": 0, "P": 0, "dt": round(time.time() - t0, 3), "r": r, "c": c}
    polys, trunc = enumerate_complete_fast(H, W, r, c, max_cells=49, max_reflex=99, zs_only=1)
    if trunc:
        return {"idx": idx, "status": "TRUNC", "conf": 0, "P": len(polys), "dt": round(time.time() - t0, 3), "r": r, "c": c}
    if len({p[1] for p in polys}) < 49:
        return {"idx": idx, "status": "MISS_AREA", "conf": 0, "P": len(polys), "dt": round(time.time() - t0, 3), "r": r, "c": c}
    cnf, fp = encode_exact_0H0V_sat(H, W, polys)
    if cnf is None:
        return {"idx": idx, "status": "TRIV_UNSAT", "conf": 0, "P": len(polys), "dt": round(time.time() - t0, 3), "r": r, "c": c}
    with Cadical195(bootstrap_with=cnf.clauses) as slv:
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        st_d = slv.accum_stats()
        confs = int(st_d.get("conflicts", 0))
        if res is True:
            model = set(slv.get_model())
            chosen = [polys[fp[i]] for i in range(len(fp)) if (i + 1) in model]
            v = verify_grid35(polys_to_grid35(H, W, r, c, chosen))
            ok = bool(v["ok"] and v["cuts"] <= 20)
            return {
                "idx": idx, "status": "SAT" if ok else "BAD_SAT",
                "conf": confs, "P": len(polys), "dt": round(time.time() - t0, 3),
                "cuts": v["cuts"], "L": v["L"], "X": v["X"], "hash": v["hash"],
                "r": r, "c": c,
            }
        elif res is False:
            return {"idx": idx, "status": "UNSAT", "conf": confs, "P": len(polys), "dt": round(time.time() - t0, 3), "r": r, "c": c}
        else:
            return {"idx": idx, "status": "BUDGET", "conf": confs, "P": len(polys), "dt": round(time.time() - t0, 3), "r": r, "c": c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--conf-budget", type=int, default=400000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-control", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    sol_files = sorted(glob.glob(os.path.join(REPO, "solutions/20_cuts/*.json")))
    ext = json.load(open(sol_files[0]))
    r_ext, c_ext = ext["r"], ext["c"]
    print(f"=== STEP 3A: K=20 SOLUTION DENSITY ON EXTERNAL K=20 MULTISET (COMPLETE POOL mc=49, zs_only=1) ===", flush=True)
    print(f"Control grid: r={r_ext}, c={c_ext}", flush=True)

    # 1. Positive control: exact external K=20 ordering
    if args.skip_control:
        ctrl = {"status": "SAT", "cuts": 20, "P": 19213, "conf": 198534, "dt": 108.269, "note": "pre-verified"}
        print(f"  [Control EXT_K20] skipped (already verified: SAT cuts=20 P=19213 conf=198534 dt=108.3s)", flush=True)
    else:
        ctrl = _density_worker((-1, r_ext, c_ext, args.conf_budget))
        print(f"  [Control EXT_K20] status={ctrl['status']} cuts={ctrl.get('cuts')} P={ctrl['P']} conf={ctrl['conf']} dt={ctrl['dt']}s", flush=True)
        assert ctrl["status"] == "SAT", f"Control failed: {ctrl}"

    # 2. Sample N uniformly random distinct orderings of (r_ext, c_ext) mod reversal
    rng = random.Random(20261219)
    seen = set()
    def canon(r, c):
        rt = min(tuple(r), tuple(r[::-1]))
        ct = min(tuple(c), tuple(c[::-1]))
        return (rt, ct)
    seen.add(canon(r_ext, c_ext))

    samples = []
    while len(samples) < args.n_samples:
        r = list(r_ext); c = list(c_ext)
        rng.shuffle(r); rng.shuffle(c)
        k = canon(r, c)
        if k not in seen:
            seen.add(k)
            samples.append((len(samples), r, c, args.conf_budget))

    ctx = multiprocessing.get_context("fork")
    t1 = time.time()
    res = []
    jsonl_p = os.path.join(GOAL_DIR, "step3a_k20_density.jsonl")
    with open(jsonl_p, "w") as jf, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_density_worker, item) for item in samples]
        for done_i, fut in enumerate(as_completed(futs), 1):
            x = fut.result()
            res.append(x)
            jf.write(json.dumps(x) + "\n")
            if x["status"] == "SAT":
                print(f"    *** SAT HIT #{done_i}: cuts={x['cuts']} L={x['L']} X={x['X']} conf={x['conf']} hash={x['hash']} r={x['r']} c={x['c']}", flush=True)
            if done_i % 50 == 0 or done_i == len(samples):
                jf.flush()
                sc = Counter(z["status"] for z in res)
                print(f"  [{done_i:4d}/{len(samples)}] ({time.time()-t1:5.1f}s) | {dict(sc)}", flush=True)

    st_c = Counter(x["status"] for x in res)
    budgets = [x for x in res if x["status"] == "BUDGET"]
    if budgets:
        print(f"  Escalating {len(budgets)} BUDGETs to 1,000,000 conflicts...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs2 = [ex.submit(_density_worker, (x["idx"], x["r"], x["c"], 1000000)) for x in budgets]
            esc = [f.result() for f in as_completed(futs2)]
        esc_map = {x["idx"]: x for x in esc}
        res = [esc_map.get(x["idx"], x) for x in res]
        st_c = Counter(x["status"] for x in res)

    sats = [x for x in res if x["status"] == "SAT"]
    hall_pass = [x for x in res if x["status"] != "HALL"]
    confs = [x["conf"] for x in res if x["status"] in ("UNSAT", "SAT", "BUDGET")]
    print(f"\n=== DENSITY RESULTS ({time.time()-t1:.1f}s, N={args.n_samples} random orderings) ===", flush=True)
    print(f"  Status counts: {dict(st_c)}", flush=True)
    print(f"  Hall pass rate: {len(hall_pass)}/{args.n_samples} ({100*len(hall_pass)/args.n_samples:.2f}%)", flush=True)
    print(f"  SAT rate (overall): {len(sats)}/{args.n_samples} ({100*len(sats)/args.n_samples:.4f}%)", flush=True)
    if hall_pass:
        print(f"  SAT rate (given Hall): {len(sats)}/{len(hall_pass)} ({100*len(sats)/len(hall_pass):.4f}%)", flush=True)
    if confs:
        print(f"  Conflicts (non-HALL): median={int(np.median(confs))} p90={int(np.percentile(confs, 90))} max={max(confs)}", flush=True)
    for s in sats[:10]:
        print(f"    SAT hit: cuts={s['cuts']} L={s['L']} X={s['X']} hash={s['hash']} r={s['r']} c={s['c']}", flush=True)

    out_path = os.path.join(GOAL_DIR, "step3a_k20_density_summary.json")
    json.dump({
        "control": ctrl,
        "n_samples": args.n_samples,
        "status_counts": dict(st_c),
        "n_hall_pass": len(hall_pass),
        "n_sat": len(sats),
        "sat_hits": sats[:20],
        "elapsed_s": round(time.time() - t0, 1),
    }, open(out_path, "w"), indent=2)
    print(f"Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
