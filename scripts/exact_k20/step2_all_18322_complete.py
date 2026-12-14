"""Step 2 (Guarded 2-Phase Exhaustive Run): Check ALL 18,322 Step-2 Skeleton Grids on 32 Cores!
  - Phase A (~3-5m): Checks ALL 18,322 grids (10,577 20-line 0H+0V + 7,745 19-line s<=1)
                     under fast mode=2 (mc<=5) on 32 persistent workers (unblocked as_completed!).
  - Phase B (~12m):  Upgrades Phase-A UNKNOWN grids + diverse grids across L=6, L=5, L=4 to the
                     TRUE `max_cells=49, max_reflex=99` complete shape pool (with 12M DFS-node guard
                     so [1,1,1,1,1] clusters never hang; truncated grids are explicitly flagged
                     TRUNCATED_DFS and NEVER miscounted as UNSAT!).
"""
import ctypes
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step2_all18322")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, EX_DIR)

from fast_enum_zs import enumerate_polys_zs
from zs00_sat_solver import encode_exact_0H0V_sat
from s1_sinzfree_sat import encode_exact_1split_sat
from euler_sat_encoder import solve_cadical
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution

_lib = None


def _get_lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(EX_DIR, "libcomplete_enum.so"))
        _lib.enumerate_complete_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        _lib.enumerate_complete_c.restype = ctypes.c_int
        _lib.enumerate_complete_s1_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        _lib.enumerate_complete_s1_c.restype = ctypes.c_int
    return _lib


def enum_0h0v_mc49(H, W, r, c, max_polys=180000):
    lib = _get_lib()
    r_arr = (ctypes.c_int * H)(*r)
    c_arr = (ctypes.c_int * W)(*c)
    max_cb = max_polys * 14
    oc = (ctypes.c_int * max_cb)()
    oo = (ctypes.c_int * (max_polys + 1))()
    oa = (ctypes.c_int * max_polys)()
    orx = (ctypes.c_int * max_polys)()
    tr = ctypes.c_int(0)
    n = lib.enumerate_complete_c(H, W, r_arr, c_arr, 49, 49, 99, 1, oc, max_cb, oo, oa, orx, max_polys, ctypes.byref(tr))
    if tr.value:
        return [], int(tr.value)
    return [(tuple(oc[oo[k]:oo[k + 1]]), int(oa[k]), int(orx[k])) for k in range(n)], 0


def enum_s1_mc49(H, W, r, c, split_dir, split_idx, max_polys=180000):
    lib = _get_lib()
    r_arr = (ctypes.c_int * H)(*r)
    c_arr = (ctypes.c_int * W)(*c)
    max_cb = max_polys * 14
    oc = (ctypes.c_int * max_cb)()
    oo = (ctypes.c_int * (max_polys + 1))()
    oa = (ctypes.c_int * max_polys)()
    orx = (ctypes.c_int * max_polys)()
    tr = ctypes.c_int(0)
    n = lib.enumerate_complete_s1_c(H, W, r_arr, c_arr, 49, 49, 99, split_dir, split_idx, oc, max_cb, oo, oa, orx, max_polys, ctypes.byref(tr))
    if tr.value:
        return [], int(tr.value)
    return [(tuple(oc[oo[k]:oo[k + 1]]), int(oa[k]), int(orx[k])) for k in range(n)], 0


def _worker_mode2(args):
    """Phase A worker: exact mode=2 (mc<=5) K<=20 check on one grid."""
    gid, H, W, r, c, tl_20, tl_19 = args
    hv = (H - 1) + (W - 1)
    polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
    if hv == 20:
        cnf, fp = encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=())
        if cnf is None:
            return gid, "UNSAT_MODE2_MC5", None
        st, ch, _ = solve_cadical(cnf, len(fp), time_limit=tl_20, seed=100 + gid)
        if st == "SAT":
            return gid, "SAT", [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch]
        return gid, ("UNSAT_MODE2_MC5" if st == "UNSAT" else "UNKNOWN"), None
    else:
        lines = [("H", i) for i in range(H - 1)] + [("V", j) for j in range(W - 1)]
        for li, sl in enumerate(lines):
            cnf, fp = encode_exact_1split_sat(H, W, polys, split_line=sl, fixed_poly_indices=())
            if cnf is None:
                continue
            st, ch, _ = solve_cadical(cnf, len(fp), time_limit=tl_19, seed=300 + gid * 23 + li)
            if st == "SAT":
                return gid, "SAT", [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch]
            if st != "UNSAT":
                return gid, "UNKNOWN", None
        return gid, "UNSAT_MODE2_MC5", None


def _worker_mc49(args):
    """Phase B worker: TRUE max_cells=49, max_reflex=99 complete pool K<=20 check on one grid."""
    gid, H, W, r, c, tl_20, tl_19 = args
    hv = (H - 1) + (W - 1)
    if hv == 20:
        polys, tr = enum_0h0v_mc49(H, W, r, c, max_polys=180000)
        if tr:
            return gid, f"TRUNCATED_{tr}", None, 0
        cnf, fp = encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=())
        if cnf is None:
            return gid, "PROVEN_UNSAT_MC49", None, len(polys)
        st, ch, _ = solve_cadical(cnf, len(fp), time_limit=tl_20, seed=500 + gid)
        if st == "SAT":
            return gid, "SAT", [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch], len(polys)
        return gid, ("PROVEN_UNSAT_MC49" if st == "UNSAT" else "UNKNOWN"), None, len(polys)
    else:
        lines = [(0, i) for i in range(H - 1)] + [(1, j) for j in range(W - 1)]
        max_np = 0
        for sdir, sidx in lines:
            polys, tr = enum_s1_mc49(H, W, r, c, sdir, sidx, max_polys=180000)
            if tr:
                return gid, f"TRUNCATED_{tr}", None, max_np
            if len(polys) > max_np:
                max_np = len(polys)
            sl = ("H" if sdir == 0 else "V", sidx)
            cnf, fp = encode_exact_1split_sat(H, W, polys, split_line=sl, fixed_poly_indices=())
            if cnf is None:
                continue
            st, ch, _ = solve_cadical(cnf, len(fp), time_limit=tl_19, seed=700 + gid * 23 + sidx)
            if st == "SAT":
                return gid, "SAT", [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch], max_np
            if st != "UNSAT":
                return gid, "UNKNOWN", None, max_np
        return gid, "PROVEN_UNSAT_MC49", None, max_np


def main():
    t0 = time.time()
    grids = json.load(open(os.path.join(OUT_DIR, "step2_all_18322_grids.json")))
    n20 = sum((g["H"] - 1) + (g["W"] - 1) == 20 for g in grids)
    n19 = len(grids) - n20
    print(f"=== STEP 2 (2-PHASE GUARDED): ALL {len(grids):,} SKELETON GRIDS (20-line:{n20:,}, 19-line:{n19:,}) ===", flush=True)

    # --- PHASE A: ALL 18,322 GRIDS AT mode=2 (mc<=5) ---
    print("\n--- Phase A: Exact mode=2 (mc<=5) across ALL 18,322 grids on 32 cores ---", flush=True)
    pA_counts = {"UNSAT_MODE2_MC5": 0, "UNKNOWN": 0, "SAT": 0}
    pA_by_case = {"20_0": {"UNSAT": 0, "UNK": 0}, "19_1": {"UNSAT": 0, "UNK": 0}}
    pA_unk = []
    done = 0
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_worker_mode2, (g["gid"], g["H"], g["W"], g["r"], g["c"], 3.0, 1.0)) for g in grids]
        for fut in as_completed(futs):
            gid, st, sol = fut.result()
            g = grids[gid]
            done += 1
            pA_counts[st] = pA_counts.get(st, 0) + 1
            ck = "20_0" if (g["H"] - 1) + (g["W"] - 1) == 20 else "19_1"
            if st == "UNSAT_MODE2_MC5":
                pA_by_case[ck]["UNSAT"] += 1
            elif st == "UNKNOWN":
                pA_by_case[ck]["UNK"] += 1
                pA_unk.append(gid)
            elif st == "SAT" and sol is not None:
                grid35 = polys_to_grid35(g["H"], g["W"], g["r"], g["c"], sol)
                v = verify_grid35(grid35)
                fp, _ = save_verified_solution(grid35, tag=f"STEP2_PA_K20_g{gid}", out_dir=OUT_DIR)
                print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} HIT IN STEP 2 PHASE A (gid={gid}, {g['skel']}) -> {fp} !!!\n  {v}\n{'!'*78}\n", flush=True)
                return
            if done % 2000 == 0 or done == len(grids):
                el = time.time() - t0
                print(f"  [PA {done:5d}/{len(grids)} {el:5.1f}s ({done/max(el,0.1):5.1f} g/s)] {pA_counts} | {pA_by_case}", flush=True)

    # --- PHASE B: TRUE max_cells=49, max_reflex=99 UPGRADE PASS (~12 min budget!) ---
    # Order: Phase-A UNKNOWNs first, then round-robin across L=6, L=5, L=4 (both 20-line and 19-line)!
    by_L = {6: [], 5: [], 4: []}
    unk_set = set(pA_unk)
    for g in grids:
        if g["gid"] not in unk_set:
            by_L[g["L_tgt"]].append(g["gid"])
    pB_order = list(pA_unk)
    max_len = max(len(v) for v in by_L.values())
    for i in range(max_len):
        for Lt in (6, 5, 4):
            if i < len(by_L[Lt]):
                pB_order.append(by_L[Lt][i])

    PHASE_B_BUDGET_S = 720.0  # 12 minutes
    t_b0 = time.time()
    print(f"\n--- Phase B (12m): TRUE max_cells=49 Upgrade Pass (starting with {len(pA_unk)} PA-UNK, then L=6/5/4 round-robin) ---", flush=True)
    pB_counts = {"PROVEN_UNSAT_MC49": 0, "UNKNOWN": 0, "TRUNCATED_1": 0, "TRUNCATED_2": 0, "SAT": 0}
    pB_by_case = {"20_0": {"UNSAT": 0, "UNK": 0, "TR": 0}, "19_1": {"UNSAT": 0, "UNK": 0, "TR": 0}}
    ledger_path = os.path.join(OUT_DIR, "step2_mc49_ledger.jsonl")
    done_b = 0
    next_idx = 0
    BATCH_INFLIGHT = 64

    with open(ledger_path, "w") as lf, ProcessPoolExecutor(max_workers=32) as ex:
        inflight = set()
        while next_idx < len(pB_order) and len(inflight) < BATCH_INFLIGHT:
            gid = pB_order[next_idx]; next_idx += 1
            g = grids[gid]
            inflight.add(ex.submit(_worker_mc49, (gid, g["H"], g["W"], g["r"], g["c"], 5.0, 1.5)))

        while inflight:
            for fut in as_completed(list(inflight)):
                inflight.remove(fut)
                gid, st, sol, n_p = fut.result()
                g = grids[gid]
                done_b += 1
                pB_counts[st] = pB_counts.get(st, 0) + 1
                ck = "20_0" if (g["H"] - 1) + (g["W"] - 1) == 20 else "19_1"
                if st == "PROVEN_UNSAT_MC49":
                    pB_by_case[ck]["UNSAT"] += 1
                elif st == "UNKNOWN":
                    pB_by_case[ck]["UNK"] += 1
                elif st.startswith("TRUNCATED"):
                    pB_by_case[ck]["TR"] += 1
                elif st == "SAT" and sol is not None:
                    grid35 = polys_to_grid35(g["H"], g["W"], g["r"], g["c"], sol)
                    v = verify_grid35(grid35)
                    fp, _ = save_verified_solution(grid35, tag=f"STEP2_PB_MC49_K20_g{gid}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} HIT IN STEP 2 PHASE B (gid={gid}) -> {fp} !!!\n  {v}\n{'!'*78}\n", flush=True)
                    return

                lf.write(json.dumps({"gid": gid, "H": g["H"], "W": g["W"], "L_tgt": g["L_tgt"], "status": st, "n_p": n_p}) + "\n")
                if done_b % 200 == 0:
                    lf.flush()
                    el_b = time.time() - t_b0
                    print(f"  [PB {done_b:5d} {el_b:5.1f}s ({done_b/max(el_b,0.1):4.1f} g/s)] {pB_counts} | {pB_by_case}", flush=True)

                if (time.time() - t_b0) < PHASE_B_BUDGET_S and next_idx < len(pB_order):
                    gid_n = pB_order[next_idx]; next_idx += 1
                    gn = grids[gid_n]
                    inflight.add(ex.submit(_worker_mc49, (gid_n, gn["H"], gn["W"], gn["r"], gn["c"], 5.0, 1.5)))
                break  # Re-enter outer while so we promptly refill or drain

    summary = {
        "total_grids": len(grids), "n20": n20, "n19": n19,
        "phaseA_mode2_mc5": {"counts": pA_counts, "by_case": pA_by_case, "n_unk": len(pA_unk)},
        "phaseB_mc49": {"evaluated": done_b, "counts": pB_counts, "by_case": pB_by_case},
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "step2_summary_final.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== STEP 2 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
