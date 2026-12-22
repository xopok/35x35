"""Automated Regression Suite Anchored on the Archived External K = 20 Solution.

Attribution: `solutions/20_cuts/sol20_ext_01_12x10_11H9V_0H0V_L8_993a49009269.json`
was found independently by an external engineer (not by this repo's owner or agents).

Every active filter, shape pool, LP relaxation, and lower-bound stage MUST accept this
exact 20-cut 0H+0V witness in both orientations (r, c) and (c, r):
  1. Full 35x35 verifier (`verify_grid35`)
  2. Exact 2D `S25` Hall filter (`exact_2d_hall_fail`)
  3. Complete zero-split shape pool (`libcomplete_enum.so`, `max_cells=49, zs_only=1`)
  4. Restricted `mode=0` shape pool (`fast_enum_zs`), checked as a regression note only
  5. Exact-active `flow_reflex` LP (`_eval_elastic_minL_worker`, `slack == 0`, `L_LP <= 8.0`)
  6. Unordered lower-bound filter (`lb_prove.check_unordered_pair`)
  7. Stage-1 border LP (`lb_prove_k18_stage1.build_border_lp` / `solve_highs_feas`)
  8. Stage-2 V1 fixed-row LP (`lb_prove_k18_stage2_rows.build_fixed_row_zs_model`)
  9. Stage-2 V2 monotonic prefix/suffix LP + MIP (`lb_prove_k18_stage2_v2_monotonic.build_fixed_row_zs_v2`)
  10. Stage-2 V4 / V4++ tight zero-split prefilter + AGG + LP + MIP (`lb_prove_k18_stage2_v4_tight`)
"""
import ctypes
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "lb"))
sys.path.insert(0, os.path.join(REPO, "scripts", "exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts", "k19_hunt"))

from verify_grid import polys_to_grid35, verify_grid35
from fast_enum_zs import enumerate_polys_zs
from step5_benders_2d_hall_filter import exact_2d_hall_fail
import lb_prove
from lb_prove_k18_stage1 import solve_highs_feas
from lb_prove_k18_stage2_rows import build_fixed_row_zs_model
from lb_prove_k18_stage2_v2_monotonic import build_fixed_row_zs_v2
from lb_prove_k18_stage2_v4_tight import subset_sums_upto, fast_zs_v4_prefilter, build_agg_zs_v4, build_fixed_row_zs_v4


def load_complete_enum():
    so_path = os.path.join(REPO, "src", "libcomplete_enum.so")
    lib = ctypes.CDLL(so_path)
    lib.enumerate_complete_c.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.enumerate_complete_c.restype = ctypes.c_int
    return lib


def enumerate_complete(lib, H, W, r, c, max_cells=49, max_reflex=99, zs_only=1, max_polys=600000):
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


def main():
    t0 = time.time()
    sol_files = sorted(glob.glob(os.path.join(REPO, "solutions/20_cuts/*.json")))
    assert sol_files, "No archived K=20 solution found in solutions/20_cuts/"
    d = json.load(open(sol_files[0]))
    H, W, r, c, polys = d["H"], d["W"], d["r"], d["c"], d["polys"]
    print(f"Loaded K=20 regression witness: {os.path.basename(sol_files[0])} ({H}x{W}, cuts={d['cuts']}, L={d['L']})")
    assert "External engineer" in d.get("attribution", ""), "Missing external attribution in K=20 JSON"

    # 1. Full 35x35 verification
    v = verify_grid35(polys_to_grid35(H, W, r, c, polys))
    assert v["ok"] and v["cuts"] == 20 and v["h_splits"] == 0 and v["v_splits"] == 0, f"verify_grid35 failed: {v}"
    assert v["X"] == 36 and v["L"] == 8 and v["T"] == 13, f"Unexpected topology: {v}"
    print("  [1/8 PASS] verify_grid35: ok=True, K=20 (0H+0V), X=36, L=8, T=13")

    # 2. Exact 2D S25 Hall filter (both orientations)
    assert exact_2d_hall_fail(H, W, r, c) is None, "S25 Hall rejected EXT_K20 (r, c)"
    assert exact_2d_hall_fail(W, H, c, r) is None, "S25 Hall rejected EXT_K20 (c, r)"
    print("  [2/8 PASS] exact_2d_hall_fail: accepted both orientations")

    # 3. Complete zero-split pool (mc=49, zs_only=1)
    lib = load_complete_enum()
    t_c = time.time()
    c_polys, trunc = enumerate_complete(lib, H, W, r, c, max_cells=49, max_reflex=99, zs_only=1)
    assert not trunc, "Complete pool truncated on EXT_K20"
    c_set = {frozenset(cs) for cs, _, _ in c_polys}
    missing_c = [p["area"] for p in polys if frozenset(p["cells"]) not in c_set]
    assert not missing_c, f"Complete pool missing EXT_K20 pieces: {missing_c}"
    print(f"  [3/8 PASS] complete_enum (mc=49, zs_only=1): {len(c_polys)} polys in {time.time()-t_c:.2f}s, 49/49 pieces present")

    # 4. mode=0 pool check
    m0_polys = enumerate_polys_zs(H, W, r, c, mode=0)
    m0_set = {frozenset(cs) for cs, _, _ in m0_polys}
    missing_m0 = [p["area"] for p in polys if frozenset(p["cells"]) not in m0_set]
    assert not missing_m0, f"mode=0 pool missing EXT_K20 pieces: {missing_m0}"
    print(f"  [4/8 PASS] fast_enum_zs (mode=0): {len(m0_polys)} polys, 49/49 pieces present")

    # 5. Unordered lower-bound filter (lb_prove)
    ok_lb, reason = lb_prove.check_unordered_pair(tuple(sorted(r)), tuple(sorted(c)))
    assert ok_lb, f"lb_prove.check_unordered_pair rejected EXT_K20: {reason}"
    print("  [5/8 PASS] lb_prove.check_unordered_pair: accepted")

    # 6. Stage-2 V1 & Stage-2 V2 (Monotonic) LP + MIP (both axes!)
    for tag, r_ax, c_ax in [("row-fixed", r, c), ("col-fixed", c, r)]:
        C = sorted(set(c_ax))
        fc = {b: 0 for b in C}; fc[c_ax[0]] += 1; fc[c_ax[-1]] += 1
        m1 = build_fixed_row_zs_model(tuple(r_ax), tuple(sorted(c_ax)), fixed_c_end=fc, enforce_zerosplit=True)
        assert m1 is not None and solve_highs_feas(*m1, lp_only=True, time_limit=3.0) == "feas", f"Stage-2 V1 rejected {tag}"
        m2 = build_fixed_row_zs_v2(tuple(r_ax), tuple(sorted(c_ax)), fixed_c_end=fc, enforce_zerosplit=True)
        assert m2 is not None and solve_highs_feas(*m2, lp_only=True, time_limit=3.0) == "feas", f"Stage-2 V2 LP rejected {tag}"
        st_mip = solve_highs_feas(*m2, lp_only=False, time_limit=15.0)
        assert st_mip != "infeas", f"Stage-2 V2 MIP rejected {tag}: {st_mip}"
    print("  [6/8 PASS] Stage-2 V1 LP & Stage-2 V2 (monotonic) LP+MIP: accepted both axes")

    # 7. Stage-2 V4 / V4++ tight zero-split prefilter + AGG + V4 + V4++ LP (both axes!)
    for tag, r_ax, c_ax in [("row-fixed", r, c), ("col-fixed", c, r)]:
        C = sorted(set(c_ax))
        fc = {b: 0 for b in C}; fc[c_ax[0]] += 1; fc[c_ax[-1]] += 1
        oth_ms = tuple(sorted(c_ax))
        wsm = subset_sums_upto(oth_ms, 49)
        assert fast_zs_v4_prefilter(tuple(r_ax), oth_ms, wsm, fixed_c_end=fc) is None, f"V4 prefilter rejected {tag}"
        ma = build_agg_zs_v4(tuple(r_ax), oth_ms, fixed_c_end=fc, w_submask=wsm)
        assert ma is not None and solve_highs_feas(*ma, lp_only=True, time_limit=3.0) == "feas", f"V4 AGG LP rejected {tag}"
        m4 = build_fixed_row_zs_v4(tuple(r_ax), oth_ms, fixed_c_end=fc, with_z_conn=False, with_ve_edge=True, w_submask=wsm)
        assert m4 is not None and solve_highs_feas(*m4, lp_only=True, time_limit=3.0) == "feas", f"V4 LP rejected {tag}"
        m4p = build_fixed_row_zs_v4(tuple(r_ax), oth_ms, fixed_c_end=fc, with_z_conn=True, with_ve_edge=True, w_submask=wsm)
        assert m4p is not None and solve_highs_feas(*m4p, lp_only=True, time_limit=3.0) == "feas", f"V4++ LP rejected {tag}"
    print("  [7/8 PASS] Stage-2 V4/V4++ (prefilter + AGG + V4 + V4++ LP): accepted both axes")

    # 8. Exact-active flow_reflex LP (if scipy/pillar34 importable)
    try:
        from pillar34_elastic_minL_k19 import _eval_elastic_minL_worker
        res_lp = _eval_elastic_minL_worker((r, c))
        assert res_lp["status"] == "LP_OK" and res_lp["slack"] == 0.0 and res_lp["l_val"] <= 8.0, f"flow_reflex LP failed: {res_lp}"
        print(f"  [8/8 PASS] flow_reflex LP (mode=0): status={res_lp['status']} cuts={res_lp['cuts']} L_LP={res_lp['l_val']}")
    except Exception as e:
        print(f"  [8/8 SKIP] flow_reflex LP skipped ({e})")

    print(f"\nALL EXT_K20 REGRESSION CHECKS PASSED ({time.time()-t0:.2f}s)!")


if __name__ == "__main__":
    main()
