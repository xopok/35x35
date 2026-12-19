"""Step 3B: Benchmark Complete-Pool (`complete_enum`, `mc=49, zs_only=1`) Elastic `flow_reflex` LP
Speed & Gap vs Restricted `mode=0` LP across EXT_K20 and Previously Sampled Non-Sweet Regimes."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ctypes
import glob
import json
import sys
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "k19_hunt"))

from fast_enum_zs import enumerate_polys_zs

INF = 1e30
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


def enum_complete(H, W, r, c, zs_only=1, max_polys=300000):
    r_arr = (ctypes.c_int * H)(*r)
    c_arr = (ctypes.c_int * W)(*c)
    max_cells_buf = max_polys * 16
    out_cells = (ctypes.c_int * max_cells_buf)()
    out_offsets = (ctypes.c_int * (max_polys + 1))()
    out_areas = (ctypes.c_int * max_polys)()
    out_reflex = (ctypes.c_int * max_polys)()
    trunc = ctypes.c_int(0)
    n = _LIB.enumerate_complete_c(
        H, W, r_arr, c_arr, 49, 49, 99, zs_only,
        out_cells, max_cells_buf, out_offsets, out_areas, out_reflex, max_polys,
        ctypes.byref(trunc),
    )
    polys = [(tuple(out_cells[out_offsets[k]:out_offsets[k + 1]]), int(out_areas[k]), int(out_reflex[k])) for k in range(n)]
    return polys, bool(trunc.value)


def solve_elastic_lp_on_polys(H, W, polys, tl=30.0):
    t0 = time.time()
    n_p = len(polys)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "P": n_p, "cuts": 99.0, "slack": 99.0, "l_val": 99.0, "dt": round(time.time() - t0, 2)}

    poly_sets = [set(cells) for cells, _, _ in polys]
    reflex_arr = np.array([rx for _, _, rx in polys], dtype=np.float64)
    n_v = (H - 1) * (W - 1)
    n_he = (H - 1) * W
    n_ve = H * (W - 1)

    rows_i, cols_j, vals_v, row_lb, row_ub = [], [], [], [], []
    def add_row(entries, lb, ub):
        ridx = len(row_lb)
        for cidx, v in entries:
            rows_i.append(ridx); cols_j.append(cidx); vals_v.append(v)
        row_lb.append(lb); row_ub.append(ub)

    col_cost, col_lb, col_ub = [], [], []
    def add_vars(count, cost=0.0, lb=0.0, ub=1.0):
        st = len(col_cost)
        col_cost.extend([cost] * count if np.ndim(cost) == 0 else cost)
        col_lb.extend([lb] * count); col_ub.extend([ub] * count)
        return st

    add_vars(n_p, cost=0.05 * reflex_arr, lb=0.0, ub=1.0)
    cell_p = [[] for _ in range(H * W)]
    area_p = [[] for _ in range(50)]
    he_m = [[] for _ in range(n_he)]
    ve_m = [[] for _ in range(n_ve)]
    for k, (cells, ar, _) in enumerate(polys):
        pset = poly_sets[k]
        if 1 <= ar <= 49:
            area_p[ar].append(k)
        for cl in cells:
            cell_p[cl].append(k)
            i, j = divmod(cl, W)
            if i + 1 < H and (cl + W) in pset:
                he_m[i * W + j].append(k)
            if j + 1 < W and (cl + 1) in pset:
                ve_m[i * (W - 1) + j].append(k)

    for cl in range(H * W):
        add_row([(k, 1.0) for k in cell_p[cl]], 1.0, 1.0)
    for a in range(1, 50):
        add_row([(k, 1.0) for k in area_p[a]], 1.0, 1.0)

    xv_start = add_vars(n_v, 0.0, 0.0, 1.0)
    q = [[[] for _ in range(n_v)] for _ in range(4)]
    w3 = [[[] for _ in range(n_v)] for _ in range(4)]
    for k, pset in enumerate(poly_sets):
        vs = set()
        for cl in pset:
            i, j = divmod(cl, W)
            for vi in (i - 1, i):
                if 0 <= vi < H - 1:
                    for vj in (j - 1, j):
                        if 0 <= vj < W - 1:
                            vs.add(vi * (W - 1) + vj)
        for vidx in vs:
            vi, vj = divmod(vidx, W - 1)
            c0 = vi * W + vj
            bs = (c0 in pset, (c0 + 1) in pset, (c0 + W) in pset, (c0 + W + 1) in pset)
            s = sum(bs)
            if s == 1:
                q[bs.index(True)][vidx].append(k)
            elif s == 3:
                w3[bs.index(False)][vidx].append(k)

    for vidx in range(n_v):
        for t in range(4):
            add_row([(xv_start + vidx, 1.0)] + [(k, -1.0) for k in q[t][vidx]], -INF, 0.0)

    sH = add_vars((H - 1) * (W + 1), 1.0, 0.0, 1.0)
    tH = add_vars((H - 1) * (W + 1), 0.0, 0.0, 1.0)
    sV = add_vars((W - 1) * (H + 1), 1.0, 0.0, 1.0)
    tV = add_vars((W - 1) * (H + 1), 0.0, 0.0, 1.0)
    spH = add_vars(H - 1, 20.0, 0.0, 10.0)
    spV = add_vars(W - 1, 20.0, 0.0, 10.0)

    for i in range(H - 1):
        for j in range(W + 1):
            agg = {sH + i * (W + 1) + j: 1.0, tH + i * (W + 1) + j: -1.0}
            rhs = 0.0
            if j < W:
                rhs += 1.0
                for k in he_m[i * W + j]:
                    agg[k] = agg.get(k, 0.0) + 1.0
            if j > 0:
                rhs -= 1.0
                for k in he_m[i * W + j - 1]:
                    agg[k] = agg.get(k, 0.0) - 1.0
            add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)
        add_row([(sH + i * (W + 1) + j, 1.0) for j in range(W + 1)] + [(spH + i, -1.0)], -INF, 1.0)

    for j in range(W - 1):
        for i in range(H + 1):
            agg = {sV + j * (H + 1) + i: 1.0, tV + j * (H + 1) + i: -1.0}
            rhs = 0.0
            if i < H:
                rhs += 1.0
                for k in ve_m[i * (W - 1) + j]:
                    agg[k] = agg.get(k, 0.0) + 1.0
            if i > 0:
                rhs -= 1.0
                for k in ve_m[(i - 1) * (W - 1) + j]:
                    agg[k] = agg.get(k, 0.0) - 1.0
            add_row([(cidx, v) for cidx, v in agg.items() if abs(v) > 1e-12], rhs, rhs)
        add_row([(sV + j * (H + 1) + i, 1.0) for i in range(H + 1)] + [(spV + j, -1.0)], -INF, 1.0)

    for vidx in range(n_v):
        vi, vj = divmod(vidx, W - 1)
        sh = sH + vi * (W + 1) + vj + 1; th = tH + vi * (W + 1) + vj + 1
        sv = sV + vj * (H + 1) + vi + 1; tv = tV + vj * (H + 1) + vi + 1
        if w3[1][vidx] or w3[3][vidx]:
            add_row([(sh, 1.0)] + [(k, -1.0) for k in w3[1][vidx] + w3[3][vidx]], 0.0, INF)
        if w3[0][vidx] or w3[2][vidx]:
            add_row([(th, 1.0)] + [(k, -1.0) for k in w3[0][vidx] + w3[2][vidx]], 0.0, INF)
        if w3[2][vidx] or w3[3][vidx]:
            add_row([(sv, 1.0)] + [(k, -1.0) for k in w3[2][vidx] + w3[3][vidx]], 0.0, INF)
        if w3[0][vidx] or w3[1][vidx]:
            add_row([(tv, 1.0)] + [(k, -1.0) for k in w3[0][vidx] + w3[1][vidx]], 0.0, INF)

    euler_entries = (
        [(sH + idx, 1.0) for idx in range((H - 1) * (W + 1))]
        + [(sV + idx, 1.0) for idx in range((W - 1) * (H + 1))]
        + [(xv_start + vidx, 1.0) for vidx in range(n_v)]
        + [(k, -float(reflex_arr[k])) for k in range(n_p) if reflex_arr[k] > 0]
    )
    add_row(euler_entries, 48.0, 48.0)

    n_cols = len(col_cost)
    A = csc_matrix((vals_v, (rows_i, cols_j)), shape=(len(row_lb), n_cols))
    res = milp(
        c=np.array(col_cost, dtype=np.float64),
        integrality=np.zeros(n_cols, dtype=np.int8),
        bounds=Bounds(np.array(col_lb, dtype=np.float64), np.array(col_ub, dtype=np.float64)),
        constraints=LinearConstraint(A, np.array(row_lb, dtype=np.float64), np.array(row_ub, dtype=np.float64)),
        options={"time_limit": tl},
    )
    dt = round(time.time() - t0, 2)
    if not res.success or res.x is None:
        return {"status": "INFEAS", "P": n_p, "cuts": 99.0, "slack": 99.0, "l_val": 99.0, "dt": dt}
    x = res.x
    cuts = float(np.sum(x[sH:sH + (H - 1) * (W + 1)]) + np.sum(x[sV:sV + (W - 1) * (H + 1)]))
    slack = float(np.sum(x[spH:spH + (H - 1)]) + np.sum(x[spV:spV + (W - 1)]))
    l_val = float(np.dot(x[:n_p], reflex_arr))
    return {"status": "LP_OK" if slack <= 1e-4 else "LP_ELASTIC", "P": n_p, "cuts": round(cuts, 4), "slack": round(slack, 4), "l_val": round(l_val, 4), "dt": dt}


def load_best_regime_samples():
    samples = []
    sol_files = sorted(glob.glob(os.path.join(REPO, "solutions/20_cuts/*.json")))
    ext = json.load(open(sol_files[0]))
    samples.append(("EXT_K20_12x10", ext["r"], ext["c"], 1))

    # Pull best elastic hits from prior regime logs
    def best_from(fn, pred, tag, zs=1):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            return
        best = None
        for l in open(fp):
            d = json.loads(l)
            if d.get("status") not in ("LP_OK", "LP_ELASTIC"):
                continue
            if pred(d):
                if best is None or d["cuts"] < best["cuts"]:
                    best = d
        if best is not None:
            samples.append((tag, best["r"], best["c"], zs))

    best_from("pb_k19_p19b_13x8_59_11x10_68.jsonl", lambda d: (d["H"], d["W"]) == (13, 8), "13x8_best")
    best_from("pb_k19_p19b_13x8_59_11x10_68.jsonl", lambda d: tuple(sorted((max(d["r"]), max(d["c"])))) == (5, 9), "(5,9)_best")
    best_from("pb_k19_p20b_n16_n12_66_58.jsonl", lambda d: d["r"].count(1) + d["c"].count(1) == 6, "n1=6_best")
    best_from("pb_k19_p20b_n16_n12_66_58.jsonl", lambda d: d["r"].count(1) + d["c"].count(1) == 2, "n1=2_best")
    best_from("pb_k19_p20b_n16_n12_66_58.jsonl", lambda d: tuple(sorted((max(d["r"]), max(d["c"])))) == (5, 8), "(5,8)_best")
    best_from("pb_k19_p20b_n16_n12_66_58.jsonl", lambda d: tuple(sorted((max(d["r"]), max(d["c"])))) == (6, 6), "(6,6)_best")
    best_from("pb_k19_p13_s1_flow_reflex.jsonl", lambda d: d["H"] + d["W"] - 2 == 18, "(18,1)_best", zs=0)
    return samples


def main():
    samples = load_best_regime_samples()
    print(f"=== STEP 3B: COMPLETE-POOL (mc=49) vs RESTRICTED (mode=0) FLOW_REFLEX LP BENCHMARK ({len(samples)} grids) ===", flush=True)
    rows = []
    for tag, r, c, zs in samples:
        H, W = len(r), len(c)
        t0 = time.time()
        p0 = enumerate_polys_zs(H, W, r, c, mode=0)
        res0 = solve_elastic_lp_on_polys(H, W, p0, tl=20.0)
        t1 = time.time()
        pc, trunc = enum_complete(H, W, r, c, zs_only=zs, max_polys=300000)
        t_enum = round(time.time() - t1, 2)
        if trunc:
            resc = {"status": "TRUNC", "P": len(pc), "cuts": 99.0, "slack": 99.0, "l_val": 99.0, "dt": t_enum}
        else:
            resc = solve_elastic_lp_on_polys(H, W, pc, tl=60.0)
            resc["t_enum"] = t_enum
        delta = round(resc["cuts"] - res0["cuts"], 4) if resc["cuts"] < 90 and res0["cuts"] < 90 else None
        print(
            f"  {tag:15s} ({H}x{W} zs={zs}) | mode0: P={res0['P']:5d} cuts={res0['cuts']:7.4f} ({res0['dt']:4.2f}s) | "
            f"mc49: P={resc['P']:6d} cuts={resc['cuts']:7.4f} slack={resc['slack']:.4f} (enum={t_enum:.2f}s, lp={resc['dt']:5.2f}s) | delta={delta}",
            flush=True,
        )
        rows.append({"tag": tag, "H": H, "W": W, "zs": zs, "r": r, "c": c, "mode0": res0, "mc49": resc, "delta": delta})
    out_path = os.path.join(GOAL_DIR, "step3b_complete_lp_benchmark.json")
    json.dump(rows, open(out_path, "w"), indent=2)
    print(f"Saved benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
