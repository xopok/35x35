"""Step 4: Both-Axes, Pair-Level Exact `0H+0V` CP-SAT Prover for K >= 18 (`8x11` and `9x10`)!

Solves an entire unordered band-multiset pair `(rp, wp)` across ALL `H! * W!` orderings
and ALL hole-free orthogonal polyomino shapes (ZERO shape-pool cap!) in ONE exact CP-SAT model:
  1. Row & column band-ordering permutation variables `r[0..H-1]`, `c[0..W-1]` (mirror-broken
     and restricted to Stage-1 surviving outer border pairs `(r[0], r[H-1])`, `(c[0], c[W-1])`).
  2. Elementary cell areas `a[i, j] = r[i] * c[j]` via small `AddAllowedAssignments` tables.
  3. Exact `0H+0V` zero-split prefix/suffix monotonicity on BOTH axes simultaneously:
       - Horizontal lines `i in 0..H-2`: `hp[i, j] + hs[i, j] == hm[i, j]`, monotonic left/right,
         `hm[i, j] => a[i, j] + a[i+1, j] <= 49`, `sum_j hm[i, j] <= W - 1`.
       - Vertical lines `j in 0..W-2`: `vp[i, j] + vs[i, j] == vm[i, j]`, monotonic top/bottom,
         `vm[i, j] => a[i, j] + a[i, j+1] <= 49`, `sum_i vm[i, j] <= H - 1`.
  4. Exact interior vertex topology (zero dangling slits `sum_merged != 3`, exact `X - L = 48 - K`,
     exact Euler forest balance `sum(hm) + sum(vm) - sum(C0) == H * W - 49`).
  5. Symmetry-free piece-area assignment `p_area[i, j] in 1..49` (`in_piece[i, j, A]`):
       - `hm[i, j] == 1  <=>  p_area[i, j] == p_area[i+1, j]` (and same for `vm[i, j]`),
       - `sum_{i, j} a[i, j] * in_piece[i, j, A] == A` for EVERY `A in 1..49`!
       - `solo[i, j] == 1 => p_area[i, j] == a[i, j]` (strong propagation on the `~40+` solo cells!).
       - Border-Reflex bound `L >= max(4, 9 - n1)` and `sum_bdr_h >= L`, `sum_bdr_v >= L`.

100% mathematically sound necessary condition for EVERY valid `0H+0V` partition of `(rp, wp)`.
Verifies soundness directly against the archived external K = 20 solution (`solutions/20_cuts/`)
before running on remaining `H = 8` (`34` pairs) or `H = 9` (`293` pairs).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import glob
import gzip
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from ortools.sat.python import cp_model

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/stage3_both_axes"


def build_and_solve_both_axes_0h0v(rp, wp, surv_bdrs=None, time_limit=60.0, num_workers=8, fix_rc=None):
    """Build and solve the exact both-axes pair-level 0H+0V CP-SAT model for unordered pair (rp, wp).
    If `fix_rc=(r_exact, c_exact)` is provided (for regression tests), fixes the ordering.
    Returns (status_name, dt, extra_info).
    """
    t0 = time.time()
    H, W = len(rp), len(wp)
    K_target = (H - 1) + (W - 1)
    r_cnt = Counter(rp)
    w_cnt = Counter(wp)
    R_vals = sorted(r_cnt.keys())
    C_vals = sorted(w_cnt.keys())
    n1 = r_cnt.get(1, 0) + w_cnt.get(1, 0)
    L_const = max(4, 9 - n1)

    m = cp_model.CpModel()

    # 1. Permutation variables for row heights r[0..H-1] and col widths c[0..W-1]
    r_dom = cp_model.Domain.FromValues(R_vals)
    c_dom = cp_model.Domain.FromValues(C_vals)
    r = [m.NewIntVarFromDomain(r_dom, f"r{i}") for i in range(H)]
    c = [m.NewIntVarFromDomain(c_dom, f"c{j}") for j in range(W)]

    if fix_rc is not None:
        r_fix, c_fix = fix_rc
        for i in range(H):
            m.Add(r[i] == r_fix[i])
        for j in range(W):
            m.Add(c[j] == c_fix[j])
    else:
        # Exact multiset cardinalities
        for v in R_vals:
            bs = [m.NewBoolVar(f"ris_{i}_{v}") for i in range(H)]
            for i in range(H):
                m.Add(r[i] == v).OnlyEnforceIf(bs[i])
                m.Add(r[i] != v).OnlyEnforceIf(bs[i].Not())
            m.Add(sum(bs) == r_cnt[v])
        for w in C_vals:
            bs = [m.NewBoolVar(f"cis_{j}_{w}") for j in range(W)]
            for j in range(W):
                m.Add(c[j] == w).OnlyEnforceIf(bs[j])
                m.Add(c[j] != w).OnlyEnforceIf(bs[j].Not())
            m.Add(sum(bs) == w_cnt[w])
        # Break reflection symmetries on both axes
        m.Add(r[0] <= r[H - 1])
        m.Add(c[0] <= c[W - 1])
        # Restrict outer borders to Stage-1 surviving pairs (if supplied)
        if surv_bdrs:
            allowed_bdrs = []
            for (r1, r2), (c1, c2) in surv_bdrs:
                allowed_bdrs.append([min(r1, r2), max(r1, r2), min(c1, c2), max(c1, c2)])
            m.AddAllowedAssignments([r[0], r[H - 1], c[0], c[W - 1]], allowed_bdrs)

    # 2. Elementary cell areas a[i, j] = r[i] * c[j]
    prod_table = [[rv, cv, rv * cv] for rv in R_vals for cv in C_vals if rv * cv <= 49]
    a_vals = sorted({rv * cv for rv in R_vals for cv in C_vals if rv * cv <= 49})
    a_dom = cp_model.Domain.FromValues(a_vals)
    a = [[m.NewIntVarFromDomain(a_dom, f"a_{i}_{j}") for j in range(W)] for i in range(H)]
    for i in range(H):
        for j in range(W):
            m.AddAllowedAssignments([r[i], c[j], a[i][j]], prod_table)

    # 3. Exact 0H+0V zero-split merge variables with prefix/suffix monotonicity on BOTH axes!
    # Horizontal lines i in 0..H-2 (vertical merges between row i and i+1 at col j in 0..W-1)
    hp = [[m.NewBoolVar(f"hp_{i}_{j}") if j < W - 1 else None for j in range(W)] for i in range(H - 1)]
    hs = [[m.NewBoolVar(f"hs_{i}_{j}") if j > 0 else None for j in range(W)] for i in range(H - 1)]
    hm = [[m.NewBoolVar(f"hm_{i}_{j}") for j in range(W)] for i in range(H - 1)]
    for i in range(H - 1):
        for j in range(W):
            terms = []
            if hp[i][j] is not None:
                terms.append(hp[i][j])
            if hs[i][j] is not None:
                terms.append(hs[i][j])
            m.Add(hm[i][j] == sum(terms))
            if j > 0 and hp[i][j] is not None:
                m.AddImplication(hp[i][j], hp[i][j - 1])
            if j + 1 < W and hs[i][j] is not None:
                m.AddImplication(hs[i][j], hs[i][j + 1])
            # Immediate 2-cell area kill: merged => a[i,j] + a[i+1,j] <= 49
            m.Add(a[i][j] + a[i + 1][j] <= 49).OnlyEnforceIf(hm[i][j])
        # At least 1 active cut edge on every line
        m.Add(sum(hm[i]) <= W - 1)

    # Vertical lines j in 0..W-2 (horizontal merges between col j and j+1 at row i in 0..H-1)
    vp = [[m.NewBoolVar(f"vp_{i}_{j}") if i < H - 1 else None for j in range(W - 1)] for i in range(H)]
    vs = [[m.NewBoolVar(f"vs_{i}_{j}") if i > 0 else None for j in range(W - 1)] for i in range(H)]
    vm = [[m.NewBoolVar(f"vm_{i}_{j}") for j in range(W - 1)] for i in range(H)]
    for j in range(W - 1):
        for i in range(H):
            terms = []
            if vp[i][j] is not None:
                terms.append(vp[i][j])
            if vs[i][j] is not None:
                terms.append(vs[i][j])
            m.Add(vm[i][j] == sum(terms))
            if i > 0 and vp[i][j] is not None:
                m.AddImplication(vp[i][j], vp[i - 1][j])
            if i + 1 < H and vs[i][j] is not None:
                m.AddImplication(vs[i][j], vs[i + 1][j])
            m.Add(a[i][j] + a[i][j + 1] <= 49).OnlyEnforceIf(vm[i][j])
        m.Add(sum(vm[i][j] for i in range(H)) <= H - 1)

    # 4. Exact interior vertex topology (zero slits, X - L == 48 - K, M_H + M_V - C0 == H*W - 49)
    # Vertex (i, j) touches hm[i][j] (W), hm[i][j+1] (E), vm[i][j] (N), vm[i+1][j] (S).
    # Wait: let's encode each vertex's 4 incident merge bits (mW, mE, mN, mS) with a 12-row table!
    # Valid states of (mW, mE, mN, mS, is_X, is_L, is_C0):
    #   sum=0 -> (0,0,0,0, 1, 0, 0) [X-crossing]
    #   sum=1 -> (1,0,0,0, 0, 0, 0), etc. (4 T-junctions)
    #   sum=2 straight -> (1,1,0,0, 0, 0, 0), (0,0,1,1, 0, 0, 0)
    #   sum=2 corner   -> (1,0,1,0), (1,0,0,1), (0,1,1,0), (0,1,0,1) -> is_L = 1!
    #   sum=3 -> FORBIDDEN (dangling slit!)
    #   sum=4 -> (1,1,1,1, 0, 0, 1) [interior of 2x2 block: C0 = 1!]
    v_table = [
        [0, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 1, 0], [1, 0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0],
        [1, 1, 1, 1, 0, 0, 1],
    ]
    xs, ls, c0s = [], [], []
    for i in range(H - 1):
        for j in range(W - 1):
            xv = m.NewBoolVar(f"X_{i}_{j}")
            lv = m.NewBoolVar(f"L_{i}_{j}")
            cv = m.NewBoolVar(f"C0_{i}_{j}")
            m.AddAllowedAssignments([hm[i][j], hm[i][j + 1], vm[i][j], vm[i + 1][j], xv, lv, cv], v_table)
            xs.append(xv); ls.append(lv); c0s.append(cv)

    m.Add(sum(ls) >= L_const)
    m.Add(sum(xs) - sum(ls) == 48 - K_target)
    all_hm = [hm[i][j] for i in range(H - 1) for j in range(W)]
    all_vm = [vm[i][j] for i in range(H) for j in range(W - 1)]
    m.Add(sum(all_hm) + sum(all_vm) - sum(c0s) == H * W - 49)

    # Border-Reflex Theorem: merged edges touching outer border on each axis >= sum(ls)
    bdr_hm = [hm[i][0] for i in range(H - 1)] + [hm[i][W - 1] for i in range(H - 1)]
    bdr_vm = [vm[0][j] for j in range(W - 1)] + [vm[H - 1][j] for j in range(W - 1)]
    m.Add(sum(bdr_hm) >= sum(ls))
    m.Add(sum(bdr_vm) >= sum(ls))

    # 5. Symmetry-free piece-area assignment p_area[i, j] in 1..49!
    p_area = [[m.NewIntVar(1, 49, f"pa_{i}_{j}") for j in range(W)] for i in range(H)]
    for i in range(H):
        for j in range(W):
            inc = []
            if i > 0: inc.append(hm[i - 1][j])
            if i + 1 < H: inc.append(hm[i][j])
            if j > 0: inc.append(vm[i][j - 1])
            if j + 1 < W: inc.append(vm[i][j])
            solo = m.NewBoolVar(f"solo_{i}_{j}")
            m.Add(sum(inc) == 0).OnlyEnforceIf(solo)
            m.Add(sum(inc) >= 1).OnlyEnforceIf(solo.Not())
            m.Add(p_area[i][j] == a[i][j]).OnlyEnforceIf(solo)
            m.Add(p_area[i][j] >= a[i][j])

    # Consistency across every interior edge: merged <=> same piece area!
    # Wait: hm[i][j] == 0 => p_area[i][j] != p_area[i+1][j] (no dangling internal slits!)
    for i in range(H - 1):
        for j in range(W):
            m.Add(p_area[i][j] == p_area[i + 1][j]).OnlyEnforceIf(hm[i][j])
            m.Add(p_area[i][j] != p_area[i + 1][j]).OnlyEnforceIf(hm[i][j].Not())
            m.Add(p_area[i][j] >= a[i][j] + a[i + 1][j]).OnlyEnforceIf(hm[i][j])
    for i in range(H):
        for j in range(W - 1):
            m.Add(p_area[i][j] == p_area[i][j + 1]).OnlyEnforceIf(vm[i][j])
            m.Add(p_area[i][j] != p_area[i][j + 1]).OnlyEnforceIf(vm[i][j].Not())
            m.Add(p_area[i][j] >= a[i][j] + a[i][j + 1]).OnlyEnforceIf(vm[i][j])

    # Exact area conservation for EVERY target A = 1..49: sum_{i,j} a[i,j] * [p_area[i,j] == A] == A!
    # Notice: if A < min(a_vals), impossible; also if a[i,j] > A then in_piece[i,j,A] == 0!
    in_p = [[[m.NewBoolVar(f"ip_{i}_{j}_{A}") for A in range(50)] for j in range(W)] for i in range(H)]
    for i in range(H):
        for j in range(W):
            m.Add(in_p[i][j][0] == 0)
            m.AddExactlyOne([in_p[i][j][A] for A in range(1, 50)])
            m.Add(p_area[i][j] == sum(A * in_p[i][j][A] for A in range(1, 50)))
            for A in range(1, 50):
                m.Add(a[i][j] <= A).OnlyEnforceIf(in_p[i][j][A])

    # Linearize contrib[i, j, A] = a[i, j] * in_p[i, j, A] via exact indicator bounds!
    # Even tighter: group by distinct cell-area value v in a_vals? No, a[i,j] is small; direct indicator var:
    # Actually: let's create `cell_is_v[i, j, v]` (only ~18 values of v in a_vals!) -> NO, `contrib` is just
    # `Add(contrib == a[i][j]).OnlyEnforceIf(in_p[i][j][A])` & `Add(contrib == 0).OnlyEnforceIf(in_p[i][j][A].Not())`!
    for A in range(1, 50):
        contribs = []
        for i in range(H):
            for j in range(W):
                cv = m.NewIntVar(0, A, f"ct_{i}_{j}_{A}")
                m.Add(cv == a[i][j]).OnlyEnforceIf(in_p[i][j][A])
                m.Add(cv == 0).OnlyEnforceIf(in_p[i][j][A].Not())
                contribs.append(cv)
        m.Add(sum(contribs) == A)
        # At least 1 cell in piece A
        m.Add(sum(in_p[i][j][A] for i in range(H) for j in range(W)) >= 1)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(num_workers)
    st = solver.Solve(m)
    dt = round(time.time() - t0, 2)
    name = solver.StatusName(st)
    extra = {}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        extra = {
            "r": [int(solver.Value(v)) for v in r],
            "c": [int(solver.Value(v)) for v in c],
            "X": int(sum(solver.Value(v) for v in xs)),
            "L": int(sum(solver.Value(v) for v in ls)),
        }
    return name, dt, extra


def run_regression_check():
    sol_files = sorted(glob.glob(os.path.join(REPO, "solutions/20_cuts/*.json")))
    ext = json.load(open(sol_files[0]))
    r, c = ext["r"], ext["c"]
    print(f"Regression test on archived EXT_K20 ({len(r)}x{len(c)}) with fixed (r, c)...", flush=True)
    st, dt, extra = build_and_solve_both_axes_0h0v(tuple(sorted(r)), tuple(sorted(c)), time_limit=30.0, num_workers=8, fix_rc=(r, c))
    print(f"  [EXT_K20 fixed-rc] status={st} dt={dt}s extra={extra}", flush=True)
    assert st != "INFEASIBLE", f"SOUNDNESS BUG! Both-axes CP-SAT rejected EXT_K20: {st}"


def _pair_worker(item):
    H, rp, wp, sb, tl, wpp = item
    st, dt, extra = build_and_solve_both_axes_0h0v(rp, wp, surv_bdrs=sb, time_limit=tl, num_workers=wpp)
    return {"H": H, "W": 19 - H, "rp": list(rp), "wp": list(wp), "status": st, "dt": dt, "extra": extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8, choices=[8, 9])
    ap.add_argument("--tl", type=float, default=60.0)
    ap.add_argument("--workers-per-pair", type=int, default=8)
    ap.add_argument("--parallel-pairs", type=int, default=4)
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    run_regression_check()
    if args.test_only:
        return

    os.makedirs(args.out_dir, exist_ok=True)
    p327 = json.load(open(os.path.join(REPO, "solutions/lb_survivors/surv_17_remaining_327.json")))
    s1 = json.load(gzip.open(os.path.join(REPO, "solutions/lb_survivors/surv_17_stage1_bdr.json.gz")))
    bdr_map = {}
    for H, W, rp, wp, sb in s1:
        bdr_map[(H, tuple(rp), tuple(wp))] = [(tuple(rb), tuple(cb)) for rb, cb, _ in sb]

    pairs = [(H, W, tuple(rp), tuple(wp)) for H, W, rp, wp in p327 if H == args.H]
    ledger_p = os.path.join(args.out_dir, f"both_axes_h{args.H}_ledger.jsonl")
    done = {}
    if os.path.exists(ledger_p):
        for l in open(ledger_p):
            if l.strip():
                d = json.loads(l)
                done[(tuple(d["rp"]), tuple(d["wp"]))] = d

    pending = [(args.H, rp, wp, bdr_map.get((H, rp, wp)), args.tl, args.workers_per_pair) for H, W, rp, wp in pairs if (rp, wp) not in done]
    print(f"=== STEP 4: BOTH-AXES PAIR-LEVEL 0H+0V CP-SAT H={args.H} | total={len(pairs)} pending={len(pending)} tl={args.tl}s ===", flush=True)

    ctx = multiprocessing.get_context("fork")
    with open(ledger_p, "a") as lf, ProcessPoolExecutor(max_workers=args.parallel_pairs, mp_context=ctx) as ex:
        futs = [ex.submit(_pair_worker, it) for it in pending]
        for idx, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            done[(tuple(rec["rp"]), tuple(rec["wp"]))] = rec
            sc = Counter(x["status"] for x in done.values())
            print(f"  [{idx:3d}/{len(pending)}] {rec['status']:10s} ({rec['dt']:5.1f}s) | tot={dict(sc)} | rp={rec['rp']} wp={rec['wp']}", flush=True)


if __name__ == "__main__":
    main()
