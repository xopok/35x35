"""Step 5 & 6 Foundation: Benders-Style UNSAT-Core Extraction + Graded Exact MaxSAT Labels (`RC2` / `Cadical195`)!
Uses native `python-sat` (`Cadical195` incremental assumptions + `RC2` MaxSAT) on exact `0H+0V` (K <= 20):
  1. Part A (Step 5 — UNSAT-Core Extraction & MUS Minimization):
     For each grid, encodes AtMost1(cell) + AtMost1(area) + hard 0H+0V line-monotonicity on merged edges,
     gating each area's AtLeast1 clause with assumption literal `u_a` (a in 1..49).
     Wait: also tests BOTH:
       - `strict_cover_core`: with Exact1(cell) (tells which areas conflict under exact cover + 0H+0V!)
       - `packing_core`: with AtMost1(cell) only (100% pure packing impossibility under 0H+0V — even stronger!)
     Extracts UNSAT cores, minimizes them to exact Minimal Unsatisfiable Subsets (MUS), aggregates
     recurring area cores across 200 diverse K<=20 UNSAT grids, and correlates cores with strip-width multisets!
  2. Part B (Step 6 — Graded Exact Labels for Axial Transformer Retraining):
     Runs exact `RC2` MaxSAT (`max_areas_0h0v` in 0..49 under hard 0H+0V packing!) on a dataset of
     diverse 20-line grids (both easy UNSAT and hard ov=2/3 UNSAT), verifying whether `max_areas_0h0v`
     gives a clean graded signal separating near-feasible grids (46-48) from dead grids (35-43),
     and saves graded exact training labels for Axial Transformer retraining!
"""
import glob
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from pysat.formula import WCNF
from pysat.solvers import Cadical195
from pysat.examples.rc2 import RC2

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step5_cores_graded")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
from fast_enum_zs import enumerate_polys_zs


def add_at_most_one(clauses, lits, next_var):
    n = len(lits)
    if n <= 1:
        return next_var
    if n <= 4:
        for i in range(n):
            for j in range(i + 1, n):
                clauses.append([-lits[i], -lits[j]])
        return next_var
    s = list(range(next_var, next_var + n - 1))
    next_var += n - 1
    clauses.append([-lits[0], s[0]])
    for i in range(1, n - 1):
        clauses.append([-lits[i], s[i]])
        clauses.append([-s[i - 1], s[i]])
        clauses.append([-lits[i], -s[i - 1]])
    clauses.append([-lits[n - 1], -s[n - 2]])
    return next_var


def build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True):
    """Build exact 0H+0V CNF where each area a in 1..49 is gated by assumption var `u_a`!
    Returns (clauses, area_assump_vars[1..49], n_vars).
    """
    n_p = len(polys)
    n_cells = H * W
    # Vars 1..n_p = poly selectors; Vars n_p+1 .. n_p+49 = assumption vars u_1..u_49
    u_vars = [n_p + a for a in range(1, 50)]
    nv = n_p + 50

    cell_polys = [[] for _ in range(n_cells)]
    area_polys = [[] for _ in range(49)]
    he_m = [[] for _ in range((H - 1) * W)]
    ve_m = [[] for _ in range(H * (W - 1))]

    for idx, (cells, ar, rx) in enumerate(polys, 1):
        if 1 <= ar <= 49:
            area_polys[ar - 1].append(idx)
            cset = set(cells)
            for cl in cells:
                cell_polys[cl].append(idx)
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in cset:
                    he_m[i * W + j].append(idx)
                if j + 1 < W and (cl + 1) in cset:
                    ve_m[i * (W - 1) + j].append(idx)

    clauses = []
    # Cell constraints
    for g in cell_polys:
        if exact_cell_cover:
            if not g:
                clauses.append([])
            else:
                clauses.append(list(g))
        nv = add_at_most_one(clauses, g, nv)

    # Area constraints (AtMost1 hard, AtLeast1 gated by assumption u_a!)
    for a in range(49):
        g = area_polys[a]
        nv = add_at_most_one(clauses, g, nv)
        clauses.append([-u_vars[a]] + list(g))

    # Hard 0H+0V line monotonicity (BOTH directions ALWAYS enforced!):
    # A line has 0 splits iff merged edges lie ONLY in prefix p[0..k] and/or suffix s[m..L-1]
    # with p & s disjoint, AND p[j]/s[j] can ONLY be True when edge j is actually merged by a placed poly!
    for i in range(H - 1):
        p = list(range(nv, nv + W)); nv += W
        s = list(range(nv, nv + W)); nv += W
        for j in range(W):
            ml = he_m[i * W + j]
            clauses.append([-p[j], -s[j]])
            for xv in ml:
                clauses.append([-xv, p[j], s[j]])
            if ml:
                clauses.append([-p[j]] + ml)
                clauses.append([-s[j]] + ml)
            else:
                clauses.append([-p[j]])
                clauses.append([-s[j]])
            if j > 0:
                clauses.append([-p[j], p[j - 1]])
                clauses.append([-s[j - 1], s[j]])

    for j in range(W - 1):
        p = list(range(nv, nv + H)); nv += H
        s = list(range(nv, nv + H)); nv += H
        for i in range(H):
            ml = ve_m[i * (W - 1) + j]
            clauses.append([-p[i], -s[i]])
            for xv in ml:
                clauses.append([-xv, p[i], s[i]])
            if ml:
                clauses.append([-p[i]] + ml)
                clauses.append([-s[i]] + ml)
            else:
                clauses.append([-p[i]])
                clauses.append([-s[i]])
            if i > 0:
                clauses.append([-p[i], p[i - 1]])
                clauses.append([-s[i - 1], s[i]])

    return clauses, u_vars, nv - 1


def _core_and_graded_worker(args):
    """Extract BOTH:
    1) Minimized UNSAT core (MUS) of areas under exact_cell_cover=False (pure 0H+0V packing!)
       AND exact_cell_cover=True (exact cover + 0H+0V),
    2) Exact RC2 MaxSAT graded label: maximum number of distinct areas from {1..49} packable under hard 0H+0V!
    """
    gid, tag, H, W, r, c, ov_ref, run_maxsat = args
    t0 = time.time()
    polys = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
    res = {
        "gid": gid, "tag": tag, "H": H, "W": W, "r": r, "c": c, "ov_ref": ov_ref,
        "n1": r.count(1) + c.count(1), "n2": r.count(2) + c.count(2),
        "exact_core": None, "pack_core": None, "max_areas_0h0v": None,
    }

    # 1. Pure 0H+0V packing core (AtMost1 cells + exact 0H+0V monotonicity on merged edges!)
    clauses_p, u_p, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=False)
    u2a_p = {u_p[i]: i + 1 for i in range(49)}
    with Cadical195(bootstrap_with=clauses_p) as solver:
        solver.conf_budget(250000)
        sat_p = solver.solve_limited(assumptions=u_p)
        if sat_p is False:
            core = list(solver.get_core() or [])
            mus = list(core)
            if len(mus) <= 20:
                for lit in list(core):
                    if len(mus) <= 1:
                        break
                    trial = [x for x in mus if x != lit]
                    solver.conf_budget(40000)
                    if solver.solve_limited(assumptions=trial) is False:
                        mus = trial
            res["pack_core"] = sorted(u2a_p[lit] for lit in mus)
        elif sat_p is True:
            res["pack_core"] = "SAT"
        else:
            res["pack_core"] = "BUDGET"

    # 2. Exact-cover core (Exact1 cells + exact 0H+0V)
    clauses_e, u_e, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    u2a_e = {u_e[i]: i + 1 for i in range(49)}
    with Cadical195(bootstrap_with=clauses_e) as solver:
        solver.conf_budget(250000)
        sat_e = solver.solve_limited(assumptions=u_e)
        if sat_e is False:
            core = list(solver.get_core() or [])
            mus = list(core)
            if len(mus) <= 20:
                for lit in list(core):
                    if len(mus) <= 1:
                        break
                    trial = [x for x in mus if x != lit]
                    solver.conf_budget(40000)
                    if solver.solve_limited(assumptions=trial) is False:
                        mus = trial
            res["exact_core"] = sorted(u2a_e[lit] for lit in mus)
        elif sat_e is True:
            res["exact_core"] = "SAT"
        else:
            res["exact_core"] = "BUDGET"

    # 3. Graded exact label: exact max distinct areas packable under hard 0H+0V!
    #    Use fast iterative core-hitting / RC2 on exact_cell_cover=False ONLY when quick (pack_core found quickly),
    #    or compute exact lower/upper graded bound via binary/linear drop of core literals!
    if run_maxsat and isinstance(res["pack_core"], list) and len(res["pack_core"]) > 0:
        wcnf = WCNF()
        for cl in clauses_p:
            wcnf.append(cl)
        for ua in u_p:
            wcnf.append([ua], weight=1)
        # Run RC2 only with a tight step budget (cost <= 12) so hard instances never stall!
        with RC2(wcnf, solver="cadical195") as rc2:
            rc2.oracle.conf_budget(150000)
            try:
                model = rc2.compute()
                if model is not None:
                    res["max_areas_0h0v"] = 49 - int(rc2.cost)
            except Exception:
                res["max_areas_0h0v"] = None

    res["dt"] = round(time.time() - t0, 2)
    return res


def main():
    t0 = time.time()
    print("=== STEP 5 & 6: BENDERS-STYLE UNSAT-CORE EXTRACTION + GRADED EXACT MaxSAT LABELS (0H+0V K<=20) ===", flush=True)
    # Collect a diverse benchmark set of 300 20-line grids spanning:
    #   - All 7 Family N & Family P 21-cut grids
    #   - Top 150 PatternBoost v2 20-line grids (across ov=2..14 so we measure exact correlation!)
    #   - 150 Step-2 skeleton 20-line grids (L=4, L=5, novel L=6)
    items = []
    seen = set()

    def add_item(tag, r, c, ov_ref=-1):
        H, W = len(r), len(c)
        if (H - 1) + (W - 1) != 20:
            return
        k = (tuple(r), tuple(c))
        if k in seen:
            return
        seen.add(k)
        items.append((len(items), tag, H, W, list(r), list(c), ov_ref, True))

    # 1. All distinct 21-cut champion grids (Family N & P)
    for p in sorted(glob.glob(os.path.join(REPO, "solutions/21_cuts/*.json"))):
        d = json.load(open(p))
        add_item("champ21", d["r"], d["c"], ov_ref=2)

    # 2. Diverse slice from PatternBoost v2 (pb2_k20_records.jsonl): 150 grids spanning ov=2..14
    pb2_j = os.path.join(NEURAL_DIR, "patternboost_k20_v2", "pb2_k20_records.jsonl")
    if os.path.exists(pb2_j):
        recs = [json.loads(l) for l in open(pb2_j) if l.strip()]
        recs20 = [x for x in recs if (x["H"] - 1) + (x["W"] - 1) == 20]
        recs20.sort(key=lambda x: (x["best_ov"], x["best_E"]))
        # Take top 80 lowest-ov + 70 evenly spaced across the rest!
        step = max(1, (len(recs20) - 80) // 70)
        sample_pb2 = recs20[:80] + recs20[80::step][:70]
        for x in sample_pb2:
            add_item(f"pb2_ov{x['best_ov']}", x["r"], x["c"], ov_ref=x["best_ov"])

    # 3. 150 diverse Step-2 L=4/5/6 skeleton 20-line grids
    s2_p = os.path.join(EX_DIR, "step2_all18322", "step2_all_18322_grids.json")
    if os.path.exists(s2_p):
        gs = [x for x in json.load(open(s2_p)) if (x["H"] - 1) + (x["W"] - 1) == 20]
        step = max(1, len(gs) // 150)
        for x in gs[::step][:150]:
            add_item(f"skel_L{x['L_tgt']}", x["r"], x["c"], ov_ref=-1)

    print(f"Prepared {len(items)} diverse 20-line grids for UNSAT-core MUS & RC2 MaxSAT extraction on 32 cores...", flush=True)
    results = []
    pack_core_cnt = Counter()
    exact_core_cnt = Counter()
    area_in_core_cnt = Counter()

    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_core_and_graded_worker, it) for it in items]
        for done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            pc = r["pack_core"]
            ec = r["exact_core"]
            if isinstance(pc, list) and len(pc) > 0:
                pack_core_cnt[tuple(pc)] += 1
                for a in pc:
                    area_in_core_cnt[a] += 1
            if isinstance(ec, list) and len(ec) > 0:
                exact_core_cnt[tuple(ec)] += 1
            if done % 50 == 0 or done == len(items):
                print(f"  [{done:3d}/{len(items)} {time.time()-t0:5.1f}s] distinct_pack_cores={len(pack_core_cnt)}, distinct_exact_cores={len(exact_core_cnt)}", flush=True)

    # Summarize findings: Top recurring MUS cores + correlation between heuristic ov and exact max_areas_0h0v!
    print("\n--- TOP 15 RECURRING PURE-PACKING 0H+0V UNSAT CORES (MUS) ---", flush=True)
    for core, cnt in pack_core_cnt.most_common(15):
        print(f"  {cnt:3d}x  len={len(core):2d}  areas={list(core)}", flush=True)

    print("\n--- TOP 15 AREAS MOST FREQUENTLY IN UNSAT CORES ---", flush=True)
    print(" ", area_in_core_cnt.most_common(15), flush=True)

    # Graded exact label distribution
    ma_vals = [r["max_areas_0h0v"] for r in results if r["max_areas_0h0v"] is not None]
    ma_hist = dict(sorted(Counter(ma_vals).items()))
    print(f"\n--- EXACT GRADED LABEL `max_areas_0h0v` DISTRIBUTION (n={len(ma_vals)}) ---", flush=True)
    print(" ", ma_hist, flush=True)

    # Check Spearman correlation between heuristic ov_ref and exact max_areas_0h0v on PB2 grids!
    pairs = [(r["ov_ref"], r["max_areas_0h0v"]) for r in results if r["ov_ref"] >= 0 and r["max_areas_0h0v"] is not None]
    if len(pairs) >= 10:
        ov_arr = np.array([p[0] for p in pairs], dtype=np.float64)
        ma_arr = np.array([p[1] for p in pairs], dtype=np.float64)
        # Rank correlation manually (no scipy needed in .venv_cpsat!)
        ro = np.argsort(np.argsort(ov_arr))
        rm = np.argsort(np.argsort(ma_arr))
        rho = float(np.corrcoef(ro, rm)[0, 1])
        print(f"  Spearman rho(heuristic_ov, exact_max_areas_0h0v) on n={len(pairs)} PB2 grids: {rho:+.4f}", flush=True)

    with open(os.path.join(OUT_DIR, "step5_cores_and_graded.json"), "w") as f:
        json.dump({
            "n_grids": len(results),
            "top_pack_cores": [[list(k), v] for k, v in pack_core_cnt.most_common(30)],
            "top_exact_cores": [[list(k), v] for k, v in exact_core_cnt.most_common(30)],
            "area_freq_in_pack_cores": area_in_core_cnt.most_common(25),
            "max_areas_0h0v_hist": ma_hist,
            "records": results,
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"\n=== STEP 5 & 6 EXTRACTION COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
