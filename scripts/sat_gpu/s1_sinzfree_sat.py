"""Sinz-Free Exact s <= 1 (At-Most-One-Split) SAT Encoder for 13x9, 12x10, 11x11 (K <= 21)!
Key Mathematical Insight:
  On ANY H x W grid with (H-1) + (W-1) = 20 (specifically 13x9, 12x10, 11x11!):
    - K <= 21 is 100% EQUIVALENT to total splits s = h_splits + v_splits <= 1!
    - Instead of a 17,000-variable Sinz cardinality counter, branch over the 20 choices of
      WHICH single gridline l* is allowed <= 1 split (<= 2 cut segments), while locking the
      other 19 gridlines to strict 0-split monotone prefix/suffix!
    - On the single allowed split line l* (length N), enforce <= 2 cut segments using a tiny
      5-state monotone DFA (only 5*N ~ 60 boolean variables, ~150 clauses!):
        State 0: leading merged prefix     (edge MUST be merged, m=1)
        State 1: first cut segment         (edge MUST be cut,    m=0)
        State 2: interior merged island    (edge MUST be merged, m=1)
        State 3: second cut segment        (edge MUST be cut,    m=0)
        State 4: trailing merged suffix    (edge MUST be merged, m=1)
      Monotone transitions: state[j] <= state[j+1] (encoded cleanly via 4 step bits t_1..t_4!).
      Verify:
        - Cut edges (m=0) occur ONLY in States {1, 3} -> AT MOST TWO contiguous cut runs -> AT MOST 1 SPLIT!
        - Merged edges (m=1) occur in States {0, 2, 4}!
        - Every 0-split pattern (0 or 1 cut segment) AND every 1-split pattern (2 cut segments)
          has a valid monotone assignment of t_1 <= t_2 <= t_3 <= t_4!
        - ZERO 2-split patterns (3+ cut segments) can EVER satisfy the DFA!
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35
from euler_sat_encoder import CNFBuilder, solve_cadical


def _add_0split_line(cnf, length, edge_m_lits, fixed_merged_set, eidx_fn):
    """Exact 0-split (<= 1 cut segment) monotone prefix/suffix constraints on one line."""
    p = cnf.new_vars(length)
    s = cnf.new_vars(length)
    for j in range(length):
        eidx = eidx_fn(j)
        cnf.add((-p[j], -s[j]))
        if eidx in fixed_merged_set:
            cnf.add((p[j], s[j]))
        else:
            ml = edge_m_lits[eidx]
            for xv in ml:
                cnf.add((-xv, p[j], s[j]))
            if ml:
                cnf.add((-p[j],) + tuple(ml))
                cnf.add((-s[j],) + tuple(ml))
            else:
                cnf.add((-p[j],))
                cnf.add((-s[j],))
        if j > 0:
            cnf.add((-p[j], p[j - 1]))
            cnf.add((-s[j - 1], s[j]))


def _add_1split_line(cnf, length, edge_m_lits, fixed_merged_set, eidx_fn):
    """
    Exact <= 1-split (<= 2 cut segments) 5-state monotone DFA on one line!
    Uses 4 monotone step variables per position j: t1[j], t2[j], t3[j], t4[j] with:
      1) Ordering across thresholds at same j: t4[j] -> t3[j] -> t2[j] -> t1[j]
      2) Monotonicity along line j: tk[j-1] -> tk[j] for k in {1,2,3,4}
    State at j is sum(t1[j]+t2[j]+t3[j]+t4[j]) in {0, 1, 2, 3, 4}:
      - State 1 (cut1): t1[j] & ~t2[j]
      - State 3 (cut2): t3[j] & ~t4[j]
      - Merged (States 0, 2, 4): ~t1[j]  OR  (t2[j] & ~t3[j])  OR  t4[j]
    Equivalently:
      - If edge j is MERGED (m_j = 1): NOT in State 1 (~t1 | t2) AND NOT in State 3 (~t3 | t4)!
      - If edge j is CUT    (m_j = 0): NOT in State 0 (t1), NOT in State 2 (~t2 | t3), NOT in State 4 (~t4)!
    100% exact, 4*length variables, ~14*length clauses!
    """
    t1 = cnf.new_vars(length)
    t2 = cnf.new_vars(length)
    t3 = cnf.new_vars(length)
    t4 = cnf.new_vars(length)
    for j in range(length):
        # Threshold ordering: t4 -> t3 -> t2 -> t1
        cnf.add((-t4[j], t3[j]))
        cnf.add((-t3[j], t2[j]))
        cnf.add((-t2[j], t1[j]))
        if j > 0:
            cnf.add((-t1[j - 1], t1[j]))
            cnf.add((-t2[j - 1], t2[j]))
            cnf.add((-t3[j - 1], t3[j]))
            cnf.add((-t4[j - 1], t4[j]))

        eidx = eidx_fn(j)
        if eidx in fixed_merged_set:
            # Forced merged: NOT State 1 and NOT State 3
            cnf.add((-t1[j], t2[j]))
            cnf.add((-t3[j], t4[j]))
        else:
            ml = edge_m_lits[eidx]
            if not ml:
                # Forced cut: State 1 or State 3 -> t1, (~t2 | t3), ~t4
                cnf.add((t1[j],))
                cnf.add((-t2[j], t3[j]))
                cnf.add((-t4[j],))
            else:
                # m_j = OR(ml):
                #   xv -> merged => (-xv, -t1, t2) and (-xv, -t3, t4)
                for xv in ml:
                    cnf.add((-xv, -t1[j], t2[j]))
                    cnf.add((-xv, -t3[j], t4[j]))
                #   all xv false (cut) => t1, (~t2 | t3), ~t4
                ml_t = tuple(ml)
                cnf.add((t1[j],) + ml_t)
                cnf.add((-t2[j], t3[j]) + ml_t)
                cnf.add((-t4[j],) + ml_t)


def encode_exact_1split_sat(H, W, polys, split_line=None, fixed_poly_indices=()):
    """
    Build Sinz-free exact SAT CNF on H x W grid where:
      - If split_line is None: ALL lines have 0 splits (0H + 0V -> K <= H + W - 2).
      - If split_line == ('H', i_star): H-line i_star allows <= 1 split, all other lines 0 splits (K <= H + W - 1).
      - If split_line == ('V', j_star): V-line j_star allows <= 1 split, all other lines 0 splits (K <= H + W - 1).
    On 13x9, 12x10, 11x11 (H+W-2 = 20), K <= 21 iff SAT for at least one split_line in the 20 lines!
    """
    n_cells = H * W
    fixed_poly_indices = list(fixed_poly_indices)
    cell_owner = [-1] * n_cells
    fixed_areas = set()
    fixed_he_merged = set()
    fixed_ve_merged = set()

    for fid, pk in enumerate(fixed_poly_indices):
        cells, ar, _ = polys[pk]
        if ar in fixed_areas:
            return None, []
        fixed_areas.add(ar)
        pset = set(cells)
        for cl in pset:
            if cell_owner[cl] != -1:
                return None, []
            cell_owner[cl] = fid
            i, j = divmod(cl, W)
            if i + 1 < H and (cl + W) in pset:
                fixed_he_merged.add(i * W + j)
            if j + 1 < W and (cl + 1) in pset:
                fixed_ve_merged.add(i * (W - 1) + j)

    free_cells = [cl for cl in range(n_cells) if cell_owner[cl] == -1]
    free_areas = [a for a in range(1, 50) if a not in fixed_areas]
    c2i = {cl: i for i, cl in enumerate(free_cells)}
    a2i = {a: i for i, a in enumerate(free_areas)}
    n_fc, n_fa = len(free_cells), len(free_areas)

    free_poly_indices = [
        k for k, (cells, ar, _) in enumerate(polys)
        if ar in a2i and all(cell_owner[cl] == -1 for cl in cells)
    ]
    n_p = len(free_poly_indices)
    if n_p < n_fa:
        return None, []

    cnf = CNFBuilder()
    x_vars = cnf.new_vars(n_p)

    cell_polys = [[] for _ in range(n_fc)]
    area_polys = [[] for _ in range(n_fa)]
    he_m = [[] for _ in range((H - 1) * W)]
    ve_m = [[] for _ in range(H * (W - 1))]

    for idx, pk in enumerate(free_poly_indices):
        cells, ar, _ = polys[pk]
        xv = x_vars[idx]
        area_polys[a2i[ar]].append(xv)
        pset = set(cells)
        for cl in pset:
            cell_polys[c2i[cl]].append(xv)
            i, j = divmod(cl, W)
            if i + 1 < H and (cl + W) in pset:
                he_m[i * W + j].append(xv)
            if j + 1 < W and (cl + 1) in pset:
                ve_m[i * (W - 1) + j].append(xv)

    if any(not g for g in cell_polys) or any(not g for g in area_polys):
        return None, []

    for g in cell_polys:
        cnf.add_exact_one(g)
    for g in area_polys:
        cnf.add_exact_one(g)

    for i in range(H - 1):
        if split_line == ("H", i):
            _add_1split_line(cnf, W, he_m, fixed_he_merged, lambda j, ii=i: ii * W + j)
        else:
            _add_0split_line(cnf, W, he_m, fixed_he_merged, lambda j, ii=i: ii * W + j)

    for j in range(W - 1):
        if split_line == ("V", j):
            _add_1split_line(cnf, H, ve_m, fixed_ve_merged, lambda i, jj=j: i * (W - 1) + jj)
        else:
            _add_0split_line(cnf, H, ve_m, fixed_ve_merged, lambda i, jj=j: i * (W - 1) + jj)

    return cnf, free_poly_indices


def _s1_worker(args):
    H, W, r, c, mode, split_line, fixed_idxs, tl, seed = args
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    cnf, fp = encode_exact_1split_sat(H, W, polys, split_line=split_line, fixed_poly_indices=fixed_idxs)
    if cnf is None:
        return "TRIV_UNSAT", None, 0.0, split_line, fixed_idxs
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=tl, seed=seed)
    if st == "SAT":
        full_idxs = list(fixed_idxs) + [fp[i] for i in ch]
        return "SAT", full_idxs, dt, split_line, fixed_idxs
    return st, None, dt, split_line, fixed_idxs


def solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=8.0, tl_cube=10.0, max_workers=32):
    """
    Test ALL (H-1)+(W-1) = 20 split-line choices in PARALLEL on 32 cores (zero fixed anchors!)!
    For any split line that returns UNKNOWN in Stage 1 (if <= 6 lines), optionally branch on the
    rarest area a0 across 32 cores!
    Returns (status, sol_polys_or_None, info_dict).
    """
    t0 = time.time()
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    by_a = {a: [] for a in range(1, 50)}
    for k, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            by_a[ar].append(k)
    if any(len(by_a[a]) == 0 for a in range(1, 50)):
        return "PROVEN_UNSAT", None, {"lines": 0, "unsat": 0, "unk": 0, "wall": time.time() - t0}

    lines = [("H", i) for i in range(H - 1)] + [("V", j) for j in range(W - 1)]
    tasks = [(H, W, r, c, mode, sl, (), tl_per_line, 100 + idx) for idx, sl in enumerate(lines)]
    n_unsat = 0
    unk_lines = []
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
        for st, full_idxs, dt, sl, _ in ex.map(_s1_worker, tasks):
            if st == "SAT":
                sol = [(polys[k][0], polys[k][1]) for k in full_idxs]
                return "SAT", sol, {"lines": len(lines), "unsat": n_unsat, "unk": len(unk_lines), "hit_line": sl, "wall": time.time() - t0}
            elif st in ("UNSAT", "TRIV_UNSAT"):
                n_unsat += 1
            else:
                unk_lines.append(sl)

    # Stage 2: If <= 8 lines are UNKNOWN and tl_cube > 0, branch each UNKNOWN line on rarest area a0!
    final_unk = len(unk_lines)
    n_cubes = 0
    if 0 < len(unk_lines) <= 8 and tl_cube > 0:
        a0 = min(range(1, 50), key=lambda a: len(by_a[a]))
        if len(unk_lines) * len(by_a[a0]) <= 160:
            tasks2 = []
            for li, sl in enumerate(unk_lines):
                for ki, k0 in enumerate(by_a[a0]):
                    tasks2.append((H, W, r, c, mode, sl, (k0,), tl_cube, 5000 + li * 100 + ki))
            n_cubes = len(tasks2)
            unk_by_line = {sl: 0 for sl in unk_lines}
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                for st, full_idxs, dt, sl, _ in ex.map(_s1_worker, tasks2):
                    if st == "SAT":
                        sol = [(polys[k][0], polys[k][1]) for k in full_idxs]
                        return "SAT", sol, {
                            "lines": len(lines), "s2_cubes": n_cubes, "unsat": n_unsat,
                            "unk": 0, "hit_line": sl, "wall": time.time() - t0,
                        }
                    elif st in ("UNSAT", "TRIV_UNSAT"):
                        n_unsat += 1
                    else:
                        unk_by_line[sl] += 1
            final_unk = sum(1 for v in unk_by_line.values() if v > 0)

    status = "PROVEN_UNSAT" if final_unk == 0 else "PARTIAL_UNSAT"
    return status, None, {"lines": len(lines), "s2_cubes": n_cubes, "unsat": n_unsat, "unk_lines": final_unk, "wall": time.time() - t0}


if __name__ == "__main__":
    print("=== SINZ-FREE s <= 1 SAT ENCODER SOUNDNESS & SPEED CALIBRATION ===", flush=True)
    # 1. Soundness Test A: sol22_15 (12x11, 1H+0V = s=1, cuts=22!) MUST return SAT with 0 fixed shapes!
    p15 = os.path.join(REPO, "solutions/22_cuts/sol22_15_12x11_1H0V_95b5d992b409.json")
    d15 = json.load(open(p15))
    st, sol, info = solve_s1_full_grid(d15["H"], d15["W"], d15["r"], d15["c"], mode=1, tl_per_line=15.0, tl_cube=0.0)
    print(f"TEST 1 (FULL-BOARD 0-fixed s<=1 on sol22_15 12x11 1H+0V): {st} | {info}", flush=True)
    if st == "SAT":
        v = verify_grid35(polys_to_grid35(d15["H"], d15["W"], d15["r"], d15["c"], sol))
        print(f"  VERIFIED: cuts={v['cuts']} ({v['h_cuts']}H+{v['v_cuts']}V, splits={v['h_splits']}H+{v['v_splits']}V, L={v['L']})", flush=True)
        assert v["ok"] and v["cuts"] <= 22

    # 2. Soundness Test B: sol22_11 (13x10, 0H+1V = s=1, cuts=22!) MUST return SAT!
    p11 = os.path.join(REPO, "solutions/22_cuts/sol22_11_13x10_0H1V_af6472f50d83.json")
    d11 = json.load(open(p11))
    st2, sol2, info2 = solve_s1_full_grid(d11["H"], d11["W"], d11["r"], d11["c"], mode=1, tl_per_line=15.0, tl_cube=0.0)
    print(f"TEST 2 (FULL-BOARD 0-fixed s<=1 on sol22_11 13x10 0H+1V): {st2} | {info2}", flush=True)
    if st2 == "SAT":
        v2 = verify_grid35(polys_to_grid35(d11["H"], d11["W"], d11["r"], d11["c"], sol2))
        print(f"  VERIFIED: cuts={v2['cuts']} ({v2['h_cuts']}H+{v2['v_cuts']}V, splits={v2['h_splits']}H+{v2['v_splits']}V, L={v2['L']})", flush=True)
        assert v2["ok"] and v2["cuts"] <= 22

    # 3. Live K <= 21 test on sol22_2 (13x9, L=8, h'+v'=20 -> s<=1 GUARANTEES K <= 21!)
    p2 = os.path.join(REPO, "solutions/22_cuts/sol22_2_13x9_0H2V_L8_c41aa60d5966.json")
    d2 = json.load(open(p2))
    st3, sol3, info3 = solve_s1_full_grid(d2["H"], d2["W"], d2["r"], d2["c"], mode=2, tl_per_line=12.0, tl_cube=12.0)
    print(f"TEST 3 (EXACT K<=21 s<=1 mode=2 on sol22_2 13x9 L=8!): {st3} | {info3}", flush=True)
    if st3 == "SAT":
        v3 = verify_grid35(polys_to_grid35(d2["H"], d2["W"], d2["r"], d2["c"], sol3))
        print("  !!! 21-CUT HIT ON 13x9 L=8 !!!", v3, flush=True)
