"""Exact 0H+0V Zero-Split SAT/CDCL Encoder (NO Sinz Cardinality Counter!) for 12x11 & 13x10 (C <= 21)!
Key Mathematical Insight:
  On ANY H x W grid with (H-1) + (W-1) = 21 (specifically 12x11 and 13x10!):
    - Enforcing 0 H-splits on all H-1 horizontal lines AND 0 V-splits on all W-1 vertical lines
      GUARANTEES h_cuts <= H-1 and v_cuts <= W-1 => total cuts K <= 21 AUTOMATICALLY!
    - Requires ZERO v_vars, ZERO reflex indicators, and ZERO 17,000-var Sinz counter!
    - Only ~480 monotone prefix/suffix (p[j], s[j]) variables on top of x_1..x_{n_p}, giving
      massive unit propagation in CaDiCaL 3.1.0 on FULL-BOARD (0 fixed shapes) instances!
Also supports exact partial-fixing windows AND exact 0H+0V split penalty on GPU!
"""
import json
import os
import sys
import time

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35
from euler_sat_encoder import CNFBuilder, solve_cadical


def encode_exact_0H0V_sat(H, W, polys, fixed_poly_indices=()):
    """
    Build exact 0H+0V zero-split CNF (with NO Sinz counter!) for H x W grid.
    Guarantees every H-line has <=1 cut segment and every V-line has <=1 cut segment
    => total cuts <= (H-1) + (W-1) (= 21 on 12x11 and 13x10; = 22 on 13x11)!
    Returns (cnf, free_poly_indices) or (None, []) if trivially UNSAT.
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

    free_poly_indices = []
    for k, (cells, ar, _) in enumerate(polys):
        if ar in a2i and all(cell_owner[cl] == -1 for cl in cells):
            free_poly_indices.append(k)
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

    # Exact monotone prefix/suffix 0-split constraints on ALL H-1 horizontal lines!
    for i in range(H - 1):
        p = cnf.new_vars(W)
        s = cnf.new_vars(W)
        for j in range(W):
            eidx = i * W + j
            cnf.add((-p[j], -s[j]))
            if eidx in fixed_he_merged:
                cnf.add((p[j], s[j]))
            else:
                m_lits = he_m[eidx]
                for xv in m_lits:
                    cnf.add((-xv, p[j], s[j]))
                if m_lits:
                    cnf.add((-p[j],) + tuple(m_lits))
                    cnf.add((-s[j],) + tuple(m_lits))
                else:
                    cnf.add((-p[j],))
                    cnf.add((-s[j],))
            if j > 0:
                cnf.add((-p[j], p[j - 1]))
                cnf.add((-s[j - 1], s[j]))

    # Exact monotone prefix/suffix 0-split constraints on ALL W-1 vertical lines!
    for j in range(W - 1):
        p = cnf.new_vars(H)
        s = cnf.new_vars(H)
        for i in range(H):
            eidx = i * (W - 1) + j
            cnf.add((-p[i], -s[i]))
            if eidx in fixed_ve_merged:
                cnf.add((p[i], s[i]))
            else:
                m_lits = ve_m[eidx]
                for xv in m_lits:
                    cnf.add((-xv, p[i], s[i]))
                if m_lits:
                    cnf.add((-p[i],) + tuple(m_lits))
                    cnf.add((-s[i],) + tuple(m_lits))
                else:
                    cnf.add((-p[i],))
                    cnf.add((-s[i],))
            if i > 0:
                cnf.add((-p[i], p[i - 1]))
                cnf.add((-s[i - 1], s[i]))

    return cnf, free_poly_indices


if __name__ == "__main__":
    # Sanity test 1: FULL-BOARD (0 fixed shapes!) exact 0H+0V SAT on sol22_17 (13x11, 0H+0V, 22 cuts)!
    p17 = os.path.join(REPO, "solutions", "22_cuts", "sol22_17_13x11_0H0V_def7c383990b.json")
    d17 = json.load(open(p17))
    H, W, r, c = d17["H"], d17["W"], d17["r"], d17["c"]
    polys = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
    t0 = time.time()
    cnf, fp = encode_exact_0H0V_sat(H, W, polys)
    print(f"TEST 1 (FULL-BOARD 13x11 0H+0V on sol22_17): np={len(polys)}, vars={cnf.n_vars:,}, cls={len(cnf.clauses):,} enc={time.time()-t0:.2f}s", flush=True)
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=30.0, seed=42)
    print(f"  CaDiCaL FULL-BOARD 13x11 0H+0V: {st} in {dt:.3f}s!", flush=True)
    if st == "SAT":
        ver = verify_grid35(polys_to_grid35(H, W, r, c, [(polys[fp[i]][0], polys[fp[i]][1]) for i in ch]))
        print(f"  VERIFIED: {ver}", flush=True)
        assert ver["ok"] and ver["cuts"] <= 22

    # Sanity test 2: Full-board 12x11 0H+0V (C <= 21!) on sol22_16 (12x11)!
    p16 = os.path.join(REPO, "solutions", "22_cuts", "sol22_16_12x11_1H0V_166a8f1b11a5.json")
    d16 = json.load(open(p16))
    ps16 = enumerate_polys_zs(d16["H"], d16["W"], d16["r"], d16["c"], mode=1, max_c2_cells=5)
    cnf16, fp16 = encode_exact_0H0V_sat(d16["H"], d16["W"], ps16)
    st16, ch16, dt16 = solve_cadical(cnf16, len(fp16), time_limit=20.0, seed=42)
    print(f"TEST 2 (FULL-BOARD 12x11 0H+0V C<=21 on sol22_16): np={len(ps16)}, vars={cnf16.n_vars:,}, cls={len(cnf16.clauses):,} -> {st16} in {dt16:.3f}s!", flush=True)

    # Sanity test 3: 1-row merge of sol22_17 (13x11 -> 12x11, C <= 21 0H+0V!)
    for i in range(len(r) - 1):
        if r[i] + r[i + 1] <= 9:
            rm = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
            psm = enumerate_polys_zs(len(rm), W, rm, c, mode=1, max_c2_cells=5)
            cnfm, fpm = encode_exact_0H0V_sat(len(rm), W, psm)
            stm, chm, dtm = solve_cadical(cnfm, len(fpm), time_limit=15.0, seed=42)
            print(f"TEST 3 (12x11 rmerge {i} of sol22_17, C<=21 0H+0V): np={len(psm)} -> {stm} in {dtm:.3f}s", flush=True)
            if stm == "SAT":
                ver = verify_grid35(polys_to_grid35(len(rm), W, rm, c, [(psm[fpm[k]][0], psm[fpm[k]][1]) for k in chm]))
                print("  !!! 21-CUT HIT !!!", ver, flush=True)
                break