"""Ultra-Compact Pure-Euler SAT/CDCL Encoder & CaDiCaL 3.1.0 Driver!
Supports BOTH:
  1. Full-board Pure-Euler SAT (`encode_pure_euler_sat`)
  2. Exact Window / Partial-Fixing Pure-Euler SAT (`encode_window_pure_euler_sat`),
     taking a disjoint subset of `fixed_polys` (e.g., clean anchor shapes from GPU WalkSAT)
     and encoding the EXACT remaining free cells, free areas, active X-crossings, and
     global Pure-Euler cut budget `C <= target_cuts`!
"""
import os
import subprocess
import sys
import time

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
sys.path.insert(0, os.path.join(REPO, "src"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35

CADICAL_BIN = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu/cadical/build/cadical"


class CNFBuilder:
    def __init__(self):
        self.n_vars = 0
        self.clauses = []

    def new_var(self):
        self.n_vars += 1
        return self.n_vars

    def new_vars(self, k):
        s = self.n_vars + 1
        self.n_vars += k
        return list(range(s, s + k))

    def add(self, lits):
        self.clauses.append(lits)

    def add_at_most_one(self, lits):
        """Sinz sequential counter AtMost1 (3n-4 clauses, n-1 aux vars) or pairwise for n<=4."""
        n = len(lits)
        if n <= 1:
            return
        if n <= 4:
            for i in range(n):
                for j in range(i + 1, n):
                    self.clauses.append((-lits[i], -lits[j]))
            return
        s = self.new_vars(n - 1)
        self.clauses.append((-lits[0], s[0]))
        for i in range(1, n - 1):
            self.clauses.append((-lits[i], s[i]))
            self.clauses.append((-s[i - 1], s[i]))
            self.clauses.append((-lits[i], -s[i - 1]))
        self.clauses.append((-lits[n - 1], -s[n - 2]))

    def add_exact_one(self, lits):
        if not lits:
            self.clauses.append(())  # UNSAT
            return
        self.clauses.append(tuple(lits))
        self.add_at_most_one(lits)

    def add_at_most_k(self, lits, k):
        """Sinz sequential counter for sum(lits) <= k."""
        n = len(lits)
        if k < 0:
            self.clauses.append(())  # UNSAT
            return
        if k >= n:
            return
        if k == 0:
            for x in lits:
                self.clauses.append((-x,))
            return
        if k == 1:
            self.add_at_most_one(lits)
            return
        s = [self.new_vars(k) for _ in range(n - 1)]
        self.clauses.append((-lits[0], s[0][0]))
        for j in range(1, k):
            self.clauses.append((-s[0][j],))
        for i in range(1, n - 1):
            self.clauses.append((-lits[i], s[i][0]))
            self.clauses.append((-s[i - 1][0], s[i][0]))
            for j in range(1, k):
                self.clauses.append((-lits[i], -s[i - 1][j - 1], s[i][j]))
                self.clauses.append((-s[i - 1][j], s[i][j]))
            self.clauses.append((-lits[i], -s[i - 1][k - 1]))
        self.clauses.append((-lits[n - 1], -s[n - 2][k - 1]))

    def to_dimacs_bytes(self):
        lines = [f"p cnf {self.n_vars} {len(self.clauses)}"]
        for cl in self.clauses:
            lines.append(" ".join(map(str, cl)) + " 0")
        return ("\n".join(lines) + "\n").encode("ascii")


def encode_window_pure_euler_sat(
    H, W, polys,
    fixed_poly_indices=(),
    target_cuts=22,
    zs_h_lines=None,
    zs_v_lines=None,
    assumptions=None,
):
    """
    Exact Pure-Euler SAT encoder for full board (`fixed_poly_indices=()`) OR any partial window!
    `fixed_poly_indices`: iterable of indices into `polys` that are fixed (must be pairwise
    cell-disjoint and area-distinct).
    Returns (cnf, free_poly_indices, x_vars, v_vars) or (None, [], [], []) if trivially UNSAT.
    """
    n_cells = H * W
    fixed_poly_indices = list(fixed_poly_indices)

    # Map each cell covered by a fixed poly to its fixed poly id (0..len-1)
    cell_owner = [-1] * n_cells
    fixed_areas = set()
    fixed_ref = 0
    for fid, pk in enumerate(fixed_poly_indices):
        cells, ar, rx = polys[pk]
        if ar in fixed_areas:
            return None, [], [], []
        fixed_areas.add(ar)
        fixed_ref += rx
        for cl in cells:
            if cell_owner[cl] != -1:
                return None, [], [], []
            cell_owner[cl] = fid

    free_cells = [cl for cl in range(n_cells) if cell_owner[cl] == -1]
    free_areas = [a for a in range(1, 50) if a not in fixed_areas]
    if not free_cells and not free_areas:
        # Already complete!
        return None, [], [], []

    c2i = {cl: i for i, cl in enumerate(free_cells)}
    a2i = {a: i for i, a in enumerate(free_areas)}
    n_fc = len(free_cells)
    n_fa = len(free_areas)

    # Filter candidate polys to those using only free cells and free areas
    free_poly_indices = []
    for k, (cells, ar, rx) in enumerate(polys):
        if ar in a2i:
            ok = True
            for cl in cells:
                if cell_owner[cl] != -1:
                    ok = False
                    break
            if ok:
                free_poly_indices.append(k)

    n_p = len(free_poly_indices)
    if n_p < n_fa:
        return None, [], [], []

    # Classify all (H-1)*(W-1) interior vertices into:
    #   - dead (killed by a fixed poly covering >=2 of its 4 quadrants)
    #   - forced_alive (all 4 quadrants covered by 4 distinct fixed polys)
    #   - active (remaining potential X-crossings)
    active_verts = []       # list of (vidx, free_quad_mask_tuple)
    vert_to_ai = {}         # vidx -> index in active_verts
    n_v_forced_alive = 0
    for vi in range(H - 1):
        for vj in range(W - 1):
            c0 = vi * W + vj
            q_cells = (c0, c0 + 1, c0 + W, c0 + W + 1)
            owners = [cell_owner[q] for q in q_cells]
            fixed_owners = [o for o in owners if o != -1]
            if len(fixed_owners) != len(set(fixed_owners)):
                # Some fixed poly covers >= 2 quadrants -> vertex is permanently DEAD!
                continue
            free_q = [qi for qi, o in enumerate(owners) if o == -1]
            if not free_q:
                # All 4 quadrants covered by 4 distinct fixed polys -> FORCED ALIVE!
                n_v_forced_alive += 1
            else:
                vidx = vi * (W - 1) + vj
                vert_to_ai[vidx] = len(active_verts)
                active_verts.append((vidx, tuple(free_q)))

    n_v = len(active_verts)

    cnf = CNFBuilder()
    x_vars = cnf.new_vars(n_p)  # 1 .. n_p
    v_vars = cnf.new_vars(n_v)  # n_p+1 .. n_p+n_v

    cell_polys = [[] for _ in range(n_fc)]
    area_polys = [[] for _ in range(n_fa)]
    area_r1 = [[] for _ in range(n_fa)]
    area_r2 = [[] for _ in range(n_fa)]
    area_has_r0 = [False] * n_fa

    for idx, pk in enumerate(free_poly_indices):
        cells, ar, rx = polys[pk]
        xv = x_vars[idx]
        ai = a2i[ar]
        area_polys[ai].append(xv)
        if rx == 0:
            area_has_r0[ai] = True
        elif rx == 1:
            area_r1[ai].append(xv)
        else:
            area_r2[ai].append(xv)
        for cl in cells:
            cell_polys[c2i[cl]].append(xv)

    # Quick feasibility check before building clauses
    for cl_i in range(n_fc):
        if not cell_polys[cl_i]:
            return None, [], [], []
    for ai in range(n_fa):
        if not area_polys[ai]:
            return None, [], [], []

    # 1. Exact-1 Cell Cover & Exact-1 Area Cover
    for cl_i in range(n_fc):
        cnf.add_exact_one(cell_polys[cl_i])
    for ai in range(n_fa):
        cnf.add_exact_one(area_polys[ai])

    # 2. Exact X-crossing clauses for active vertices
    q_lits = [[[] for _ in range(4)] for _ in range(n_v)]
    for idx, pk in enumerate(free_poly_indices):
        cells, _, _ = polys[pk]
        pset = set(cells)
        xv = x_vars[idx]
        v_seen = set()
        for cl in pset:
            i, j = divmod(cl, W)
            for vi in (i - 1, i):
                if 0 <= vi < H - 1:
                    for vj in (j - 1, j):
                        if 0 <= vj < W - 1:
                            vidx = vi * (W - 1) + vj
                            if vidx in vert_to_ai:
                                v_seen.add(vidx)
        for vidx in v_seen:
            avi = vert_to_ai[vidx]
            vi, vj = divmod(vidx, W - 1)
            c0 = vi * W + vj
            b0 = 1 if c0 in pset else 0
            b1 = 1 if (c0 + 1) in pset else 0
            b2 = 1 if (c0 + W) in pset else 0
            b3 = 1 if (c0 + W + 1) in pset else 0
            s = b0 + b1 + b2 + b3
            if s == 1:
                if b0: q_lits[avi][0].append(xv)
                elif b1: q_lits[avi][1].append(xv)
                elif b2: q_lits[avi][2].append(xv)
                else: q_lits[avi][3].append(xv)
            elif s >= 2:
                cnf.add((-v_vars[avi], -xv))

    for avi, (_, free_q) in enumerate(active_verts):
        vv = v_vars[avi]
        for qi in free_q:
            ql = q_lits[avi][qi]
            if not ql:
                cnf.add((-vv,))
            else:
                cnf.add((-vv,) + tuple(ql))

    # 3. Exact Global Pure-Euler Cardinality Constraint:
    #    48 + fixed_ref + sum_{free a} r(a) - (n_v_forced_alive + sum_{active v} v) <= target_cuts
    # <=> sum_{active v} (!v) + sum_{free a} r(a) <= n_v + n_v_forced_alive + target_cuts - 48 - fixed_ref
    budget = n_v + n_v_forced_alive + target_cuts - 48 - fixed_ref
    card_lits = [-vv for vv in v_vars]

    for ai in range(n_fa):
        has_r0 = area_has_r0[ai]
        has_r1 = bool(area_r1[ai])
        has_r2 = bool(area_r2[ai])
        if not has_r0:
            budget -= 1
            if has_r2:
                e2 = cnf.new_var()
                for xv in area_r2[ai]:
                    cnf.add((-xv, e2))
                card_lits.append(e2)
        else:
            if has_r1 or has_r2:
                b1 = cnf.new_var()
                for xv in area_r1[ai]:
                    cnf.add((-xv, b1))
                for xv in area_r2[ai]:
                    cnf.add((-xv, b1))
                card_lits.append(b1)
            if has_r2:
                b2 = cnf.new_var()
                for xv in area_r2[ai]:
                    cnf.add((-xv, b2))
                card_lits.append(b2)

    if budget < 0:
        return None, [], [], []
    cnf.add_at_most_k(card_lits, budget)

    # 4. Optional zero-split line constraints (full-board mode)
    if (zs_h_lines or zs_v_lines) and not fixed_poly_indices:
        zs_h_lines = set(zs_h_lines) if zs_h_lines else set()
        zs_v_lines = set(zs_v_lines) if zs_v_lines else set()
        he_m = [[] for _ in range((H - 1) * W)]
        ve_m = [[] for _ in range(H * (W - 1))]
        for idx, pk in enumerate(free_poly_indices):
            pset = set(polys[pk][0])
            xv = x_vars[idx]
            for cl in pset:
                i, j = divmod(cl, W)
                if i + 1 < H and (cl + W) in pset: he_m[i * W + j].append(xv)
                if j + 1 < W and (cl + 1) in pset: ve_m[i * (W - 1) + j].append(xv)
        for i in sorted(zs_h_lines):
            p = cnf.new_vars(W); s = cnf.new_vars(W)
            for j in range(W):
                m_lits = he_m[i * W + j]
                cnf.add((-p[j], -s[j]))
                for xv in m_lits:
                    cnf.add((-xv, p[j], s[j]))
                if m_lits:
                    cnf.add((-p[j],) + tuple(m_lits))
                    cnf.add((-s[j],) + tuple(m_lits))
                else:
                    cnf.add((-p[j],)); cnf.add((-s[j],))
                if j > 0:
                    cnf.add((-p[j], p[j - 1]))
                    cnf.add((-s[j - 1], s[j]))
        for j in sorted(zs_v_lines):
            p = cnf.new_vars(H); s = cnf.new_vars(H)
            for i in range(H):
                m_lits = ve_m[i * (W - 1) + j]
                cnf.add((-p[i], -s[i]))
                for xv in m_lits:
                    cnf.add((-xv, p[i], s[i]))
                if m_lits:
                    cnf.add((-p[i],) + tuple(m_lits))
                    cnf.add((-s[i],) + tuple(m_lits))
                else:
                    cnf.add((-p[i],)); cnf.add((-s[i],))
                if i > 0:
                    cnf.add((-p[i], p[i - 1]))
                    cnf.add((-s[i - 1], s[i]))

    if assumptions:
        for lit in assumptions:
            cnf.add((int(lit),))

    return cnf, free_poly_indices, x_vars, v_vars


def encode_pure_euler_sat(H, W, polys, target_cuts=22, zs_h_lines=None, zs_v_lines=None, assumptions=None):
    cnf, _, x_vars, v_vars = encode_window_pure_euler_sat(
        H, W, polys, fixed_poly_indices=(), target_cuts=target_cuts,
        zs_h_lines=zs_h_lines, zs_v_lines=zs_v_lines, assumptions=assumptions
    )
    return cnf, x_vars, v_vars


def solve_cadical(cnf, n_p, time_limit=30.0, seed=0):
    """Run CaDiCaL 3.1.0 via stdin/stdout pipe (zero disk I/O!)."""
    if cnf is None:
        return "UNSAT", [], 0.0
    dimacs = cnf.to_dimacs_bytes()
    cmd = [CADICAL_BIN, "-q", "--modelalllits=true", f"--seed={int(seed) & 0x7FFFFFFF}", "-t", str(max(1, int(round(time_limit))))]
    t0 = time.time()
    proc = subprocess.run(cmd, input=dimacs, capture_output=True)
    dt = time.time() - t0
    rc = proc.returncode
    if rc == 10:
        chosen = []
        for line in proc.stdout.decode("ascii", errors="ignore").splitlines():
            if line.startswith("v "):
                for tok in line[2:].split():
                    v = int(tok)
                    if 1 <= v <= n_p:
                        chosen.append(v - 1)
        return "SAT", chosen, dt
    elif rc == 20:
        return "UNSAT", [], dt
    else:
        return "UNKNOWN", [], dt


if __name__ == "__main__":
    import json
    # Sanity test: Champion A 12x10 window with 20 fixed shapes (29 free shapes!) -> MUST solve SAT in < 2s!
    p23 = os.path.join(REPO, "solutions", "23_cuts", "sol23_1_12x10_1H2V_x6_y33.json")
    with open(p23) as f:
        d = json.load(f)
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    polys = enumerate_polys_zs(H, W, r, c, mode=0)
    # Match Champion A's 49 polys in `polys`
    by_cells = {tuple(sorted(p[0])): k for k, p in enumerate(polys)}
    sol_idx = [by_cells[tuple(sorted(cl))] for cl, ar in d["polys"] if tuple(sorted(cl)) in by_cells]
    print(f"Matched {len(sol_idx)}/49 Champion A polys in mode=0 pool (n_p={len(polys)})", flush=True)
    for n_fix in (25, 20, 15):
        fixed = sol_idx[:n_fix]
        cnf, fp_idx, _, _ = encode_window_pure_euler_sat(H, W, polys, fixed_poly_indices=fixed, target_cuts=23)
        st, ch, dt = solve_cadical(cnf, len(fp_idx), time_limit=15.0, seed=42)
        print(f"  Window fix={n_fix} (free={49-n_fix}, n_p={len(fp_idx)}, vars={cnf.n_vars:,}, cls={len(cnf.clauses):,}): {st} in {dt:.3f}s", flush=True)
        if st == "SAT":
            full_idx = list(fixed) + [fp_idx[i] for i in ch]
            ver = verify_grid35(polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in full_idx]))
            assert ver["ok"] and ver["cuts"] <= 23, f"Verify failed: {ver}"
            print(f"    -> VERIFIED! cuts={ver['cuts']}, ok={ver['ok']}", flush=True)
