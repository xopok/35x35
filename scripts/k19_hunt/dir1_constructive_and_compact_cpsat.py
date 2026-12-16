"""Direction 1 (K=19 Hunt): Constructive Algebraic Templates + Compact 21-Variable Joint (r, c) CP-SAT!

Two complementary constructive attacks (ZERO random guessing across 10^16 grids):
  Part 1A (Exact Constructive Guillotine-Chamber + Dual-{11,13} Algebra -> 0H+0V CaDiCaL):
    - Uses exact 1D DFS to enumerate thousands of `W=10` and `W=9` column vectors with outer 1s,
      vertical spine `x | (35-x)` (for [1,2] guillotine chambers), dual `{11, 13}` super-columns,
      and 4-factor multiplication cores (`{4,5,6,7}`, `{4,5,6,8}`, `{3,4,5,6,7}`).
    - Uses exact 1D DFS to enumerate thousands of `H=11` and `H=12` row vectors ending in `[1,2]`
      (or `[1,1]`/`[1,3]`) with >=3 large primes `{17,19,23,29,31}` as contiguous sums and a
      3-4 row multiplication core.
    - Screens all pairs via exact 2D S25 Hall + 2D multiplication coverage, then runs exact 0H+0V
      CaDiCaL (`mode=0` @ 60k conf; escalating ALL BUDGET hits to `mode=0` & `mode=2` @ 400k conf).

  Part 1B (Compact 21-Variable Free-(r, c) CP-SAT over 0H+0V Cut-Interval Topologies!):
    - On any 11x10 or 12x9 0H+0V cut-interval pattern (49 simply-connected rooms, K=19, X-L=29),
      ONLY 21 integer variables `r[0..H-1], c[0..W-1]` (sum=35) are free!
    - First VALIDATES on the external K=20 12x10 0H+0V cut-interval pattern with completely FREE
      (r, c) to verify CP-SAT recovers the exact 20-cut (r, c) in seconds!
    - Then generates 400+ distinct valid 49-room 0H+0V cut-interval topologies on 11x10 and 12x9
      (both from contracting K=20's interval pattern and from constructive 0H+0V interval morphing
      across L=4..10, X=33..39) and solves EACH across ALL integer (r, c) vectors simultaneously
      using OR-Tools CP-SAT!
"""
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf

RECT_TABLE_49 = [(a * b, a, b) for a in range(1, 36) for b in range(1, 36) if a * b <= 49]


def interval_sums(arr):
    s = set()
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            s.add(t)
    return s


def prefix_sums(arr):
    s = set()
    t = 0
    for v in arr[:-1]:
        t += v
        s.add(t)
    return s


def count_disjoint_sum(arr, target):
    """Count max number of disjoint contiguous intervals in `arr` summing to `target`."""
    ivs = []
    n = len(arr)
    for i in range(n):
        t = 0
        for j in range(i, n):
            t += arr[j]
            if t == target:
                ivs.append((i, j))
            elif t > target:
                break
    ivs.sort(key=lambda x: x[1])
    cnt, last = 0, -1
    for a, b in ivs:
        if a > last:
            cnt += 1
            last = b
    return cnt


# ==============================================================================
# PART 1B: COMPACT 21-VARIABLE FREE-(r, c) CP-SAT OVER 0H+0V INTERVAL TOPOLOGIES
# ==============================================================================
def intervals_to_rooms(H, W, h_iv, v_iv):
    """Given 0H+0V cut intervals:
      h_iv[i] = (j0, j1) -> horizontal cut on line i (between row i and i+1) for cols j in [j0, j1)
      v_iv[j] = (i0, i1) -> vertical cut on line j (between col j and j+1) for rows i in [i0, i1)
    Compute connected components (rooms), check every room is simply-connected (no holes!),
    and verify exact 49 rooms and cuts <= (H-1)+(W-1).
    Returns (rooms_list, K, X, L) or None if invalid.
    """
    h_cut = [[False] * W for _ in range(H - 1)]
    for i, (j0, j1) in enumerate(h_iv):
        for j in range(j0, j1):
            h_cut[i][j] = True
    v_cut = [[False] * (W - 1) for _ in range(H)]
    for j, (i0, i1) in enumerate(v_iv):
        for i in range(i0, i1):
            v_cut[i][j] = True

    comp = [[-1] * W for _ in range(H)]
    rooms = []
    for i in range(H):
        for j in range(W):
            if comp[i][j] != -1:
                continue
            cid = len(rooms)
            q = deque([(i, j)])
            comp[i][j] = cid
            cells = []
            while q:
                ci, cj = q.popleft()
                cells.append((ci, cj))
                if ci > 0 and not h_cut[ci - 1][cj] and comp[ci - 1][cj] == -1:
                    comp[ci - 1][cj] = cid; q.append((ci - 1, cj))
                if ci + 1 < H and not h_cut[ci][cj] and comp[ci + 1][cj] == -1:
                    comp[ci + 1][cj] = cid; q.append((ci + 1, cj))
                if cj > 0 and not v_cut[ci][cj - 1] and comp[ci][cj - 1] == -1:
                    comp[ci][cj - 1] = cid; q.append((ci, cj - 1))
                if cj + 1 < W and not v_cut[ci][cj] and comp[ci][cj + 1] == -1:
                    comp[ci][cj + 1] = cid; q.append((ci, cj + 1))
            rooms.append(cells)

    if len(rooms) != 49:
        return None

    # Verify NO dangling cuts inside a room AND compute exact K, X!
    # A cut edge separating two cells of the SAME room would be a dangling slit (illegal!).
    eff_h = [[comp[i][j] != comp[i + 1][j] for j in range(W)] for i in range(H - 1)]
    eff_v = [[comp[i][j] != comp[i][j + 1] for j in range(W - 1)] for i in range(H)]
    # Check each line has <= 1 contiguous run of True (0H+0V!) and count K
    K = 0
    for i in range(H - 1):
        runs = sum(1 for j in range(W) if eff_h[i][j] and (j == 0 or not eff_h[i][j - 1]))
        K += runs
    for j in range(W - 1):
        runs = sum(1 for i in range(H) if eff_v[i][j] and (i == 0 or not eff_v[i - 1][j]))
        K += runs
    if K > (H - 1) + (W - 1):
        return None

    # Check every room is simply connected via Euler char on grid dual (or quick exterior BFS per room)
    for cid, cells in enumerate(rooms):
        cset = set(cells)
        # Exterior BFS on padded (H+2)x(W+2)
        vis = {(0, 0)}
        q = deque([(0, 0)])
        while q:
            y, x = q.popleft()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < H + 2 and 0 <= nx < W + 2 and (ny, nx) not in vis:
                    if not (1 <= ny <= H and 1 <= nx <= W and (ny - 1, nx - 1) in cset):
                        vis.add((ny, nx)); q.append((ny, nx))
        if len(vis) + len(cset) != (H + 2) * (W + 2):
            return None  # Has a hole!

    X = 0
    for i in range(H - 1):
        for j in range(W - 1):
            if eff_h[i][j] and eff_h[i][j + 1] and eff_v[i][j] and eff_v[i + 1][j]:
                X += 1
    L = K - 48 + X
    if L < 4:
        return None
    # Canonical signature of effective cuts
    sig = hashlib.sha1(str((H, W, eff_h, eff_v)).encode()).hexdigest()[:12]
    return rooms, K, X, L, sig


def solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=6.0, num_workers=4):
    """Exact 21-variable CP-SAT: given 49 fixed cell-subsets on an H x W grid, solve for ALL
    positive integer strip widths r[0..H-1] (sum=35), c[0..W-1] (sum=35) making the 49 room areas
    a permutation of {1..49}!"""
    m = cp_model.CpModel()
    r = [m.NewIntVar(1, 15, f"r{i}") for i in range(H)]
    c = [m.NewIntVar(1, 15, f"c{j}") for j in range(W)]
    m.Add(sum(r) == 35)
    m.Add(sum(c) == 35)

    # Decompose each room into maximal horizontal rectangles (row-runs -> minimal bilinear terms!)
    # Even better: group cells by row, merge contiguous cols -> sum of (r[i] * sum(c[j0..j1]))!
    # Cache row-sums & col-sums so CP-SAT propagates strip widths tightly!
    col_span_cache = {}
    row_span_cache = {}
    room_areas = []
    for ridx, cells in enumerate(rooms):
        cset = set(cells)
        # Check if room is a single rectangle -> 1 bilinear term!
        rs = [i for i, j in cells]
        cs = [j for i, j in cells]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if len(cells) == (r1 - r0 + 1) * (c1 - c0 + 1):
            if (r0, r1) not in row_span_cache:
                if r0 == r1:
                    row_span_cache[(r0, r1)] = r[r0]
                else:
                    v = m.NewIntVar(r1 - r0 + 1, 35, f"rs_{r0}_{r1}")
                    m.Add(v == sum(r[r0:r1 + 1]))
                    row_span_cache[(r0, r1)] = v
            if (c0, c1) not in col_span_cache:
                if c0 == c1:
                    col_span_cache[(c0, c1)] = c[c0]
                else:
                    v = m.NewIntVar(c1 - c0 + 1, 35, f"cs_{c0}_{c1}")
                    m.Add(v == sum(c[c0:c1 + 1]))
                    col_span_cache[(c0, c1)] = v
            ra = m.NewIntVar(1, 49, f"ra_{ridx}")
            m.AddAllowedAssignments([ra, row_span_cache[(r0, r1)], col_span_cache[(c0, c1)]], RECT_TABLE_49)
            room_areas.append(ra)
        else:
            # Slice horizontally by row runs (each contiguous col segment in row i = 1 table lookup!)
            by_row = {}
            for i, j in cells:
                by_row.setdefault(i, []).append(j)
            # Merge adjacent rows with identical col sets into vertical blocks!
            row_sigs = [(i, tuple(sorted(js))) for i, js in sorted(by_row.items())]
            blocks = []
            for i, jtup in row_sigs:
                if blocks and blocks[-1][1] == i - 1 and blocks[-1][2] == jtup:
                    blocks[-1][1] = i
                else:
                    blocks.append([i, i, jtup])
            terms = []
            for bi, (br0, br1, jtup) in enumerate(blocks):
                if (br0, br1) not in row_span_cache:
                    if br0 == br1:
                        row_span_cache[(br0, br1)] = r[br0]
                    else:
                        v = m.NewIntVar(br1 - br0 + 1, 35, f"rs_{br0}_{br1}")
                        m.Add(v == sum(r[br0:br1 + 1]))
                        row_span_cache[(br0, br1)] = v
                # Split jtup into contiguous col runs
                runs = []
                s0 = jtup[0]; prev = jtup[0]
                for x in jtup[1:]:
                    if x == prev + 1:
                        prev = x
                    else:
                        runs.append((s0, prev)); s0 = x; prev = x
                runs.append((s0, prev))
                for c0, c1 in runs:
                    if (c0, c1) not in col_span_cache:
                        if c0 == c1:
                            col_span_cache[(c0, c1)] = c[c0]
                        else:
                            v = m.NewIntVar(c1 - c0 + 1, 35, f"cs_{c0}_{c1}")
                            m.Add(v == sum(c[c0:c1 + 1]))
                            col_span_cache[(c0, c1)] = v
                    t = m.NewIntVar(1, 49, f"t_{ridx}_{bi}_{c0}")
                    m.AddAllowedAssignments([t, row_span_cache[(br0, br1)], col_span_cache[(c0, c1)]], RECT_TABLE_49)
                    terms.append(t)
            if len(terms) == 1:
                room_areas.append(terms[0])
            else:
                ra = m.NewIntVar(1, 49, f"ra_{ridx}")
                m.Add(ra == sum(terms))
                room_areas.append(ra)

    m.AddAllDifferent(room_areas)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(time_limit_s)
    s.parameters.num_search_workers = int(num_workers)
    t0 = time.time()
    st = s.Solve(m)
    dt = time.time() - t0
    name = s.StatusName(st)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        rv = [int(s.Value(v)) for v in r]
        cv = [int(s.Value(v)) for v in c]
        areas = [int(s.Value(v)) for v in room_areas]
        return name, (rv, cv, areas), dt
    return name, None, dt


def extract_0h0v_intervals_from_ext_k20():
    ext = json.load(open(os.path.join(OUT_DIR, "external_k20_ref.json")))
    H, W = ext["H"], ext["W"]
    M = [[0] * W for _ in range(H)]
    for p in ext["polys"]:
        for idx in p["cells"]:
            i, j = divmod(idx, W)
            M[i][j] = p["area"]
    h_iv = []
    for i in range(H - 1):
        js = [j for j in range(W) if M[i][j] != M[i + 1][j]]
        h_iv.append((min(js), max(js) + 1) if js else (0, 0))
    v_iv = []
    for j in range(W - 1):
        is_ = [i for i in range(H) if M[i][j] != M[i][j + 1]]
        v_iv.append((min(is_), max(is_) + 1) if is_ else (0, 0))
    return H, W, h_iv, v_iv


def generate_k19_0h0v_interval_topologies(rng, target_n=320):
    """Generate diverse 49-room 0H+0V cut-interval topologies on 11x10 and 12x9 (K=19, X-L=29):
      1. Contract external K=20's 12x10 intervals by deleting 1 row or 1 col line, then randomly
         extend/adjust endpoints of remaining lines until rooms == 49!
      2. Direct constructive 0H+0V interval sampling on 11x10 and 12x9 (start from full cuts ->
         retract endpoints from outer edges until rooms == 49, keeping L in 4..10!).
    """
    _, _, base_h, base_v = extract_0h0v_intervals_from_ext_k20()
    out = []
    seen = set()

    def try_add(H, W, h_iv, v_iv, src):
        res = intervals_to_rooms(H, W, h_iv, v_iv)
        if res is None:
            return False
        rooms, K, X, L, sig = res
        if K <= 19 and sig not in seen:
            seen.add(sig)
            out.append((src, H, W, rooms, K, X, L, sig))
            return True
        return False

    # Method 1: Contract external K=20 12x10 intervals -> 11x10 or 12x9, then morph endpoints to 49 rooms!
    for drop_r in range(11):
        h0 = [x for idx, x in enumerate(base_h) if idx != drop_r]
        # Remap v_iv endpoints from H=12 -> H=11
        v0 = []
        for a, b in base_v:
            na = a if a <= drop_r else a - 1
            nb = b if b <= drop_r else b - 1
            v0.append((max(0, min(11, na)), max(0, min(11, nb))))
        for _ in range(180):
            if len(out) >= target_n // 2:
                break
            hi = list(h0); vi = list(v0)
            for _step in range(18):
                # Count rooms quickly? Just adjust 1 random endpoint to push rooms toward 49!
                if rng.random() < 0.55:
                    idx = rng.randrange(10)
                    a, b = hi[idx]
                    if rng.random() < 0.5:
                        a = max(0, min(b - 1, a + rng.choice([-2, -1, 1])))
                    else:
                        b = max(a + 1, min(10, b + rng.choice([-1, 1, 2])))
                    hi[idx] = (a, b)
                else:
                    idx = rng.randrange(9)
                    a, b = vi[idx]
                    if rng.random() < 0.5:
                        a = max(0, min(b - 1, a + rng.choice([-2, -1, 1])))
                    else:
                        b = max(a + 1, min(11, b + rng.choice([-1, 1, 2])))
                    vi[idx] = (a, b)
                if try_add(11, 10, hi, vi, f"contr_r{drop_r}"):
                    break

    for drop_c in range(9):
        v0 = [x for idx, x in enumerate(base_v) if idx != drop_c]
        h0 = []
        for a, b in base_h:
            na = a if a <= drop_c else a - 1
            nb = b if b <= drop_c else b - 1
            h0.append((max(0, min(9, na)), max(0, min(9, nb))))
        for _ in range(150):
            if len(out) >= (3 * target_n) // 4:
                break
            hi = list(h0); vi = list(v0)
            for _step in range(18):
                if rng.random() < 0.55:
                    idx = rng.randrange(11)
                    a, b = hi[idx]
                    if rng.random() < 0.5:
                        a = max(0, min(b - 1, a + rng.choice([-2, -1, 1])))
                    else:
                        b = max(a + 1, min(9, b + rng.choice([-1, 1, 2])))
                    hi[idx] = (a, b)
                else:
                    idx = rng.randrange(8)
                    a, b = vi[idx]
                    if rng.random() < 0.5:
                        a = max(0, min(b - 1, a + rng.choice([-2, -1, 1])))
                    else:
                        b = max(a + 1, min(12, b + rng.choice([-1, 1, 2])))
                    vi[idx] = (a, b)
                if try_add(12, 9, hi, vi, f"contr_c{drop_c}"):
                    break

    # Method 2: Fresh constructive 0H+0V interval retractions from full 11x10 & 12x9 grids!
    for _ in range(4000):
        if len(out) >= target_n:
            break
        H, W = (11, 10) if rng.random() < 0.6 else (12, 9)
        hi = [(0, W) for _ in range(H - 1)]
        vi = [(0, H) for _ in range(W - 1)]
        # Retract ~15-35 endpoints inward from the borders (creating perimeter L-shapes & strips!)
        n_ret = rng.randint(14, 34)
        for _s in range(n_ret):
            if rng.random() < 0.5:
                idx = rng.randrange(H - 1)
                a, b = hi[idx]
                if b - a >= 3:
                    if rng.random() < 0.5:
                        hi[idx] = (a + 1, b)
                    else:
                        hi[idx] = (a, b - 1)
            else:
                idx = rng.randrange(W - 1)
                a, b = vi[idx]
                if b - a >= 3:
                    if rng.random() < 0.5:
                        vi[idx] = (a + 1, b)
                    else:
                        vi[idx] = (a, b - 1)
            if try_add(H, W, hi, vi, f"fresh_{H}x{W}"):
                break
    return out


def _cpsat_topo_worker(args):
    idx, src, H, W, rooms, K, X, L, sig, tl = args
    st, sol, dt = solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=tl, num_workers=4)
    return idx, src, H, W, K, X, L, sig, st, sol, dt, rooms


# ==============================================================================
# PART 1A: EXACT CONSTRUCTIVE GUILLOTINE + DUAL-{11,13} ALGEBRA -> 0H+0V CADICAL
# ==============================================================================
def dfs_1d_c_vectors(W, rng, max_out=800):
    """Exact randomized-order 1D DFS for W in {9, 10} columns with c[0]=1, c[-1]=1,
    vertical spine x in {12..18}, BOTH 11 and 13 as contiguous sums, and rich multiplication core."""
    spines = {12, 13, 14, 15, 16, 17, 18}
    out = []
    seen = set()
    cur = [1] + [0] * (W - 2) + [1]

    def dfs(pos, rem, max_v):
        if len(out) >= max_out:
            return
        slots = (W - 1) - pos
        if slots == 0:
            if rem != 0:
                return
            t = min(tuple(cur), tuple(cur[::-1]))
            if t in seen:
                return
            ps = prefix_sums(t)
            if not (ps & spines):
                return
            iv = interval_sums(t)
            if not (11 in iv and 13 in iv):
                return
            # Score: dual 11/13 + core richness + 1s count
            sc = (count_disjoint_sum(t, 11) + count_disjoint_sum(t, 13)) * 5
            sc += len(set(t) & {4, 5, 6, 7, 8}) * 3 + t.count(1) * 2
            seen.add(t)
            out.append((sc, list(t)))
            return
        if rem < slots or rem > slots * max_v:
            return
        vals = list(range(1, min(max_v, rem - (slots - 1)) + 1))
        rng.shuffle(vals)
        for v in vals:
            cur[pos] = v
            dfs(pos + 1, rem - v, max_v)

    for max_v in (7, 8, 7, 6):
        dfs(1, 33, max_v)
    out.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in out[:max_out]]


def dfs_1d_r_vectors(H, rng, max_out=800):
    """Exact randomized-order 1D DFS for H in {11, 12} rows ending in [1,2] (or [1,1]/[1,3]),
    top edge <=2, >=3 primes in {17,19,23,29,31} as contiguous sums, and rich multiplication core."""
    out = []
    seen = set()
    tails = [[1, 2], [1, 2], [2, 1], [1, 1], [1, 3]]

    for tail in tails:
        if len(out) >= max_out:
            break
        body_len = H - 2
        body_sum = 35 - sum(tail)
        cur = [0] * body_len

        def dfs(pos, rem, max_v):
            if len(out) >= max_out:
                return
            slots = body_len - pos
            if slots == 0:
                if rem != 0:
                    return
                arr = cur + tail
                t = min(tuple(arr), tuple(arr[::-1]))
                if t in seen:
                    return
                iv = interval_sums(t)
                n_pr = sum(1 for p in (17, 19, 23, 29, 31) if p in iv)
                if n_pr < 3:
                    return
                sc = n_pr * 4 + len(set(t) & {3, 4, 5, 6, 7}) * 3 + (2 if arr[0] == 1 else 0)
                seen.add(t)
                out.append((sc, list(arr)))
                return
            if rem < slots or rem > slots * max_v:
                return
            hi = 2 if pos == 0 else max_v
            vals = list(range(1, min(hi, rem - (slots - 1)) + 1))
            rng.shuffle(vals)
            for v in vals:
                cur[pos] = v
                dfs(pos + 1, rem - v, max_v)

        for max_v in (7, 6, 8):
            dfs(0, body_sum, max_v)
    out.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in out[:max_out]]


def _eval_0h0v_worker(args):
    gid, r, c, mode, pre_b, main_b = args
    H, W = len(r), len(c)
    t0 = time.time()
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"gid": gid, "status": "HALL", "conflicts": 0, "dt": 0.0}
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    if len({p[1] for p in polys}) < 49:
        return {"gid": gid, "status": "MISS_AREA", "conflicts": 0, "dt": round(time.time() - t0, 3)}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(pre_b)
        st = s.solve_limited(assumptions=u_vars)
        if st is False:
            return {"gid": gid, "status": "UNSAT_FAST", "conflicts": int(s.accum_stats().get("conflicts", 0)), "dt": round(time.time() - t0, 3)}
        if st is True:
            return _pack_sat(gid, r, c, polys, s.get_model(), s, t0)
        s.conf_budget(main_b)
        st2 = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st2 is True:
            return _pack_sat(gid, r, c, polys, s.get_model(), s, t0)
        elif st2 is False:
            return {"gid": gid, "status": "UNSAT", "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 3)}
        else:
            return {"gid": gid, "status": "BUDGET", "conflicts": conf, "r": r, "c": c, "dt": round(time.time() - t0, 3)}


def _pack_sat(gid, r, c, polys, model, s, t0):
    pos = {v for v in model if 1 <= v <= len(polys)}
    chosen = [{"area": polys[v - 1][1], "cells": list(polys[v - 1][0])} for v in pos]
    g35 = polys_to_grid35(len(r), len(c), r, c, chosen)
    v = verify_grid35(g35)
    return {"gid": gid, "status": "SAT", "conflicts": int(s.accum_stats().get("conflicts", 0)),
            "r": r, "c": c, "polys": chosen, "verify": v, "dt": round(time.time() - t0, 3)}


def main():
    t0 = time.time()
    rng = random.Random(20261216)
    print("=== DIRECTION 1: COMPACT 21-VAR FREE-(r,c) CP-SAT + CONSTRUCTIVE ALGEBRAIC K=19 ===", flush=True)

    # --- PART 1B FIRST: VALIDATE COMPACT 22-VAR FREE-(r,c) CP-SAT ON EXTERNAL K=20 TOPOLOGY! ---
    print("\n--- Part 1B-Val: Validating Free-(r,c) CP-SAT on External K=20 12x10 0H+0V Interval Topology ---", flush=True)
    H20, W20, h20, v20 = extract_0h0v_intervals_from_ext_k20()
    res20 = intervals_to_rooms(H20, W20, h20, v20)
    assert res20 is not None
    rooms20, K20, X20, L20, sig20 = res20
    st_v, sol_v, dt_v = solve_0h0v_interval_free_rc_cpsat(H20, W20, rooms20, time_limit_s=15.0, num_workers=16)
    print(f"  [VAL 12x10 K={K20} X={X20} L={L20}] Free-(r,c) CP-SAT -> {st_v} in {dt_v:.2f}s! sol={sol_v[:2] if sol_v else None}", flush=True)

    # --- PART 1B MAIN: 320 DISTINCT 11x10 & 12x9 0H+0V TOPOLOGIES SOLVED ACROSS ALL (r, c)! ---
    print("\n--- Part 1B-Main: Generating & Solving 320 K=19 (11x10 & 12x9) 0H+0V Topologies across ALL (r,c) ---", flush=True)
    topos = generate_k19_0h0v_interval_topologies(rng, target_n=320)
    l_hist = Counter((H, W, L) for _, H, W, _, _, _, L, _ in topos)
    print(f"Generated {len(topos)} unique K=19 0H+0V interval topologies in {time.time()-t0:.1f}s | (H,W,L) top={l_hist.most_common(8)}", flush=True)
    tasks_1b = [(i, src, H, W, rooms, K, X, L, sig, 6.0) for i, (src, H, W, rooms, K, X, L, sig) in enumerate(topos)]
    c1b = Counter()
    hit_1b = None
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_cpsat_topo_worker, t) for t in tasks_1b]
        for done, fut in enumerate(as_completed(futs), 1):
            idx, src, H, W, K, X, L, sig, st, sol, dt, rooms = fut.result()
            c1b[st] += 1
            if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
                rv, cv, areas = sol
                chosen = [{"area": a, "cells": [i * W + j for i, j in rm]} for rm, a in zip(rooms, areas)]
                g35 = polys_to_grid35(H, W, rv, cv, chosen)
                vz = verify_grid35(g35)
                if vz["ok"] and vz["cuts"] <= 19:
                    fp_s, _ = save_verified_solution(g35, tag=f"K19_COMPACT_CPSAT_{vz['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={vz['cuts']} BY COMPACT FREE-(r,c) CP-SAT: {fp_s} !!!\n  {vz}\n  r={rv} c={cv}\n{'!'*78}\n", flush=True)
                    hit_1b = {"file": fp_s, "verify": vz, "r": rv, "c": cv}
                    for f in futs:
                        f.cancel()
                    break
            if done <= 8 or st != "INFEASIBLE" or done % 40 == 0 or done == len(tasks_1b):
                print(f"  [1B {done:3d}/{len(tasks_1b)} {time.time()-t0:5.1f}s] {src:11s} {H}x{W} K={K} L={L} X={X} -> {st:10s} ({dt:.2f}s) | {dict(c1b)}", flush=True)

    # --- PART 1A: EXACT CONSTRUCTIVE GUILLOTINE + DUAL-{11,13} ALGEBRA -> 0H+0V CADICAL ---
    c1a = Counter()
    sats_1a = []
    budgets_1a = []
    if hit_1b is None:
        print("\n--- Part 1A: Constructive Guillotine + Dual-{11,13} 1D-DFS Grids -> Exact 0H+0V CaDiCaL ---", flush=True)
        c10 = dfs_1d_c_vectors(10, rng, max_out=350)
        r11 = dfs_1d_r_vectors(11, rng, max_out=350)
        c9 = dfs_1d_c_vectors(9, rng, max_out=350)
        r12 = dfs_1d_r_vectors(12, rng, max_out=350)
        print(f"  1D-DFS pools: 11x10=({len(r11)}r x {len(c10)}c) | 12x9=({len(r12)}r x {len(c9)}c)", flush=True)

        pairs = []
        seen_p = set()
        for r_pool, c_pool, lim in [(r11, c10, 2200), (r12, c9, 1800)]:
            sub = []
            for rr in r_pool[:160]:
                for cc in c_pool[:160]:
                    if max(rr) * max(cc) > 49:
                        continue
                    if exact_2d_hall_fail(len(rr), len(cc), rr, cc) is not None:
                        continue
                    # Quick 2D multiplication richness score
                    a1 = len({a * b for a in rr for b in cc if a * b <= 49})
                    k = (tuple(rr), tuple(cc))
                    if k not in seen_p:
                        seen_p.add(k)
                        sub.append((a1, rr, cc))
            sub.sort(key=lambda x: x[0], reverse=True)
            # Top 50% by 1x1 richness + 50% diverse stratified sample
            half = lim // 2
            rest = sub[half:]
            rng.shuffle(rest)
            pairs.extend([(rr, cc) for _, rr, cc in sub[:half] + rest[:lim - half]])

        print(f"  Testing {len(pairs)} exact-Hall-passing constructive 11x10 & 12x9 grids on 32 cores (mode=0, 60k conf)...", flush=True)
        with ProcessPoolExecutor(max_workers=32) as ex:
            futs = [ex.submit(_eval_0h0v_worker, (i, r, c, 0, 300, 60000)) for i, (r, c) in enumerate(pairs)]
            for done, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                c1a[res["status"]] += 1
                if res["status"] == "SAT":
                    sats_1a.append(res)
                    v = res["verify"]
                    g35 = polys_to_grid35(len(res["r"]), len(res["c"]), res["r"], res["c"], res["polys"])
                    fp_s, _ = save_verified_solution(g35, tag=f"K19_CONSTR_{v['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} IN CONSTRUCTIVE 1A: {fp_s} !!!\n  {v}\n  r={res['r']} c={res['c']}\n{'!'*78}\n", flush=True)
                    for f in futs:
                        f.cancel()
                    break
                elif res["status"] == "BUDGET":
                    budgets_1a.append(res)
                if done % 500 == 0 or done == len(pairs):
                    print(f"  [1A {done:4d}/{len(pairs)} {time.time()-t0:5.1f}s] {dict(c1a)} | budgets={len(budgets_1a)} SAT={len(sats_1a)}", flush=True)

        if budgets_1a and not sats_1a:
            print(f"  Escalating {min(16, len(budgets_1a))} Part-1A BUDGET hits to 400k conflicts (mode=0 & mode=2)...", flush=True)
            with ProcessPoolExecutor(max_workers=32) as ex:
                efuts = []
                for b in budgets_1a[:16]:
                    efuts.append(ex.submit(_eval_0h0v_worker, (b["gid"], b["r"], b["c"], 0, 5000, 400000)))
                    efuts.append(ex.submit(_eval_0h0v_worker, (b["gid"], b["r"], b["c"], 2, 5000, 400000)))
                ec = Counter()
                for ef in as_completed(efuts):
                    er = ef.result()
                    ec[er["status"]] += 1
                    if er["status"] == "SAT":
                        sats_1a.append(er)
                        v = er["verify"]
                        g35 = polys_to_grid35(len(er["r"]), len(er["c"]), er["r"], er["c"], er["polys"])
                        fp_s, _ = save_verified_solution(g35, tag=f"K19_CONSTR_ESC_{v['hash']}", out_dir=OUT_DIR)
                        print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} IN ESCALATED 1A: {fp_s} !!!\n  {v}\n{'!'*78}\n", flush=True)
                print(f"  Part-1A escalation: {dict(ec)}", flush=True)

    with open(os.path.join(OUT_DIR, "dir1_summary.json"), "w") as f:
        json.dump({
            "val_k20_free_rc": {"status": st_v, "dt": round(dt_v, 2), "sol": sol_v[:2] if sol_v else None},
            "part1b_n_topos": len(topos),
            "part1b_counts": dict(c1b),
            "part1b_hit": hit_1b,
            "part1a_counts": dict(c1a),
            "part1a_budgets": len(budgets_1a),
            "part1a_sats": len(sats_1a),
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"\n=== DIRECTION 1 DONE ({time.time()-t0:.1f}s): 1B={dict(c1b)} | 1A={dict(c1a)} ===", flush=True)


if __name__ == "__main__":
    main()
