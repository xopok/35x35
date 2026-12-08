import time
from collections import Counter

def partitions(n, k, max_val, min_val=1):
    if k == 1:
        if min_val <= n <= max_val:
            yield (n,)
        return
    if n < k * min_val or n > k * max_val:
        return
    for v in range(min_val, min(max_val, n - (k - 1) * min_val) + 1):
        for rest in partitions(n - v, k - 1, max_val, v):
            yield (v,) + rest

def max_bipartite_matching(adj, n_left, n_right):
    """Kuhn's algorithm for small exact bipartite matching (n_left <= 50, n_right = 25)."""
    match_r = [-1] * n_right
    def dfs(u, vis):
        for v in adj[u]:
            if not vis[v]:
                vis[v] = True
                if match_r[v] == -1 or dfs(match_r[v], vis):
                    match_r[v] = u
                    return True
        return False
    res = 0
    for u in range(n_left):
        vis = [False] * n_right
        if dfs(u, vis):
            res += 1
        else:
            return res # early exit: we need ALL left nodes matched!
    return res

def check_unordered_pair(rp, wp):
    """
    100% mathematically rigorous, ORDER-INDEPENDENT necessary conditions for (rp, wp) to admit
    ANY valid orthogonal partition into areas {1..49} (regardless of cut count or shapes!).
    Returns (ok, reason).
    """
    H, W = len(rp), len(wp)
    G = H * W
    if rp[-1] * wp[-1] > 49:
        return False, "max>49"

    # Precompute min other element in rp and wp for each index
    r_cnt = Counter(rp)
    w_cnt = Counter(wp)
    r_sorted = sorted(r_cnt.keys())
    w_sorted = sorted(w_cnt.keys())
    r_min1 = r_sorted[0]
    r_min2 = r_sorted[1] if len(r_sorted) > 1 else r_min1
    w_min1 = w_sorted[0]
    w_min2 = w_sorted[1] if len(w_sorted) > 1 else w_min1

    # 1. Basic 1-cell / 2-cell / 3-cell cell-count bound
    rset = set(rp)
    wset = set(wp)
    rpair = {rp[i] + rp[j] for i in range(H) for j in range(i + 1, H)}
    wpair = {wp[i] + wp[j] for i in range(W) for j in range(i + 1, W)}
    c1 = {a * b for a in rset for b in wset}
    c2 = {a * s for a in rset for s in wpair} | {s * b for s in rpair for b in wset}
    cells_needed = 0
    for area in range(1, 50):
        if area in c1: cells_needed += 1
        elif area in c2: cells_needed += 2
        else: cells_needed += 3
    if cells_needed > G:
        return False, "basic_cells"

    # 2. Large-cell (>24) Hall/Bipartite matching theorem!
    # No two cells of area >= 25 can EVER be in the same region (25+25=50 > 49).
    # Each cell (i,j) with area a >= 25 must either stay single (target a)
    # OR merge with >= 1 adjacent cell (min area delta(i,j)) to reach some target T in [a+delta, 49].
    # Even stronger: if it merges with 1 neighbor (r_i * c_k or r_k * c_j), T must be a + neighbor_area,
    # or if >= 2 neighbors, T >= a + delta1 + delta2 (actually T >= a + min_neighbor_area is always 100% valid!).
    large_cells = [] # list of (area, allowed_targets_in_25..49)
    forced_unmergeable = set()
    # Precompute all possible single-neighbor areas for each (ri, cj)
    for i, ri in enumerate(rp):
        r_other_min = r_min1 if (ri != r_min1 or r_cnt[r_min1] > 1) else r_min2
        for j, cj in enumerate(wp):
            a = ri * cj
            if a < 25:
                continue
            w_other_min = w_min1 if (cj != w_min1 or w_cnt[w_min1] > 1) else w_min2
            delta = min(ri * w_other_min, r_other_min * cj)
            if a + delta > 49:
                # Forced single-cell region of area a!
                if a in forced_unmergeable:
                    return False, "unmergeable_dup"
                forced_unmergeable.add(a)
                large_cells.append([a - 25])
            else:
                # Allowed targets: {a} union all T in [a + delta, 49] achievable as a + (sum of >=1 cells starting with a neighbor)
                # 100% valid superset: {a} U {T : a + delta <= T <= 49}
                # Wait: even tighter 100% valid check! To get T > a, we MUST add at least one neighbor:
                # either a same-row cell (ri * c_k, k != j) or a same-col cell (r_k * cj, k != i),
                # PLUS zero or more other cells (each >= r_min1 * w_min1 = 1).
                # Wait: if we add ONLY 1 cell, T - a must be in {ri*c_k} U {r_k*cj}.
                # If we add >= 2 cells, T - a >= delta + min_second_cell.
                # Specifically, any neighbor has area in N_set = {ri*ck} U {rk*cj};
                # if we add >= 2 cells, total added >= delta + (1 if (1,1) exists else ...)
                # Let's check exact reachable deltas:
                nbr_areas = set()
                for j2, cj2 in enumerate(wp):
                    if j2 != j and a + ri * cj2 <= 49:
                        nbr_areas.add(ri * cj2)
                for i2, ri2 in enumerate(rp):
                    if i2 != i and a + ri2 * cj <= 49:
                        nbr_areas.add(ri2 * cj)
                # Can reach a, or a + d for d in nbr_areas, or anything >= a + delta + 1 (Wait: if there's a 1x1 cell, >= a + delta + 1;
                # actually what if the 1x1 cell IS the neighbor? Doesn't hurt to allow ALL T >= a + delta + 1, still 100% sound!)
                targets = [a - 25]
                for T in range(a + delta, 50):
                    d = T - a
                    if d in nbr_areas or d >= delta + 1:
                        targets.append(T - 25)
                large_cells.append(targets)

    if len(large_cells) > 25:
        return False, "too_many_large"
    if large_cells:
        m = max_bipartite_matching(large_cells, len(large_cells), 25)
        if m < len(large_cells):
            return False, "hall_large"

    # 3. Strengthened cell-count bound incorporating DUPLICATE large cells AND small-cell budget!
    # Every cell in the grid of area a >= 25 MUST be matched to a distinct target in 25..49,
    # and if it is NOT matched to `a` itself, it uses >= 2 cells!
    # Even simpler & 100% sound: count excess duplicates in the ENTIRE grid!
    # Wait: if a value `v` appears `k` times in the grid, at most 1 copy can be a 1-cell region of area `v`;
    # the other `k-1` copies MUST participate in regions of size >= 2.
    # Let `single_cap` = number of distinct areas a in {1..49} that can be 1-cell regions = len(c1).
    # Better yet: any area a in {25..49} that is NOT in c1 AND has NO 2-cell representation uses >= 3 cells,
    # AND any area a in {1..49} that IS in c1 can ONLY be formed as 1-cell if we leave 1 copy of `a` unmerged.
    # Even stronger: exact 3-cell check for primes & hard numbers!
    # Can a target T not in c1 and not in c2 be formed by 3 connected cells?
    # A 3-cell connected polyomino in a grid is ALWAYS one of:
    #   (a) 1x3 in row i: ri * (c_a + c_b + c_d)
    #   (b) 3x1 in col j: (r_a + r_b + r_d) * cj
    #   (c) L-tromino: ri1*cj1 + ri1*cj2 + ri2*cj1 = ri1*(cj1+cj2) + ri2*cj1
    # Notice: (a), (b), (c) are ALL purely functions of the multisets (rp, wp)!!
    c3 = set()
    # (a) 1x3 in row
    if W >= 3:
        wtriples = set()
        for a in range(W):
            for b in range(a + 1, W):
                s2 = wp[a] + wp[b]
                for d in range(b + 1, W):
                    if s2 + wp[d] <= 49:
                        wtriples.add(s2 + wp[d])
        for ri in rset:
            for s3 in wtriples:
                if ri * s3 <= 49: c3.add(ri * s3)
    # (b) 3x1 in col
    if H >= 3:
        rtriples = set()
        for a in range(H):
            for b in range(a + 1, H):
                s2 = rp[a] + rp[b]
                for d in range(b + 1, H):
                    if s2 + rp[d] <= 49:
                        rtriples.add(s2 + rp[d])
        for cj in wset:
            for s3 in rtriples:
                if cj * s3 <= 49: c3.add(cj * s3)
    # (c) L-tromino: corner (i1, j1) + (i1, j2) + (i2, j1)
    # = r1*(c1+c2) + r2*c1, where (r1,r2) distinct indices in rp and (c1,c2) distinct indices in wp
    r_ord_pairs = set()
    for i1 in range(H):
        for i2 in range(H):
            if i1 != i2:
                r_ord_pairs.add((rp[i1], rp[i2]))
    w_ord_pairs = set()
    for j1 in range(W):
        for j2 in range(W):
            if j1 != j2:
                w_ord_pairs.add((wp[j1], wp[j2]))
    for r1, r2 in r_ord_pairs:
        for cw1, cw2 in w_ord_pairs:
            v = r1 * (cw1 + cw2) + r2 * cw1
            if v <= 49:
                c3.add(v)

    cells_needed_4 = 0
    for area in range(1, 50):
        if area in c1: cells_needed_4 += 1
        elif area in c2: cells_needed_4 += 2
        elif area in c3: cells_needed_4 += 3
        else: cells_needed_4 += 4
    if cells_needed_4 > G:
        return False, "3cell_bound"

    # 4. Exact small-cell capacity bound!
    # Check: how many cells of area <= K exist?
    # For any threshold X (e.g. X=1, 2, 3, ..., 24):
    # Every region of area <= X can ONLY be composed of cells of area <= X!
    # Therefore, the TOTAL AREA of all grid cells with area <= X must be >= sum(1..X) = X*(X+1)/2!
    # AND the NUMBER of grid cells with area <= X must be >= sum_{a=1..X} min_cells(a)!
    cell_areas = sorted(ri * cj for ri in rp for cj in wp)
    # Prefix sums of cell areas and counts
    idx = 0
    area_avail = 0
    cnt_avail = 0
    req_area = 0
    req_cnt = 0
    for X in range(1, 50):
        req_area += X
        if X in c1: req_cnt += 1
        elif X in c2: req_cnt += 2
        elif X in c3: req_cnt += 3
        else: req_cnt += 4
        while idx < G and cell_areas[idx] <= X:
            area_avail += cell_areas[idx]
            cnt_avail += 1
            idx += 1
        if area_avail < req_area:
            return False, f"prefix_area_{X}"
        if cnt_avail < req_cnt:
            return False, f"prefix_cnt_{X}"

    return True, "ok"

if __name__ == "__main__":
    for total_lines in [17, 18]:
        t0 = time.time()
        stats = Counter()
        survivors = []
        for H in range(2, (total_lines + 2) // 2 + 1):
            W = total_lines + 2 - H
            if H * W < 49: continue
            r_parts = [(1,) + p for p in partitions(34, H - 1, 49, 1)]
            w_parts = [(1,) + p for p in partitions(34, W - 1, 49, 1)]
            for rp in r_parts:
                for wp in w_parts:
                    if H == W and rp > wp: continue
                    ok, reason = check_unordered_pair(rp, wp)
                    stats[reason] += 1
                    if ok:
                        survivors.append((H, W, rp, wp))
        print(f"=== h'+v' = {total_lines} ({time.time()-t0:.2f}s) ===")
        print(f"  SURVIVORS: {len(survivors)}")
        print(f"  Rejections: {dict(stats)}")
        for s in survivors[:10]:
            print("   ", s)
