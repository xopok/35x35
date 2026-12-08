import time
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from lb_prove import partitions, check_unordered_pair

def check_hungarian_strong(rp, wp):
    """
    100% mathematically sound, ORDER-INDEPENDENT lower bound using exact minimum-weight
    assignment of ALL cells of area >= 25 to targets {25..49}, combined with exact 1/2/3-cell
    lower bounds for unmatched targets in {25..49} and all targets in {1..24}!
    """
    H, W = len(rp), len(wp)
    G = H * W
    r_cnt = Counter(rp)
    w_cnt = Counter(wp)
    r_sorted = sorted(r_cnt.keys())
    w_sorted = sorted(w_cnt.keys())
    r_min1 = r_sorted[0]
    r_min2 = r_sorted[1] if len(r_sorted) > 1 else r_min1
    w_min1 = w_sorted[0]
    w_min2 = w_sorted[1] if len(w_sorted) > 1 else w_min1

    rset, wset = set(rp), set(wp)
    # 1-cell, 2-cell, 3-cell achievable sets (general)
    c1 = {a * b for a in rset for b in wset}
    rpair = {rp[i] + rp[j] for i in range(H) for j in range(i + 1, H)}
    wpair = {wp[i] + wp[j] for i in range(W) for j in range(i + 1, W)}
    c2 = {a * s for a in rset for s in wpair} | {s * b for s in rpair for b in wset}

    # 2-cell achievable using ONLY cells of area <= 24 (for unmatched targets in 25..49!)
    c2_le24 = set()
    for i, ri in enumerate(rp):
        for j1 in range(W):
            if ri * wp[j1] > 24: continue
            for j2 in range(j1 + 1, W):
                if ri * wp[j2] <= 24:
                    v = ri * (wp[j1] + wp[j2])
                    if 25 <= v <= 49: c2_le24.add(v)
    for j, cj in enumerate(wp):
        for i1 in range(H):
            if rp[i1] * cj > 24: continue
            for i2 in range(i1 + 1, H):
                if rp[i2] * cj <= 24:
                    v = (rp[i1] + rp[i2]) * cj
                    if 25 <= v <= 49: c2_le24.add(v)

    # 3-cell achievable (general) and 3-cell using ONLY cells <= 24!
    c3 = set()
    c3_le24 = set()
    # 1x3 in row
    for ri in rset:
        for a in range(W):
            va = ri * wp[a]
            for b in range(a + 1, W):
                vb = ri * wp[b]
                if va + vb >= 49: continue
                for d in range(b + 1, W):
                    vd = ri * wp[d]
                    s = va + vb + vd
                    if s <= 49:
                        c3.add(s)
                        if va <= 24 and vb <= 24 and vd <= 24:
                            c3_le24.add(s)
    # 3x1 in col
    for cj in wset:
        for a in range(H):
            va = rp[a] * cj
            for b in range(a + 1, H):
                vb = rp[b] * cj
                if va + vb >= 49: continue
                for d in range(b + 1, H):
                    vd = rp[d] * cj
                    s = va + vb + vd
                    if s <= 49:
                        c3.add(s)
                        if va <= 24 and vb <= 24 and vd <= 24:
                            c3_le24.add(s)
    # L-tromino: (r1, c1) + (r1, c2) + (r2, c1)
    r_ord = {(rp[i1], rp[i2]) for i1 in range(H) for i2 in range(H) if i1 != i2}
    w_ord = {(wp[j1], wp[j2]) for j1 in range(W) for j2 in range(W) if j1 != j2}
    for r1, r2 in r_ord:
        for cw1, cw2 in w_ord:
            v1, v2, v3 = r1 * cw1, r1 * cw2, r2 * cw1
            s = v1 + v2 + v3
            if s <= 49:
                c3.add(s)
                if v1 <= 24 and v2 <= 24 and v3 <= 24:
                    c3_le24.add(s)

    # Min cells for targets 1..24
    min_low = 0
    for T in range(1, 25):
        if T in c1: min_low += 1
        elif T in c2: min_low += 2
        elif T in c3: min_low += 3
        else: min_low += 4

    # Min cells for UNMATCHED targets T in 25..49 (cannot contain any cell >= 25!)
    unmatched_cost = []
    for T in range(25, 50):
        if T in c2_le24: unmatched_cost.append(2)
        elif T in c3_le24: unmatched_cost.append(3)
        else: unmatched_cost.append(4)

    # Build cost matrix for matching large cells (>= 25) to targets 25..49!
    # We create a 25 x 25 matrix: rows 0..L-1 are the L large cells, rows L..24 are dummy "unmatched" rows!
    # Wait: cost of assigning large cell u to target T (col T-25):
    #   - 1 if T == a_u
    #   - 2 if T - a_u in nbr_areas(u)
    #   - 3 if T is reachable by u + 2 cells (a connected 3-cell shape containing u!)
    #   - 4 if T >= a_u + delta + 2 (100% sound lower bound for >=4 cells; actually wait: can 4 cells have sum a_u + delta + 1?
    #     Adding 3 cells >= delta + 1 + 1 = delta + 2! So if not reachable in 1,2,3 cells and T >= a_u + delta + 2 -> cost 4!
    #     If T < a_u + delta + 2 and not in 1,2,3 -> IMPOSSIBLE!)
    BIG = 10000
    large_rows = []
    # Precompute small cell list for 3-cell check from u
    for i, ri in enumerate(rp):
        r_other_min = r_min1 if (ri != r_min1 or r_cnt[r_min1] > 1) else r_min2
        for j, cj in enumerate(wp):
            a = ri * cj
            if a < 25: continue
            w_other_min = w_min1 if (cj != w_min1 or w_cnt[w_min1] > 1) else w_min2
            delta = min(ri * w_other_min, r_other_min * cj)

            # 2-cell targets containing (i, j): a + ri*c_k (k!=j) or a + r_k*cj (k!=i)
            t2 = set()
            for j2, cj2 in enumerate(wp):
                if j2 != j and a + ri * cj2 <= 49: t2.add(a + ri * cj2)
            for i2, ri2 in enumerate(rp):
                if i2 != i and a + ri2 * cj <= 49: t2.add(a + ri2 * cj)

            # 3-cell connected targets containing (i, j):
            # Case 1: (i,j) + (i,j2) + (i,j3) in row i
            # Case 2: (i,j) + (i2,j) + (i3,j) in col j
            # Case 3: L-shape with (i,j) at corner: (i,j) + (i,j2) + (i2,j)
            # Case 4: L-shape with (i,j2) at corner: (i,j) + (i,j2) + (i2,j2)
            # Case 5: L-shape with (i2,j) at corner: (i,j) + (i2,j) + (i2,j2)
            t3 = set()
            # Row triples containing j
            for j2 in range(W):
                if j2 == j: continue
                v1 = a + ri * wp[j2]
                if v1 >= 49: continue
                for j3 in range(j2 + 1, W):
                    if j3 == j: continue
                    if v1 + ri * wp[j3] <= 49: t3.add(v1 + ri * wp[j3])
                # L-shapes using (i, j2): add (i2, j) or (i2, j2)
                for i2 in range(H):
                    if i2 == i: continue
                    if v1 + rp[i2] * cj <= 49: t3.add(v1 + rp[i2] * cj)
                    if v1 + rp[i2] * wp[j2] <= 49: t3.add(v1 + rp[i2] * wp[j2])
            # Col triples containing i
            for i2 in range(H):
                if i2 == i: continue
                v1 = a + rp[i2] * cj
                if v1 >= 49: continue
                for i3 in range(i2 + 1, H):
                    if i3 == i: continue
                    if v1 + rp[i3] * cj <= 49: t3.add(v1 + rp[i3] * cj)
                # L-shape using (i2, j) + (i2, j2)
                for j2 in range(W):
                    if j2 == j: continue
                    if v1 + rp[i2] * wp[j2] <= 49: t3.add(v1 + rp[i2] * wp[j2])

            row_cost = [BIG] * 25
            row_cost[a - 25] = 1
            for T in t2:
                if row_cost[T - 25] > 2: row_cost[T - 25] = 2
            for T in t3:
                if row_cost[T - 25] > 3: row_cost[T - 25] = 3
            # For >= 4 cells: must add at least delta + 2 other cells (each >= 1) => T >= a + delta + 2!
            for T in range(a + delta + 2, 50):
                if row_cost[T - 25] > 4: row_cost[T - 25] = 4
            large_rows.append(row_cost)

    L = len(large_rows)
    if L > 25:
        return False, "L>25"
    # Pad to 25 rows with unmatched_cost
    mat = np.array(large_rows + [unmatched_cost] * (25 - L), dtype=np.int32)
    r_ind, c_ind = linear_sum_assignment(mat)
    min_high = int(mat[r_ind, c_ind].sum())
    if min_high >= BIG:
        return False, "high_infeas"
    total_min_cells = min_low + min_high
    if total_min_cells > G:
        return False, f"hungarian_cells({total_min_cells}>{G})"
    return True, G - total_min_cells

if __name__ == "__main__":
    t0 = time.time()
    for total_lines in [17]:
        surv = []
        rej = Counter()
        for H in range(2, (total_lines + 2) // 2 + 1):
            W = total_lines + 2 - H
            if H * W < 49: continue
            r_parts = [(1,) + p for p in partitions(34, H - 1, 49, 1)]
            w_parts = [(1,) + p for p in partitions(34, W - 1, 49, 1)]
            for rp in r_parts:
                for wp in w_parts:
                    if H == W and rp > wp: continue
                    ok, rsn = check_unordered_pair(rp, wp)
                    if not ok: continue
                    ok2, info = check_hungarian_strong(rp, wp)
                    if ok2:
                        surv.append((info, H, W, rp, wp))
                    else:
                        rej[info.split("(")[0]] += 1
        surv.sort(reverse=True)
        print(f"=== h'+v' = {total_lines} ({time.time()-t0:.2f}s) ===")
        print(f"  SURVIVORS AFTER HUNGARIAN BOUND: {len(surv)}")
        print(f"  Rejected by Hungarian: {dict(rej)}")
        for s in surv[:15]:
            print("   ", s)
