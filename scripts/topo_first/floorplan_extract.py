"""Topology-First Floorplan Extractor & Exact Bilinear Area / DAG Representation!
Given ANY valid 35x35 partition into 49 simply-connected orthogonal rooms (with K cuts):
  1. Extracts every maximal horizontal interior cut segment h_1..h_{m_H} (plus h_0=0, h_{m_H+1}=35)
     and every maximal vertical interior cut segment v_1..v_{m_V} (plus v_0=0, v_{m_V+1}=35).
     Crucially, collinear split segments become INDEPENDENT coordinate variables, immediately
     unlocking non-Cartesian staggered realizations with ZERO extra cuts!
  2. Extracts exact Green's-theorem bilinear area formula for each room p in 1..49:
       Area_p(Y, X) = sum_t coeff_t * Y[h_t] * X[v_t]
  3. Extracts exact non-crossing DAG constraints (Y[v] >= Y[u] + 1, X[v] >= X[u] + 1)
     plus room horizontal-strip decomposition so ANY valid (Y, X) rasterizes cleanly to 35x35!
"""
import glob
import json
import os
import sys
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
sys.path.insert(0, os.path.join(REPO, "src"))
from verify_grid import polys_to_grid35, verify_grid35


def extract_floorplan(grid):
    """
    Extract decoupled (H_segs, V_segs, bilinear_terms, y_dag, x_dag, room_strips) from a 35x35 grid.
    grid may have any 49 distinct positive room labels (e.g., 1..49, or 1..49 with non-exact areas for EMD grids).
    Returns dict with exact topology + original coordinates (Y0, X0).
    """
    grid = np.asarray(grid, dtype=np.int32)
    assert grid.shape == (35, 35)
    labels = sorted(int(v) for v in np.unique(grid))
    n_rooms = len(labels)
    lbl2idx = {lb: idx for idx, lb in enumerate(labels)}

    # 1. Extract all maximal horizontal interior cut segments: (y, x0, x1)
    h_segs = [(0, 0, 35)]  # id 0 = top border (fixed at 0)
    for y in range(1, 35):
        x = 0
        while x < 35:
            if grid[y - 1, x] != grid[y, x]:
                x0 = x
                while x < 35 and grid[y - 1, x] != grid[y, x]:
                    x += 1
                h_segs.append((y, x0, x))
            else:
                x += 1
    h_segs.append((35, 0, 35))  # id m_H+1 = bottom border (fixed at 35)
    n_h = len(h_segs)

    # 2. Extract all maximal vertical interior cut segments: (x, y0, y1)
    v_segs = [(0, 0, 35)]  # id 0 = left border (fixed at 0)
    for x in range(1, 35):
        y = 0
        while y < 35:
            if grid[y, x - 1] != grid[y, x]:
                y0 = y
                while y < 35 and grid[y, x - 1] != grid[y, x]:
                    y += 1
                v_segs.append((x, y0, y))
            else:
                y += 1
    v_segs.append((35, 0, 35))  # id m_V+1 = right border (fixed at 35)
    n_v = len(v_segs)

    # Map every unit boundary edge (y, x) -> h_seg_id and v_seg_id!
    # h_edge_id[y, x] = id of H segment covering unit edge from (y, x) to (y, x+1), else -1
    h_edge_id = np.full((36, 35), -1, dtype=np.int32)
    for hid, (y, x0, x1) in enumerate(h_segs):
        h_edge_id[y, x0:x1] = hid

    # v_edge_id[y, x] = id of V segment covering unit edge from (y, x) to (y+1, x), else -1
    v_edge_id = np.full((35, 36), -1, dtype=np.int32)
    for vid, (x, y0, y1) in enumerate(v_segs):
        v_edge_id[y0:y1, x] = vid

    # Helper: at corner vertex (y, x) where an H-segment and V-segment meet (for a room boundary),
    # find which V-segment touches (y, x) (either above or below) or which H-segment touches (y, x).
    def find_v_at(y, x, room_lbl):
        # Find the V-segment incident to (y, x) that borders room_lbl!
        cands = set()
        if y < 35 and v_edge_id[y, x] >= 0:
            left_l = grid[y, x - 1] if x > 0 else -1
            right_l = grid[y, x] if x < 35 else -1
            if left_l == room_lbl or right_l == room_lbl:
                cands.add(int(v_edge_id[y, x]))
        if y > 0 and v_edge_id[y - 1, x] >= 0:
            left_l = grid[y - 1, x - 1] if x > 0 else -1
            right_l = grid[y - 1, x] if x < 35 else -1
            if left_l == room_lbl or right_l == room_lbl:
                cands.add(int(v_edge_id[y - 1, x]))
        if len(cands) == 1:
            return next(iter(cands))
        # Fallback: prefer vertical segment bordering the exact horizontal step
        for dy in (0, -1):
            yy = y + dy
            if 0 <= yy < 35 and v_edge_id[yy, x] >= 0:
                return int(v_edge_id[yy, x])
        raise RuntimeError(f"No V-segment found at ({y}, {x}) for room {room_lbl}")

    # 3. Decompose every room into exact horizontal rectangles (strips between its horizontal boundary y's)
    #    AND extract Green's theorem bilinear terms AND exact DAG edges!
    y_edges = set()
    x_edges = set()
    room_strips = [[] for _ in range(n_rooms)]  # list of (h_top, h_bot, v_left, v_right) per room!

    # First: ordering edges along every V-segment and H-segment!
    for vid, (x, y0, y1) in enumerate(v_segs):
        # Collect all H-segments touching this V-segment at y in [y0..y1]
        touching_h = []
        for y in range(y0, y1 + 1):
            hids = set()
            if x > 0 and h_edge_id[y, x - 1] >= 0:
                hids.add(int(h_edge_id[y, x - 1]))
            if x < 35 and h_edge_id[y, x] >= 0:
                hids.add(int(h_edge_id[y, x]))
            for hid in hids:
                touching_h.append((y, hid))
        touching_h.sort()
        # Any two consecutive strictly-increasing y's on this V-segment give Y[h_next] >= Y[h_prev] + 1
        by_y = []
        for y, hid in touching_h:
            if not by_y or by_y[-1][0] != y:
                by_y.append((y, [hid]))
            else:
                by_y[-1][1].append(hid)
        for k in range(len(by_y) - 1):
            for h_a in by_y[k][1]:
                for h_b in by_y[k + 1][1]:
                    if h_a != h_b:
                        y_edges.add((h_a, h_b))

    for hid, (y, x0, x1) in enumerate(h_segs):
        touching_v = []
        for x in range(x0, x1 + 1):
            vids = set()
            if y > 0 and v_edge_id[y - 1, x] >= 0:
                vids.add(int(v_edge_id[y - 1, x]))
            if y < 35 and v_edge_id[y, x] >= 0:
                vids.add(int(v_edge_id[y, x]))
            for vid in vids:
                touching_v.append((x, vid))
        touching_v.sort()
        by_x = []
        for x, vid in touching_v:
            if not by_x or by_x[-1][0] != x:
                by_x.append((x, [vid]))
            else:
                by_x[-1][1].append(vid)
        for k in range(len(by_x) - 1):
            for v_a in by_x[k][1]:
                for v_b in by_x[k + 1][1]:
                    if v_a != v_b:
                        x_edges.add((v_a, v_b))

    # Now decompose each room into horizontal rectangles!
    for lb in labels:
        ridx = lbl2idx[lb]
        mask = (grid == lb)
        ys_r = np.where(mask.any(axis=1))[0]
        y_min, y_max = int(ys_r[0]), int(ys_r[-1]) + 1

        # Find all critical y coordinates inside [y_min, y_max] where the room's x-span changes or hits a boundary
        crit_ys = [y_min]
        prev_row = mask[y_min]
        for y in range(y_min + 1, y_max):
            if not np.array_equal(mask[y], prev_row):
                crit_ys.append(y)
                prev_row = mask[y]
        crit_ys.append(y_max)

        for ki in range(len(crit_ys) - 1):
            ya, yb = crit_ys[ki], crit_ys[ki + 1]
            row_m = mask[ya]
            # Extract contiguous x-runs in this horizontal band (usually 1, or 2 for U-shapes!)
            x = 0
            while x < 35:
                if row_m[x]:
                    xa = x
                    while x < 35 and row_m[x]:
                        x += 1
                    xb = x
                    # Find the H-segment IDs for ya and yb, and V-segment IDs for xa and xb!
                    # Note: if ya is an internal split y where the room's x-span narrowed/widened,
                    # the H-segment lives on the step part of y=ya (just outside [xa, xb] or inside it!).
                    def find_h_for_band(y_coord, x_start, x_end):
                        # Check directly inside [x_start, x_end) first
                        for xx in range(x_start, x_end):
                            if h_edge_id[y_coord, xx] >= 0:
                                return int(h_edge_id[y_coord, xx])
                        # Otherwise the step is adjacent at x_start-1 or x_end!
                        for xx in (x_start - 1, x_end):
                            if 0 <= xx < 35 and h_edge_id[y_coord, xx] >= 0:
                                return int(h_edge_id[y_coord, xx])
                        # Scan outward along y_coord for the H-segment of this room's reflex corner
                        for dist in range(1, 35):
                            for xx in (x_start - dist, x_end - 1 + dist):
                                if 0 <= xx < 35 and h_edge_id[y_coord, xx] >= 0:
                                    # Must border lb above or below!
                                    a1 = grid[y_coord - 1, xx] if y_coord > 0 else -1
                                    a2 = grid[y_coord, xx] if y_coord < 35 else -1
                                    if a1 == lb or a2 == lb:
                                        return int(h_edge_id[y_coord, xx])
                        raise RuntimeError(f"No H-seg found for room {lb} at y={y_coord}, x=[{x_start},{x_end})")

                    ht = find_h_for_band(ya, xa, xb)
                    hb = find_h_for_band(yb, xa, xb)
                    vl = int(v_edge_id[ya, xa])
                    vr = int(v_edge_id[ya, xb])
                    assert vl >= 0 and vr >= 0, f"Bad V-seg for room {lb}: vl={vl}, vr={vr}"
                    room_strips[ridx].append((ht, hb, vl, vr))
                    y_edges.add((ht, hb))
                    x_edges.add((vl, vr))
                else:
                    x += 1

    # Also ensure every interior segment lies strictly between 0 and 35!
    for hid in range(1, n_h - 1):
        y_edges.add((0, hid))
        y_edges.add((hid, n_h - 1))
    for vid in range(1, n_v - 1):
        x_edges.add((0, vid))
        x_edges.add((vid, n_v - 1))

    # Build sparse bilinear terms (room_idx, hid, vid, sign) from room_strips:
    # Area(ht, hb, vl, vr) = (Y[hb] - Y[ht]) * (X[vr] - X[vl])
    #                      = +Y[hb]*X[vr] - Y[hb]*X[vl] - Y[ht]*X[vr] + Y[ht]*X[vl]
    # Combine duplicate (room_idx, hid, vid) terms!
    term_map = {}
    for ridx, strips in enumerate(room_strips):
        for (ht, hb, vl, vr) in strips:
            for (h_k, v_k, sgn) in ((hb, vr, 1), (hb, vl, -1), (ht, vr, -1), (ht, vl, 1)):
                key = (ridx, h_k, v_k)
                term_map[key] = term_map.get(key, 0) + sgn
    terms = [(ridx, h_k, v_k, sgn) for (ridx, h_k, v_k), sgn in sorted(term_map.items()) if sgn != 0]

    Y0 = np.array([s[0] for s in h_segs], dtype=np.int32)
    X0 = np.array([s[0] for s in v_segs], dtype=np.int32)

    # Verify exact area reproduction on (Y0, X0)!
    areas_check = np.zeros(n_rooms, dtype=np.int32)
    for ridx, h_k, v_k, sgn in terms:
        areas_check[ridx] += sgn * Y0[h_k] * X0[v_k]
    true_areas = np.array([int((grid == lb).sum()) for lb in labels], dtype=np.int32)
    assert np.array_equal(areas_check, true_areas), f"Area mismatch: {areas_check} vs {true_areas}"

    # Verify all DAG edges hold on (Y0, X0)!
    for u, v in y_edges:
        assert Y0[v] >= Y0[u] + 1, f"Bad y_edge ({u}->{v}): {Y0[u]} vs {Y0[v]}"
    for u, v in x_edges:
        assert X0[v] >= X0[u] + 1, f"Bad x_edge ({u}->{v}): {X0[u]} vs {X0[v]}"

    # Count extra non-Cartesian degrees of freedom gained by decoupling splits!
    distinct_y = len(set(Y0[1:-1].tolist()))
    distinct_x = len(set(X0[1:-1].tolist()))
    h_cuts = n_h - 2
    v_cuts = n_v - 2

    return {
        "n_rooms": n_rooms,
        "n_h": n_h,
        "n_v": n_v,
        "h_cuts": h_cuts,
        "v_cuts": v_cuts,
        "cuts": h_cuts + v_cuts,
        "h_splits_orig": h_cuts - distinct_y,
        "v_splits_orig": v_cuts - distinct_x,
        "Y0": Y0,
        "X0": X0,
        "y_edges": sorted(y_edges),
        "x_edges": sorted(x_edges),
        "room_strips": room_strips,
        "terms": terms,
    }


def rasterize_floorplan(fp, Y, X):
    """
    Reconstruct 35x35 integer grid from floorplan `fp` and candidate coordinates (Y, X).
    Labels rooms by their exact realized area (or unique 1..49 if all areas distinct 1..49!).
    Returns (grid, ok_partition, areas) where ok_partition checks zero overlap & full 35x35 cover.
    """
    n_rooms = fp["n_rooms"]
    grid = np.zeros((35, 35), dtype=np.int32)
    areas = np.zeros(n_rooms, dtype=np.int32)
    for ridx, strips in enumerate(fp["room_strips"]):
        for (ht, hb, vl, vr) in strips:
            y0, y1 = int(Y[ht]), int(Y[hb])
            x0, x1 = int(X[vl]), int(X[vr])
            if not (0 <= y0 < y1 <= 35 and 0 <= x0 < x1 <= 35):
                return None, False, areas
            sub = grid[y0:y1, x0:x1]
            if np.any(sub != 0):
                return None, False, areas
            sub[:] = ridx + 1
            areas[ridx] += (y1 - y0) * (x1 - x0)
    if np.any(grid == 0):
        return None, False, areas
    # If areas are a permutation of 1..49, relabel cells directly to their area!
    if sorted(areas.tolist()) == list(range(1, 50)):
        lut = np.zeros(n_rooms + 1, dtype=np.int32)
        for ridx, ar in enumerate(areas):
            lut[ridx + 1] = ar
        grid = lut[grid]
    return grid, True, areas


if __name__ == "__main__":
    # Verify 100% exact extraction + rasterization on ALL 29 verified 22-cut champions AND all 79 low_emd_21_22!
    s22 = sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json")))
    for p in s22:
        d = json.load(open(p))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        fp = extract_floorplan(g)
        g2, ok, areas = rasterize_floorplan(fp, fp["Y0"], fp["X0"])
        assert ok and np.array_equal(g, g2), f"Raster mismatch on {p}"
        ver = verify_grid35(g2)
        assert ver["ok"] and ver["cuts"] == 22
    print(f"ALL {len(s22)}/29 verified 22-cut champions: 100% exact bilinear & DAG extraction PASS!", flush=True)

    # Also inspect all 79 low_emd_21_22 topologies!
    low_fs = sorted(glob.glob(os.path.join(REPO, "solutions", "low_emd_21_22", "*.json")))
    c_counts = {}
    ok_low = 0
    for p in low_fs:
        d = json.load(open(p))
        plist = d.get("polys") or d.get("chosen_cells")
        if not plist:
            continue
        ys = [0]
        for v in d["r"]: ys.append(ys[-1] + int(v))
        xs = [0]
        for v in d["c"]: xs.append(xs[-1] + int(v))
        g = np.zeros((35, 35), dtype=np.int32)
        for rid, poly in enumerate(plist, start=1):
            cells = poly["cells"] if isinstance(poly, dict) else (poly[0] if isinstance(poly[0], list) else poly)
            for cl in cells:
                i, j = divmod(int(cl), d["W"])
                g[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = rid
        if np.any(g == 0) or len(np.unique(g)) != 49:
            continue
        fp = extract_floorplan(g)
        g2, ok, areas = rasterize_floorplan(fp, fp["Y0"], fp["X0"])
        assert ok, f"Raster fail on {p}"
        c_counts[fp["cuts"]] = c_counts.get(fp["cuts"], 0) + 1
        ok_low += 1
        if fp["cuts"] <= 21:
            emd = int(np.abs(np.sort(areas) - np.arange(1, 50)).sum())
            print(f"  K={fp['cuts']} topology: {os.path.basename(p)} | {fp['h_cuts']}H+{fp['v_cuts']}V "
                  f"(decoupled splits: {fp['h_splits_orig']}H+{fp['v_splits_orig']}V) | orig_EMD={emd} | terms={len(fp['terms'])}")
    print(f"Extracted {ok_low}/{len(low_fs)} low_emd topologies cleanly! By cuts: {c_counts}", flush=True)
