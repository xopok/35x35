"""Topology-First 21-Cut Prototype Hunt (~45 min on Radeon 8060S GPU):
  Part A (0..15m): Exact 22 -> 21 Topological Surgeries (Delete-1-Cut + Extend-1-Cut)
                   from ALL 29 verified 22-cut champions (incl. L=8, 0H+0V, 13H+9V)!
  Part B (15..30m): Brand-New From-Scratch K=21 (and K=20) 49-Room Floorplans with L in {4..8}
                    (ZERO Family-F bias!) on 12x11, 13x10, 14x9, 15x8, 13x9, 12x10!
  Part C (30..45m): Joint Topology + Coordinate Basin-Hopping (chained 21 -> 21 surgeries
                    + warm-started GPU Coordinate PT) from the lowest-EMD K<=21 elites!
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
from collections import deque
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
HIT_DIR = os.path.join(TOPO_DIR, "hits")
os.makedirs(HIT_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, TOPO_DIR)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan
from gpu_coord_solver import gpu_solve_coords

TOTAL_BUDGET_S = 2700.0   # 45 minutes total
PART_A_END_S = 900.0      # 0..15m: 22 -> 21 surgeries from all 29 champions
PART_B_END_S = 1800.0     # 15..30m: from-scratch K<=21 low-L (4..8) floorplans
# 30..45m: Part C joint topology + coordinate basin-hopping on lowest-EMD K<=21 elites!


def is_simply_connected_mask(mask):
    """Check 4-connectivity and 0 holes for a boolean mask inside 35x35."""
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return False
    start = (int(pts[0, 0]), int(pts[0, 1]))
    vis = {start}
    q = deque([start])
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < 35 and 0 <= nx < 35 and mask[ny, nx] and (ny, nx) not in vis:
                vis.add((ny, nx))
                q.append((ny, nx))
    if len(vis) != len(pts):
        return False
    # Zero holes check inside padded 37x37 box
    pad = np.zeros((37, 37), dtype=bool)
    pad[1:36, 1:36] = mask
    vis_out = {(0, 0)}
    q = deque([(0, 0)])
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < 37 and 0 <= nx < 37 and (not pad[ny, nx]) and (ny, nx) not in vis_out:
                vis_out.add((ny, nx))
                q.append((ny, nx))
    return len(vis_out) == 37 * 37 - len(pts)


def count_cuts_and_segs(grid):
    """Return (h_segs, v_segs) where each seg is (coord, start, end)."""
    h_segs = []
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
    v_segs = []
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
    return h_segs, v_segs


def count_reflex_corners(grid):
    """Exact total interior reflex corners L across all rooms in 35x35 grid."""
    # Exact Euler: K = (F - 1) - X + L => L = K - (F - 1) + X!
    h_segs, v_segs = count_cuts_and_segs(grid)
    K = len(h_segs) + len(v_segs)
    F = len(np.unique(grid))
    # Count interior X-crossings (vertices where all 4 incident unit edges are cuts)
    X = 0
    for y in range(1, 35):
        for x in range(1, 35):
            if (grid[y - 1, x - 1] != grid[y - 1, x] and
                grid[y, x - 1] != grid[y, x] and
                grid[y - 1, x - 1] != grid[y, x - 1] and
                grid[y - 1, x] != grid[y, x]):
                X += 1
    return K - (F - 1) + X, K, X


def topo_signature(fp):
    """Fast canonical signature of a floorplan's bilinear topology (independent of coordinates!)."""
    return hashlib.sha1(str((fp["n_h"], fp["n_v"], fp["y_edges"], fp["x_edges"], fp["terms"])).encode()).hexdigest()[:12]


def generate_delete_extend_surgeries(grid, target_max_cuts=21, max_out=80, rng=None):
    """
    Exact Delete-1-Cut + Extend-1-Cut topological surgeries on a 49-room grid:
      1. Find every maximal cut segment s separating EXACTLY 1 pair of rooms (A, B).
         Merging A and B erases s completely -> 48 simply-connected rooms, K - 1 cuts!
      2. Find every endpoint of every remaining cut segment that terminates at a T-junction
         against a room R, and extend that straight segment through R to split R into 2 rooms!
         -> Back to 49 simply-connected rooms with cuts <= K - 1!
    Returns list of valid 35x35 grids (with arbitrary room areas, exact 49 rooms, cuts <= target_max_cuts).
    """
    h_segs, v_segs = count_cuts_and_segs(grid)
    K0 = len(h_segs) + len(v_segs)
    out = []

    # Collect all single-pair erasable segments!
    erasable = []
    for (y, x0, x1) in h_segs:
        pairs = set()
        for x in range(x0, x1):
            a, b = int(grid[y - 1, x]), int(grid[y, x])
            pairs.add((min(a, b), max(a, b)))
        if len(pairs) == 1:
            erasable.append(("H", y, x0, x1, next(iter(pairs))))
    for (x, y0, y1) in v_segs:
        pairs = set()
        for y in range(y0, y1):
            a, b = int(grid[y, x - 1]), int(grid[y, x])
            pairs.add((min(a, b), max(a, b)))
        if len(pairs) == 1:
            erasable.append(("V", x, y0, y1, next(iter(pairs))))

    if rng is not None:
        rng.shuffle(erasable)

    for kind, coord, s0, s1, (a, b) in erasable:
        g48 = grid.copy()
        g48[g48 == b] = a
        if not is_simply_connected_mask(g48 == a):
            continue
        hs48, vs48 = count_cuts_and_segs(g48)
        K48 = len(hs48) + len(vs48)
        if K48 > target_max_cuts:
            continue

        # Now try extending EVERY endpoint of hs48 and vs48 through its blocking room!
        new_lbl = int(g48.max()) + 1
        ext_cands = []
        # Horizontal segment extensions
        for (y, x0, x1) in hs48:
            # Extend right from x1
            if x1 < 35 and g48[y - 1, x1] == g48[y, x1]:
                ext_cands.append(("HR", y, x1, int(g48[y, x1])))
            # Extend left from x0
            if x0 > 0 and g48[y - 1, x0 - 1] == g48[y, x0 - 1]:
                ext_cands.append(("HL", y, x0 - 1, int(g48[y, x0 - 1])))
        # Vertical segment extensions
        for (x, y0, y1) in vs48:
            if y1 < 35 and g48[y1, x - 1] == g48[y1, x]:
                ext_cands.append(("VD", x, y1, int(g48[y1, x])))
            if y0 > 0 and g48[y0 - 1, x - 1] == g48[y0 - 1, x]:
                ext_cands.append(("VU", x, y0 - 1, int(g48[y0 - 1, x])))

        if rng is not None:
            rng.shuffle(ext_cands)

        for ekind, ec, start_pos, R in ext_cands:
            maskR = (g48 == R)
            if ekind == "HR":
                y = ec
                # Walk right inside R until leaving R
                x = start_pos
                while x < 35 and maskR[y - 1, x] and maskR[y, x]:
                    x += 1
                # Split R along y for x in [start_pos..x): check if splitting disconnects R into 2!
                # Build adjacency of R without vertical crossings at y for [start_pos..x)
                cut_xs = set(range(start_pos, x))
                pts = np.argwhere(maskR)
                # Flood fill from (y, start_pos) without crossing y in cut_xs
                p0 = (y, start_pos)
                vis = {p0}
                q = deque([p0])
                while q:
                    cy, cx = q.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if not (0 <= ny < 35 and 0 <= nx < 35 and maskR[ny, nx]) or (ny, nx) in vis:
                            continue
                        if (cy == y - 1 and ny == y and cx in cut_xs) or (cy == y and ny == y - 1 and cx in cut_xs):
                            continue
                        vis.add((ny, nx))
                        q.append((ny, nx))
            elif ekind == "HL":
                y = ec
                x = start_pos
                while x >= 0 and maskR[y - 1, x] and maskR[y, x]:
                    x -= 1
                cut_xs = set(range(x + 1, start_pos + 1))
                pts = np.argwhere(maskR)
                p0 = (y, start_pos)
                vis = {p0}
                q = deque([p0])
                while q:
                    cy, cx = q.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if not (0 <= ny < 35 and 0 <= nx < 35 and maskR[ny, nx]) or (ny, nx) in vis:
                            continue
                        if (cy == y - 1 and ny == y and cx in cut_xs) or (cy == y and ny == y - 1 and cx in cut_xs):
                            continue
                        vis.add((ny, nx))
                        q.append((ny, nx))
            elif ekind == "VD":
                x = ec
                y = start_pos
                while y < 35 and maskR[y, x - 1] and maskR[y, x]:
                    y += 1
                cut_ys = set(range(start_pos, y))
                pts = np.argwhere(maskR)
                p0 = (start_pos, x)
                vis = {p0}
                q = deque([p0])
                while q:
                    cy, cx = q.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if not (0 <= ny < 35 and 0 <= nx < 35 and maskR[ny, nx]) or (ny, nx) in vis:
                            continue
                        if (cx == x - 1 and nx == x and cy in cut_ys) or (cx == x and nx == x - 1 and cy in cut_ys):
                            continue
                        vis.add((ny, nx))
                        q.append((ny, nx))
            else:  # VU
                x = ec
                y = start_pos
                while y >= 0 and maskR[y, x - 1] and maskR[y, x]:
                    y -= 1
                cut_ys = set(range(y + 1, start_pos + 1))
                pts = np.argwhere(maskR)
                p0 = (start_pos, x)
                vis = {p0}
                q = deque([p0])
                while q:
                    cy, cx = q.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if not (0 <= ny < 35 and 0 <= nx < 35 and maskR[ny, nx]) or (ny, nx) in vis:
                            continue
                        if (cx == x - 1 and nx == x and cy in cut_ys) or (cx == x and nx == x - 1 and cy in cut_ys):
                            continue
                        vis.add((ny, nx))
                        q.append((ny, nx))

            if 0 < len(vis) < len(pts):
                g49 = g48.copy()
                for (py, px) in vis:
                    g49[py, px] = new_lbl
                # Check both halves simply connected & exact cuts <= target_max_cuts!
                if is_simply_connected_mask(g49 == R) and is_simply_connected_mask(g49 == new_lbl):
                    h49, v49 = count_cuts_and_segs(g49)
                    if len(h49) + len(v49) <= target_max_cuts and len(np.unique(g49)) == 49:
                        out.append(g49)
                        if len(out) >= max_out:
                            return out
    return out


def generate_from_scratch_k21_floorplan(rng, target_L_max=8):
    """
    Build a BRAND-NEW 49-room, K <= 21 floorplan from scratch (ZERO Family-F bias!)
    by merging cells on an H x W grid (h'+v'=21: 12x11, 13x10, 14x9, 15x8; or h'+v'=20: 12x10, 13x9, 11x11)
    while keeping L in {4..target_L_max} and cuts <= 21!
    """
    H, W = rng.choice([(12, 11), (13, 10), (14, 9), (15, 8), (12, 10), (13, 9), (11, 11)])
    # Start with balanced initial strip coords summing to 35 (coordinates will be freed on GPU anyway!)
    r = [35 // H + (1 if i < 35 % H else 0) for i in range(H)]
    c = [35 // W + (1 if j < 35 % W else 0) for j in range(W)]
    # Macro grid of room IDs [H, W]
    mg = np.arange(1, H * W + 1, dtype=np.int32).reshape(H, W)
    n_rooms = H * W

    # Precompute cell->room adjacency and greedily merge down to 49 rooms!
    # Prefer rectangle-preserving merges (0 added reflex) ~82% of the time, and L-forming merges ~18%!
    for step in range(400):
        if n_rooms == 49:
            break
        # Collect all valid adjacent room pairs (A, B)
        adj_pairs = set()
        for i in range(H):
            for j in range(W):
                a = int(mg[i, j])
                if i + 1 < H and mg[i + 1, j] != a:
                    b = int(mg[i + 1, j]); adj_pairs.add((min(a, b), max(a, b)))
                if j + 1 < W and mg[i, j + 1] != a:
                    b = int(mg[i, j + 1]); adj_pairs.add((min(a, b), max(a, b)))
        pairs = list(adj_pairs)
        rng.shuffle(pairs)

        best_cand = None
        for a, b in pairs[:35]:
            # Check if merging a and b keeps 0 splits (or <= 1 split if H+W-2 == 20) and small L!
            # Quick check on macro-grid mg:
            m2 = mg.copy()
            m2[m2 == b] = a
            # Count exact cuts on macro-grid (same as 35x35 cuts!)
            hc = 0
            for i in range(H - 1):
                in_seg = False
                for j in range(W):
                    if m2[i, j] != m2[i + 1, j]:
                        if not in_seg:
                            hc += 1; in_seg = True
                    else:
                        in_seg = False
            vc = 0
            for j in range(W - 1):
                in_seg = False
                for i in range(H):
                    if m2[i, j] != m2[i, j + 1]:
                        if not in_seg:
                            vc += 1; in_seg = True
                    else:
                        in_seg = False
            if hc + vc > 21:
                continue
            # Check merged room shape (bbox == area => rect, else non-rect)
            pts = np.argwhere(m2 == a)
            if len(pts) > 14:
                continue
            # Ensure no hole inside merged room
            is_rect = ((pts[:, 0].max() - pts[:, 0].min() + 1) * (pts[:, 1].max() - pts[:, 1].min() + 1) == len(pts))
            if is_rect:
                best_cand = (0, m2)
                break
            elif best_cand is None and rng.random() < 0.25:
                # Check simple connectivity on tiny HxW macro-grid
                pad = np.zeros((H + 2, W + 2), dtype=bool)
                pad[1:H + 1, 1:W + 1] = (m2 == a)
                vis = {(0, 0)}
                q = deque([(0, 0)])
                while q:
                    cy, cx = q.popleft()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < H + 2 and 0 <= nx < W + 2 and (not pad[ny, nx]) and (ny, nx) not in vis:
                            vis.add((ny, nx)); q.append((ny, nx))
                if len(vis) == (H + 2) * (W + 2) - len(pts):
                    best_cand = (1, m2)
        if best_cand is None:
            return None
        mg = best_cand[1]
        n_rooms -= 1

    if n_rooms != 49:
        return None
    # Expand macro-grid to 35x35 grid
    ys = [0]
    for v in r: ys.append(ys[-1] + v)
    xs = [0]
    for v in c: xs.append(xs[-1] + v)
    g35 = np.zeros((35, 35), dtype=np.int32)
    for i in range(H):
        for j in range(W):
            g35[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = mg[i, j]
    L, K, X = count_reflex_corners(g35)
    if K > 21 or L > target_L_max or L < 4:
        return None
    return g35, L, K, X, f"scratch_{H}x{W}_L{L}_K{K}"


def main():
    t_start = time.time()
    rng = random.Random(20261212)
    print("=== TOPOLOGY-FIRST 21-CUT PROTOTYPE HUNT (45m) ===", flush=True)

    # Warmup GPU
    p0 = sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json")))[0]
    d0 = json.load(open(p0))
    fp0 = extract_floorplan(polys_to_grid35(d0["H"], d0["W"], d0["r"], d0["c"], d0["polys"]))
    _ = gpu_solve_coords(fp0, batch_size=512, n_sweeps=5, seed=0)

    seen_sigs = set()
    elites = []  # (best_emd, K, L, tag, grid_at_best_coords)
    stats = {
        "partA_topos": 0, "partA_best_emd": 99,
        "partB_topos": 0, "partB_best_emd": 99,
        "partC_topos": 0, "partC_best_emd": 99,
        "emd_le_4": 0, "emd_le_2": 0, "hits_21": 0,
    }

    def evaluate_k21_grid(g, tag, part_key, warm_frac=0.35):
        fp = extract_floorplan(g)
        if fp["cuts"] > 21 or fp["n_rooms"] != 49:
            return None
        sig = topo_signature(fp)
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)
        L, K, X = count_reflex_corners(g)

        # Fast GPU screen: B=4096 x 180 (~4.5s!)
        res = gpu_solve_coords(fp, batch_size=4096, n_sweeps=180, seed=1000 + len(seen_sigs), warm_frac=warm_frac)
        emd = res["best_emd"]
        bY, bX = res["best_Y"], res["best_X"]

        # Deep polish if promising (EMD <= 6)!
        if emd <= 6 and emd > 0:
            fp_w = dict(fp)
            fp_w["Y0"] = bY
            fp_w["X0"] = bX
            res2 = gpu_solve_coords(fp_w, batch_size=8192, n_sweeps=500, seed=9000 + len(seen_sigs), warm_frac=0.45)
            if res2["best_emd"] < emd or res2["zero_hits"]:
                emd = res2["best_emd"]
                bY, bX = res2["best_Y"], res2["best_X"]
                res = res2

        stats[f"{part_key}_topos"] += 1
        if emd < stats[f"{part_key}_best_emd"]:
            stats[f"{part_key}_best_emd"] = emd
        if emd <= 4:
            stats["emd_le_4"] += 1
        if emd <= 2:
            stats["emd_le_2"] += 1

        # Verify ANY EMD == 0 hit immediately!
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                ver = verify_grid35(gz)
                if ver["ok"] and ver["cuts"] <= 21:
                    fpath, _ = save_verified_solution(gz, tag=f"tf_{tag[:16]}", out_dir=HIT_DIR)
                    stats["hits_21"] += 1
                    print(f"\n{'!'*72}\n!!! VERIFIED {ver['cuts']}-CUT CHAMPION VIA TOPOLOGY-FIRST !!!\n"
                          f"  Tag: {tag} | Saved: {fpath}\n  {ver}\n{'!'*72}\n", flush=True)
                    return "HIT21"

        # Save rasterized grid at best coords into elite archive for Part C basin-hopping!
        gb, ok_b, _ = rasterize_floorplan(fp, bY, bX)
        if ok_b:
            elites.append((emd, K, L, X, tag, gb))
            elites.sort(key=lambda x: (x[0], x[1], x[2]))
            if len(elites) > 80:
                elites[:] = elites[:80]

        if emd <= 4 or stats[f"{part_key}_topos"] % 15 == 0:
            print(f"  [{part_key} #{stats[f'{part_key}_topos']:03d} {time.time()-t_start:5.0f}s] "
                  f"K={K} L={L} X={X} {tag[:24]:24s} -> EMD={emd:2d} (best={stats[f'{part_key}_best_emd']}) "
                  f"dt={res['elapsed']:.1f}s", flush=True)
        return emd

    # =========================================================================
    # PART A (0..15m): 22 -> 21 Topological Surgeries from ALL 29 Champions!
    # =========================================================================
    print("\n--- PART A (0..15m): Exact 22 -> 21 Delete+Extend Surgeries from 29 Champions ---", flush=True)
    champ_files = sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json")),
                         key=lambda x: int(os.path.basename(x).split("_")[1]))
    # Prioritize diverse flagship champions first: L=8 (#2,#5,#10), 13H+9V (#18,#19), 0H+0V (#17,#20), 12x9 (#1), then rest!
    prio_order = [1, 4, 9, 17, 18, 16, 19, 0, 2, 3, 10, 14] + [i for i in range(len(champ_files)) if i not in {1, 4, 9, 17, 18, 16, 19, 0, 2, 3, 10, 14}]
    for ci in prio_order:
        if time.time() - t_start >= PART_A_END_S:
            break
        fp_c = champ_files[ci]
        d = json.load(open(fp_c))
        g22 = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        surgs = generate_delete_extend_surgeries(g22, target_max_cuts=21, max_out=25, rng=rng)
        cname = os.path.basename(fp_c).split("_")[0] + "_" + os.path.basename(fp_c).split("_")[1]
        for si, g21 in enumerate(surgs):
            if time.time() - t_start >= PART_A_END_S:
                break
            r_ev = evaluate_k21_grid(g21, f"{cname}_s{si}", "partA", warm_frac=0.40)
            if r_ev == "HIT21":
                return

    # =========================================================================
    # PART B (15..30m): Brand-New From-Scratch K<=21 Low-L (4..8) Floorplans!
    # =========================================================================
    print("\n--- PART B (15..30m): From-Scratch K<=21 Low-L (4..8) Non-Family-F Floorplans ---", flush=True)
    attempts = 0
    while time.time() - t_start < PART_B_END_S:
        attempts += 1
        res_s = generate_from_scratch_k21_floorplan(rng, target_L_max=8)
        if res_s is None:
            continue
        g21, L, K, X, tag = res_s
        r_ev = evaluate_k21_grid(g21, f"{tag}_{attempts}", "partB", warm_frac=0.0)
        if r_ev == "HIT21":
            return

    # =========================================================================
    # PART C (30..45m): Joint Topology + Coordinate Basin-Hopping at K<=21!
    # =========================================================================
    print("\n--- PART C (30..45m): Joint Topology + Coordinate Basin-Hopping at K<=21 ---", flush=True)
    # Also seed elites with the best existing K=21 EMD=2 topology!
    p_e2 = os.path.join(REPO, "solutions", "low_emd_21_22", "emd2_c21_11x9_evow19_r44.json")
    if os.path.exists(p_e2):
        d = json.load(open(p_e2))
        ys = [0]
        for v in d["r"]: ys.append(ys[-1] + int(v))
        xs = [0]
        for v in d["c"]: xs.append(xs[-1] + int(v))
        g_e2 = np.zeros((35, 35), dtype=np.int32)
        for rid, cells in enumerate(d["chosen_cells"], start=1):
            for cl in cells:
                i, j = divmod(int(cl), d["W"])
                g_e2[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = rid
        L, K, X = count_reflex_corners(g_e2)
        elites.insert(0, (2, K, L, X, "seed_emd2_c21", g_e2))

    hop_it = 0
    while time.time() - t_start < TOTAL_BUDGET_S and elites:
        hop_it += 1
        # Rank-biased selection from top 25 lowest-EMD K<=21 elites
        pool_n = min(25, len(elites))
        pidx = int((rng.random() ** 1.6) * pool_n)
        p_emd, p_K, p_L, p_X, p_tag, p_grid = elites[pidx]
        surgs = generate_delete_extend_surgeries(p_grid, target_max_cuts=21, max_out=8, rng=rng)
        for si, g21 in enumerate(surgs):
            if time.time() - t_start >= TOTAL_BUDGET_S:
                break
            r_ev = evaluate_k21_grid(g21, f"hop{hop_it}_{p_tag[:12]}_s{si}", "partC", warm_frac=0.45)
            if r_ev == "HIT21":
                return

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    stats["unique_k21_topos_tested"] = len(seen_sigs)
    stats["top10_elites"] = [
        {"emd": e[0], "K": e[1], "L": e[2], "X": e[3], "tag": e[4]}
        for e in elites[:10]
    ]
    with open(os.path.join(TOPO_DIR, "hunt_21_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("\n=== TOPOLOGY-FIRST 21-CUT PROTOTYPE COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
