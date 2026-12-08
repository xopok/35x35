"""Independent full-35x35 verifier, Euler analyzer, and atomic pool saver."""
import hashlib
import json
import os
from collections import deque
import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
POOL_DIR = os.path.join(V2_DIR, "pool")
os.makedirs(POOL_DIR, exist_ok=True)


def polys_to_grid35(H, W, r, c, polys):
    """Build 35x35 integer grid from (r, c, polys) list of (cells, area)."""
    assert sum(r) == 35 and sum(c) == 35, f"Bad sums: {sum(r)}, {sum(c)}"
    ys = [0]
    for v in r:
        ys.append(ys[-1] + int(v))
    xs = [0]
    for v in c:
        xs.append(xs[-1] + int(v))
    grid = np.zeros((35, 35), dtype=np.int32)
    for item in polys:
        if isinstance(item, dict):
            cells, area = item["cells"], int(item["area"])
        else:
            cells, area = item[0], int(item[1])
        for cl in cells:
            i, j = divmod(int(cl), W)
            grid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = area
    return grid


def grid35_to_induced(grid):
    """Extract minimal induced (r, c, polys) from a 35x35 grid."""
    ys = [0]
    for y in range(1, 35):
        if np.any(grid[y - 1, :] != grid[y, :]):
            ys.append(y)
    ys.append(35)
    xs = [0]
    for x in range(1, 35):
        if np.any(grid[:, x - 1] != grid[:, x]):
            xs.append(x)
    xs.append(35)
    H, W = len(ys) - 1, len(xs) - 1
    r = [ys[i + 1] - ys[i] for i in range(H)]
    c = [xs[j + 1] - xs[j] for j in range(W)]
    by_area = {}
    for i in range(H):
        for j in range(W):
            a = int(grid[ys[i], xs[j]])
            by_area.setdefault(a, []).append(i * W + j)
    polys = [{"cells": sorted(cells), "area": a} for a, cells in sorted(by_area.items())]
    return H, W, r, c, polys


def verify_grid35(grid):
    """
    Independently verify a 35x35 partition into 49 polyominoes of areas 1..49.
    Returns dict with exact metrics and 'ok': True/False.
    """
    grid = np.asarray(grid, dtype=np.int32)
    if grid.shape != (35, 35):
        return {"ok": False, "error": f"Bad shape {grid.shape}"}
    vals, counts = np.unique(grid, return_counts=True)
    if len(vals) != 49 or not np.array_equal(vals, np.arange(1, 50)):
        return {"ok": False, "error": f"Areas mismatch: {len(vals)} unique"}
    for a, cnt in zip(vals, counts):
        if int(a) != int(cnt):
            return {"ok": False, "error": f"Area {a} has {cnt} cells"}

    # Check 4-connectivity and 0 holes for each region
    for a in range(1, 50):
        pts = np.argwhere(grid == a)
        start = (int(pts[0, 0]), int(pts[0, 1]))
        vis = {start}
        q = deque([start])
        while q:
            y, x = q.popleft()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < 35 and 0 <= nx < 35 and grid[ny, nx] == a and (ny, nx) not in vis:
                    vis.add((ny, nx))
                    q.append((ny, nx))
        if len(vis) != a:
            return {"ok": False, "error": f"Area {a} disconnected ({len(vis)}/{a})"}

        # Check 0 holes: complement inside padded 37x37 box must be 4-connected
        ys = pts[:, 0]
        xs = pts[:, 1]
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bh, bw = (y1 - y0 + 3), (x1 - x0 + 3)
        sub = np.zeros((bh, bw), dtype=np.uint8)
        sub[ys - y0 + 1, xs - x0 + 1] = 1
        # BFS on zeros from (0,0)
        q = deque([(0, 0)])
        sub[0, 0] = 2
        zvis = 1
        while q:
            y, x = q.popleft()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < bh and 0 <= nx < bw and sub[ny, nx] == 0:
                    sub[ny, nx] = 2
                    zvis += 1
                    q.append((ny, nx))
        if zvis + a != bh * bw:
            return {"ok": False, "error": f"Area {a} has a hole!"}

    # Count maximal interior H and V cut segments and verify 0 dangling slits
    h_cuts = 0
    h_segs = []
    for y in range(1, 35):
        in_seg = False
        s0 = 0
        for x in range(35):
            diff = (grid[y - 1, x] != grid[y, x])
            if diff and not in_seg:
                in_seg = True
                s0 = x
            elif not diff and in_seg:
                in_seg = False
                h_cuts += 1
                h_segs.append((y, s0, x))
        if in_seg:
            h_cuts += 1
            h_segs.append((y, s0, 35))

    v_cuts = 0
    v_segs = []
    for x in range(1, 35):
        in_seg = False
        s0 = 0
        for y in range(35):
            diff = (grid[y, x - 1] != grid[y, x])
            if diff and not in_seg:
                in_seg = True
                s0 = y
            elif not diff and in_seg:
                in_seg = False
                v_cuts += 1
                v_segs.append((x, s0, y))
        if in_seg:
            v_cuts += 1
            v_segs.append((x, s0, 35))

    # Vertex degree audit (detect dangling slits deg=1, count X, T, L)
    n_x = 0
    n_t = 0
    n_l = 0
    for y in range(1, 35):
        for x in range(1, 35):
            tl = grid[y - 1, x - 1]
            tr = grid[y - 1, x]
            bl = grid[y, x - 1]
            br = grid[y, x]
            e_l = (tl != bl)
            e_r = (tr != br)
            e_u = (tl != tr)
            e_d = (bl != br)
            deg = int(e_l) + int(e_r) + int(e_u) + int(e_d)
            if deg == 1:
                return {"ok": False, "error": f"Dangling slit at ({y},{x})"}
            elif deg == 4:
                n_x += 1
            elif deg == 3:
                n_t += 1
            elif deg == 2 and (e_l != e_r):
                n_l += 1

    cuts = h_cuts + v_cuts
    euler_ok = (cuts == 48 - n_x + n_l)
    if not euler_ok:
        return {"ok": False, "error": f"Euler mismatch: cuts={cuts} vs 48-{n_x}+{n_l}={48-n_x+n_l}"}

    h_lines = len(set(s[0] for s in h_segs))
    v_lines = len(set(s[0] for s in v_segs))
    grid_hash = hashlib.sha1(grid.tobytes()).hexdigest()[:12]
    return {
        "ok": True,
        "cuts": cuts,
        "h_cuts": h_cuts,
        "v_cuts": v_cuts,
        "h_lines": h_lines,
        "v_lines": v_lines,
        "h_splits": h_cuts - h_lines,
        "v_splits": v_cuts - v_lines,
        "X": n_x,
        "T": n_t,
        "L": n_l,
        "hash": grid_hash,
    }


def save_verified_solution(grid, tag="v2", out_dir=POOL_DIR):
    """Verify full 35x35 grid and atomically save canonical JSON to out_dir."""
    res = verify_grid35(grid)
    if not res["ok"]:
        raise ValueError(f"Invalid solution: {res['error']}")
    H, W, r, c, polys = grid35_to_induced(grid)
    os.makedirs(out_dir, exist_ok=True)
    fname = f"sol_{res['cuts']}_H{res['h_cuts']}_V{res['v_cuts']}_{tag}_{res['hash']}.json"
    fpath = os.path.join(out_dir, fname)
    payload = {
        "cuts": res["cuts"],
        "h_cuts": res["h_cuts"],
        "v_cuts": res["v_cuts"],
        "H": H,
        "W": W,
        "r": r,
        "c": c,
        "X": res["X"],
        "T": res["T"],
        "L": res["L"],
        "tag": tag,
        "hash": res["hash"],
        "polys": polys,
    }
    tmp = fpath + f".tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, fpath)
    return fpath, res


if __name__ == "__main__":
    # Sanity test against Champion A
    p = os.path.join(os.path.dirname(V2_DIR), "pool_famF", "elite_23_H12_V11_07173021cb22.json")
    with open(p) as f:
        d = json.load(f)
    g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
    info = verify_grid35(g)
    print("Champion A verify:", info)
    assert info["ok"] and info["cuts"] == 23 and info["X"] == 34 and info["L"] == 9
