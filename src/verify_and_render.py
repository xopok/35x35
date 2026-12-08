import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from collections import deque

def full_verify(json_path):
    with open(json_path) as f:
        d = json.load(f)
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    assert sum(r) == 35 and sum(c) == 35
    ys = [0]
    for v in r: ys.append(ys[-1] + v)
    xs = [0]
    for v in c: xs.append(xs[-1] + v)

    grid = np.zeros((35, 35), dtype=np.int32)
    for p in d["polys"]:
        area = p["area"]
        for cell in p["cells"]:
            i, j = divmod(cell, W)
            # Ensure no overlap
            assert np.all(grid[ys[i]:ys[i+1], xs[j]:xs[j+1]] == 0), f"Overlap at {i},{j}"
            grid[ys[i]:ys[i+1], xs[j]:xs[j+1]] = area

    assert np.all(grid > 0), "Uncovered unit cell!"
    # Check areas 1..49
    unique_vals, counts = np.unique(grid, return_counts=True)
    assert list(unique_vals) == list(range(1, 50)), f"Bad labels: {unique_vals}"
    for v, cnt in zip(unique_vals, counts):
        assert v == cnt, f"Area mismatch for {v}: got {cnt}"

    # Check 4-connectivity AND simple connectivity (no holes) for each region 1..49
    holes_count = 0
    non_rects = []
    for a in range(1, 50):
        pts = np.argwhere(grid == a)
        # 4-connectivity
        vis = set()
        q = deque([(int(pts[0][0]), int(pts[0][1]))])
        vis.add(q[0])
        while q:
            y, x = q.popleft()
            for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < 35 and 0 <= nx < 35 and grid[ny, nx] == a and (ny, nx) not in vis:
                    vis.add((ny, nx))
                    q.append((ny, nx))
        assert len(vis) == a, f"Region {a} is disconnected! ({len(vis)}/{a})"

        # Check bbox -> rectangle?
        miny, maxy = int(pts[:,0].min()), int(pts[:,0].max())
        minx, maxx = int(pts[:,1].min()), int(pts[:,1].max())
        if (maxy - miny + 1) * (maxx - minx + 1) != a:
            non_rects.append(a)

        # Check simply connected (complement in padded 37x37 grid is 4-connected)
        pad = np.zeros((37, 37), dtype=np.uint8)
        pad[1:36, 1:36] = (grid == a).astype(np.uint8)
        vis_out = set([(0, 0)])
        q = deque([(0, 0)])
        while q:
            y, x = q.popleft()
            for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < 37 and 0 <= nx < 37 and pad[ny, nx] == 0 and (ny, nx) not in vis_out:
                    vis_out.add((ny, nx))
                    q.append((ny, nx))
        if len(vis_out) != 37 * 37 - a:
            holes_count += 1

    # Extract exact maximal horizontal and vertical interior cut segments on 35x35 grid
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

    print(f"=== VERIFIED: {json_path} ===")
    print(f"  Grid: {H}x{W}, r={r}, c={c}")
    print(f"  Total cuts: {len(h_segs) + len(v_segs)} (H={len(h_segs)}, V={len(v_segs)})")
    print(f"  Holes: {holes_count} (all simply connected: {holes_count == 0})")
    print(f"  Rectangles: {49 - len(non_rects)}, Non-rectangles: {len(non_rects)} -> {non_rects}")
    print(f"  H-segments ({len(h_segs)}): {h_segs}")
    print(f"  V-segments ({len(v_segs)}): {v_segs}")
    return grid, h_segs, v_segs, d

def render_solution(grid, h_segs, v_segs, out_png, title=""):
    # Greedy graph coloring of the 49 regions with 4 pleasant pastel colors (like the original post!)
    adj = {a: set() for a in range(1, 50)}
    for y in range(35):
        for x in range(35):
            a = int(grid[y, x])
            if y + 1 < 35 and grid[y + 1, x] != a:
                b = int(grid[y + 1, x]); adj[a].add(b); adj[b].add(a)
            if x + 1 < 35 and grid[y, x + 1] != a:
                b = int(grid[y, x + 1]); adj[a].add(b); adj[b].add(a)

    palette = ["#c7e9f1", "#fce1b0", "#e6d4f7", "#d3f0c2", "#fcd2d2"]
    colors = {}
    # DSATUR greedy coloring
    uncolored = set(range(1, 50))
    while uncolored:
        # Pick node with highest saturation degree
        node = max(uncolored, key=lambda u: (len({colors[v] for v in adj[u] if v in colors}), len(adj[u])))
        used = {colors[v] for v in adj[node] if v in colors}
        for ci in range(len(palette)):
            if ci not in used:
                colors[node] = ci
                break
        uncolored.remove(node)

    fig, ax = plt.subplots(figsize=(10, 10.4), dpi=180)
    ax.set_xlim(0, 35)
    ax.set_ylim(35, 0) # y=0 at top, matching matrix orientation
    ax.set_aspect("equal")
    ax.axis("off")

    # Fill unit cells
    for y in range(35):
        for x in range(35):
            a = int(grid[y, x])
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=palette[colors[a]], edgecolor="#b5b5b5", linewidth=0.35))

    # Draw interior cuts boldly
    for (y, x0, x1) in h_segs:
        ax.plot([x0, x1], [y, y], color="#111111", linewidth=2.0, solid_capstyle="butt")
    for (x, y0, y1) in v_segs:
        ax.plot([x, x], [y0, y1], color="#111111", linewidth=2.0, solid_capstyle="butt")

    # Outer border
    ax.add_patch(Rectangle((0, 0), 35, 35, fill=False, edgecolor="#111111", linewidth=2.6))

    # Place area label nicely inside each region (at cell closest to centroid, or center of largest horizontal bar)
    for a in range(1, 50):
        pts = np.argwhere(grid == a)
        # Find best interior point: prefer a cell whose 4-neighbors are also inside, closest to centroid
        cy, cx = pts[:, 0].mean() + 0.5, pts[:, 1].mean() + 0.5
        best_pt = None
        best_score = 1e18
        for (py, px) in pts:
            # Check how many same-region neighbors it has
            same_nb = 0
            for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
                ny, nx = py + dy, px + dx
                if 0 <= ny < 35 and 0 <= nx < 35 and grid[ny, nx] == a:
                    same_nb += 1
            # Prefer interior cells close to centroid
            dist = (py + 0.5 - cy)**2 + (px + 0.5 - cx)**2
            score = dist - 1.5 * same_nb
            if score < best_score:
                best_score = score
                best_pt = (py + 0.5, px + 0.5)
        # Check if centroid itself lies inside the region!
        ci_y, ci_x = int(cy), int(cx)
        if 0 <= ci_y < 35 and 0 <= ci_x < 35 and grid[ci_y, ci_x] == a:
            # If it's a rectangle, exact centroid is cleanest!
            miny, maxy = pts[:,0].min(), pts[:,0].max()
            minx, maxx = pts[:,1].min(), pts[:,1].max()
            if (maxy - miny + 1) * (maxx - minx + 1) == a:
                ly, lx = (miny + maxy + 1) / 2.0, (minx + maxx + 1) / 2.0
            else:
                ly, lx = best_pt
        else:
            ly, lx = best_pt
        fs = 10.5 if a >= 10 else 10.0
        if a == 1: fs = 9.0
        ax.text(lx, ly, str(a), ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111")

    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved image to {out_png}")

if __name__ == "__main__":
    g1, h1, v1, d1 = full_verify("lns4_sol_28_H10W11_c17.json")
    g2, h2, v2, d2 = full_verify("lns3_sol_28_H10W12_c4.json")
    render_solution(g1, h1, v1, "solution_28cuts_10x11.png",
                    "Квадрат 35×35 → площади 1..49: 28 разрезов (14 гориз. + 14 верт.)")
    render_solution(g2, h2, v2, "solution_28cuts_10x12.png",
                    "Квадрат 35×35 → площади 1..49: 28 разрезов (14 гориз. + 14 верт.)")
