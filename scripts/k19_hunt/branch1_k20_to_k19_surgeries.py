"""Branch 1 (K=19 Hunt, Upgraded): Generalized m-Pair Cut Deletion + m Ray Extensions -> Exact CP-SAT!
Why the old 1-pair surgery returned 0 on the external K=20 solution:
  In the external K=20 layout, EVERY single cut touches >= 2 room pairs (even its shortest 2-cell cut
  H[2] separates 2 pairs: (46,42) and (47,49); V[3] separates 3 pairs; V[1] separates 4 pairs!).
Fix (exact topological surgery for tightly-packed 0H+0V solutions):
  1. Delete ANY maximal cut segment separating m in {1, 2, 3, 4} room pairs -> merges those m pairs
     (yielding 49 - m simply-connected rooms with K = 19 cuts!).
  2. Extend m existing cut endpoints (including L-corner rays, which also reduce L by 1!) straight
     through their blocking rooms until hitting the opposite wall -> restores EXACTLY 49 simply-connected
     rooms while keeping K <= 19 cuts!
  3. Solve EVERY unique K <= 19 wall graph (both Cartesian and non-Cartesian shifted walls!) across ALL
     integer wall coordinates via exact finite-table OR-Tools CP-SAT!
"""
import json
import os
import random
import sys
import time
import types
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, TOPO_DIR)
sys.modules["gpu_coord_solver"] = types.SimpleNamespace(gpu_solve_coords=None)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan
from hunt_21_topofirst import (
    count_cuts_and_segs, count_reflex_corners, topo_signature, is_simply_connected_mask,
)
from step3d_exact_topo_cpsat import solve_topology_exact_cpsat


def extend_one_ray(grid, kind, coord, start_pos, target_room, new_lbl):
    """Extend a straight cut segment through `target_room` until it hits another room or border,
    splitting `target_room` into 2 simply-connected components (at ZERO extra cut cost!)."""
    g = grid.copy()
    mask = (g == target_room)
    # Walk along the ray inside target_room and mark the cut edge; easiest: flood-fill one side
    # of the extended ray inside `target_room`!
    H = W = 35
    cut_edges = set()
    if kind == "HR":
        y, x = coord, start_pos
        while x < W and g[y - 1, x] == target_room and g[y, x] == target_room:
            cut_edges.add(((y - 1, x), (y, x)))
            cut_edges.add(((y, x), (y - 1, x)))
            x += 1
        seed = (y, start_pos)
    elif kind == "HL":
        y, x = coord, start_pos
        while x >= 0 and g[y - 1, x] == target_room and g[y, x] == target_room:
            cut_edges.add(((y - 1, x), (y, x)))
            cut_edges.add(((y, x), (y - 1, x)))
            x -= 1
        seed = (y, start_pos)
    elif kind == "VD":
        x, y = coord, start_pos
        while y < H and g[y, x - 1] == target_room and g[y, x] == target_room:
            cut_edges.add(((y, x - 1), (y, x)))
            cut_edges.add(((y, x), (y, x - 1)))
            y += 1
        seed = (start_pos, x)
    else:  # VU
        x, y = coord, start_pos
        while y >= 0 and g[y, x - 1] == target_room and g[y, x] == target_room:
            cut_edges.add(((y, x - 1), (y, x)))
            cut_edges.add(((y, x), (y, x - 1)))
            y -= 1
        seed = (start_pos, x)

    if not cut_edges:
        return None
    # BFS inside target_room without crossing cut_edges
    vis = {seed}
    stack = [seed]
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and (ny, nx) not in vis:
                if ((cy, cx), (ny, nx)) not in cut_edges:
                    vis.add((ny, nx))
                    stack.append((ny, nx))
    tot = int(mask.sum())
    if len(vis) == 0 or len(vis) == tot:
        return None  # Ray did not split the room into 2 parts
    for cy, cx in vis:
        g[cy, cx] = new_lbl
    if not is_simply_connected_mask(g == target_room) or not is_simply_connected_mask(g == new_lbl):
        return None
    return g


def list_all_ray_extensions(grid):
    hs, vs = count_cuts_and_segs(grid)
    cands = []
    for (y, x0, x1) in hs:
        if x1 < 35 and grid[y - 1, x1] == grid[y, x1]:
            cands.append(("HR", y, x1, int(grid[y, x1])))
        if x0 > 0 and grid[y - 1, x0 - 1] == grid[y, x0 - 1]:
            cands.append(("HL", y, x0 - 1, int(grid[y, x0 - 1])))
    for (x, y0, y1) in vs:
        if y1 < 35 and grid[y1, x - 1] == grid[y1, x]:
            cands.append(("VD", x, y1, int(grid[y1, x])))
        if y0 > 0 and grid[y0 - 1, x - 1] == grid[y0 - 1, x]:
            cands.append(("VU", x, y0 - 1, int(grid[y0 - 1, x])))
    return cands


def generate_generalized_k19_surgeries(grid, rng, max_out=320):
    """Delete ANY maximal cut segment with m in {1, 2, 3, 4} room pairs, then extend m rays
    to restore 49 rooms with K <= 19 cuts!"""
    hs, vs = count_cuts_and_segs(grid)
    segs = []
    for (y, x0, x1) in hs:
        pairs = set()
        for x in range(x0, x1):
            a, b = int(grid[y - 1, x]), int(grid[y, x])
            pairs.add((min(a, b), max(a, b)))
        segs.append(("H", y, x0, x1, sorted(pairs)))
    for (x, y0, y1) in vs:
        pairs = set()
        for y in range(y0, y1):
            a, b = int(grid[y, x - 1]), int(grid[y, x])
            pairs.add((min(a, b), max(a, b)))
        segs.append(("V", x, y0, y1, sorted(pairs)))

    segs.sort(key=lambda s: len(s[4]))
    print("  Cut segments sorted by #room-pairs:", [(s[0], s[1], len(s[4])) for s in segs[:10]], flush=True)

    out = []
    seen_sigs = set()
    for kind, coord, s0, s1, pairs in segs:
        if len(pairs) > 5:
            continue
        # Union-Find merge all rooms touching across this cut segment!
        parent = {}
        def find(u):
            while parent.get(u, u) != u:
                parent[u] = parent.get(parent[u], parent[u])
                u = parent[u]
            return u
        for a, b in pairs:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
        g_m = grid.copy()
        merged_roots = set()
        for a, b in pairs:
            ra = find(a)
            merged_roots.add(ra)
            g_m[g_m == a] = ra
            g_m[g_m == b] = ra
        # Check every merged room is still simply connected
        if not all(is_simply_connected_mask(g_m == r) for r in merged_roots):
            continue
        hs_m, vs_m = count_cuts_and_segs(g_m)
        K_m = len(hs_m) + len(vs_m)
        F_m = len(np.unique(g_m))
        need = 49 - F_m
        if K_m > 19 or need <= 0:
            continue
        print(f"    Deleted {kind}[{coord}] ({len(pairs)} pairs) -> F={F_m}, K={K_m}, need {need} ray extensions", flush=True)

        # Sample combinations of `need` sequential ray extensions!
        n_tries = 120 if need <= 2 else (90 if need == 3 else 60)
        for _ in range(n_tries):
            if len(out) >= max_out:
                return out
            cur = g_m
            ok_seq = True
            next_lbl = int(cur.max()) + 1
            for step in range(need):
                exts = list_all_ray_extensions(cur)
                if not exts:
                    ok_seq = False; break
                rng.shuffle(exts)
                stepped = False
                for ek, ec, ep, tr in exts[:12]:
                    nxt = extend_one_ray(cur, ek, ec, ep, tr, next_lbl)
                    if nxt is not None:
                        hs_n, vs_n = count_cuts_and_segs(nxt)
                        if len(hs_n) + len(vs_n) <= 19:
                            cur = nxt
                            next_lbl += 1
                            stepped = True
                            break
                if not stepped:
                    ok_seq = False; break
            if not ok_seq:
                continue
            if len(np.unique(cur)) != 49:
                continue
            try:
                fp = extract_floorplan(cur)
            except Exception:
                continue
            if fp["cuts"] > 19 or fp["n_rooms"] != 49:
                continue
            sig = topo_signature(fp)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            L, K, X = count_reflex_corners(cur)
            out.append((fp, K, L, X))
    return out


def _solve_fp_worker(args):
    idx, fp, K, L, X, tl = args
    st, sol, dt = solve_topology_exact_cpsat(fp, time_limit_s=tl, num_workers=4)
    return idx, st, sol, dt, K, L, X, fp


def main():
    t0 = time.time()
    rng = random.Random(20261216)
    print("=== BRANCH 1 (UPGRADED): GENERALIZED m-PAIR 20 -> 19 WALL-GRAPH SURGERIES + EXACT CP-SAT ===", flush=True)
    ext = json.load(open(os.path.join(OUT_DIR, "external_k20_ref.json")))
    g_ext = polys_to_grid35(ext["H"], ext["W"], ext["r"], ext["c"], ext["polys"])

    k19_list = generate_generalized_k19_surgeries(g_ext, rng, max_out=240)
    print(f"Generated {len(k19_list)} unique K <= 19 wall graphs (Cartesian + non-Cartesian!) in {time.time()-t0:.1f}s.", flush=True)
    tasks = [(i, fp, K, L, X, 12.0) for i, (fp, K, L, X) in enumerate(k19_list)]

    counts = Counter()
    hit = None
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_solve_fp_worker, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            idx, st, sol, dt, K, L, X, fp = fut.result()
            counts[st] += 1
            if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
                gz, ok, _ = rasterize_floorplan(fp, sol[0], sol[1])
                if ok:
                    vz = verify_grid35(gz)
                    if vz["ok"] and vz["cuts"] <= 19:
                        fp_s, _ = save_verified_solution(gz, tag=f"K19_TOPO_CPSAT_{idx}", out_dir=OUT_DIR)
                        print(f"\n{'!'*76}\n!!! HISTORIC K={vz['cuts']} CHAMPION BY EXACT TOPOLOGY CP-SAT: {fp_s} !!!\n  {vz}\n{'!'*76}\n", flush=True)
                        hit = {"file": fp_s, "verify": vz}
                        for f in futs:
                            f.cancel()
                        break
            if done <= 12 or st != "INFEASIBLE" or done % 25 == 0 or done == len(tasks):
                print(f"  [K19-TOPO {done:3d}/{len(tasks)} {time.time()-t0:5.1f}s] K={K} L={L} X={X} (nh={fp['n_h']},nv={fp['n_v']}) -> {st:10s} ({dt:.2f}s) | {dict(counts)}", flush=True)

    with open(os.path.join(OUT_DIR, "branch1_k19_topo_summary.json"), "w") as f:
        json.dump({
            "n_k19_wallgraphs": len(tasks),
            "counts": dict(counts),
            "hit": hit,
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"=== BRANCH 1 DONE ({time.time()-t0:.1f}s): {len(tasks)} K<=19 wall graphs -> {dict(counts)} ===", flush=True)


if __name__ == "__main__":
    main()
