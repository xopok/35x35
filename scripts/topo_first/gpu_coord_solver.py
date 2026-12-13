"""AMD Radeon 8060S GPU Parallel-Tempering Bilinear Coordinate Solver (Topology-First Engine)!
For ANY fixed K-cut 49-room floorplan topology `fp`:
  - Evaluates exact room areas via linear incremental updates `areas + delta * slope` across
    B = 8,192 parallel-tempering replicas simultaneously on GPU!
  - Tests ALL shifts delta in {-5..+5} (plus random legal jumps) for each segment coordinate Y_k, X_k
    strictly respecting the exact non-crossing DAG constraints!
  - Also performs 2-coordinate strip-translation moves (shifting two adjacent segments together).
  - Minimizes exact `E = EMD(sorted_areas, 1..49) + 0.5 * n_dups`; returns immediately on EMD == 0!
"""
import glob
import json
import os
import sys
import time
from collections import deque
import numpy as np
import torch

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, TOPO_DIR)

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from floorplan_extract import extract_floorplan, rasterize_floorplan


def _topo_order_and_bounds(n, edges):
    """Return topological order, preds list, succs list, and min_from_0 / max_to_35 static bounds."""
    preds = [[] for _ in range(n)]
    succs = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        preds[v].append(u)
        succs[u].append(v)
        indeg[v] += 1
    q = deque([i for i in range(n) if indeg[i] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    assert len(order) == n, "Cycle detected in coordinate DAG!"

    # Longest path from 0 (static lower bound) and to n-1 (static upper bound)
    lb = [0] * n
    for u in order:
        for v in succs[u]:
            if lb[v] < lb[u] + 1:
                lb[v] = lb[u] + 1
    ub = [35] * n
    for u in reversed(order):
        for p in preds[u]:
            if ub[p] > ub[u] - 1:
                ub[p] = ub[u] - 1
    return order, preds, succs, lb, ub


def _sample_random_valid_coords(B, n, order, preds, ub, rng):
    """Sample B strictly valid integer coordinate vectors [B, n] with C[0]=0, C[n-1]=35."""
    out = np.zeros((B, n), dtype=np.int32)
    out[:, n - 1] = 35
    for u in order:
        if u == 0 or u == n - 1:
            continue
        if preds[u]:
            lo = out[:, preds[u]].max(axis=1) + 1
        else:
            lo = np.ones(B, dtype=np.int32)
        hi = np.full(B, ub[u], dtype=np.int32)
        span = np.maximum(hi - lo + 1, 1)
        # Mix uniform random inside [lo, hi] and bias toward balanced spacing
        out[:, u] = lo + (rng.random(B) * span).astype(np.int32)
    return out


@torch.no_grad()
def gpu_solve_coords(
    fp,
    batch_size=8192,
    n_sweeps=300,
    seed=42,
    warm_frac=0.0,
    device="cuda",
    max_delta=5,
):
    """
    GPU Parallel-Tempering Bilinear Coordinate Solver for floorplan `fp`.
    `warm_frac`: fraction of replicas initialized near (Y0, X0) (0.0 = pure cold random!).
    Returns dict with best_emd, best_E, best_Y, best_X, zero_hits, elapsed, moves_per_sec.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    n_h = fp["n_h"]
    n_v = fp["n_v"]
    n_rooms = fp["n_rooms"]
    assert n_rooms == 49

    y_order, y_preds, y_succs, y_lb, y_ub = _topo_order_and_bounds(n_h, fp["y_edges"])
    x_order, x_preds, x_succs, x_lb, x_ub = _topo_order_and_bounds(n_v, fp["x_edges"])

    # Dense bilinear tensor Q[n_h, 49, n_v] (tiny: ~35 KB!)
    Q_np = np.zeros((n_h, 49, n_v), dtype=np.float32)
    for ridx, hk, vk, sgn in fp["terms"]:
        Q_np[hk, ridx, vk] += float(sgn)
    Q = torch.from_numpy(Q_np).to(dev)
    Q_h_flat = Q.reshape(n_h * 49, n_v)                 # for S_Y = (Q_h_flat @ X.T)
    Q_v_flat = Q.permute(2, 1, 0).contiguous().reshape(n_v * 49, n_h)  # for S_X

    B = int(batch_size)
    Y_np = _sample_random_valid_coords(B, n_h, y_order, y_preds, y_ub, rng)
    X_np = _sample_random_valid_coords(B, n_v, x_order, x_preds, x_ub, rng)

    if warm_frac > 0.0:
        nw = int(B * warm_frac)
        Y_np[:nw] = fp["Y0"][None, :]
        X_np[:nw] = fp["X0"][None, :]

    Y = torch.from_numpy(Y_np).to(dev, dtype=torch.int32)
    X = torch.from_numpy(X_np).to(dev, dtype=torch.int32)

    # If warm-started, apply light random valid kicks to replicas 32..nw
    target = torch.arange(1, 50, device=dev, dtype=torch.float32).view(1, 1, 49)
    deltas_1d = torch.arange(-max_delta, max_delta + 1, device=dev, dtype=torch.int32)  # [2*M+1]
    n_del = int(deltas_1d.numel())
    deltas_f = deltas_1d.float().view(1, n_del, 1)

    # Geometric temperature ladder
    temps = torch.exp(torch.linspace(np.log(0.12), np.log(5.5), B, device=dev))
    inv_T = 1.0 / temps

    # Pre-build index tensors for preds/succs on GPU
    y_free = [k for k in range(1, n_h - 1)]
    x_free = [k for k in range(1, n_v - 1)]
    y_preds_t = {k: torch.tensor(y_preds[k], device=dev, dtype=torch.long) for k in y_free}
    y_succs_t = {k: torch.tensor(y_succs[k], device=dev, dtype=torch.long) for k in y_free}
    x_preds_t = {k: torch.tensor(x_preds[k], device=dev, dtype=torch.long) for k in x_free}
    x_succs_t = {k: torch.tensor(x_succs[k], device=dev, dtype=torch.long) for k in x_free}

    # Initial exact areas [B, 49]
    S_Y = torch.matmul(X.float(), Q_h_flat.T).view(B, n_h, 49)
    areas = (Y.float().unsqueeze(2) * S_Y).sum(dim=1)  # [B, 49]

    best_emd = 9999
    best_E = 1e9
    best_Y = None
    best_X = None
    zero_hits = []
    seen_zero = set()
    b_arange = torch.arange(B, device=dev)

    # Optional initial kick for warm replicas 32..nw so they explore around (Y0, X0)
    if warm_frac > 0.0 and int(B * warm_frac) > 32:
        nw = int(B * warm_frac)
        for _ in range(3):
            for k in rng.permutation(y_free):
                lo = Y[32:nw, y_preds_t[k]].max(dim=1).values + 1
                hi = Y[32:nw, y_succs_t[k]].min(dim=1).values - 1
                step = torch.randint(-2, 3, (nw - 32,), device=dev, dtype=torch.int32)
                Y[32:nw, k] = (Y[32:nw, k] + step).clamp(min=lo, max=hi)
            for k in rng.permutation(x_free):
                lo = X[32:nw, x_preds_t[k]].max(dim=1).values + 1
                hi = X[32:nw, x_succs_t[k]].min(dim=1).values - 1
                step = torch.randint(-2, 3, (nw - 32,), device=dev, dtype=torch.int32)
                X[32:nw, k] = (X[32:nw, k] + step).clamp(min=lo, max=hi)
        S_Y = torch.matmul(X.float(), Q_h_flat.T).view(B, n_h, 49)
        areas = (Y.float().unsqueeze(2) * S_Y).sum(dim=1)

    for sw in range(n_sweeps):
        eff_inv_T = inv_T
        if sw > 0 and sw % 12 == 11:
            eff_inv_T = inv_T.clone()
            eff_inv_T[:min(1024, B)] = 50.0  # cold greedy quench!

        # 1. Y-sweep (all m_H horizontal segment coordinates!)
        S_Y = torch.matmul(X.float(), Q_h_flat.T).view(B, n_h, 49)
        areas = (Y.float().unsqueeze(2) * S_Y).sum(dim=1)
        for k in rng.permutation(y_free):
            k = int(k)
            lo = Y[:, y_preds_t[k]].max(dim=1).values + 1  # [B]
            hi = Y[:, y_succs_t[k]].min(dim=1).values - 1  # [B]
            cur_v = Y[:, k]                                # [B]
            cand_v = cur_v.unsqueeze(1) + deltas_1d.unsqueeze(0)  # [B, n_del]
            valid = (cand_v >= lo.unsqueeze(1)) & (cand_v <= hi.unsqueeze(1))

            slope_k = S_Y[:, k, :]  # [B, 49]
            cand_areas = areas.unsqueeze(1) + deltas_f * slope_k.unsqueeze(1)  # [B, n_del, 49]
            sorted_a, _ = torch.sort(cand_areas, dim=2)
            emd = (sorted_a - target).abs().sum(dim=2)  # [B, n_del]
            dups = ((sorted_a[:, :, 1:] - sorted_a[:, :, :-1]).abs() < 0.5).float().sum(dim=2)
            cand_E = emd + 0.5 * dups
            cand_E = cand_E.masked_fill(~valid, 1e6)

            logits = -cand_E * eff_inv_T.unsqueeze(1)
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            pick = (logits - torch.log(-torch.log(u))).argmax(dim=1)
            d_pick = deltas_1d[pick]
            Y[:, k] = cur_v + d_pick
            areas = areas + d_pick.float().unsqueeze(1) * slope_k

        # 2. X-sweep (all m_V vertical segment coordinates!)
        S_X = torch.matmul(Y.float(), Q_v_flat.T).view(B, n_v, 49)
        areas = (X.float().unsqueeze(2) * S_X).sum(dim=1)
        for k in rng.permutation(x_free):
            k = int(k)
            lo = X[:, x_preds_t[k]].max(dim=1).values + 1
            hi = X[:, x_succs_t[k]].min(dim=1).values - 1
            cur_v = X[:, k]
            cand_v = cur_v.unsqueeze(1) + deltas_1d.unsqueeze(0)
            valid = (cand_v >= lo.unsqueeze(1)) & (cand_v <= hi.unsqueeze(1))

            slope_k = S_X[:, k, :]
            cand_areas = areas.unsqueeze(1) + deltas_f * slope_k.unsqueeze(1)
            sorted_a, _ = torch.sort(cand_areas, dim=2)
            emd = (sorted_a - target).abs().sum(dim=2)
            dups = ((sorted_a[:, :, 1:] - sorted_a[:, :, :-1]).abs() < 0.5).float().sum(dim=2)
            cand_E = emd + 0.5 * dups
            cand_E = cand_E.masked_fill(~valid, 1e6)

            logits = -cand_E * eff_inv_T.unsqueeze(1)
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            pick = (logits - torch.log(-torch.log(u))).argmax(dim=1)
            d_pick = deltas_1d[pick]
            X[:, k] = cur_v + d_pick
            areas = areas + d_pick.float().unsqueeze(1) * slope_k

        # 3. Every 4th sweep: 2-coordinate joint strip-translation move (shift 2 segments together by +-1!)
        if sw % 4 == 3:
            for axis in (0, 1):
                if axis == 0 and len(y_free) >= 2:
                    S_Y = torch.matmul(X.float(), Q_h_flat.T).view(B, n_h, 49)
                    areas = (Y.float().unsqueeze(2) * S_Y).sum(dim=1)
                    k1, k2 = rng.choice(y_free, size=2, replace=False)
                    k1, k2 = int(k1), int(k2)
                    # Try delta in {-1, +1} applied to BOTH k1 and k2 simultaneously!
                    d_pair = torch.tensor([-1, 0, 1], device=dev, dtype=torch.int32)
                    # Validate both against ALL preds/succs (excluding each other since both move together!)
                    p1_ext = [u for u in y_preds[k1] if u != k2]
                    s1_ext = [u for u in y_succs[k1] if u != k2]
                    p2_ext = [u for u in y_preds[k2] if u != k1]
                    s2_ext = [u for u in y_succs[k2] if u != k1]
                    lo1 = Y[:, p1_ext].max(dim=1).values + 1 if p1_ext else torch.ones(B, device=dev, dtype=torch.int32)
                    hi1 = Y[:, s1_ext].min(dim=1).values - 1 if s1_ext else torch.full((B,), 34, device=dev, dtype=torch.int32)
                    lo2 = Y[:, p2_ext].max(dim=1).values + 1 if p2_ext else torch.ones(B, device=dev, dtype=torch.int32)
                    hi2 = Y[:, s2_ext].min(dim=1).values - 1 if s2_ext else torch.full((B,), 34, device=dev, dtype=torch.int32)
                    v1 = Y[:, k1].unsqueeze(1) + d_pair.unsqueeze(0)
                    v2 = Y[:, k2].unsqueeze(1) + d_pair.unsqueeze(0)
                    val = (v1 >= lo1.unsqueeze(1)) & (v1 <= hi1.unsqueeze(1)) & (v2 >= lo2.unsqueeze(1)) & (v2 <= hi2.unsqueeze(1))
                    slope12 = S_Y[:, k1, :] + S_Y[:, k2, :]
                    ca = areas.unsqueeze(1) + d_pair.float().view(1, 3, 1) * slope12.unsqueeze(1)
                    sa, _ = torch.sort(ca, dim=2)
                    cE = (sa - target).abs().sum(dim=2) + 0.5 * ((sa[:, :, 1:] - sa[:, :, :-1]).abs() < 0.5).float().sum(dim=2)
                    cE = cE.masked_fill(~val, 1e6)
                    logits = -cE * eff_inv_T.unsqueeze(1)
                    u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                    pick = (logits - torch.log(-torch.log(u))).argmax(dim=1)
                    dp = d_pair[pick]
                    Y[:, k1] += dp; Y[:, k2] += dp
                    areas = areas + dp.float().unsqueeze(1) * slope12
                elif axis == 1 and len(x_free) >= 2:
                    S_X = torch.matmul(Y.float(), Q_v_flat.T).view(B, n_v, 49)
                    areas = (X.float().unsqueeze(2) * S_X).sum(dim=1)
                    k1, k2 = rng.choice(x_free, size=2, replace=False)
                    k1, k2 = int(k1), int(k2)
                    d_pair = torch.tensor([-1, 0, 1], device=dev, dtype=torch.int32)
                    p1_ext = [u for u in x_preds[k1] if u != k2]
                    s1_ext = [u for u in x_succs[k1] if u != k2]
                    p2_ext = [u for u in x_preds[k2] if u != k1]
                    s2_ext = [u for u in x_succs[k2] if u != k1]
                    lo1 = X[:, p1_ext].max(dim=1).values + 1 if p1_ext else torch.ones(B, device=dev, dtype=torch.int32)
                    hi1 = X[:, s1_ext].min(dim=1).values - 1 if s1_ext else torch.full((B,), 34, device=dev, dtype=torch.int32)
                    lo2 = X[:, p2_ext].max(dim=1).values + 1 if p2_ext else torch.ones(B, device=dev, dtype=torch.int32)
                    hi2 = X[:, s2_ext].min(dim=1).values - 1 if s2_ext else torch.full((B,), 34, device=dev, dtype=torch.int32)
                    v1 = X[:, k1].unsqueeze(1) + d_pair.unsqueeze(0)
                    v2 = X[:, k2].unsqueeze(1) + d_pair.unsqueeze(0)
                    val = (v1 >= lo1.unsqueeze(1)) & (v1 <= hi1.unsqueeze(1)) & (v2 >= lo2.unsqueeze(1)) & (v2 <= hi2.unsqueeze(1))
                    slope12 = S_X[:, k1, :] + S_X[:, k2, :]
                    ca = areas.unsqueeze(1) + d_pair.float().view(1, 3, 1) * slope12.unsqueeze(1)
                    sa, _ = torch.sort(ca, dim=2)
                    cE = (sa - target).abs().sum(dim=2) + 0.5 * ((sa[:, :, 1:] - sa[:, :, :-1]).abs() < 0.5).float().sum(dim=2)
                    cE = cE.masked_fill(~val, 1e6)
                    logits = -cE * eff_inv_T.unsqueeze(1)
                    u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                    pick = (logits - torch.log(-torch.log(u))).argmax(dim=1)
                    dp = d_pair[pick]
                    X[:, k1] += dp; X[:, k2] += dp
                    areas = areas + dp.float().unsqueeze(1) * slope12

        # 4. End of sweep evaluation & Parallel Tempering exchange!
        sa_all, _ = torch.sort(areas, dim=1)
        emd_all = (sa_all - target.squeeze(1)).abs().sum(dim=1)
        dups_all = ((sa_all[:, 1:] - sa_all[:, :-1]).abs() < 0.5).float().sum(dim=1)
        E_all = emd_all + 0.5 * dups_all

        min_E_v, min_i = E_all.min(dim=0)
        mv = float(min_E_v.item())
        if mv < best_E:
            bi = int(min_i.item())
            best_E = mv
            best_emd = int(round(float(emd_all[bi].item())))
            best_Y = Y[bi].cpu().numpy().copy()
            best_X = X[bi].cpu().numpy().copy()

        # Capture any EMD == 0 hits!
        if mv < 0.25:
            z_idxs = torch.nonzero(emd_all < 0.5, as_tuple=False).squeeze(1).cpu().tolist()
            for zi in z_idxs[:8]:
                yk = tuple(Y[zi].cpu().tolist())
                xk = tuple(X[zi].cpu().tolist())
                if (yk, xk) not in seen_zero:
                    seen_zero.add((yk, xk))
                    zero_hits.append((np.array(yk, dtype=np.int32), np.array(xk, dtype=np.int32)))
            if len(zero_hits) >= 4:
                break

        # Parallel Tempering replica exchange
        if sw % 2 == 1 and B >= 4:
            offset = (sw // 2) % 2
            i0 = torch.arange(offset, B - 1, 2, device=dev)
            i1 = i0 + 1
            dE = E_all[i0] - E_all[i1]
            dBeta = inv_T[i0] - inv_T[i1]
            acc = torch.rand(i0.shape, device=dev) < torch.exp((dE * dBeta).clamp(max=0.0))
            if acc.any():
                s0, s1 = i0[acc], i1[acc]
                tmp = Y[s0].clone(); Y[s0] = Y[s1]; Y[s1] = tmp
                tmp = X[s0].clone(); X[s0] = X[s1]; X[s1] = tmp
                tmp = areas[s0].clone(); areas[s0] = areas[s1]; areas[s1] = tmp

    dt = time.time() - t0
    tot_evals = B * (sw + 1) * (len(y_free) + len(x_free)) * n_del
    return {
        "best_emd": best_emd, "best_E": round(best_E, 2),
        "best_Y": best_Y, "best_X": best_X,
        "zero_hits": zero_hits, "elapsed": round(dt, 3),
        "evals_per_sec": int(tot_evals / max(dt, 1e-6)),
    }


if __name__ == "__main__":
    print("=== CALIBRATION 1: COLD Rediscovery (0% warm-start!) on Known 22-Cut Topologies ===", flush=True)
    test_champs = [
        "sol22_1_12x9_1H2V_ca36247c73c1.json",
        "sol22_2_13x9_0H2V_L8_c41aa60d5966.json",
        "sol22_17_13x11_0H0V_def7c383990b.json",
        "sol22_19_13x10_H13V9_1H0V_2141ba3d713a.json",
    ]
    # GPU warmup
    d0 = json.load(open(os.path.join(REPO, "solutions", "22_cuts", test_champs[0])))
    fp0 = extract_floorplan(polys_to_grid35(d0["H"], d0["W"], d0["r"], d0["c"], d0["polys"]))
    _ = gpu_solve_coords(fp0, batch_size=512, n_sweeps=5, seed=0)

    for fn in test_champs:
        d = json.load(open(os.path.join(REPO, "solutions", "22_cuts", fn)))
        g0 = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        fp = extract_floorplan(g0)
        res = gpu_solve_coords(fp, batch_size=8192, n_sweeps=400, seed=42, warm_frac=0.0)
        n_ok_ver = 0
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                ver = verify_grid35(gz)
                if ver["ok"]:
                    n_ok_ver += 1
                    same = np.array_equal(gz, g0)
                    print(f"    -> VERIFIED EMD=0 HIT: cuts={ver['cuts']} ({ver['h_cuts']}H+{ver['v_cuts']}V, "
                          f"splits={ver['h_splits']}H+{ver['v_splits']}V, L={ver['L']}, same_as_orig={same}, hash={ver['hash']})", flush=True)
        print(f"  [COLD] {fn:44s} | best_EMD={res['best_emd']:2d} hits={len(res['zero_hits'])} (ver={n_ok_ver}) "
              f"in {res['elapsed']:.2f}s ({res['evals_per_sec']/1e6:.1f}M evals/s)", flush=True)

    print("\n=== TEST 2: Immediate Non-Cartesian Decoupled Coordinate Hunt on ALL 46 K<=21 low_emd Topologies! ===", flush=True)
    low_fs = sorted(glob.glob(os.path.join(REPO, "solutions", "low_emd_21_22", "*.json")))
    n_k21 = 0
    best_overall = 99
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
        fp = extract_floorplan(g)
        if fp["cuts"] > 21:
            continue
        n_k21 += 1
        res = gpu_solve_coords(fp, batch_size=8192, n_sweeps=500, seed=100 + n_k21, warm_frac=0.35)
        if res["best_emd"] < best_overall:
            best_overall = res["best_emd"]
        if res["best_emd"] <= 2 or res["zero_hits"]:
            print(f"  [K={fp['cuts']} {os.path.basename(p):32s}] best_EMD={res['best_emd']} hits={len(res['zero_hits'])} "
                  f"in {res['elapsed']:.2f}s (splits={fp['h_splits_orig']}H+{fp['v_splits_orig']}V)", flush=True)
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                ver = verify_grid35(gz)
                if ver["ok"] and ver["cuts"] <= 21:
                    out_p, _ = save_verified_solution(gz, tag=f"topofirst_{os.path.basename(p)[:12]}", out_dir=os.path.join(TOPO_DIR, "hits"))
                    print(f"\n{'!'*72}\n!!! VERIFIED {ver['cuts']}-CUT CHAMPION VIA TOPOLOGY-FIRST !!!\n  {out_p}\n  {ver}\n{'!'*72}\n", flush=True)
    print(f"Tested all {n_k21} K<=21 low_emd topologies with decoupled non-Cartesian coords! Best EMD={best_overall}", flush=True)
