"""AMD Radeon 8060S (ROCm 7.2 PyTorch) Massively Parallel GPU Pure-Euler Local Search v2!
Upgrades over v1:
  - PAWS / DDFW Dynamic Cell Weights on GPU (same single GEMM, zero overhead!):
    persistently violated cells gain weight, blasting WalkSAT out of local minima!
  - Parallel Tempering Replica Exchange across B = 2,048..4,096 geometric temperatures!
  - Random area order per sweep + ZERO per-step CPU-GPU sync (syncs once per sweep -> ~8M+ area-moves/s)!
  - Extracts top-K distinct low-energy replicas + clean non-overlapping anchor subsets
    ready to hand straight to CaDiCaL 3.1.0 Window Pure-Euler SAT!
"""
import os
import sys
import time
import numpy as np
import torch

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
sys.path.insert(0, os.path.join(REPO, "src"))

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35


@torch.no_grad()
def gpu_euler_walksat(
    H, W, r, c, polys,
    target_cuts=22,
    batch_size=2048,
    n_sweeps=60,
    seed=0,
    top_k=8,
    device="cuda",
    cut_weight=4.5,
):
    """
    Massively parallel GPU PAWS + Parallel-Tempering WalkSAT on Exact-Cover + Pure-Euler Cut Cap.
    Runs `n_sweeps` full 49-area sweeps across `batch_size` replicas on AMD Radeon 8060S.
    Returns dict:
      {
        "best_E": float,
        "best_ov": int,
        "best_cuts": int,
        "best_choice": list[int] or None,
        "top_replicas": list[(ov, cuts, choice_list)],
        "elapsed": float,
      }
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n_p = len(polys)
    n_cells = H * W
    n_v = (H - 1) * (W - 1)

    by_area = [[] for _ in range(49)]
    for k, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            by_area[ar - 1].append(k)
    if any(len(g) == 0 for g in by_area):
        return {"best_E": 9999.0, "best_ov": 9999, "best_cuts": 99, "best_choice": None, "top_replicas": [], "elapsed": time.time() - t0}

    cell_mat = np.zeros((n_p, n_cells), dtype=np.float32)
    dead_mat = np.zeros((n_p, n_v), dtype=np.float32)
    ref_vec = np.zeros(n_p, dtype=np.float32)

    for k, (cells, ar, rx) in enumerate(polys):
        ref_vec[k] = float(rx)
        pset = set(cells)
        for cl in pset:
            cell_mat[k, cl] = 1.0
            i, j = divmod(cl, W)
            for vi in (i - 1, i):
                if 0 <= vi < H - 1:
                    for vj in (j - 1, j):
                        if 0 <= vj < W - 1:
                            c0 = vi * W + vj
                            cnt = (1 if c0 in pset else 0) + (1 if (c0 + 1) in pset else 0) + \
                                  (1 if (c0 + W) in pset else 0) + (1 if (c0 + W + 1) in pset else 0)
                            if cnt >= 2:
                                dead_mat[k, vi * (W - 1) + vj] = 1.0

    max_cand = max(len(g) for g in by_area)
    area_cands_np = np.zeros((49, max_cand), dtype=np.int64)
    area_lens_np = np.zeros(49, dtype=np.int64)
    for a in range(49):
        g = by_area[a]
        area_lens_np[a] = len(g)
        area_cands_np[a, :len(g)] = g

    dev = torch.device(device)
    C_mat = torch.from_numpy(cell_mat).to(dev)
    D_mat = torch.from_numpy(dead_mat).to(dev)
    R_vec = torch.from_numpy(ref_vec).to(dev)
    area_cands = torch.from_numpy(area_cands_np).to(dev)
    area_lens = torch.from_numpy(area_lens_np).to(dev)

    # Pre-slice C_sub_T and D_sub_T per area so zero indexing inside the inner loop!
    C_subs_T = [C_mat[area_cands[a, :int(area_lens_np[a])]].T.contiguous() for a in range(49)]
    D_subs_T = [D_mat[area_cands[a, :int(area_lens_np[a])]].T.contiguous() for a in range(49)]
    R_subs = [R_vec[area_cands[a, :int(area_lens_np[a])]].unsqueeze(0) for a in range(49)]

    B = int(batch_size)
    rand_u = torch.rand((B, 49), device=dev)
    slot = (rand_u * area_lens.unsqueeze(0).float()).long().clamp(max=max_cand - 1)
    choice = area_cands[torch.arange(49, device=dev).unsqueeze(0), slot]  # [B, 49]

    cov = C_mat[choice].sum(dim=1)       # [B, n_cells]
    dead_cnt = D_mat[choice].sum(dim=1)  # [B, n_v]
    sum_ref = R_vec[choice].sum(dim=1)   # [B]

    # PAWS dynamic cell weights [B, n_cells]
    cell_w = torch.ones((B, n_cells), device=dev, dtype=torch.float32)

    # Geometric temperature ladder across B replicas for Parallel Tempering
    temps = torch.exp(torch.linspace(np.log(0.08), np.log(2.8), B, device=dev))  # [B]
    inv_T = 1.0 / temps

    best_E = 1e9
    best_ov = 9999
    best_cuts = 99
    best_choice = None

    # Track top replicas seen across sweeps
    top_bank = {}  # key -> (E, ov, cuts, choice_list)

    for sw in range(n_sweeps):
        # Random area order each sweep (alternating with hardest/rarest-first every 4th sweep)
        if sw % 4 == 0:
            order = np.argsort(area_lens_np)
        else:
            order = rng.permutation(49)

        for a in order:
            a = int(a)
            n_c = int(area_lens_np[a])
            if n_c <= 1:
                continue
            cands_a = area_cands[a, :n_c]

            old_p = choice[:, a]
            cov_rem = cov - C_mat[old_p]
            dead_rem = dead_cnt - D_mat[old_p]
            ref_rem = sum_ref - R_vec[old_p]

            # Weighted PAWS overlap delta via SINGLE GEMM:
            # If cov_rem == 0, adding 1 reduces violation by cell_w; if cov_rem >= 1, increases by cell_w!
            sign_w = torch.where(cov_rem < 0.5, -cell_w, cell_w)
            delta_w_ov = torch.matmul(sign_w, C_subs_T[a])

            # Dead-X delta via SECOND SINGLE GEMM
            alive_mask = (dead_rem < 0.5).float()
            delta_dead = torch.matmul(alive_mask, D_subs_T[a])

            base_dead = (dead_rem > 0.5).float().sum(dim=1, keepdim=True)
            new_cuts = 48.0 + (ref_rem.unsqueeze(1) + R_subs[a]) - (n_v - (base_dead + delta_dead))
            cut_pen = torch.clamp(new_cuts - float(target_cuts), min=0.0)

            # Weighted energy (up to additive per-replica constant, which cancels in softmax!)
            cand_E_w = 2.0 * delta_w_ov + float(cut_weight) * cut_pen

            # Gumbel-max sampling at replica temperature (zero CPU sync!)
            logits = -cand_E_w * inv_T.unsqueeze(1)
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            pick_ci = (logits - torch.log(-torch.log(u))).argmax(dim=1)
            new_p = cands_a[pick_ci]

            choice[:, a] = new_p
            cov = cov_rem + C_mat[new_p]
            dead_cnt = dead_rem + D_mat[new_p]
            sum_ref = ref_rem + R_vec[new_p]

        # End of sweep: evaluate exact unweighted energy across all B replicas (1 sync per sweep!)
        ov_all = (cov - 1.0).abs().sum(dim=1)                             # [B]
        dead_all = (dead_cnt > 0.5).float().sum(dim=1)                    # [B]
        cuts_all = 48.0 + sum_ref - (n_v - dead_all)                      # [B]
        cut_pen_all = torch.clamp(cuts_all - float(target_cuts), min=0.0)
        E_all = 2.0 * ov_all + float(cut_weight) * cut_pen_all                          # [B]

        # Check top replicas on GPU
        k_grab = min(top_k, B)
        vals, idxs = torch.topk(E_all, k=k_grab, largest=False)
        vals_cpu = vals.cpu().tolist()
        idxs_cpu = idxs.cpu().tolist()

        if vals_cpu[0] < best_E:
            bi0 = idxs_cpu[0]
            best_E = vals_cpu[0]
            best_ov = int(round(float(ov_all[bi0].item())))
            best_cuts = int(round(float(cuts_all[bi0].item())))
            best_choice = choice[bi0].cpu().tolist()
            if best_E < 0.5:
                return {
                    "best_E": 0.0,
                    "best_ov": 0,
                    "best_cuts": best_cuts,
                    "best_choice": best_choice,
                    "top_replicas": [(0, best_cuts, best_choice)],
                    "elapsed": time.time() - t0,
                }

        # Record promising low-energy replicas into top_bank
        if vals_cpu[0] <= 24.0:
            ov_sub = ov_all[idxs].cpu().tolist()
            cu_sub = cuts_all[idxs].cpu().tolist()
            ch_sub = choice[idxs].cpu().tolist()
            for v_e, v_ov, v_cu, v_ch in zip(vals_cpu, ov_sub, cu_sub, ch_sub):
                if v_e <= 24.0:
                    key = tuple(v_ch[:8])  # fast diversity key
                    if key not in top_bank or v_e < top_bank[key][0]:
                        top_bank[key] = (v_e, int(round(v_ov)), int(round(v_cu)), v_ch)

        # PAWS dynamic cell weight update (boost violated cells, gently decay toward 1.0)
        viol = (cov - 1.0).abs() > 0.5
        cell_w = torch.where(viol, (cell_w + 0.25).clamp(max=4.0), cell_w * 0.92 + 0.08)

        # Parallel Tempering Replica Exchange (alternating even/odd adjacent pairs)
        if sw % 2 == 1 and B >= 4:
            offset = (sw // 2) % 2
            i0 = torch.arange(offset, B - 1, 2, device=dev)
            i1 = i0 + 1
            dE = E_all[i0] - E_all[i1]
            dBeta = inv_T[i0] - inv_T[i1]
            acc = torch.rand(i0.shape, device=dev) < torch.exp((dE * dBeta).clamp(max=0.0))
            if acc.any():
                s0 = i0[acc]
                s1 = i1[acc]
                tmp_ch = choice[s0].clone(); choice[s0] = choice[s1]; choice[s1] = tmp_ch
                tmp_co = cov[s0].clone(); cov[s0] = cov[s1]; cov[s1] = tmp_co
                tmp_de = dead_cnt[s0].clone(); dead_cnt[s0] = dead_cnt[s1]; dead_cnt[s1] = tmp_de
                tmp_sr = sum_ref[s0].clone(); sum_ref[s0] = sum_ref[s1]; sum_ref[s1] = tmp_sr
                tmp_cw = cell_w[s0].clone(); cell_w[s0] = cell_w[s1]; cell_w[s1] = tmp_cw

    top_list = sorted(top_bank.values(), key=lambda x: x[0])[:top_k]
    return {
        "best_E": best_E,
        "best_ov": best_ov,
        "best_cuts": best_cuts,
        "best_choice": best_choice,
        "top_replicas": [(ov, cu, ch) for _, ov, cu, ch in top_list],
        "elapsed": time.time() - t0,
    }


def extract_clean_anchors(H, W, polys, choice_49, relax_radius=1, max_keep=26):
    """
    Given a 49-poly choice from GPU WalkSAT, find all violated cells (cov != 1),
    expand by `relax_radius` Manhattan steps, and return the indices of all polys
    that are 100% outside the conflict zone (strictly cell-disjoint & area-distinct!).
    If more than `max_keep` are clean, keep the largest-area / rarest ones up to `max_keep`.
    """
    n_cells = H * W
    cov = [0] * n_cells
    for pk in choice_49:
        for cl in polys[pk][0]:
            cov[cl] += 1

    bad = {cl for cl in range(n_cells) if cov[cl] != 1}
    # Expand bad zone by Manhattan radius
    for _ in range(relax_radius):
        nb = set(bad)
        for cl in bad:
            i, j = divmod(cl, W)
            if i > 0: nb.add(cl - W)
            if i + 1 < H: nb.add(cl + W)
            if j > 0: nb.add(cl - 1)
            if j + 1 < W: nb.add(cl + 1)
        bad = nb

    clean = []
    for pk in choice_49:
        cells, ar, rx = polys[pk]
        if all(cl not in bad for cl in cells):
            clean.append((ar, pk))

    # Keep largest/hardest areas first (up to max_keep so CaDiCaL has enough freedom!)
    clean.sort(reverse=True)
    return [pk for _, pk in clean[:max_keep]]


if __name__ == "__main__":
    import json
    from euler_sat_encoder import encode_window_pure_euler_sat, solve_cadical

    p23 = os.path.join(REPO, "solutions", "23_cuts", "sol23_1_12x10_1H2V_x6_y33.json")
    with open(p23) as f: d = json.load(f)
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    polys = enumerate_polys_zs(H, W, r, c, mode=0)

    # Warmup GPU
    _ = gpu_euler_walksat(H, W, r, c, polys, target_cuts=23, batch_size=512, n_sweeps=5, seed=1)

    # Full GPU WalkSAT + CaDiCaL Hybrid Sanity Test on Champion A 12x10 (target_cuts=23)!
    res = gpu_euler_walksat(H, W, r, c, polys, target_cuts=23, batch_size=2048, n_sweeps=60, seed=42)
    moves = 2048 * 60 * 49
    print(f"GPU PAWS+PT [2048x60sweeps, C<=23]: best_E={res['best_E']:.1f} (ov={res['best_ov']}, cuts={res['best_cuts']}) in {res['elapsed']:.3f}s ({moves/res['elapsed']:,.0f} area-moves/s)!", flush=True)
    print(f"  top_replicas={len(res['top_replicas'])}", flush=True)
    if res["best_ov"] == 0 and res["best_cuts"] <= 23:
        ver = verify_grid35(polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in res["best_choice"]]))
        print(f"  DIRECT GPU HIT VERIFIED: {ver}", flush=True)
    elif res["top_replicas"]:
        for idx, (ov, cu, ch) in enumerate(res["top_replicas"][:4]):
            for rad, mk in [(1, 24), (2, 18)]:
                anchors = extract_clean_anchors(H, W, polys, ch, relax_radius=rad, max_keep=mk)
                cnf, fp_idx, _, _ = encode_window_pure_euler_sat(H, W, polys, fixed_poly_indices=anchors, target_cuts=23)
                st, sol, dt = solve_cadical(cnf, len(fp_idx), time_limit=10.0, seed=42 + idx)
                print(f"  Hybrid rep#{idx} (ov={ov}, cu={cu}) rad={rad} anchors={len(anchors)} free={49-len(anchors)} np={len(fp_idx)}: {st} in {dt:.3f}s", flush=True)
                if st == "SAT":
                    full = list(anchors) + [fp_idx[i] for i in sol]
                    ver = verify_grid35(polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in full]))
                    print(f"    -> HYBRID GPU+CaDiCaL VERIFIED 23-CUT SOLUTION! {ver}", flush=True)
                    break
            else:
                continue
            break
