"""AMD Radeon 8060S (ROCm 7.2 PyTorch) GPU Pure-Euler PAWS+PT v3!
Three major upgrades over v2:
  1. Vectorized 2-Area Joint Beam Swap on GPU:
     Every `swap_every` sweeps, identifies the most conflicted pair of areas `(a1, a2)`
     touching violated cells across cold replicas, removes BOTH simultaneously, takes the
     top-K (`K=6`) placements of `a1`, and evaluates ALL placements of `a2` for each via
     batched GEMMs -> directly breaks `ov = 2..4` 2-region deadlocks!
  2. Parent-to-Child 35x35 Pixel-Overlap Warm-Start:
     Maps a parent grid's best `ov = 0..3` tiling onto any mutated child grid `(r_c, c_c)`
     by maximizing 35x35 pixel overlap per area, seeding 50% of replicas with perturbed
     warm-starts (starting at `ov = 4..10` instead of `ov = 60`!) and 50% random.
  3. Exact `compute_min_L` + Full `mode=2` (up to `n_p = 24,000`) support + Cold-Replica
     Greedy Quench sweeps!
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


def compute_min_L(polys):
    """Exact grid reflex floor L_min = sum_{a=1..49} min_{p in polys(a)} reflex(p)."""
    min_rx = [99] * 49
    for _, ar, rx in polys:
        if 1 <= ar <= 49 and rx < min_rx[ar - 1]:
            min_rx[ar - 1] = rx
    if any(x == 99 for x in min_rx):
        return 99
    return int(sum(min_rx))


def _poly_to_35_mask(H, W, r, c, cells):
    """Fast 35x35 boolean bitmask (as 35 uint64 row ints) for a grid polyomino."""
    ry = [0]
    for v in r: ry.append(ry[-1] + v)
    cx = [0]
    for v in c: cx.append(cx[-1] + v)
    rows = [0] * 35
    for cl in cells:
        i, j = divmod(cl, W)
        x0, x1 = cx[j], cx[j + 1]
        rmask = ((1 << (x1 - x0)) - 1) << x0
        for y in range(ry[i], ry[i + 1]):
            rows[y] |= rmask
    return rows


def map_parent_choice_to_child(H_p, W_p, r_p, c_p, polys_p, choice_p, H_c, W_c, r_c, c_c, polys_c):
    """
    Map a parent grid's 49-poly choice onto a child grid's `polys_c` by maximizing
    35x35 pixel overlap for each area 1..49. Returns list[int] of length 49 (indices into polys_c).
    """
    if choice_p is None or len(choice_p) != 49:
        return None
    # Group child polys by area
    by_area_c = [[] for _ in range(49)]
    for k, (cells, ar, rx) in enumerate(polys_c):
        if 1 <= ar <= 49:
            by_area_c[ar - 1].append(k)
    if any(not g for g in by_area_c):
        return None

    # Precompute child row/col prefix sums
    ry_c = [0]
    for v in r_c: ry_c.append(ry_c[-1] + v)
    cx_c = [0]
    for v in c_c: cx_c.append(cx_c[-1] + v)

    # Precompute child cell -> (y0, y1, rmask)
    cell_info_c = []
    for cl in range(H_c * W_c):
        i, j = divmod(cl, W_c)
        x0, x1 = cx_c[j], cx_c[j + 1]
        cell_info_c.append((ry_c[i], ry_c[i + 1], ((1 << (x1 - x0)) - 1) << x0))

    mapped = [0] * 49
    for a in range(49):
        pk_p = choice_p[a]
        p_rows = _poly_to_35_mask(H_p, W_p, r_p, c_p, polys_p[pk_p][0])
        best_ov = -1
        best_k = by_area_c[a][0]
        # Score each child cell once against p_rows!
        cell_ov = [0] * (H_c * W_c)
        for cl, (y0, y1, rmask) in enumerate(cell_info_c):
            ov = 0
            for y in range(y0, y1):
                v = p_rows[y] & rmask
                if v:
                    ov += v.bit_count()
            cell_ov[cl] = ov
        for kc in by_area_c[a]:
            s = 0
            for cl in polys_c[kc][0]:
                s += cell_ov[cl]
            if s > best_ov:
                best_ov = s
                best_k = kc
        mapped[a] = best_k
    return mapped


@torch.no_grad()
def gpu_euler_walksat_v3(
    H, W, r, c, polys,
    target_cuts=21,
    batch_size=4096,
    n_sweeps=200,
    seed=0,
    top_k=8,
    device="cuda",
    cut_weight=7.0,
    swap_every=4,
    beam_k=6,
    warm_choice=None,
):
    """
    GPU Pure-Euler PAWS+PT v3 with Vectorized 2-Area Joint Beam Swaps,
    Parent Warm-Start, and Cold-Replica Greedy Quench!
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
        return {
            "best_E": 9999.0, "best_ov": 9999, "best_cuts": 99,
            "best_choice": None, "top_replicas": [], "elapsed": time.time() - t0,
            "swap_hits": 0,
        }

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

    C_subs_T = [C_mat[area_cands[a, :int(area_lens_np[a])]].T.contiguous() for a in range(49)]
    D_subs_T = [D_mat[area_cands[a, :int(area_lens_np[a])]].T.contiguous() for a in range(49)]
    R_subs = [R_vec[area_cands[a, :int(area_lens_np[a])]].unsqueeze(0) for a in range(49)]

    B = int(batch_size)
    rand_u = torch.rand((B, 49), device=dev)
    slot = (rand_u * area_lens.unsqueeze(0).float()).long().clamp(max=max_cand - 1)
    choice = area_cands[torch.arange(49, device=dev).unsqueeze(0), slot]  # [B, 49]

    # Parent Warm-Start on first 50% of replicas (with diverse 3-8 area random kicks!)
    if warm_choice is not None and len(warm_choice) == 49:
        half_B = B // 2
        wc_t = torch.tensor(warm_choice, device=dev, dtype=torch.long).unsqueeze(0).expand(half_B, 49).clone()
        # Keep replica 0..31 unperturbed, perturb 32..half_B with 2..8 random area kicks
        kick_mask = torch.rand((half_B - 32, 49), device=dev) < 0.12
        wc_t[32:] = torch.where(kick_mask, choice[32:half_B], wc_t[32:])
        choice[:half_B] = wc_t

    cov = C_mat[choice].sum(dim=1)       # [B, n_cells]
    dead_cnt = D_mat[choice].sum(dim=1)  # [B, n_v]
    sum_ref = R_vec[choice].sum(dim=1)   # [B]

    cell_w = torch.ones((B, n_cells), device=dev, dtype=torch.float32)

    # Geometric temperature ladder (lowest 12% ultra-cold for greedy snapping!)
    temps = torch.exp(torch.linspace(np.log(0.05), np.log(2.8), B, device=dev))
    inv_T = 1.0 / temps
    cw_f = float(cut_weight)
    tc_f = float(target_cuts)

    best_E = 1e9
    best_ov = 9999
    best_cuts = 99
    best_choice = None
    top_bank = {}
    swap_hits = 0

    b_arange = torch.arange(B, device=dev)
    multi_areas = [a for a in range(49) if area_lens_np[a] > 1]

    for sw in range(n_sweeps):
        # 1. Single-area PAWS sweep (alternating rarest-first and random)
        if sw % 4 == 0:
            order = np.argsort(area_lens_np)
        else:
            order = rng.permutation(49)

        # Every 10th sweep, run ultra-cold greedy quench on the coldest 512 replicas
        eff_inv_T = inv_T
        if sw > 0 and sw % 10 == 9:
            eff_inv_T = inv_T.clone()
            eff_inv_T[:min(512, B)] = 40.0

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

            sign_w = torch.where(cov_rem < 0.5, -cell_w, cell_w)
            delta_w_ov = torch.matmul(sign_w, C_subs_T[a])

            alive_mask = (dead_rem < 0.5).float()
            delta_dead = torch.matmul(alive_mask, D_subs_T[a])

            base_dead = (dead_rem > 0.5).float().sum(dim=1, keepdim=True)
            new_cuts = 48.0 + (ref_rem.unsqueeze(1) + R_subs[a]) - (n_v - (base_dead + delta_dead))
            cut_pen = torch.clamp(new_cuts - tc_f, min=0.0)

            cand_E_w = 2.0 * delta_w_ov + cw_f * cut_pen

            logits = -cand_E_w * eff_inv_T.unsqueeze(1)
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            pick_ci = (logits - torch.log(-torch.log(u))).argmax(dim=1)
            new_p = cands_a[pick_ci]

            choice[:, a] = new_p
            cov = cov_rem + C_mat[new_p]
            dead_cnt = dead_rem + D_mat[new_p]
            sum_ref = ref_rem + R_vec[new_p]

        # 2. Vectorized 2-Area Joint Beam Swap on GPU (every `swap_every` sweeps!)
        if swap_every > 0 and (sw % swap_every == swap_every - 1) and len(multi_areas) >= 2:
            # Identify conflicted areas across the coldest 256 replicas!
            cold_n = min(256, B)
            viol_cells = ((cov[:cold_n] - 1.0).abs() > 0.5).float()  # [cold_n, n_cells]
            # Score each area by how often its current poly touches a violated cell in cold replicas
            # C_mat[choice[:cold_n]] is [cold_n, 49, n_cells] -> dot with viol_cells[:, None, :]
            area_viol = (C_mat[choice[:cold_n]] * viol_cells.unsqueeze(1)).sum(dim=(0, 2))  # [49]
            av_cpu = area_viol.cpu().numpy()
            # Filter to multi-candidate areas and sample 2 distinct conflicted areas (2 pairs per swap step!)
            weights = np.array([av_cpu[a] + 0.1 for a in multi_areas], dtype=np.float64)
            weights /= weights.sum()

            for _ in range(2):
                a1, a2 = rng.choice(multi_areas, size=2, replace=False, p=weights)
                a1, a2 = int(a1), int(a2)
                n_c1, n_c2 = int(area_lens_np[a1]), int(area_lens_np[a2])
                cands_1 = area_cands[a1, :n_c1]
                cands_2 = area_cands[a2, :n_c2]

                old_p1, old_p2 = choice[:, a1], choice[:, a2]
                cov_rem = cov - C_mat[old_p1] - C_mat[old_p2]
                dead_rem = dead_cnt - D_mat[old_p1] - D_mat[old_p2]
                ref_rem = sum_ref - R_vec[old_p1] - R_vec[old_p2]

                # Top-K candidates for a1 using exact unweighted score (for clean deadlock breaking!)
                sign1 = torch.where(cov_rem < 0.5, -1.0, 1.0)
                d_ov1 = torch.matmul(sign1, C_subs_T[a1])
                alive1 = (dead_rem < 0.5).float()
                d_dead1 = torch.matmul(alive1, D_subs_T[a1])
                b_dead1 = (dead_rem > 0.5).float().sum(dim=1, keepdim=True)
                cuts1 = 48.0 + (ref_rem.unsqueeze(1) + R_subs[a1]) - (n_v - (b_dead1 + d_dead1))
                score1 = 2.0 * d_ov1 + cw_f * torch.clamp(cuts1 - tc_f, min=0.0)

                kk = min(beam_k, n_c1)
                _, top_i1 = torch.topk(score1, k=kk, dim=1, largest=False)  # [B, kk]

                # Evaluate ALL n_c2 candidates for each of the kk choices of a1!
                best_joint_E = torch.full((B,), 1e9, device=dev)
                best_p1 = old_p1.clone()
                best_p2 = old_p2.clone()

                for ki in range(kk):
                    p1_k = cands_1[top_i1[:, ki]]             # [B]
                    cov_1 = cov_rem + C_mat[p1_k]             # [B, n_cells]
                    dead_1 = dead_rem + D_mat[p1_k]           # [B, n_v]
                    ref_1 = ref_rem + R_vec[p1_k]             # [B]

                    base_ov1 = (cov_1 - 1.0).abs().sum(dim=1, keepdim=True)
                    sign2 = torch.where(cov_1 < 0.5, -1.0, 1.0)
                    cand_ov2 = base_ov1 + torch.matmul(sign2, C_subs_T[a2])

                    alive2 = (dead_1 < 0.5).float()
                    b_dead2 = (dead_1 > 0.5).float().sum(dim=1, keepdim=True)
                    d_dead2 = torch.matmul(alive2, D_subs_T[a2])
                    cuts2 = 48.0 + (ref_1.unsqueeze(1) + R_subs[a2]) - (n_v - (b_dead2 + d_dead2))
                    cand_E2 = 2.0 * cand_ov2 + cw_f * torch.clamp(cuts2 - tc_f, min=0.0)

                    min_E_k, min_i2 = cand_E2.min(dim=1)      # [B]
                    better = min_E_k < best_joint_E
                    best_joint_E = torch.where(better, min_E_k, best_joint_E)
                    best_p1 = torch.where(better, p1_k, best_p1)
                    best_p2 = torch.where(better, cands_2[min_i2], best_p2)

                # Accept joint (a1, a2) move whenever it strictly improves or matches current E!
                cur_ov = (cov - 1.0).abs().sum(dim=1)
                cur_dead = (dead_cnt > 0.5).float().sum(dim=1)
                cur_cuts = 48.0 + sum_ref - (n_v - cur_dead)
                cur_E = 2.0 * cur_ov + cw_f * torch.clamp(cur_cuts - tc_f, min=0.0)

                imp = best_joint_E < cur_E - 0.1
                # Also accept equal-energy moves with 35% prob to traverse plateaus!
                eq_acc = (best_joint_E <= cur_E + 0.1) & (torch.rand(B, device=dev) < 0.35)
                acc_mask = imp | eq_acc
                if acc_mask.any():
                    swap_hits += int(imp.sum().item())
                    new_p1 = torch.where(acc_mask, best_p1, old_p1)
                    new_p2 = torch.where(acc_mask, best_p2, old_p2)
                    choice[:, a1] = new_p1
                    choice[:, a2] = new_p2
                    cov = cov_rem + C_mat[new_p1] + C_mat[new_p2]
                    dead_cnt = dead_rem + D_mat[new_p1] + D_mat[new_p2]
                    sum_ref = ref_rem + R_vec[new_p1] + R_vec[new_p2]

        # 3. End of sweep: evaluate exact unweighted energy across all B replicas (1 sync per sweep!)
        ov_all = (cov - 1.0).abs().sum(dim=1)
        dead_all = (dead_cnt > 0.5).float().sum(dim=1)
        cuts_all = 48.0 + sum_ref - (n_v - dead_all)
        cut_pen_all = torch.clamp(cuts_all - tc_f, min=0.0)
        E_all = 2.0 * ov_all + cw_f * cut_pen_all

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
                    "best_E": 0.0, "best_ov": 0, "best_cuts": best_cuts,
                    "best_choice": best_choice,
                    "top_replicas": [(0, best_cuts, best_choice)],
                    "elapsed": time.time() - t0,
                    "swap_hits": swap_hits,
                }

        if vals_cpu[0] <= 20.0:
            ov_sub = ov_all[idxs].cpu().tolist()
            cu_sub = cuts_all[idxs].cpu().tolist()
            ch_sub = choice[idxs].cpu().tolist()
            for v_e, v_ov, v_cu, v_ch in zip(vals_cpu, ov_sub, cu_sub, ch_sub):
                if v_e <= 20.0:
                    key = tuple(v_ch[:8])
                    if key not in top_bank or v_e < top_bank[key][0]:
                        top_bank[key] = (v_e, int(round(v_ov)), int(round(v_cu)), v_ch)

        # PAWS dynamic cell weights
        viol = (cov - 1.0).abs() > 0.5
        cell_w = torch.where(viol, (cell_w + 0.25).clamp(max=4.0), cell_w * 0.92 + 0.08)

        # Parallel Tempering Replica Exchange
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
        "best_E": best_E, "best_ov": best_ov, "best_cuts": best_cuts,
        "best_choice": best_choice,
        "top_replicas": [(ov, cu, ch) for _, ov, cu, ch in top_list],
        "elapsed": time.time() - t0,
        "swap_hits": swap_hits,
    }


if __name__ == "__main__":
    import json
    # Benchmark v3 on div_13x9_g1166 in mode=2 (reflex-2 T/Z/U shapes unlocked!) + 2-area swaps!
    r = [1, 1, 2, 1, 4, 7, 2, 3, 5, 4, 1, 2, 2]
    c = [2, 3, 1, 7, 6, 5, 4, 5, 2]
    H, W = len(r), len(c)
    polys2 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
    print(f"div_13x9_g1166 mode=2 max_c2=5: n_p={len(polys2):,}, L_min={compute_min_L(polys2)}", flush=True)
    _ = gpu_euler_walksat_v3(H, W, r, c, polys2, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)
    res = gpu_euler_walksat_v3(H, W, r, c, polys2, target_cuts=21, batch_size=4096, n_sweeps=200, seed=42, cut_weight=7.0, swap_every=4)
    moves = 4096 * 200 * 49
    print(f"GPU v3 [4096x200, mode=2, 2-swaps]: best_E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']}) in {res['elapsed']:.2f}s ({moves/res['elapsed']:,.0f} moves/s, swap_hits={res['swap_hits']:,})!", flush=True)

    # Also test warm-start mapping from 22-cut champion to a 1-strip mutated child!
    p22 = os.path.join(REPO, "solutions", "22_cuts", "sol22_1_12x9_1H2V_ca36247c73c1.json")
    d22 = json.load(open(p22))
    ps_p = enumerate_polys_zs(d22["H"], d22["W"], d22["r"], d22["c"], mode=2, max_c2_cells=5)
    by_c = {tuple(sorted(p[0])): k for k, p in enumerate(ps_p)}
    ch_p = [by_c[tuple(sorted(x["cells"]))] for x in d22["polys"]]
    t_m0 = time.time()
    mapped = map_parent_choice_to_child(d22["H"], d22["W"], d22["r"], d22["c"], ps_p, ch_p, H, W, r, c, polys2)
    print(f"Warm-start map 12x9 -> 13x9 in {(time.time()-t_m0)*1000:.1f}ms (len={len(mapped)})!", flush=True)
    res_w = gpu_euler_walksat_v3(H, W, r, c, polys2, target_cuts=21, batch_size=4096, n_sweeps=200, seed=42, cut_weight=7.0, swap_every=4, warm_choice=mapped)
    print(f"GPU v3 WARM-STARTED: best_E={res_w['best_E']:.1f} (ov={res_w['best_ov']}, cu={res_w['best_cuts']}) in {res_w['elapsed']:.2f}s (swap_hits={res_w['swap_hits']:,})!", flush=True)
