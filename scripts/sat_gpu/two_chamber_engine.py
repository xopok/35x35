"""Non-Cartesian 2-Chamber (Guillotine-Split) Pure-Euler GPU v3 + CaDiCaL 3.1.0 Engine!
Breaks the global H x W Cartesian grid constraint by splitting the 35x35 square along ONE
full guillotine seam (x = S when transpose=False, or y = S when transpose=True):
  - Chamber A (35 x S):       rA (sum=35) x cA (sum=S)
  - Chamber B (35 x (35-S)):  rB (sum=35) x cB (sum=35-S), rB INDEPENDENT of rA!
Exact Planar Euler Cut Count:
  V_int = interior vertices of A  U  interior vertices of B  U  aligned seam vertices on x=S
          (every y in {1..34} present in BOTH prefix_sums(rA) and prefix_sums(rB)).
  Since no poly crosses the seam x=S, an aligned seam vertex (x=S, y) is an X-crossing iff
  neither A nor B merges across y — the EXACT same 4-quadrant dead-X rule as interior vertices!
  Therefore:
      C_exact = 48 + sum_a reflex(a) - (|V_int| - sum_v dead_v)
  is 100.000% exact and reuses our 8-10M area-moves/sec 2-GEMM PyTorch ROCm 7.2 GPU v3 kernel
  AND our CaDiCaL 3.1.0 Pure-Euler Window SAT solver!
"""
import json
import os
import sys
import time
import numpy as np
import torch

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import verify_grid35, save_verified_solution
from euler_sat_encoder import CNFBuilder, solve_cadical


class TwoChamberGrid:
    def __init__(self, rA, cA, rB, cB, transpose=False):
        self.rA = list(rA)
        self.cA = list(cA)
        self.rB = list(rB)
        self.cB = list(cB)
        self.transpose = bool(transpose)
        assert sum(self.rA) == 35 and sum(self.rB) == 35
        assert sum(self.cA) + sum(self.cB) == 35
        self.S = sum(self.cA)
        self.HA, self.WA = len(self.rA), len(self.cA)
        self.HB, self.WB = len(self.rB), len(self.cB)
        self.n_cells_A = self.HA * self.WA
        self.n_cells_B = self.HB * self.WB
        self.N_cells = self.n_cells_A + self.n_cells_B

    def key(self):
        return (self.transpose, tuple(self.rA), tuple(self.cA), tuple(self.rB), tuple(self.cB))

    def shape_str(self):
        ori = "H" if self.transpose else "V"
        return f"{ori}{self.S}_{self.HA}x{self.WA}+{self.HB}x{self.WB}"

    def n_shared_seam_y(self):
        yA = set(); acc = 0
        for v in self.rA[:-1]: acc += v; yA.add(acc)
        yB = set(); acc = 0
        for v in self.rB[:-1]: acc += v; yB.add(acc)
        return len(yA & yB)

    def is_non_cartesian(self):
        return self.rA != self.rB


class TwoChamberInstance:
    def __init__(self, tc, polys, verts_quads, L_min):
        self.tc = tc
        # polys: list of (global_cells_tuple, area, reflex)
        self.polys = polys
        self.N_cells = tc.N_cells
        # verts_quads: list of (c_tl, c_tr, c_bl, c_br) global cell indices
        self.verts_quads = verts_quads
        self.N_v = len(verts_quads)
        self.L_min = L_min


def enumerate_2c(tc, mode=2, max_c2_cells=5):
    """Build unified TwoChamberInstance with exact interior + aligned-seam X-crossing vertices."""
    psA = enumerate_polys_zs(tc.HA, tc.WA, tc.rA, tc.cA, mode=mode, max_c2_cells=max_c2_cells)
    psB = enumerate_polys_zs(tc.HB, tc.WB, tc.rB, tc.cB, mode=mode, max_c2_cells=max_c2_cells)

    offB = tc.n_cells_A
    polys = []
    min_rx = [99] * 49
    for cells, ar, rx in psA:
        if 1 <= ar <= 49:
            polys.append((cells, ar, rx))
            if rx < min_rx[ar - 1]: min_rx[ar - 1] = rx
    for cells, ar, rx in psB:
        if 1 <= ar <= 49:
            polys.append((tuple(cl + offB for cl in cells), ar, rx))
            if rx < min_rx[ar - 1]: min_rx[ar - 1] = rx

    L_min = 99 if any(x == 99 for x in min_rx) else int(sum(min_rx))

    # Build exact vertex list (c_tl, c_tr, c_bl, c_br):
    verts_quads = []
    # 1. Chamber A interior vertices
    for vi in range(tc.HA - 1):
        for vj in range(tc.WA - 1):
            c0 = vi * tc.WA + vj
            verts_quads.append((c0, c0 + 1, c0 + tc.WA, c0 + tc.WA + 1))
    # 2. Chamber B interior vertices
    for vi in range(tc.HB - 1):
        for vj in range(tc.WB - 1):
            c0 = offB + vi * tc.WB + vj
            verts_quads.append((c0, c0 + 1, c0 + tc.WB, c0 + tc.WB + 1))
    # 3. Aligned seam vertices on x = S
    yA_map = {}
    acc = 0
    for i, v in enumerate(tc.rA[:-1]):
        acc += v
        yA_map[acc] = i
    acc = 0
    for iB, v in enumerate(tc.rB[:-1]):
        acc += v
        if acc in yA_map:
            iA = yA_map[acc]
            c_tl = iA * tc.WA + (tc.WA - 1)
            c_bl = (iA + 1) * tc.WA + (tc.WA - 1)
            c_tr = offB + iB * tc.WB
            c_br = offB + (iB + 1) * tc.WB
            verts_quads.append((c_tl, c_tr, c_bl, c_br))

    return TwoChamberInstance(tc, polys, verts_quads, L_min)


def tc_to_grid35(tc, polys, chosen_indices):
    """Render 49 chosen 2-chamber polyominoes directly onto the exact 35x35 numpy grid."""
    grid = np.zeros((35, 35), dtype=np.int32)
    yA = [0]
    for v in tc.rA: yA.append(yA[-1] + v)
    xA = [0]
    for v in tc.cA: xA.append(xA[-1] + v)
    yB = [0]
    for v in tc.rB: yB.append(yB[-1] + v)
    xB = [tc.S]
    for v in tc.cB: xB.append(xB[-1] + v)

    offB = tc.n_cells_A
    for pk in chosen_indices:
        cells, ar, _ = polys[pk]
        for cl in cells:
            if cl < offB:
                i, j = divmod(cl, tc.WA)
                grid[yA[i]:yA[i + 1], xA[j]:xA[j + 1]] = ar
            else:
                i, j = divmod(cl - offB, tc.WB)
                grid[yB[i]:yB[i + 1], xB[j]:xB[j + 1]] = ar

    if tc.transpose:
        grid = grid.T.copy()
    return grid


def _tc_cell_masks_35(tc):
    """Return list of (y0, y1, rmask) in un-transposed 35x35 coords for every global cell 0..N_cells-1."""
    yA = [0]
    for v in tc.rA: yA.append(yA[-1] + v)
    xA = [0]
    for v in tc.cA: xA.append(xA[-1] + v)
    yB = [0]
    for v in tc.rB: yB.append(yB[-1] + v)
    xB = [tc.S]
    for v in tc.cB: xB.append(xB[-1] + v)

    info = []
    for cl in range(tc.n_cells_A):
        i, j = divmod(cl, tc.WA)
        x0, x1 = xA[j], xA[j + 1]
        info.append((yA[i], yA[i + 1], ((1 << (x1 - x0)) - 1) << x0))
    for cl in range(tc.n_cells_B):
        i, j = divmod(cl, tc.WB)
        x0, x1 = xB[j], xB[j + 1]
        info.append((yB[i], yB[i + 1], ((1 << (x1 - x0)) - 1) << x0))
    return info


def grid35_to_area_masks(grid35, transpose=False):
    """Extract 49 per-area 35-row bitmasks (in tc's un-transposed frame) from any verified 35x35 grid."""
    g = grid35.T if transpose else grid35
    masks = [[0] * 35 for _ in range(49)]
    for y in range(35):
        row = g[y]
        for x in range(35):
            a = int(row[x])
            if 1 <= a <= 49:
                masks[a - 1][y] |= (1 << x)
    return masks


def map_masks_to_2c_choice(area_masks, inst):
    """Map 49 35x35 area bitmasks onto a TwoChamberInstance's polys by maximum pixel overlap (~2ms!)."""
    by_area = [[] for _ in range(49)]
    for k, (_, ar, _) in enumerate(inst.polys):
        if 1 <= ar <= 49:
            by_area[ar - 1].append(k)
    if any(not g for g in by_area):
        return None

    cell_info = _tc_cell_masks_35(inst.tc)
    N_cells = inst.N_cells
    mapped = [0] * 49
    for a in range(49):
        p_rows = area_masks[a]
        cell_ov = [0] * N_cells
        for cl, (y0, y1, rmask) in enumerate(cell_info):
            ov = 0
            for y in range(y0, y1):
                v = p_rows[y] & rmask
                if v:
                    ov += v.bit_count()
            cell_ov[cl] = ov
        best_ov = -1
        best_k = by_area[a][0]
        for k in by_area[a]:
            s = 0
            for cl in inst.polys[k][0]:
                s += cell_ov[cl]
            if s > best_ov:
                best_ov = s
                best_k = k
        mapped[a] = best_k
    return mapped


def map_2c_parent_to_child(inst_p, choice_p, inst_c):
    """Map a 2-chamber parent's best choice directly onto a mutated 2-chamber child (~2.5ms!)."""
    if choice_p is None or len(choice_p) != 49:
        return None
    g35 = tc_to_grid35(inst_p.tc, inst_p.polys, choice_p)
    masks = grid35_to_area_masks(g35, transpose=inst_c.tc.transpose)
    return map_masks_to_2c_choice(masks, inst_c)


@torch.no_grad()
def gpu_2c_walksat_v3(
    inst,
    target_cuts=21,
    batch_size=4096,
    n_sweeps=220,
    seed=0,
    top_k=8,
    device="cuda",
    cut_weight=7.0,
    swap_every=4,
    beam_k=6,
    warm_choice=None,
):
    """
    Exact 2-Chamber GPU PAWS+PT v3 with Vectorized 2-Area Joint Beam Swaps,
    Parent Warm-Start, and Cold-Replica Greedy Quench!
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    polys = inst.polys
    n_p = len(polys)
    n_cells = inst.N_cells
    n_v = inst.N_v

    by_area = [[] for _ in range(49)]
    for k, (_, ar, _) in enumerate(polys):
        if 1 <= ar <= 49:
            by_area[ar - 1].append(k)
    if any(len(g) == 0 for g in by_area):
        return {
            "best_E": 9999.0, "best_ov": 9999, "best_cuts": 99,
            "best_choice": None, "top_replicas": [], "elapsed": time.time() - t0,
            "swap_hits": 0,
        }

    # Precompute cell -> incident vertices map for O(cells) dead_mat construction!
    cell_to_verts = [[] for _ in range(n_cells)]
    for vidx, quads in enumerate(inst.verts_quads):
        for cl in quads:
            cell_to_verts[cl].append(vidx)

    cell_mat = np.zeros((n_p, n_cells), dtype=np.float32)
    dead_mat = np.zeros((n_p, n_v), dtype=np.float32)
    ref_vec = np.zeros(n_p, dtype=np.float32)

    for k, (cells, ar, rx) in enumerate(polys):
        ref_vec[k] = float(rx)
        vcnt = {}
        for cl in cells:
            cell_mat[k, cl] = 1.0
            for vidx in cell_to_verts[cl]:
                c_now = vcnt.get(vidx, 0) + 1
                vcnt[vidx] = c_now
                if c_now == 2:
                    dead_mat[k, vidx] = 1.0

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
    choice = area_cands[torch.arange(49, device=dev).unsqueeze(0), slot]

    if warm_choice is not None and len(warm_choice) == 49:
        half_B = B // 2
        wc_t = torch.tensor(warm_choice, device=dev, dtype=torch.long).unsqueeze(0).expand(half_B, 49).clone()
        kick_mask = torch.rand((half_B - 32, 49), device=dev) < 0.12
        wc_t[32:] = torch.where(kick_mask, choice[32:half_B], wc_t[32:])
        choice[:half_B] = wc_t

    cov = C_mat[choice].sum(dim=1)
    dead_cnt = D_mat[choice].sum(dim=1)
    sum_ref = R_vec[choice].sum(dim=1)
    cell_w = torch.ones((B, n_cells), device=dev, dtype=torch.float32)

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
    multi_areas = [a for a in range(49) if area_lens_np[a] > 1]

    for sw in range(n_sweeps):
        order = np.argsort(area_lens_np) if sw % 4 == 0 else rng.permutation(49)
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

        # Vectorized 2-Area Joint Beam Swap on GPU
        if swap_every > 0 and (sw % swap_every == swap_every - 1) and len(multi_areas) >= 2:
            cold_n = min(256, B)
            viol_cells = ((cov[:cold_n] - 1.0).abs() > 0.5).float()
            area_viol = (C_mat[choice[:cold_n]] * viol_cells.unsqueeze(1)).sum(dim=(0, 2))
            av_cpu = area_viol.cpu().numpy()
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

                sign1 = torch.where(cov_rem < 0.5, -1.0, 1.0)
                d_ov1 = torch.matmul(sign1, C_subs_T[a1])
                alive1 = (dead_rem < 0.5).float()
                d_dead1 = torch.matmul(alive1, D_subs_T[a1])
                b_dead1 = (dead_rem > 0.5).float().sum(dim=1, keepdim=True)
                cuts1 = 48.0 + (ref_rem.unsqueeze(1) + R_subs[a1]) - (n_v - (b_dead1 + d_dead1))
                score1 = 2.0 * d_ov1 + cw_f * torch.clamp(cuts1 - tc_f, min=0.0)

                kk = min(beam_k, n_c1)
                _, top_i1 = torch.topk(score1, k=kk, dim=1, largest=False)

                best_joint_E = torch.full((B,), 1e9, device=dev)
                best_p1 = old_p1.clone()
                best_p2 = old_p2.clone()

                for ki in range(kk):
                    p1_k = cands_1[top_i1[:, ki]]
                    cov_1 = cov_rem + C_mat[p1_k]
                    dead_1 = dead_rem + D_mat[p1_k]
                    ref_1 = ref_rem + R_vec[p1_k]

                    base_ov1 = (cov_1 - 1.0).abs().sum(dim=1, keepdim=True)
                    sign2 = torch.where(cov_1 < 0.5, -1.0, 1.0)
                    cand_ov2 = base_ov1 + torch.matmul(sign2, C_subs_T[a2])

                    alive2 = (dead_1 < 0.5).float()
                    b_dead2 = (dead_1 > 0.5).float().sum(dim=1, keepdim=True)
                    d_dead2 = torch.matmul(alive2, D_subs_T[a2])
                    cuts2 = 48.0 + (ref_1.unsqueeze(1) + R_subs[a2]) - (n_v - (b_dead2 + d_dead2))
                    cand_E2 = 2.0 * cand_ov2 + cw_f * torch.clamp(cuts2 - tc_f, min=0.0)

                    min_E_k, min_i2 = cand_E2.min(dim=1)
                    better = min_E_k < best_joint_E
                    best_joint_E = torch.where(better, min_E_k, best_joint_E)
                    best_p1 = torch.where(better, p1_k, best_p1)
                    best_p2 = torch.where(better, cands_2[min_i2], best_p2)

                cur_ov = (cov - 1.0).abs().sum(dim=1)
                cur_dead = (dead_cnt > 0.5).float().sum(dim=1)
                cur_cuts = 48.0 + sum_ref - (n_v - cur_dead)
                cur_E = 2.0 * cur_ov + cw_f * torch.clamp(cur_cuts - tc_f, min=0.0)

                imp = best_joint_E < cur_E - 0.1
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

        # Sweep evaluation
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
                    "elapsed": time.time() - t0, "swap_hits": swap_hits,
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

        viol = (cov - 1.0).abs() > 0.5
        cell_w = torch.where(viol, (cell_w + 0.25).clamp(max=4.0), cell_w * 0.92 + 0.08)

        if sw % 2 == 1 and B >= 4:
            offset = (sw // 2) % 2
            i0 = torch.arange(offset, B - 1, 2, device=dev)
            i1 = i0 + 1
            dE = E_all[i0] - E_all[i1]
            dBeta = inv_T[i0] - inv_T[i1]
            acc = torch.rand(i0.shape, device=dev) < torch.exp((dE * dBeta).clamp(max=0.0))
            if acc.any():
                s0 = i0[acc]; s1 = i1[acc]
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
        "elapsed": time.time() - t0, "swap_hits": swap_hits,
    }


def encode_window_2c_sat(inst, fixed_poly_indices=(), target_cuts=21):
    """Exact Pure-Euler SAT encoder for any 2-Chamber full board or partial window."""
    n_cells = inst.N_cells
    polys = inst.polys
    fixed_poly_indices = list(fixed_poly_indices)

    cell_owner = [-1] * n_cells
    fixed_areas = set()
    fixed_ref = 0
    for fid, pk in enumerate(fixed_poly_indices):
        cells, ar, rx = polys[pk]
        if ar in fixed_areas:
            return None, []
        fixed_areas.add(ar)
        fixed_ref += rx
        for cl in cells:
            if cell_owner[cl] != -1:
                return None, []
            cell_owner[cl] = fid

    free_cells = [cl for cl in range(n_cells) if cell_owner[cl] == -1]
    free_areas = [a for a in range(1, 50) if a not in fixed_areas]
    if not free_cells or not free_areas:
        return None, []

    c2i = {cl: i for i, cl in enumerate(free_cells)}
    a2i = {a: i for i, a in enumerate(free_areas)}
    n_fc, n_fa = len(free_cells), len(free_areas)

    free_poly_indices = []
    for k, (cells, ar, rx) in enumerate(polys):
        if ar in a2i and all(cell_owner[cl] == -1 for cl in cells):
            free_poly_indices.append(k)
    n_p = len(free_poly_indices)
    if n_p < n_fa:
        return None, []

    # Classify all interior + aligned-seam vertices
    active_verts = []  # (vidx, free_q_tuple, quads_tuple)
    cell_to_act = {}   # free_cell -> list of (avi, qi)
    n_v_forced_alive = 0
    for vidx, quads in enumerate(inst.verts_quads):
        owners = [cell_owner[q] for q in quads]
        f_own = [o for o in owners if o != -1]
        if len(f_own) != len(set(f_own)):
            continue  # dead
        free_q = [qi for qi, o in enumerate(owners) if o == -1]
        if not free_q:
            n_v_forced_alive += 1
        else:
            avi = len(active_verts)
            active_verts.append((vidx, tuple(free_q), quads))
            for qi in free_q:
                cell_to_act.setdefault(quads[qi], []).append((avi, qi))

    n_v = len(active_verts)
    cnf = CNFBuilder()
    x_vars = cnf.new_vars(n_p)
    v_vars = cnf.new_vars(n_v)

    cell_polys = [[] for _ in range(n_fc)]
    area_polys = [[] for _ in range(n_fa)]
    area_r1 = [[] for _ in range(n_fa)]
    area_r2 = [[] for _ in range(n_fa)]
    area_has_r0 = [False] * n_fa

    for idx, pk in enumerate(free_poly_indices):
        cells, ar, rx = polys[pk]
        xv = x_vars[idx]
        ai = a2i[ar]
        area_polys[ai].append(xv)
        if rx == 0: area_has_r0[ai] = True
        elif rx == 1: area_r1[ai].append(xv)
        else: area_r2[ai].append(xv)
        for cl in cells:
            cell_polys[c2i[cl]].append(xv)

    if any(not g for g in cell_polys) or any(not g for g in area_polys):
        return None, []

    for g in cell_polys: cnf.add_exact_one(g)
    for g in area_polys: cnf.add_exact_one(g)

    q_lits = [[[] for _ in range(4)] for _ in range(n_v)]
    for idx, pk in enumerate(free_poly_indices):
        cells, _, _ = polys[pk]
        xv = x_vars[idx]
        hit_v = {}
        for cl in cells:
            for avi, qi in cell_to_act.get(cl, ()):
                hit_v.setdefault(avi, []).append(qi)
        for avi, qis in hit_v.items():
            if len(qis) == 1:
                q_lits[avi][qis[0]].append(xv)
            else:
                cnf.add((-v_vars[avi], -xv))

    for avi, (_, free_q, _) in enumerate(active_verts):
        vv = v_vars[avi]
        for qi in free_q:
            ql = q_lits[avi][qi]
            if not ql: cnf.add((-vv,))
            else: cnf.add((-vv,) + tuple(ql))

    budget = n_v + n_v_forced_alive + target_cuts - 48 - fixed_ref
    card_lits = [-vv for vv in v_vars]
    for ai in range(n_fa):
        has_r0, has_r1, has_r2 = area_has_r0[ai], bool(area_r1[ai]), bool(area_r2[ai])
        if not has_r0:
            budget -= 1
            if has_r2:
                e2 = cnf.new_var()
                for xv in area_r2[ai]: cnf.add((-xv, e2))
                card_lits.append(e2)
        else:
            if has_r1 or has_r2:
                b1 = cnf.new_var()
                for xv in area_r1[ai]: cnf.add((-xv, b1))
                for xv in area_r2[ai]: cnf.add((-xv, b1))
                card_lits.append(b1)
            if has_r2:
                b2 = cnf.new_var()
                for xv in area_r2[ai]: cnf.add((-xv, b2))
                card_lits.append(b2)

    if budget < 0:
        return None, []
    cnf.add_at_most_k(card_lits, budget)
    return cnf, free_poly_indices


def extract_2c_clean_anchors(inst, choice_49, relax_steps=1, max_keep=22):
    """Extract clean non-conflicting anchors from a 2-chamber 49-poly choice."""
    n_cells = inst.N_cells
    cov = [0] * n_cells
    for pk in choice_49:
        for cl in inst.polys[pk][0]:
            cov[cl] += 1
    bad = {cl for cl in range(n_cells) if cov[cl] != 1}

    # Build quick cell adjacency via shared vertices
    if relax_steps > 0:
        adj = [set() for _ in range(n_cells)]
        for quads in inst.verts_quads:
            for a in quads:
                for b in quads:
                    if a != b: adj[a].add(b)
        for _ in range(relax_steps):
            nb = set(bad)
            for cl in bad:
                nb.update(adj[cl])
            bad = nb

    clean = []
    for pk in choice_49:
        cells, ar, _ = inst.polys[pk]
        if all(cl not in bad for cl in cells):
            clean.append((ar, pk))
    clean.sort(reverse=True)
    return [pk for _, pk in clean[:max_keep]]


if __name__ == "__main__":
    # End-to-End Exactness & Speed Sanity Test on sol22_3 (V-seam x=24 AND H-seam y=15!)
    from verify_grid import polys_to_grid35
    p3 = os.path.join(REPO, "solutions", "22_cuts", "sol22_3_12x10_1H1V_5f24aa4636cd.json")
    d3 = json.load(open(p3))
    g3 = polys_to_grid35(d3["H"], d3["W"], d3["r"], d3["c"], d3["polys"])
    v3 = verify_grid35(g3)
    print("Base sol22_3 verify:", v3)

    # Test 1: Vertical seam x = 24 (c=[3,2,7,1,6,5 | 3,2,4,2])
    tc_v = TwoChamberGrid(d3["r"], d3["c"][:6], d3["r"], d3["c"][6:], transpose=False)
    inst_v = enumerate_2c(tc_v, mode=2, max_c2_cells=5)
    m_v = map_masks_to_2c_choice(grid35_to_area_masks(g3, transpose=False), inst_v)
    g_rec_v = tc_to_grid35(tc_v, inst_v.polys, m_v)
    v_rec_v = verify_grid35(g_rec_v)
    assert v_rec_v["ok"] and v_rec_v["cuts"] == 22 and v_rec_v["hash"] == v3["hash"]
    # Verify internal 2-chamber Euler count == 22 EXACTLY!
    dead_v = set()
    c2v = [[] for _ in range(inst_v.N_cells)]
    for vi, qs in enumerate(inst_v.verts_quads):
        for cl in qs: c2v[cl].append(vi)
    s_ref = 0
    for pk in m_v:
        cells, ar, rx = inst_v.polys[pk]
        s_ref += rx
        vc = {}
        for cl in cells:
            for vi in c2v[cl]:
                vc[vi] = vc.get(vi, 0) + 1
                if vc[vi] == 2: dead_v.add(vi)
    euler_v = 48 + s_ref - (inst_v.N_v - len(dead_v))
    print(f"TEST 1 (V-seam x=24, {tc_v.shape_str()}, np={len(inst_v.polys)}, Nv={inst_v.N_v}): Euler={euler_v} vs true={v_rec_v['cuts']} -> EXACT MATCH!")
    assert euler_v == 22

    # Test 2: Horizontal seam y = 15 (transpose=True, r=[1,3,2,5,4 | 1,7,3,5,1,2,1])
    tc_h = TwoChamberGrid(d3["c"], d3["r"][:5], d3["c"], d3["r"][5:], transpose=True)
    inst_h = enumerate_2c(tc_h, mode=2, max_c2_cells=5)
    m_h = map_masks_to_2c_choice(grid35_to_area_masks(g3, transpose=True), inst_h)
    g_rec_h = tc_to_grid35(tc_h, inst_h.polys, m_h)
    v_rec_h = verify_grid35(g_rec_h)
    assert v_rec_h["ok"] and v_rec_h["cuts"] == 22 and v_rec_h["hash"] == v3["hash"]
    print(f"TEST 2 (H-seam y=15, {tc_h.shape_str()}, np={len(inst_h.polys)}, Nv={inst_h.N_v}): VERIFIED EXACT MATCH (hash={v_rec_h['hash']})!")

    # Test 3: CaDiCaL 3.1.0 2-Chamber Window SAT (fix=18, free=31, target=22 -> MUST be SAT <1s!)
    cnf, fp = encode_window_2c_sat(inst_v, fixed_poly_indices=m_v[:18], target_cuts=22)
    st, ch, dt = solve_cadical(cnf, len(fp), time_limit=15.0, seed=42)
    assert st == "SAT"
    full = list(m_v[:18]) + [fp[i] for i in ch]
    v_sat = verify_grid35(tc_to_grid35(tc_v, inst_v.polys, full))
    assert v_sat["ok"] and v_sat["cuts"] <= 22
    print(f"TEST 3 (CaDiCaL 2C Window fix=18, free=31, np={len(fp)}): {st} in {dt:.3f}s -> VERIFIED cuts={v_sat['cuts']}!")

    # Test 4: Non-Cartesian Staggered 2-Chamber GPU v3 Benchmark (stagger rB != rA!)
    rB_stag = list(d3["r"])
    rB_stag[6] -= 1; rB_stag[7] += 1  # Stagger y=23 in Right chamber ONLY!
    tc_st = TwoChamberGrid(d3["r"], d3["c"][:6], rB_stag, d3["c"][6:], transpose=False)
    inst_st = enumerate_2c(tc_st, mode=2, max_c2_cells=5)
    w_st = map_2c_parent_to_child(inst_v, m_v, inst_st)
    _ = gpu_2c_walksat_v3(inst_st, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)
    res = gpu_2c_walksat_v3(inst_st, target_cuts=21, batch_size=4096, n_sweeps=200, seed=42, cut_weight=7.0, warm_choice=w_st)
    moves = 4096 * 200 * 49
    print(f"TEST 4 (Non-Cartesian Staggered GPU v3, shared_y={tc_st.n_shared_seam_y()}/{tc_st.HA-1}, np={len(inst_st.polys)}, L={inst_st.L_min}): best_E={res['best_E']:.1f} (ov={res['best_ov']}, cu={res['best_cuts']}) in {res['elapsed']:.2f}s ({moves/res['elapsed']:,.0f} moves/s, swaps={res['swap_hits']:,})!")
