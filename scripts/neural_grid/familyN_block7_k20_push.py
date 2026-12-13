"""Block 7 (90 min): Focused K <= 20 Assault + 21-Cut Harvest on Neural Family N!
  Stage A (0..35m): Warm-started GPU v3 (mode=2, B=4096 x 220, target_cuts=20, cut_weight=5.5)
                    across all 4 K=21 champions + 1-strip merges (11x10, 12x9), shifts/swaps (12x10),
                    1-strip splits (12x11, 13x10), 1-merge+1-split (11x11, 13x9), and remaining
                    Family-N L<=8 neighbors. Saves ALL new K<=21 hits; exits early ONLY on K<=20!
  Stage B (35..65m): 32-Core Sinz-Free Exact mode=2 CaDiCaL (ZERO anchors):
                    - 0H+0V on 12x10, 13x9, 11x11  => EXACT K <= 20!
                    - s<=1  on 12x9, 11x10         => EXACT K <= 20!
                    - 0H+0V on 12x11, 13x10        => EXACT 0-split K <= 21!
  Stage C (65..90m): Topology-First v2 (21 -> 20 Delete+Extend surgeries + K=20 -> K=20 Multi-Op
                    Basin-Hopping + exact 2/3-coord GPU endgame) starting from ALL verified K=21 champions!
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
FAMN22_HITS = os.path.join(NEURAL_DIR, "patternboost_v1", "hits")
FAMN21_HITS = os.path.join(NEURAL_DIR, "familyN_block6", "hits")
OUT_DIR = os.path.join(NEURAL_DIR, "familyN_block7")
CHAMP_DIR = os.path.join(OUT_DIR, "hits")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, TOPO_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, grid35_to_induced, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L, map_parent_choice_to_child
from zs00_gpu_engine import prove_or_solve_0H0V_grid
from s1_sinzfree_sat import solve_s1_full_grid
from floorplan_extract import extract_floorplan, rasterize_floorplan
from hunt_21_topofirst import count_reflex_corners, topo_signature, generate_delete_extend_surgeries
from topofirst_v2_engine import (
    gpu_solve_coords_v2,
    op_retract_and_extend,
    op_l_corner_flips,
    op_delete_and_new_split,
    op_i_to_h_wall_rotations,
)

TOTAL_BUDGET_S = 5400.0   # 90 minutes
STAGE_A_END_S = 2100.0    # 0..35m: GPU v3 mode=2 K<=20 assault + K=21 harvest
STAGE_B_END_S = 3900.0    # 35..65m: Sinz-free exact mode=2 CaDiCaL for K<=20 & 0H+0V K<=21
# 65..90m: Stage C Topology-First v2 (21 -> 20 surgeries + K=20 -> 20 basin-hopping)


def d4_hash(grid):
    best = None
    g = np.asarray(grid, dtype=np.int32)
    for k in range(4):
        gr = np.rot90(g, k)
        for cand in (gr, np.fliplr(gr)):
            h = hashlib.sha1(np.ascontiguousarray(cand).tobytes()).hexdigest()[:12]
            if best is None or h < best:
                best = h
    return best


def load_existing_d4():
    s = set()
    for pat in (
        os.path.join(REPO, "solutions/22_cuts/*.json"),
        os.path.join(FAMN22_HITS, "*.json"),
        os.path.join(FAMN21_HITS, "*.json"),
        os.path.join(CHAMP_DIR, "*.json"),
    ):
        for p in glob.glob(pat):
            try:
                d = json.load(open(p))
                s.add(d4_hash(polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])))
            except Exception:
                pass
    return s


def norm_rc(r, c):
    r, c = list(r), list(c)
    if len(r) < len(c):
        r, c = c, r
    return len(r), len(c), r, c


def gkey(r, c):
    _, _, r, c = norm_rc(r, c)
    return tuple(min(r, r[::-1])), tuple(min(c, c[::-1]))


def check_hit(H, W, r, c, sol_polys, tag, seen_d4, stats, k21_list=None):
    g = polys_to_grid35(H, W, r, c, sol_polys) if not isinstance(sol_polys, np.ndarray) else sol_polys
    v = verify_grid35(g)
    if not v["ok"]:
        return None
    if v["cuts"] <= 22:
        dh = d4_hash(g)
        if dh not in seen_d4:
            seen_d4.add(dh)
            fp, _ = save_verified_solution(g, tag=tag, out_dir=CHAMP_DIR)
            Hi, Wi, ri, ci, pi = grid35_to_induced(g)
            if v["cuts"] <= 20:
                stats["new_20"] += 1
                print(
                    f"\n{'!'*76}\n"
                    f"!!! HISTORIC {v['cuts']}-CUT CHAMPION ({Hi}x{Wi}, {v['h_cuts']}H+{v['v_cuts']}V, "
                    f"{v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']}) !!!\n"
                    f"  Saved: {fp}\n  {v}\n{'!'*76}\n",
                    flush=True,
                )
                return v["cuts"]
            elif v["cuts"] == 21:
                stats["new_21"] += 1
                print(
                    f"\n  *** [NEW VERIFIED 21-CUT #{stats['new_21']}] {tag} "
                    f"({Hi}x{Wi}, {v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, "
                    f"X={v['X']}, L={v['L']}) r={ri} c={ci} ***\n",
                    flush=True,
                )
                if k21_list is not None:
                    k21_list.append({"H": Hi, "W": Wi, "r": ri, "c": ci, "polys": pi, "grid": g, "v": v, "d4": dh, "name": os.path.basename(fp)})
            else:
                stats["new_22"] += 1
                print(
                    f"  [NEW 22-CUT] {tag} ({Hi}x{Wi}, {v['h_cuts']}H+{v['v_cuts']}V, "
                    f"{v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']})",
                    flush=True,
                )
    return None


def load_champs_from_dir(dpath, max_cuts=22):
    out = []
    seen = set()
    for p in sorted(glob.glob(os.path.join(dpath, "*.json"))):
        d = json.load(open(p))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        dh = d4_hash(g)
        if dh in seen:
            continue
        seen.add(dh)
        v = verify_grid35(g)
        if not v["ok"] or v["cuts"] > max_cuts:
            continue
        H, W, r, c, polys = grid35_to_induced(g)
        out.append({"H": H, "W": W, "r": r, "c": c, "polys": polys, "grid": g, "v": v, "d4": dh, "name": os.path.basename(p)})
    return out


def save_summary(stats, t_start):
    stats["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT_DIR, "block7_summary.json"), "w") as f:
        json.dump(stats, f, indent=2)


def main():
    t_start = time.time()
    rng = random.Random(20261218)
    seen_d4 = load_existing_d4()
    print("=== BLOCK 7 (90m): FOCUSED K <= 20 ASSAULT + 21-CUT HARVEST ON NEURAL FAMILY N ===", flush=True)

    k21_champs = load_champs_from_dir(FAMN21_HITS, max_cuts=21)
    k22_champs = load_champs_from_dir(FAMN22_HITS, max_cuts=22)
    k22_champs.sort(key=lambda x: (x["v"]["L"], x["v"]["h_splits"] + x["v"]["v_splits"], -x["H"]))
    print(f"Loaded {len(k21_champs)} verified 21-cut seeds + {len(k22_champs)} Family-N 22-cut seeds.", flush=True)

    stats = {
        "stageA_grids": 0, "stageA_k20_ov2": 0, "stageA_k20_ov3": 0,
        "stageB_0h0v_k20_grids": 0, "stageB_0h0v_k20_unsat": 0,
        "stageB_s1_k20_grids": 0, "stageB_s1_k20_unsat": 0,
        "stageB_0h0v_k21_grids": 0, "stageB_0h0v_k21_unsat": 0,
        "stageC_topos": 0, "stageC_best_emd": 99, "stageC_emd2": 0, "stageC_emd4": 0,
        "new_20": 0, "new_21": 0, "new_22": 0, "elapsed_s": 0.0,
    }

    # =========================================================================
    # STAGE A (0..35m): GPU v3 mode=2 target_cuts=20 Assault + 21-Cut Harvest
    # =========================================================================
    print("\n--- STAGE A (0..35m): Warm-Started mode=2 GPU Search (target_cuts=20) on K=21 & Family-N Neighborhood ---", flush=True)
    cand_grids = []
    seen_gk = set()
    ALLOWED_DIMS = {(12, 10), (11, 10), (12, 9), (11, 11), (13, 9), (12, 11), (13, 10), (14, 9)}

    def add_cand(r, c, tag, prio, par_champ=None):
        H, W, r, c = norm_rc(r, c)
        if (H, W) not in ALLOWED_DIMS:
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
            return
        k = gkey(r, c)
        if k in seen_gk:
            return
        seen_gk.add(k)
        cand_grids.append({"H": H, "W": W, "r": r, "c": c, "tag": tag, "prio": prio, "par": par_champ})

    # Priority 0: K=21 champions themselves + all 1-strip merges (12x10 -> 11x10, 12x9) + all 1-strip shifts/swaps on 12x10!
    for ci, ch in enumerate(k21_champs):
        r, c = ch["r"], ch["c"]
        add_cand(r, c, f"k21_c{ci}", 0, ch)
        # 1-row merges (12x10 -> 11x10: h'+v'=19, s<=1 gives K=20!)
        for i in range(len(r) - 1):
            if r[i] + r[i + 1] <= 9:
                add_cand(r[:i] + [r[i] + r[i + 1]] + r[i + 2:], c, f"k21c{ci}_rm{i}", 0, ch)
        # 1-col merges (12x10 -> 12x9: h'+v'=19, s<=1 gives K=20!)
        for j in range(len(c) - 1):
            if c[j] + c[j + 1] <= 9:
                add_cand(r, c[:j] + [c[j] + c[j + 1]] + c[j + 2:], f"k21c{ci}_cm{j}", 0, ch)
        # Adjacent shifts & swaps on r and c (12x10 -> 12x10: 0H+0V gives K=20, 0H+1V gives K=21!)
        for i in range(len(r) - 1):
            if r[i] != r[i + 1]:
                rr = list(r); rr[i], rr[i + 1] = rr[i + 1], rr[i]
                add_cand(rr, c, f"k21c{ci}_rsw{i}", 0, ch)
            if r[i] > 1 and r[i + 1] < 9:
                rr = list(r); rr[i] -= 1; rr[i + 1] += 1
                add_cand(rr, c, f"k21c{ci}_rsh{i}p", 0, ch)
            if r[i] < 9 and r[i + 1] > 1:
                rr = list(r); rr[i] += 1; rr[i + 1] -= 1
                add_cand(rr, c, f"k21c{ci}_rsh{i}m", 0, ch)
        for j in range(len(c) - 1):
            if c[j] != c[j + 1]:
                cc = list(c); cc[j], cc[j + 1] = cc[j + 1], cc[j]
                add_cand(r, cc, f"k21c{ci}_csw{j}", 0, ch)
            if c[j] > 1 and c[j + 1] < 9:
                cc = list(c); cc[j] -= 1; cc[j + 1] += 1
                add_cand(r, cc, f"k21c{ci}_csh{j}p", 0, ch)
            if c[j] < 9 and c[j + 1] > 1:
                cc = list(c); cc[j] += 1; cc[j + 1] -= 1
                add_cand(r, cc, f"k21c{ci}_csh{j}m", 0, ch)

    # Priority 1: 1-strip splits of K=21 (12x10 -> 12x11, 13x10: can drop a line to K=20 or hit 0H+0V K=21!)
    # AND 1-merge+1-split (12x10 -> 11x11, 13x9: h'+v'=20, 0H+0V gives K=20!)
    for ci, ch in enumerate(k21_champs[:2]):
        r, c = ch["r"], ch["c"]
        for j in range(len(c)):
            if c[j] >= 2:
                for a in range(1, c[j]):
                    add_cand(r, c[:j] + [a, c[j] - a] + c[j + 1:], f"k21c{ci}_cs{j}_{a}", 1, ch)
        for i in range(len(r)):
            if r[i] >= 2:
                for a in range(1, r[i]):
                    add_cand(r[:i] + [a, r[i] - a] + r[i + 1:], c, f"k21c{ci}_rs{i}_{a}", 1, ch)
        # 12x10 -> 11x11 (row merge + col split)
        for i in range(len(r) - 1):
            if r[i] + r[i + 1] <= 9:
                rr = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
                for j in range(len(c)):
                    if c[j] >= 3:
                        for a in (1, 2, c[j] // 2):
                            if 1 <= a < c[j]:
                                add_cand(rr, c[:j] + [a, c[j] - a] + c[j + 1:], f"k21c{ci}_11x11_{i}_{j}_{a}", 1, ch)
        # 12x10 -> 13x9 (col merge + row split)
        for j in range(len(c) - 1):
            if c[j] + c[j + 1] <= 9:
                cc = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
                for i in range(len(r)):
                    if r[i] >= 3:
                        for a in (1, 2, r[i] // 2):
                            if 1 <= a < r[i]:
                                add_cand(r[:i] + [a, r[i] - a] + r[i + 1:], cc, f"k21c{ci}_13x9_{j}_{i}_{a}", 1, ch)

    # Priority 2: Remaining L=7 / L=8 Family-N 22-cut neighbors (skipped after early Block 6 exit!)
    for ci, ch in enumerate(k22_champs):
        if ch["v"]["L"] > 8:
            continue
        r, c = ch["r"], ch["c"]
        for i in range(len(r)):
            if r[i] >= 2:
                for a in range(1, r[i]):
                    add_cand(r[:i] + [a, r[i] - a] + r[i + 1:], c, f"f22c{ci}_rs{i}_{a}", 2, ch)
        for j in range(len(c)):
            if c[j] >= 2:
                for a in range(1, c[j]):
                    add_cand(r, c[:j] + [a, c[j] - a] + c[j + 1:], f"f22c{ci}_cs{j}_{a}", 2, ch)

    cand_grids.sort(key=lambda x: x["prio"])
    print(f"Prepared {len(cand_grids)} deduplicated K<=20 / Family-N candidate grids for Stage A "
          f"(P0:{sum(x['prio']==0 for x in cand_grids)}, P1:{sum(x['prio']==1 for x in cand_grids)}, P2:{sum(x['prio']==2 for x in cand_grids)}).",
          flush=True)

    # GPU Warmup
    c0 = cand_grids[0]
    ps0 = enumerate_polys_zs(c0["H"], c0["W"], c0["r"], c0["c"], mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(c0["H"], c0["W"], c0["r"], c0["c"], ps0, target_cuts=20, batch_size=512, n_sweeps=5, seed=0)

    stageA_elites_20 = []  # h'+v' <= 20
    stageA_elites_21 = []  # h'+v' == 21
    par_cache = {}

    for gi, cg in enumerate(cand_grids):
        if time.time() - t_start >= STAGE_A_END_S:
            break
        H, W, r, c = cg["H"], cg["W"], cg["r"], cg["c"]
        ps2 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        L_min = compute_min_L(ps2)
        if L_min > 6:
            continue

        warm_ch = None
        par = cg.get("par")
        if par is not None:
            pk = par["d4"]
            if pk not in par_cache:
                ps_p = enumerate_polys_zs(par["H"], par["W"], par["r"], par["c"], mode=2, max_c2_cells=5)
                by_c = {tuple(sorted(p[0])): k for k, p in enumerate(ps_p)}
                ch_p = [by_c.get(tuple(sorted(x["cells"])), -1) for x in par["polys"]]
                par_cache[pk] = (ps_p, ch_p if (-1 not in ch_p and len(ch_p) == 49) else None)
            ps_p, ch_p = par_cache[pk]
            if ch_p is not None:
                warm_ch = map_parent_choice_to_child(par["H"], par["W"], par["r"], par["c"], ps_p, ch_p, H, W, r, c, ps2)

        res = gpu_euler_walksat_v3(
            H, W, r, c, ps2, target_cuts=20, batch_size=4096, n_sweeps=220,
            seed=7000 + gi, cut_weight=5.5, swap_every=4, top_k=32, warm_choice=warm_ch,
        )
        stats["stageA_grids"] += 1
        ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
        if ov <= 3 and cu <= 20:
            stats["stageA_k20_ov3"] += 1
        if ov <= 2 and cu <= 20:
            stats["stageA_k20_ov2"] += 1

        # Check BOTH best_choice AND all ov==0 replicas in top_replicas (so we harvest K=21 even while hunting K=20!)
        zero_choices = []
        if ov == 0 and res["best_choice"] is not None:
            zero_choices.append((cu, res["best_choice"]))
        for ov_r, cu_r, ch_r in res.get("top_replicas", []):
            if ov_r == 0 and ch_r is not None:
                zero_choices.append((cu_r, ch_r))
        for cu_r, ch_r in zero_choices:
            sol = [(ps2[k][0], ps2[k][1]) for k in ch_r]
            hit = check_hit(H, W, r, c, sol, f"b7A_{cg['tag'][:14]}", seen_d4, stats, k21_list=k21_champs)
            if hit is not None and hit <= 20:
                save_summary(stats, t_start)
                return

        hv = (H - 1) + (W - 1)
        rec = {"H": H, "W": W, "r": r, "c": c, "tag": cg["tag"], "L_min": L_min, "ov": ov, "cu": cu, "E": be}
        if hv <= 20 and (ov <= 4 or be <= 10.0):
            stageA_elites_20.append(rec)
        elif hv == 21 and (ov <= 4 or be <= 12.0):
            stageA_elites_21.append(rec)

        if (ov <= 2 and cu <= 20) or gi < 10 or stats["stageA_grids"] % 25 == 0:
            print(
                f"  [SA #{stats['stageA_grids']:03d} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} {cg['tag'][:18]:18s} "
                f"ov={ov} cu={cu} E={be:.1f} (k20_ov<=2:{stats['stageA_k20_ov2']}, new21:{stats['new_21']}) dt={res['elapsed']:.1f}s",
                flush=True,
            )

    save_summary(stats, t_start)

    # =========================================================================
    # STAGE B (35..65m): 32-Core Sinz-Free Exact mode=2 CaDiCaL for K<=20 & 0H+0V K<=21!
    # =========================================================================
    print(f"\n--- STAGE B (35..65m): 32-Core Sinz-Free Exact mode=2 CaDiCaL (K<=20 & 0-Split K<=21) ---", flush=True)
    # Build deduplicated priority queues for B1 (0H+0V on h'+v'==20 => exact K<=20),
    # B2 (s<=1 on h'+v'==19 => exact K<=20), and B3 (0H+0V on h'+v'==21 => exact 0-split K<=21).
    b1_queue, b2_queue, b3_queue = [], [], []
    seen_b = set()

    # Always include our verified K=21 champion grids at top of B1!
    for ci, ch in enumerate(k21_champs):
        H, W, r, c = norm_rc(ch["r"], ch["c"])
        if (H - 1) + (W - 1) == 20:
            k = gkey(r, c)
            if k not in seen_b:
                seen_b.add(k)
                b1_queue.append({"H": H, "W": W, "r": r, "c": c, "tag": f"k21_champ{ci}", "ov": 0, "E": 0.0})

    stageA_elites_20.sort(key=lambda x: (x["E"], x["ov"]))
    for el in stageA_elites_20:
        k = gkey(el["r"], el["c"])
        if k in seen_b:
            continue
        seen_b.add(k)
        hv = (el["H"] - 1) + (el["W"] - 1)
        if hv == 20:
            b1_queue.append(el)
        elif hv == 19:
            b2_queue.append(el)

    stageA_elites_21.sort(key=lambda x: (x["E"], x["ov"]))
    for el in stageA_elites_21:
        k = gkey(el["r"], el["c"])
        if k in seen_b:
            continue
        seen_b.add(k)
        b3_queue.append(el)

    print(f"Stage B queues: B1(0H+0V K<=20)={len(b1_queue)}, B2(s<=1 K<=20)={len(b2_queue)}, B3(0H+0V K<=21)={len(b3_queue)}", flush=True)

    # B1 (first 12 min of Stage B): 0H+0V exact K<=20 on 12x10, 13x9, 11x11!
    b1_end = STAGE_A_END_S + 720.0
    for el in b1_queue:
        if time.time() - t_start >= b1_end:
            break
        H, W, r, c = el["H"], el["W"], el["r"], el["c"]
        st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=8.0, max_workers=32, max_cubes=192)
        stats["stageB_0h0v_k20_grids"] += 1
        if st == "SAT" and sol is not None:
            hit = check_hit(H, W, r, c, sol, f"b7B1_k20_{el['tag'][:12]}", seen_d4, stats, k21_list=k21_champs)
            if hit is not None and hit <= 20:
                save_summary(stats, t_start)
                return
        elif st == "PROVEN_UNSAT":
            stats["stageB_0h0v_k20_unsat"] += 1
        print(f"  [SB1-0H0V-K20 #{stats['stageB_0h0v_k20_grids']:02d} {time.time()-t_start:5.0f}s] {H}x{W} {el['tag'][:18]:18s} -> {st:13s} ({info.get('wall',0):.1f}s)", flush=True)

    # B2 (next 10 min of Stage B): s<=1 exact K<=20 on 11x10, 12x9!
    b2_end = STAGE_A_END_S + 1320.0
    for el in b2_queue:
        if time.time() - t_start >= b2_end:
            break
        H, W, r, c = el["H"], el["W"], el["r"], el["c"]
        st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=6.0, tl_cube=8.0, max_workers=32)
        stats["stageB_s1_k20_grids"] += 1
        if st == "SAT" and sol is not None:
            hit = check_hit(H, W, r, c, sol, f"b7B2_k20_{el['tag'][:12]}", seen_d4, stats, k21_list=k21_champs)
            if hit is not None and hit <= 20:
                save_summary(stats, t_start)
                return
        elif st == "PROVEN_UNSAT":
            stats["stageB_s1_k20_unsat"] += 1
        print(f"  [SB2-S1-K20   #{stats['stageB_s1_k20_grids']:02d} {time.time()-t_start:5.0f}s] {H}x{W} {el['tag'][:18]:18s} -> {st:13s} ({info.get('wall',0):.1f}s)", flush=True)

    # B3 (last 8 min of Stage B): 0H+0V exact 0-split K<=21 on 12x11, 13x10!
    for el in b3_queue:
        if time.time() - t_start >= STAGE_B_END_S:
            break
        H, W, r, c = el["H"], el["W"], el["r"], el["c"]
        st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=8.0, max_workers=32, max_cubes=192)
        stats["stageB_0h0v_k21_grids"] += 1
        if st == "SAT" and sol is not None:
            hit = check_hit(H, W, r, c, sol, f"b7B3_0h0v_{el['tag'][:12]}", seen_d4, stats, k21_list=k21_champs)
            if hit is not None and hit <= 20:
                save_summary(stats, t_start)
                return
        elif st == "PROVEN_UNSAT":
            stats["stageB_0h0v_k21_unsat"] += 1
        print(f"  [SB3-0H0V-K21 #{stats['stageB_0h0v_k21_grids']:02d} {time.time()-t_start:5.0f}s] {H}x{W} {el['tag'][:18]:18s} -> {st:13s} ({info.get('wall',0):.1f}s)", flush=True)

    save_summary(stats, t_start)

    # =========================================================================
    # STAGE C (65..90m): Topology-First v2 (21 -> 20 Surgeries + K=20 -> K=20 Basin-Hopping!)
    # =========================================================================
    print(f"\n--- STAGE C (65..90m): Topology-First v2 (21 -> 20 & K=20 -> K=20) on {len(k21_champs)} K=21 Champions ---", flush=True)
    seen_sigs = set()
    tf_elites = []

    def eval_tf(g, tag, warm_frac=0.40):
        try:
            fp = extract_floorplan(g)
        except Exception:
            return None
        if fp["cuts"] > 20 or fp["n_rooms"] != 49:
            return None
        sig = topo_signature(fp)
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)
        L, K, X = count_reflex_corners(g)
        res = gpu_solve_coords_v2(fp, batch_size=4096, n_sweeps=200, seed=80000 + len(seen_sigs), warm_frac=warm_frac, run_endgame=True)
        emd, bY, bX = res["best_emd"], res["best_Y"], res["best_X"]
        if 0 < emd <= 4:
            fp_w = dict(fp); fp_w["Y0"] = bY; fp_w["X0"] = bX
            res2 = gpu_solve_coords_v2(fp_w, batch_size=8192, n_sweeps=500, seed=90000 + len(seen_sigs), warm_frac=0.45, run_endgame=True)
            if res2["best_emd"] < emd or res2["zero_hits"]:
                emd, bY, bX = res2["best_emd"], res2["best_Y"], res2["best_X"]
                res = res2
        stats["stageC_topos"] += 1
        if emd < stats["stageC_best_emd"]:
            stats["stageC_best_emd"] = emd
        if emd <= 4:
            stats["stageC_emd4"] += 1
        if emd <= 2:
            stats["stageC_emd2"] += 1
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                hit = check_hit(0, 0, [], [], gz, f"b7C_tf_{tag[:12]}", seen_d4, stats, k21_list=k21_champs)
                if hit is not None and hit <= 20:
                    return "HIT20"
        gb, ok_b, _ = rasterize_floorplan(fp, bY, bX)
        if ok_b:
            tf_elites.append((emd, K, L, X, tag, gb))
            tf_elites.sort(key=lambda x: (x[0], x[1], x[2]))
            if len(tf_elites) > 80:
                tf_elites[:] = tf_elites[:80]
        if emd <= 4 or stats["stageC_topos"] % 20 == 0:
            print(
                f"  [SC #{stats['stageC_topos']:03d} {time.time()-t_start:5.0f}s] K={K} L={L} X={X} {tag[:20]:20s} -> EMD={emd:2d} "
                f"(<=2:{stats['stageC_emd2']}, <=4:{stats['stageC_emd4']}) dt={res['elapsed']:.1f}s",
                flush=True,
            )
        return emd

    # First 12 min of Stage C: 21 -> 20 Delete+Extend surgeries on ALL verified K=21 champions!
    c1_end = STAGE_B_END_S + 720.0
    for ci, ch in enumerate(k21_champs):
        if time.time() - t_start >= c1_end:
            break
        surgs = generate_delete_extend_surgeries(ch["grid"], target_max_cuts=20, max_out=35, rng=rng)
        for si, g20 in enumerate(surgs):
            if time.time() - t_start >= c1_end:
                break
            if eval_tf(g20, f"k21c{ci}_L{ch['v']['L']}_s{si}", warm_frac=0.40) == "HIT20":
                save_summary(stats, t_start)
                return

    # Remaining time of Stage C: Multi-Op K=20 -> K=20 basin-hopping!
    hop = 0
    while time.time() - t_start < TOTAL_BUDGET_S and tf_elites:
        hop += 1
        par = tf_elites[int((rng.random() ** 1.6) * min(25, len(tf_elites)))]
        u = rng.random()
        if u < 0.45:
            cands = op_retract_and_extend(par[5], target_max_cuts=20, max_out=8, rng=rng)
            opn = "re"
        elif u < 0.65:
            cands = op_l_corner_flips(par[5], target_max_cuts=20, max_out=8, rng=rng)
            opn = "lf"
        elif u < 0.85:
            cands = op_delete_and_new_split(par[5], target_max_cuts=20, max_out=8, rng=rng)
            opn = "ds"
        else:
            cands = op_i_to_h_wall_rotations(par[5], target_max_cuts=20, max_out=8, rng=rng)
            opn = "ih"
        for k_i, gc in enumerate(cands):
            if time.time() - t_start >= TOTAL_BUDGET_S:
                break
            if eval_tf(gc, f"h{hop}_{opn}{k_i}", warm_frac=0.40) == "HIT20":
                save_summary(stats, t_start)
                return

    save_summary(stats, t_start)
    print(f"\n=== BLOCK 7 COMPLETE ({stats['elapsed_s']:.0f}s) ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
