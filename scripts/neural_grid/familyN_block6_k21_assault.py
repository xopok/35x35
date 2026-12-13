"""Block 6 (90 min): All-Out 3-Stage K <= 21 Assault on Brand-New Neural Family N (L=7, 11H+11V)!
  Stage A (0..30m): Warm-started GPU v3 (mode=2, B=4096 x 220) across all 1-strip splits, merges,
                    shifts, and swaps of all 19 Family-N champions (esp. L=7 11H+11V and 13x10 L=8)!
  Stage B (30..60m): 32-Core Sinz-Free Exact mode=2 CaDiCaL (0H+0V on 12x11/13x10/14x9,
                     s<=1 on 12x10/13x9/11x11) + Clean-Anchor LNS on all Family-N champions & Stage A elites!
  Stage C (60..90m): Topology-First v2 (22->21 Delete+Extend + K=21->21 Multi-Op Basin-Hopping
                     + exact 2/3-coord GPU endgame) starting from all L=7 & L=8 Family-N champions!
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
FAMN_HITS = os.path.join(NEURAL_DIR, "patternboost_v1", "hits")
OUT_DIR = os.path.join(NEURAL_DIR, "familyN_block6")
CHAMP_DIR = os.path.join(OUT_DIR, "hits")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, TOPO_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, grid35_to_induced, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L, map_parent_choice_to_child
from zs00_gpu_engine import prove_or_solve_0H0V_grid, _cad_cube_worker
from s1_sinzfree_sat import solve_s1_full_grid, _s1_worker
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
STAGE_A_END_S = 1800.0    # 0..30m: GPU v3 mode=2 neighborhood & splits of Family N
STAGE_B_END_S = 3600.0    # 30..60m: Sinz-free exact mode=2 CaDiCaL + LNS on Family N
# 60..90m: Stage C Topology-First v2 on Family N L=7 & L=8 champions!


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
    for pat in (os.path.join(REPO, "solutions/22_cuts/*.json"),
                os.path.join(FAMN_HITS, "*.json"),
                os.path.join(CHAMP_DIR, "*.json")):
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


def check_hit(H, W, r, c, sol_polys, tag, seen_d4, stats):
    g = polys_to_grid35(H, W, r, c, sol_polys) if not isinstance(sol_polys, np.ndarray) else sol_polys
    v = verify_grid35(g)
    if not v["ok"]:
        return None
    if v["cuts"] <= 22:
        dh = d4_hash(g)
        if dh not in seen_d4:
            seen_d4.add(dh)
            fp, _ = save_verified_solution(g, tag=tag, out_dir=CHAMP_DIR)
            Hi, Wi, _, _, _ = grid35_to_induced(g)
            if v["cuts"] <= 21:
                stats["new_21"] += 1
                print(f"\n{'!'*72}\n!!! FAMILY-N VERIFIED {v['cuts']}-CUT CHAMPION ({Hi}x{Wi}, {v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, L={v['L']}) !!!\n"
                      f"  Saved: {fp}\n  {v}\n{'!'*72}\n", flush=True)
                return v["cuts"]
            else:
                stats["new_22"] += 1
                print(f"  [NEW FAMILY-N 22-CUT!] {tag} ({Hi}x{Wi}, {v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']})", flush=True)
    return None


def main():
    t_start = time.time()
    rng = random.Random(20261217)
    seen_d4 = load_existing_d4()
    print(f"=== BLOCK 6 (90m): ALL-OUT 3-STAGE K<=21 ASSAULT ON NEURAL FAMILY N (L=7, 11H+11V) ===", flush=True)

    # Load all Family-N champions from FAMN_HITS (deduped by D4)
    famN_champs = []
    seen_c = set()
    for p in sorted(glob.glob(os.path.join(FAMN_HITS, "*.json"))):
        d = json.load(open(p))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        dh = d4_hash(g)
        if dh in seen_c:
            continue
        seen_c.add(dh)
        v = verify_grid35(g)
        H, W, r, c, polys = grid35_to_induced(g)
        famN_champs.append({"H": H, "W": W, "r": r, "c": c, "polys": polys, "grid": g, "v": v, "d4": dh, "name": os.path.basename(p)})
    famN_champs.sort(key=lambda x: (x["v"]["L"], x["v"]["h_splits"] + x["v"]["v_splits"], -x["H"]))
    print(f"Loaded {len(famN_champs)} D4-unique Family-N champions (L=7: {sum(x['v']['L']==7 for x in famN_champs)}, "
          f"L=8: {sum(x['v']['L']==8 for x in famN_champs)}, L=9: {sum(x['v']['L']==9 for x in famN_champs)}).", flush=True)

    stats = {
        "stageA_grids": 0, "stageA_ov2": 0, "stageA_ov3": 0,
        "stageB_sat_grids": 0, "stageB_proven_unsat": 0, "stageB_lns_solves": 0, "stageB_lns_unsat": 0,
        "stageC_topos": 0, "stageC_best_emd": 99, "stageC_emd2": 0, "stageC_emd4": 0,
        "new_21": 0, "new_22": 0, "elapsed_s": 0.0,
    }

    # =========================================================================
    # STAGE A (0..30m): Warm-started GPU v3 (mode=2) on Family-N Splits & Neighbors!
    # =========================================================================
    print("\n--- STAGE A (0..30m): Warm-Started mode=2 GPU Search on Family-N Splits & 1-Strip Neighbors ---", flush=True)
    # Build rich Family-N candidate queue from champions + pb_records ov<=4!
    cand_grids = []
    seen_gk = set()

    def add_cand(r, c, tag, prio, par_champ=None):
        H, W, r, c = norm_rc(r, c)
        if (H, W) not in ((12, 11), (13, 10), (14, 9), (13, 9), (12, 10), (11, 11), (12, 9)):
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
            return
        k = gkey(r, c)
        if k in seen_gk:
            return
        seen_gk.add(k)
        cand_grids.append({"H": H, "W": W, "r": r, "c": c, "tag": tag, "prio": prio, "par": par_champ})

    # 1. Exact Family-N champion grids + ALL 1-strip splits (12x10 -> 12x11 & 13x10! 13x9 -> 14x9!) + adjacent swaps/shifts!
    for ci, ch in enumerate(famN_champs):
        r, c = ch["r"], ch["c"]
        add_cand(r, c, f"famN_c{ci}_L{ch['v']['L']}", 0, ch)
        if ch["v"]["L"] <= 8:
            # 1-col splits (e.g. 12x10 -> 12x11 to eliminate 2V splits!)
            for j in range(len(c)):
                if c[j] >= 2:
                    for a in range(1, c[j]):
                        add_cand(r, c[:j] + [a, c[j] - a] + c[j + 1:], f"c{ci}_cs{j}_{a}", 1, ch)
            # 1-row splits (e.g. 12x10 -> 13x10!)
            for i in range(len(r)):
                if r[i] >= 2:
                    for a in range(1, r[i]):
                        add_cand(r[:i] + [a, r[i] - a] + r[i + 1:], c, f"c{ci}_rs{i}_{a}", 1, ch)
            # Adjacent shifts & swaps on r and c
            for i in range(len(r) - 1):
                if r[i] != r[i + 1]:
                    rr = list(r); rr[i], rr[i + 1] = rr[i + 1], rr[i]
                    add_cand(rr, c, f"c{ci}_rsw{i}", 2, ch)
                if r[i] > 1 and r[i + 1] < 9:
                    rr = list(r); rr[i] -= 1; rr[i + 1] += 1
                    add_cand(rr, c, f"c{ci}_rsh{i}p", 2, ch)
                if r[i] < 9 and r[i + 1] > 1:
                    rr = list(r); rr[i] += 1; rr[i + 1] -= 1
                    add_cand(rr, c, f"c{ci}_rsh{i}m", 2, ch)
            for j in range(len(c) - 1):
                if c[j] != c[j + 1]:
                    cc = list(c); cc[j], cc[j + 1] = cc[j + 1], cc[j]
                    add_cand(r, cc, f"c{ci}_csw{j}", 2, ch)
                if c[j] > 1 and c[j + 1] < 9:
                    cc = list(c); cc[j] -= 1; cc[j + 1] += 1
                    add_cand(r, cc, f"c{ci}_csh{j}p", 2, ch)
                if c[j] < 9 and c[j + 1] > 1:
                    cc = list(c); cc[j] += 1; cc[j + 1] -= 1
                    add_cand(r, cc, f"c{ci}_csh{j}m", 2, ch)

    # 2. All ov <= 4 grids from PatternBoost pb_records.jsonl!
    pb_j = os.path.join(NEURAL_DIR, "patternboost_v1", "pb_records.jsonl")
    if os.path.exists(pb_j):
        pb_low = []
        with open(pb_j) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("best_ov", 99) <= 4:
                        pb_low.append(rec)
        pb_low.sort(key=lambda x: (x["best_ov"], x["best_E"]))
        for idx, rec in enumerate(pb_low[:120]):
            add_cand(rec["r"], rec["c"], f"pb_ov{rec['best_ov']}_{idx}", 1, famN_champs[0])

    cand_grids.sort(key=lambda x: x["prio"])
    print(f"Prepared {len(cand_grids)} deduplicated Family-N candidate grids for Stage A.", flush=True)

    # Warmup GPU
    c0 = cand_grids[0]
    ps0 = enumerate_polys_zs(c0["H"], c0["W"], c0["r"], c0["c"], mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(c0["H"], c0["W"], c0["r"], c0["c"], ps0, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

    stageA_elites = []
    # Cache parent polys for fast warm-start mapping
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
            H, W, r, c, ps2, target_cuts=21, batch_size=4096, n_sweeps=200,
            seed=2000 + gi, cut_weight=7.0, swap_every=4, warm_choice=warm_ch,
        )
        stats["stageA_grids"] += 1
        ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
        if ov <= 3: stats["stageA_ov3"] += 1
        if ov <= 2: stats["stageA_ov2"] += 1

        if ov == 0 and res["best_choice"] is not None:
            sol = [(ps2[k][0], ps2[k][1]) for k in res["best_choice"]]
            if check_hit(H, W, r, c, sol, f"b6A_{cg['tag'][:14]}", seen_d4, stats) is not None:
                return

        if ov <= 4:
            stageA_elites.append({"H": H, "W": W, "r": r, "c": c, "tag": cg["tag"], "L_min": L_min, "ov": ov, "cu": cu, "E": be})
        if ov <= 2 or gi < 10 or stats["stageA_grids"] % 25 == 0:
            print(f"  [SA #{stats['stageA_grids']:03d} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} {cg['tag'][:18]:18s} "
                  f"ov={ov} cu={cu} E={be:.1f} (ov<=2:{stats['stageA_ov2']}, ov<=3:{stats['stageA_ov3']}) dt={res['elapsed']:.1f}s", flush=True)

    # =========================================================================
    # STAGE B (30..60m): 32-Core Sinz-Free Exact mode=2 CaDiCaL + LNS on Family N!
    # =========================================================================
    print(f"\n--- STAGE B (30..60m): 32-Core Sinz-Free Exact mode=2 CaDiCaL + LNS on Family N ---", flush=True)
    # Part B1: Clean-Anchor 0H+0V / s<=1 LNS directly on our L=7 and L=8 Family-N champions (free=37..42!)
    for ci, ch in enumerate(famN_champs[:12]):
        if time.time() - t_start >= STAGE_B_END_S - 900.0:
            break
        H, W, r, c = ch["H"], ch["W"], ch["r"], ch["c"]
        if (H - 1) + (W - 1) not in (20, 21):
            continue
        ps2 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        by_c = {tuple(sorted(p[0])): k for k, p in enumerate(ps2)}
        # Use ONLY rectangle anchors (rx == 0) so ZERO split conflicts!
        rect_idxs = [by_c[tuple(sorted(x["cells"]))] for x in ch["polys"] if tuple(sorted(x["cells"])) in by_c and ps2[by_c[tuple(sorted(x["cells"]))] ][2] == 0]
        if len(rect_idxs) < 10:
            continue
        tasks = []
        lines = [("H", i) for i in range(H - 1)] + [("V", j) for j in range(W - 1)]
        for wi in range(64):
            n_fix = rng.choice([7, 8, 9, 10])
            fx = tuple(sorted(rng.sample(rect_idxs, n_fix)))
            if (H - 1) + (W - 1) == 21:
                tasks.append((H, W, r, c, 2, fx, 3.0, 30000 + ci * 100 + wi))
            else:
                sl = lines[wi % len(lines)]
                tasks.append((H, W, r, c, 2, sl, fx, 3.0, 30000 + ci * 100 + wi))

        worker_fn = _cad_cube_worker if ((H - 1) + (W - 1) == 21) else _s1_worker
        n_u = 0
        with ProcessPoolExecutor(max_workers=32) as ex:
            for res_w in ex.map(worker_fn, tasks):
                st, full_idxs = res_w[0], res_w[1]
                stats["stageB_lns_solves"] += 1
                if st in ("UNSAT", "TRIV_UNSAT"):
                    stats["stageB_lns_unsat"] += 1
                    n_u += 1
                elif st == "SAT" and full_idxs is not None:
                    sol = [(ps2[k][0], ps2[k][1]) for k in full_idxs]
                    if check_hit(H, W, r, c, sol, f"b6B_lns_c{ci}", seen_d4, stats) is not None:
                        return
        print(f"  [SB-LNS c{ci:02d} {H}x{W} L={ch['v']['L']} {time.time()-t_start:5.0f}s] 64 windows (free=39..42) -> {n_u}/64 UNSAT", flush=True)

    # Part B2: Full-Board Exact mode=2 CaDiCaL (0 fixed shapes!) on ALL Stage A ov<=3 Family-N elites!
    stageA_elites.sort(key=lambda x: (x["ov"], x["E"]))
    sat_seen = set()
    for ei, el in enumerate(stageA_elites):
        if time.time() - t_start >= STAGE_B_END_S:
            break
        H, W, r, c = el["H"], el["W"], el["r"], el["c"]
        if (H - 1) + (W - 1) not in (20, 21):
            continue
        k = gkey(r, c)
        if k in sat_seen:
            continue
        sat_seen.add(k)
        if (H - 1) + (W - 1) == 21:
            st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=8.0, max_workers=32, max_cubes=192)
        else:
            st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=8.0, tl_cube=10.0, max_workers=32)
        stats["stageB_sat_grids"] += 1
        if st == "SAT" and sol is not None:
            if check_hit(H, W, r, c, sol, f"b6B_sat_{el['tag'][:12]}", seen_d4, stats) is not None:
                return
        elif st == "PROVEN_UNSAT":
            stats["stageB_proven_unsat"] += 1
        print(f"  [SB-EXACT #{stats['stageB_sat_grids']:02d} {time.time()-t_start:5.0f}s] {H}x{W} ov={el['ov']} {el['tag'][:18]:18s} -> {st:13s} ({info.get('wall',0):.1f}s)", flush=True)

    # =========================================================================
    # STAGE C (60..90m): Topology-First v2 (22->21 + 21->21) on Family-N L=7 & L=8 Champions!
    # =========================================================================
    print("\n--- STAGE C (60..90m): Topology-First v2 (22->21 + 21->21) on Family-N L=7 & L=8 Champions ---", flush=True)
    seen_sigs = set()
    tf_elites = []

    def eval_tf(g, tag, warm_frac=0.40):
        try:
            fp = extract_floorplan(g)
        except Exception:
            return None
        if fp["cuts"] > 21 or fp["n_rooms"] != 49:
            return None
        sig = topo_signature(fp)
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)
        L, K, X = count_reflex_corners(g)
        res = gpu_solve_coords_v2(fp, batch_size=4096, n_sweeps=180, seed=60000 + len(seen_sigs), warm_frac=warm_frac, run_endgame=True)
        emd, bY, bX = res["best_emd"], res["best_Y"], res["best_X"]
        if 0 < emd <= 4:
            fp_w = dict(fp); fp_w["Y0"] = bY; fp_w["X0"] = bX
            res2 = gpu_solve_coords_v2(fp_w, batch_size=8192, n_sweeps=500, seed=70000 + len(seen_sigs), warm_frac=0.45, run_endgame=True)
            if res2["best_emd"] < emd or res2["zero_hits"]:
                emd, bY, bX = res2["best_emd"], res2["best_Y"], res2["best_X"]
                res = res2
        stats["stageC_topos"] += 1
        if emd < stats["stageC_best_emd"]: stats["stageC_best_emd"] = emd
        if emd <= 4: stats["stageC_emd4"] += 1
        if emd <= 2: stats["stageC_emd2"] += 1
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                if check_hit(0, 0, [], [], gz, f"b6C_tf_{tag[:12]}", seen_d4, stats) is not None:
                    return "HIT21"
        gb, ok_b, _ = rasterize_floorplan(fp, bY, bX)
        if ok_b:
            tf_elites.append((emd, K, L, X, tag, gb))
            tf_elites.sort(key=lambda x: (x[0], x[1], x[2]))
            if len(tf_elites) > 80:
                tf_elites[:] = tf_elites[:80]
        if emd <= 4 or stats["stageC_topos"] % 20 == 0:
            print(f"  [SC #{stats['stageC_topos']:03d} {time.time()-t_start:5.0f}s] K={K} L={L} X={X} {tag[:20]:20s} -> EMD={emd:2d} "
                  f"(<=2:{stats['stageC_emd2']}, <=4:{stats['stageC_emd4']}) dt={res['elapsed']:.1f}s", flush=True)
        return emd

    # First 15 min of Stage C: 22 -> 21 surgeries on ALL L=7 & L=8 Family-N champions!
    for ci, ch in enumerate(famN_champs):
        if time.time() - t_start >= STAGE_B_END_S + 900.0:
            break
        surgs = generate_delete_extend_surgeries(ch["grid"], target_max_cuts=21, max_out=25, rng=rng)
        for si, g21 in enumerate(surgs):
            if time.time() - t_start >= STAGE_B_END_S + 900.0:
                break
            if eval_tf(g21, f"famN{ci}_L{ch['v']['L']}_s{si}", warm_frac=0.40) == "HIT21":
                return

    # Last 15 min of Stage C: Multi-Op K=21 -> K=21 basin-hopping on lowest-EMD Family-N topologies!
    hop = 0
    while time.time() - t_start < TOTAL_BUDGET_S and tf_elites:
        hop += 1
        par = tf_elites[int((rng.random() ** 1.6) * min(25, len(tf_elites)))]
        u = rng.random()
        if u < 0.50:
            cands = op_retract_and_extend(par[5], target_max_cuts=21, max_out=6, rng=rng)
            opn = "ret"
        elif u < 0.78:
            cands = op_l_corner_flips(par[5], target_max_cuts=21, max_out=6, rng=rng)
            opn = "lfl"
        else:
            cands = op_delete_and_new_split(par[5], target_max_cuts=21, max_out=5, rng=rng)
            opn = "dns"
        for si, gn in enumerate(cands):
            if time.time() - t_start >= TOTAL_BUDGET_S:
                break
            if eval_tf(gn, f"h{hop}_{opn}_{si}", warm_frac=0.45) == "HIT21":
                return

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    stats["top10_tf_elites"] = [{"emd": e[0], "K": e[1], "L": e[2], "X": e[3], "tag": e[4]} for e in tf_elites[:10]]
    with open(os.path.join(OUT_DIR, "block6_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("\n=== BLOCK 6 FAMILY-N ASSAULT COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
