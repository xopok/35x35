"""15-minute targeted follow-up to PatternBoost v2 (K <= 20):
  1. Recursive sub-rect flip closure on the 2 brand-new Family-P 21-cut champions
     (first-ever 13x9 12H+9V 21-cut AND record X=36 12x10 21-cut!).
  2. Deep 32-core Sinz-free exact mode=2 CaDiCaL (K <= 20, tl=15s/45s, 384 cubes)
     on the 11 hottest PARTIAL_UNSAT K<=20 grids (all deep_ov <= 3 + 12x9 + X=36 grid).
  3. Topology-First v2 (21 -> 20 surgeries + K=20 basin-hopping) directly on the
     brand-new X=36 and 13x9 Family-P 21-cut champions (6 min).
"""
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import deque
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
TOPO_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/topo_first"
PB2_DIR = os.path.join(NEURAL_DIR, "patternboost_k20_v2")
HIT_DIR = os.path.join(PB2_DIR, "hits")
OUT_DIR = os.path.join(PB2_DIR, "followup")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, TOPO_DIR)

from verify_grid import polys_to_grid35, verify_grid35, grid35_to_induced, save_verified_solution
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


def find_subrect_flips(g):
    ys_b = [0] + [y for y in range(1, 35) if np.any(g[y - 1, :] != g[y, :])] + [35]
    xs_b = [0] + [x for x in range(1, 35) if np.any(g[:, x - 1] != g[:, x])] + [35]
    h_sep = {y: (g[y - 1, :] != g[y, :]) for y in ys_b if 0 < y < 35}
    v_sep = {x: (g[:, x - 1] != g[:, x]) for x in xs_b if 0 < x < 35}
    out = []
    for yi in range(len(ys_b)):
        y1 = ys_b[yi]
        for yj in range(yi + 1, len(ys_b)):
            y2 = ys_b[yj]
            for xi in range(len(xs_b)):
                x1 = xs_b[xi]
                for xj in range(xi + 1, len(xs_b)):
                    x2 = xs_b[xj]
                    if (y1, y2, x1, x2) == (0, 35, 0, 35):
                        continue
                    if y1 > 0 and not np.all(h_sep[y1][x1:x2]): continue
                    if y2 < 35 and not np.all(h_sep[y2][x1:x2]): continue
                    if x1 > 0 and not np.all(v_sep[x1][y1:y2]): continue
                    if x2 < 35 and not np.all(v_sep[x2][y1:y2]): continue
                    sub = g[y1:y2, x1:x2]
                    if np.all(sub == sub[0, 0]): continue
                    for op in (np.flipud, np.fliplr, lambda a: np.rot90(a, 2)):
                        g2 = g.copy()
                        g2[y1:y2, x1:x2] = op(sub)
                        out.append(g2)
    return out


def main():
    t0 = time.time()
    rng = random.Random(20261221)
    print("=== PATTERNBOOST v2 FOLLOW-UP: FLIP CLOSURE + DEEP EXACT K<=20 SAT + TOPO-FIRST ON FAMILY P ===", flush=True)

    # Load existing D4 hashes from 35x35
    existing_d4 = set()
    for pat in (os.path.join(REPO, "solutions/21_cuts/*.json"), os.path.join(REPO, "solutions/22_cuts/*.json")):
        for p in glob.glob(pat):
            d = json.load(open(p))
            existing_d4.add(d4_hash(polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])))

    # 1. Flip closure on Family-P 21-cut champions!
    seen = {}
    q = deque()
    for p in sorted(glob.glob(os.path.join(HIT_DIR, "*.json"))):
        d = json.load(open(p))
        g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
        v = verify_grid35(g)
        dh = d4_hash(g)
        if v["ok"] and v["cuts"] <= 21 and dh not in seen:
            seen[dh] = (g, v, os.path.basename(p))
            q.append(g)
    while q:
        g = q.popleft()
        for g2 in find_subrect_flips(g):
            dh2 = d4_hash(g2)
            if dh2 in seen:
                continue
            v2 = verify_grid35(g2)
            if v2["ok"] and v2["cuts"] <= 21:
                seen[dh2] = (g2, v2, "famP_flip")
                q.append(g2)
                if v2["cuts"] <= 20:
                    print(f"!!! FLIP CLOSURE HIT K={v2['cuts']} !!! {v2}", flush=True)

    famP_list = []
    for dh, (g, v, tag) in sorted(seen.items(), key=lambda kv: (kv[1][1]["cuts"], kv[1][1]["L"], kv[0])):
        if dh not in existing_d4:
            fp, _ = save_verified_solution(g, tag=f"famP_L{v['L']}", out_dir=OUT_DIR)
            Hi, Wi, ri, ci, _ = grid35_to_induced(g)
            famP_list.append((g, v, Hi, Wi, ri, ci, dh, fp))
    print(f"PART 1 (Flip closure): {len(famP_list)} D4-unique NEW Family-P <=21-cut champions!", flush=True)
    for g, v, Hi, Wi, ri, ci, dh, fp in famP_list:
        print(f"  {Hi}x{Wi} K={v['cuts']} ({v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V) X={v['X']} L={v['L']} [{dh}] r={ri} c={ci}", flush=True)

    # 2. Deep exact K<=20 CaDiCaL on the hottest PARTIAL_UNSAT grids from pb2.log!
    print("\n--- PART 2: Deep 32-Core Exact mode=2 CaDiCaL (K<=20) on Hottest PARTIAL_UNSAT Grids ---", flush=True)
    pat_re = re.compile(r"deep_ov=(\d+) cu=(\d+).*K20-SAT:PARTIAL_UNSAT.*r=(\[[^\]]+\]) c=(\[[^\]]+\])")
    targets = []
    seen_rc = set()
    # Add Family-P X=36 12x10 grid first!
    for _, _, Hi, Wi, ri, ci, _, _ in famP_list:
        k = (tuple(ri), tuple(ci))
        if (Hi - 1) + (Wi - 1) in (19, 20) and k not in seen_rc:
            seen_rc.add(k)
            targets.append((0, Hi, Wi, ri, ci, f"famP_champ_{Hi}x{Wi}"))

    with open(os.path.join(PB2_DIR, "pb2.log")) as f:
        for line in f:
            m = pat_re.search(line)
            if m:
                ov = int(m.group(1))
                r = json.loads(m.group(3))
                c = json.loads(m.group(4))
                H, W = len(r), len(c)
                if ov <= 3 or (H - 1) + (W - 1) == 19:
                    k = (tuple(r), tuple(c))
                    if k not in seen_rc:
                        seen_rc.add(k)
                        targets.append((ov, H, W, r, c, f"pb2_ov{ov}_{H}x{W}"))
    targets.sort(key=lambda x: x[0])
    print(f"Running deep exact K<=20 CaDiCaL on {len(targets)} hottest grids (8 min budget)...", flush=True)
    deep_unsat = 0
    for idx, (ov, H, W, r, c, tag) in enumerate(targets, 1):
        if time.time() - t0 >= 540.0:
            break
        hv = (H - 1) + (W - 1)
        if hv == 20:
            st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=12.0, tl_stage2=35.0, max_workers=32, max_cubes=384)
        else:
            st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=15.0, tl_cube=30.0, max_workers=32)
        if st == "SAT" and sol is not None:
            g = polys_to_grid35(H, W, r, c, sol)
            v = verify_grid35(g)
            if v["ok"] and v["cuts"] <= 20:
                fp, _ = save_verified_solution(g, tag=f"DEEP_K20_{tag}", out_dir=OUT_DIR)
                print(f"\n{'!'*76}\n!!! HISTORIC K={v['cuts']} CHAMPION FOUND BY DEEP EXACT SAT: {fp} !!!\n  {v}\n{'!'*76}\n", flush=True)
                return
        elif st == "PROVEN_UNSAT":
            deep_unsat += 1
        print(f"  [DEEP-SAT {idx:2d}/{len(targets)} {time.time()-t0:4.0f}s] {H}x{W} ov={ov} -> {st:13s} ({info.get('wall',0):.1f}s) r={r} c={c}", flush=True)
    print(f"PART 2 Summary: {deep_unsat}/{len(targets)} newly PROVEN_UNSAT at K<=20!", flush=True)

    # 3. Topology-First v2 (21 -> 20) directly on our brand-new Family-P champions (X=36 & 13x9 X=35)!
    print("\n--- PART 3 (6 min): Topology-First v2 (21 -> 20) on Family-P X=36 & 13x9 Champions ---", flush=True)
    t_c0 = time.time()
    seen_sigs = set()
    tf_elites = []
    n_topos = 0
    best_emd = 99
    emd2 = 0

    def eval_tf(g, tag):
        nonlocal n_topos, best_emd, emd2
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
        res = gpu_solve_coords_v2(fp, batch_size=4096, n_sweeps=220, seed=91000 + n_topos, warm_frac=0.45, run_endgame=True)
        emd, bY, bX = res["best_emd"], res["best_Y"], res["best_X"]
        if 0 < emd <= 4:
            fp_w = dict(fp); fp_w["Y0"] = bY; fp_w["X0"] = bX
            res2 = gpu_solve_coords_v2(fp_w, batch_size=8192, n_sweeps=500, seed=95000 + n_topos, warm_frac=0.45, run_endgame=True)
            if res2["best_emd"] < emd or res2["zero_hits"]:
                emd, bY, bX = res2["best_emd"], res2["best_Y"], res2["best_X"]
                res = res2
        n_topos += 1
        if emd < best_emd: best_emd = emd
        if emd <= 2: emd2 += 1
        for yz, xz in res["zero_hits"]:
            gz, ok, _ = rasterize_floorplan(fp, yz, xz)
            if ok:
                vz = verify_grid35(gz)
                if vz["ok"] and vz["cuts"] <= 20:
                    fp_s, _ = save_verified_solution(gz, tag=f"TF_K20_{tag}", out_dir=OUT_DIR)
                    print(f"\n{'!'*76}\n!!! HISTORIC K={vz['cuts']} CHAMPION FOUND BY TOPO-FIRST: {fp_s} !!!\n  {vz}\n{'!'*76}\n", flush=True)
                    return "HIT20"
        gb, ok_b, _ = rasterize_floorplan(fp, bY, bX)
        if ok_b:
            tf_elites.append((emd, K, L, X, tag, gb))
            tf_elites.sort(key=lambda x: (x[0], x[1], x[2]))
            tf_elites[:] = tf_elites[:60]
        if emd <= 4 or n_topos % 15 == 0:
            print(f"  [TF #{n_topos:03d} {time.time()-t_c0:4.0f}s] K={K} L={L} X={X} {tag[:18]:18s} -> EMD={emd:2d} (<=2:{emd2})", flush=True)
        return emd

    for ci, (g, v, Hi, Wi, ri, ci_s, dh, fp) in enumerate(famP_list):
        if time.time() - t_c0 >= 220.0:
            break
        surgs = generate_delete_extend_surgeries(g, target_max_cuts=20, max_out=30, rng=rng)
        for si, g20 in enumerate(surgs):
            if time.time() - t_c0 >= 220.0:
                break
            if eval_tf(g20, f"famP{ci}_X{v['X']}_s{si}") == "HIT20":
                return

    hop = 0
    while time.time() - t_c0 < 360.0 and tf_elites:
        hop += 1
        par = tf_elites[int((rng.random() ** 1.5) * min(20, len(tf_elites)))]
        u = rng.random()
        if u < 0.45: cands = op_retract_and_extend(par[5], target_max_cuts=20, max_out=6, rng=rng); opn = "re"
        elif u < 0.70: cands = op_l_corner_flips(par[5], target_max_cuts=20, max_out=6, rng=rng); opn = "lf"
        elif u < 0.88: cands = op_delete_and_new_split(par[5], target_max_cuts=20, max_out=6, rng=rng); opn = "ds"
        else: cands = op_i_to_h_wall_rotations(par[5], target_max_cuts=20, max_out=6, rng=rng); opn = "ih"
        for k_i, gc in enumerate(cands):
            if time.time() - t_c0 >= 360.0:
                break
            if eval_tf(gc, f"h{hop}_{opn}{k_i}") == "HIT20":
                return

    print(f"=== FOLLOW-UP COMPLETE ({time.time()-t0:.0f}s): famP_21={len(famP_list)}, deep_unsat={deep_unsat}, tf_topos={n_topos}, tf_best_emd={best_emd}, tf_emd2={emd2} ===", flush=True)


if __name__ == "__main__":
    main()
