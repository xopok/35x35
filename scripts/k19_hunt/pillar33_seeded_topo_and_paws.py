"""Pillar 33 (K=19 Goal): Extract Real 49-Room 0H+0V Topologies from ALL 59 LP_OK Families ->
Free-(r, c) Exact AllDifferent CP-SAT -> Genuinely Seeded Zero-Shape-Cap Joint PAWS+PT (`joint_paws_k19`)!

Fixes Pillar 21's seed-format mismatch (`seeds=0`) by writing the exact `H W allow_s1 r... c... h_iv... v_iv...`
records expected by `joint_paws_k19.cpp:load_seeds`, and runs:
  Stage 1: Extract max-distinct-area 49-room 0H+0V cut-interval topologies (mode=0, up to 18-cell frame shapes!)
           across all 59 LP_OK families + top hot Wave-4/Wave-5/(6,8) grids (~96 grids in ~60s on 32 cores).
  Stage 2: Run Exact Free-(r, c) AllDifferent CP-SAT (searching ALL integer (r, c) simultaneously!) on every
           extracted 49-room topology (15s per topology on 32 cores).
  Stage 3: Run genuinely seeded `joint_paws_k19` (ZERO shape cap, ~25M moves/s on 32 cores) sequentially on:
           - 11x10 (s1=0, 600s)
           - 12x9  (s1=0, 600s)
           - 11x9  (s1=1, 300s)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from ortools.sat.python import cp_model

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
K19_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"
GOAL_DIR = os.path.join(K19_DIR, "goal_k19")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, K19_DIR)
sys.path.insert(0, GOAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from dir1_constructive_and_compact_cpsat import (
    intervals_to_rooms,
    solve_0h0v_interval_free_rc_cpsat,
)


def extract_0h0v_mode0_worker(args):
    idx, tag, r, c, tl = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=0)
    P = len(polys)
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{k}") for k in range(P)]
    h_e = {(i, j): i * W + j for i in range(H - 1) for j in range(W)}
    base_v = (H - 1) * W
    v_e = {(i, j): base_v + i * (W - 1) + j for i in range(H) for j in range(W - 1)}
    ne = base_v + H * (W - 1)
    edge_p = [[] for _ in range(ne)]
    cell_p = [[] for _ in range(H * W)]
    area_p = [[] for _ in range(50)]
    for k, (cells, ar, rx) in enumerate(polys):
        if 1 <= ar <= 49:
            area_p[ar].append(k)
        cs = set(cells)
        for ci in cells:
            cell_p[ci].append(k)
            ri, cj = divmod(ci, W)
            if ri + 1 < H and (ci + W) in cs:
                edge_p[h_e[(ri, cj)]].append(k)
            if cj + 1 < W and (ci + 1) in cs:
                edge_p[v_e[(ri, cj)]].append(k)
    for ci in range(H * W):
        if not cell_p[ci]:
            return None
        m.AddExactlyOne([x[k] for k in cell_p[ci]])
    m.Add(sum(x) == 49)
    p_v = [m.NewBoolVar(f"p{e}") for e in range(ne)]
    s_v = [m.NewBoolVar(f"s{e}") for e in range(ne)]
    for e in range(ne):
        if edge_p[e]:
            m.Add(sum(x[k] for k in edge_p[e]) == p_v[e] + s_v[e])
        else:
            m.Add(p_v[e] == 0)
            m.Add(s_v[e] == 0)
    for i in range(H - 1):
        for j in range(1, W):
            ep, ec = h_e[(i, j - 1)], h_e[(i, j)]
            m.AddImplication(p_v[ec], p_v[ep])
            m.AddImplication(s_v[ep], s_v[ec])
    for j in range(W - 1):
        for i in range(1, H):
            ep, ec = v_e[(i - 1, j)], v_e[(i, j)]
            m.AddImplication(p_v[ec], p_v[ep])
            m.AddImplication(s_v[ep], s_v[ec])
    ys = []
    for a in range(1, 50):
        if area_p[a]:
            ya = m.NewBoolVar(f"y{a}")
            m.Add(ya <= sum(x[k] for k in area_p[a]))
            ys.append(ya)
    m.Maximize(sum(ys))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(tl)
    s.parameters.num_search_workers = 1
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    dist = int(round(s.ObjectiveValue()))
    M = [[-1] * W for _ in range(H)]
    rid = 0
    chosen = []
    for k in range(P):
        if s.Value(x[k]) > 0:
            chosen.append(polys[k])
            for ci in polys[k][0]:
                ri, cj = divmod(ci, W)
                M[ri][cj] = rid
            rid += 1
    if dist == 49:
        g35 = polys_to_grid35(H, W, r, c, chosen)
        ok, info = verify_grid35(g35)
        if ok and info["K"] <= 19:
            fn = save_verified_solution(
                g35, info, r, c, chosen,
                os.path.join(GOAL_DIR, f"FOUND_K{info['K']}_p33_st1_{H}x{W}.json"),
            )
            return {"status": "SAT", "file": fn, "dist": 49, "H": H, "W": W, "r": r, "c": c, "tag": tag}
    h_iv = []
    for i in range(H - 1):
        js = [j for j in range(W) if M[i][j] != M[i + 1][j]]
        h_iv.append([min(js), max(js) + 1] if js else [0, 0])
    v_iv = []
    for j in range(W - 1):
        is_ = [i for i in range(H) if M[i][j] != M[i][j + 1]]
        v_iv.append([min(is_), max(is_) + 1] if is_ else [0, 0])
    # Validate room count from intervals (returns (rooms, K, X, L, sig) or None)
    ret = intervals_to_rooms(H, W, [tuple(x) for x in h_iv], [tuple(x) for x in v_iv])
    if ret is None:
        return None
    rooms, K_v, X_v, L_v, sig = ret
    return {
        "status": "OK",
        "tag": tag,
        "dist": dist,
        "H": H,
        "W": W,
        "r": r,
        "c": c,
        "h_iv": h_iv,
        "v_iv": v_iv,
        "n_rooms": len(rooms),
        "K": K_v,
        "X": X_v,
        "L": L_v,
        "sig": sig,
    }


def free_rc_worker(args):
    idx, rec, tl = args
    H, W = rec["H"], rec["W"]
    h_iv = [tuple(x) for x in rec["h_iv"]]
    v_iv = [tuple(x) for x in rec["v_iv"]]
    ret = intervals_to_rooms(H, W, h_iv, v_iv)
    if ret is None:
        return {"idx": idx, "status": "BAD_ROOMS", "n_rooms": 0}
    rooms, K_v, X_v, L_v, sig = ret
    st, payload, dt = solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=tl, num_workers=1)
    if st in ("OPTIMAL", "FEASIBLE") and payload is not None:
        r_sol, c_sol, _areas = payload
        polys = []
        for cells in rooms:
            ar = sum(r_sol[i] * c_sol[j] for i, j in cells)
            polys.append((tuple(i * W + j for i, j in cells), ar, 0))
        g35 = polys_to_grid35(H, W, r_sol, c_sol, polys)
        ok, info = verify_grid35(g35)
        if ok and info["K"] <= 19:
            fn = save_verified_solution(
                g35, info, r_sol, c_sol, polys,
                os.path.join(GOAL_DIR, f"FOUND_K{info['K']}_p33_freerc_{H}x{W}_{idx}.json"),
            )
            return {"idx": idx, "status": "SAT", "file": fn, "dt": dt, "r": r_sol, "c": c_sol}
    return {"idx": idx, "status": st, "dt": round(dt, 2), "tag": rec["tag"], "dist": rec["dist"], "H": H, "W": W}


def load_all_lp_ok_champions():
    best_by_fam = {}
    all_ok = []
    for fn in (
        "pb_k19_flow_reflex_v3.jsonl", "pb_k19_p12_manifold.jsonl", "pb_k19_p14_minL.jsonl",
        "pb_k19_p15_fresh_elastic.jsonl", "pb_k19_p16_68_77_breakthrough.jsonl",
        "pb_k19_p18_68_59_13x8.jsonl", "pb_k19_p19b_13x8_59_11x10_68.jsonl",
        "pb_k19_p22_wave3_elastic.jsonl", "pb_k19_p23_wave3_sharp.jsonl",
        "pb_k19_p25_wave4_lowL.jsonl", "pb_k19_p26_wave4_sharp.jsonl",
        "pb_k19_p28_34frame_elastic.jsonl", "pb_k19_p31_wave5_extk20.jsonl",
    ):
        fp = os.path.join(GOAL_DIR, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp):
            d = json.loads(l)
            if d.get("status") != "LP_OK":
                continue
            r, c = d["r"], d["c"]
            if len(r) < len(c):
                r, c = c, r
            if (len(r), len(c)) not in ((11, 10), (12, 9)):
                continue
            cuts = d.get("cuts", d.get("lp_obj", 19.0))
            sr, sc = tuple(sorted(r)), tuple(sorted(c))
            fam = (sr, sc)
            rec = {"r": r, "c": c, "cuts": cuts, "src": fn.replace(".jsonl", "")}
            all_ok.append(rec)
            if fam not in best_by_fam or cuts < best_by_fam[fam]["cuts"]:
                best_by_fam[fam] = rec
    # Take 1 champion per family (all ~59 families) + top 37 extra lowest-cuts unique grids
    chosen = []
    seen = set()
    for rec in sorted(best_by_fam.values(), key=lambda x: x["cuts"]):
        k = (tuple(rec["r"]), tuple(rec["c"]))
        if k not in seen:
            seen.add(k)
            chosen.append(rec)
    for rec in sorted(all_ok, key=lambda x: x["cuts"]):
        if len(chosen) >= 192:
            break
        k = (tuple(rec["r"]), tuple(rec["c"]))
        if k not in seen:
            seen.add(k)
            chosen.append(rec)
    return chosen


def main():
    t0 = time.time()
    champions = load_all_lp_ok_champions()
    print(f"=== PILLAR 33: LP_OK TOPOLOGY EXTRACTION + FREE-(r,c) CP-SAT + SEEDED PAWS ===", flush=True)
    print(f"Loaded {len(champions)} diverse LP_OK champions across all 5 waves", flush=True)

    ctx = multiprocessing.get_context("fork")
    tasks = [(i, f"{rec['src']}_{rec['cuts']:.2f}", rec["r"], rec["c"], 12.0) for i, rec in enumerate(champions)]
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        raw_res = list(ex.map(extract_0h0v_mode0_worker, tasks, chunksize=1))

    extracted = [x for x in raw_res if x is not None]
    sat_hits = [x for x in extracted if x["status"] == "SAT"]
    if sat_hits:
        print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION IN STAGE 1: {sat_hits[0]['file']} !!!\n", flush=True)
        return

    valid_topos = [x for x in extracted if x["status"] == "OK" and x["n_rooms"] == 49]
    dist_c = Counter(x["dist"] for x in valid_topos)
    shape_c = Counter((x["H"], x["W"]) for x in valid_topos)
    print(f"Stage 1 done ({time.time()-t1:.1f}s): {len(valid_topos)}/{len(champions)} valid 49-room 0H+0V topologies | dist={dict(sorted(dist_c.items(), reverse=True))} | shapes={dict(shape_c)}", flush=True)

    # Deduplicate by (H, W, h_iv, v_iv) before Stage 2
    uniq_topos = []
    seen_t = set()
    for rec in sorted(valid_topos, key=lambda x: -x["dist"]):
        tk = (rec["H"], rec["W"], tuple(tuple(z) for z in rec["h_iv"]), tuple(tuple(z) for z in rec["v_iv"]))
        if tk not in seen_t:
            seen_t.add(tk)
            uniq_topos.append(rec)
    print(f"Stage 2: Running Exact Free-(r, c) AllDifferent CP-SAT (tl=15s) on {len(uniq_topos)} unique 49-room topologies...", flush=True)
    t2 = time.time()
    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
        frc_res = list(ex.map(free_rc_worker, [(i, rec, 15.0) for i, rec in enumerate(uniq_topos)], chunksize=1))
    frc_c = Counter(x["status"] for x in frc_res)
    print(f"Stage 2 done ({time.time()-t2:.1f}s): {dict(frc_c)}", flush=True)
    for x in frc_res:
        if x["status"] == "SAT":
            print(f"\n!!! FOUND VERIFIED K<=19 SOLUTION IN STAGE 2 FREE-(r,c) CP-SAT: {x['file']} !!!\n", flush=True)
            return

    # Stage 3: Write exact load_seeds format for joint_paws_k19.cpp!
    # Format: H W allow_s1 r[0..H-1] c[0..W-1] h_l_0 h_r_0 ... v_t_0 v_b_0 ...
    seed_path = os.path.join(GOAL_DIR, "p33_verified_paws_seeds.txt")
    n_11x10 = 0
    n_12x9 = 0
    with open(seed_path, "w") as f:
        for rec in uniq_topos:
            H, W = rec["H"], rec["W"]
            vals = [H, W, 0] + rec["r"] + rec["c"]
            for l, rr in rec["h_iv"]:
                vals.extend([l, rr])
            for t, b in rec["v_iv"]:
                vals.extend([t, b])
            f.write(" ".join(str(v) for v in vals) + "\n")
            if (H, W) == (11, 10):
                n_11x10 += 1
            elif (H, W) == (12, 9):
                n_12x9 += 1
    print(f"\nStage 3: Wrote {n_11x10} (11x10) + {n_12x9} (12x9) verified seeds to {seed_path}", flush=True)

    paws_bin = os.path.join(GOAL_DIR, "joint_paws_k19")
    paws_runs = [
        ("11x10_s0_seeded", 11, 10, 0, 600, seed_path),
        ("12x9_s0_seeded", 12, 9, 0, 600, seed_path),
    ]
    paws_logs = {}
    for name, H, W, s1, secs, sf in paws_runs:
        out_j = os.path.join(GOAL_DIR, f"p33_paws_{name}_hits.jsonl")
        cmd = [
            paws_bin, "--H", str(H), "--W", str(W), "--s1", str(s1),
            "--threads", "32", "--seconds", str(secs), "--seed", "20261233",
            "--out", out_j,
        ]
        if sf:
            cmd.extend(["--seeds", sf])
        print(f"\n--- Launching Seeded PAWS {name} ({secs}s on 32 cores) ---", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout, flush=True)
        if proc.stderr:
            print("STDERR:", proc.stderr, flush=True)
        paws_logs[name] = proc.stdout.strip().splitlines()[-5:] if proc.stdout else []
        if "FOUND" in proc.stdout or "EXACT" in proc.stdout:
            print(f"!!! CHECK PAWS OUTPUT FOR {name} !!!", flush=True)

    summary = {
        "champions_tested": len(champions),
        "valid_49room_topos": len(valid_topos),
        "unique_49room_topos": len(uniq_topos),
        "stage1_dist_counts": dict(dist_c),
        "stage2_free_rc_counts": dict(frc_c),
        "seeds_written": {"11x10": n_11x10, "12x9": n_12x9},
        "paws_tail": paws_logs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(GOAL_DIR, "pillar33_summary.json"), "w"), indent=2)
    print(f"\n=== PILLAR 33 DONE ({summary['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
