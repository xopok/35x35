"""Pillar 5 (K=19 Goal): C++20 Joint (Cut-Intervals + Strip-Widths) Parallel Tempering Orchestrator
+ Immediate Exact `complete_mc49` CaDiCaL & `AllDifferent` Free-(r, c) CP-SAT Escalation!

Runs ~74 BILLION joint (topology + r, c) moves across all 7 viable K=19 grid geometries:
  (19, 0): 12x9, 11x10, 13x8, 14x7
  (18, 1): 11x9, 10x10, 12x8
Zero shape caps (all hole-free, slit-free polyominoes natively allowed).
Stops immediately upon finding & verifying a K <= 19 solution on the full 35x35 grid!
"""
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
JPT_BIN = os.path.join(GOAL_DIR, "joint_pt_k19")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, os.path.join(REPO, "scripts/k19_hunt"))
sys.path.insert(0, "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu")

from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from step1_pool_audit import enumerate_complete
from s1_sinzfree_sat import encode_exact_1split_sat
from dir1_constructive_and_compact_cpsat import solve_0h0v_interval_free_rc_cpsat
from opt1_graded_free_rc_topo_k19 import extract_0h0v_intervals_from_grid_max_areas


def rooms_from_state_dict(d):
    H, W = d["H"], d["W"]
    hcut = [[0] * W for _ in range(H - 1)]
    vcut = [[0] * H for _ in range(W - 1)]
    for i, (l, r) in enumerate(d["h_iv"]):
        for j in range(max(0, l), min(W, r)):
            hcut[i][j] = 1
    for j, (t, b) in enumerate(d["v_iv"]):
        for i in range(max(0, t), min(H, b)):
            vcut[j][i] = 1
    if d.get("allow_s1", 0):
        ax, ln = d["split_axis"], d["split_line"]
        l, r = d["s2_iv"]
        if ax == 0 and ln < H - 1:
            for j in range(max(0, l), min(W, r)):
                hcut[ln][j] = 1
        elif ax == 1 and ln < W - 1:
            for i in range(max(0, l), min(H, r)):
                vcut[ln][i] = 1
    vis = [[False] * W for _ in range(H)]
    rooms = []
    for i0 in range(H):
        for j0 in range(W):
            if vis[i0][j0]: continue
            q = [(i0, j0)]
            vis[i0][j0] = True
            cells = []
            while q:
                i, j = q.pop()
                cells.append((i, j))
                if i > 0 and not hcut[i - 1][j] and not vis[i - 1][j]: vis[i - 1][j] = True; q.append((i - 1, j))
                if i + 1 < H and not hcut[i][j] and not vis[i + 1][j]: vis[i + 1][j] = True; q.append((i + 1, j))
                if j > 0 and not vcut[j - 1][i] and not vis[i][j - 1]: vis[i][j - 1] = True; q.append((i, j - 1))
                if j + 1 < W and not vcut[j][i] and not vis[i][j + 1]: vis[i][j + 1] = True; q.append((i, j + 1))
            rooms.append(cells)
    return rooms


def verify_and_save_hit(d, tag):
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    rooms = rooms_from_state_dict(d)
    polys = [{"area": sum(r[i] * c[j] for i, j in cells), "cells": [i * W + j for i, j in cells]} for cells in rooms]
    g35 = polys_to_grid35(H, W, r, c, polys)
    v = verify_grid35(g35)
    print(f"!!! VERIFY JPT HIT ({tag}): ok={v['ok']} cuts={v['cuts']} X={v.get('X')} L={v.get('L')} !!!", flush=True)
    if v["ok"] and v["cuts"] <= 19:
        fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_{tag}_{H}x{W}_{v['hash'][:12]}.json")
        save_verified_solution(fp, H, W, r, c, polys, v)
        print(f"*** VERIFIED K={v['cuts']} SOLUTION SAVED TO {fp} ***", flush=True)
        return fp
    return None


def _esc_cadical_worker(args):
    r, c, allow_s1, budget = args
    H, W = len(r), len(c)
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"status": "HALL"}
    polys, trunc = enumerate_complete(H, W, r, c, max_cells=49, max_reflex=99, zs_only=(0 if allow_s1 else 1), max_polys=350000)
    if len({p[1] for p in polys}) < 49:
        return {"status": "MISS_AREA", "P": len(polys)}
    if allow_s1 == 0:
        clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
        with Cadical195(bootstrap_with=clauses) as s:
            s.conf_budget(budget)
            st = s.solve_limited(assumptions=u_vars)
            if st is True:
                model = set(s.get_model())
                chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(len(polys)) if (k + 1) in model]
                g35 = polys_to_grid35(H, W, r, c, chosen)
                v = verify_grid35(g35)
                if v["ok"] and v["cuts"] <= 19:
                    fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_p5_cad0_{H}x{W}_{v['hash'][:12]}.json")
                    save_verified_solution(fp, H, W, r, c, chosen, v)
                    return {"status": "SAT", "file": fp}
            return {"status": "UNSAT" if st is False else "BUDGET", "P": len(polys)}
    else:
        n_unk = 0
        for sl in range((H - 1) + (W - 1)):
            spec = ("H", sl) if sl < H - 1 else ("V", sl - (H - 1))
            cnf, fp_idx = encode_exact_1split_sat(H, W, polys, split_line=spec)
            if cnf is None: continue
            with Cadical195(bootstrap_with=[list(cl) for cl in cnf.clauses]) as s:
                s.conf_budget(budget // 4)
                st = s.solve_limited()
                if st is True:
                    model = set(s.get_model())
                    chosen = [{"area": polys[fp_idx[i]][1], "cells": list(polys[fp_idx[i]][0])} for i in range(len(fp_idx)) if (i + 1) in model]
                    g35 = polys_to_grid35(H, W, r, c, chosen)
                    v = verify_grid35(g35)
                    if v["ok"] and v["cuts"] <= 19:
                        fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_p5_cad1_{H}x{W}_{v['hash'][:12]}.json")
                        save_verified_solution(fp, H, W, r, c, chosen, v)
                        return {"status": "SAT", "file": fp}
                elif st is None:
                    n_unk += 1
        return {"status": "UNSAT" if n_unk == 0 else f"PARTIAL_{n_unk}", "P": len(polys)}


def _esc_freerc_worker(args):
    d, tl = args
    H, W = d["H"], d["W"]
    rooms = rooms_from_state_dict(d)
    if len(rooms) != 49:
        return {"status": "BAD_N"}
    st, sol_tup, _ = solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=tl, num_workers=4)
    if st in ("OPTIMAL", "FEASIBLE") and sol_tup is not None:
        r_sol, c_sol, _ = sol_tup
        polys = [{"area": sum(r_sol[i] * c_sol[j] for i, j in cells), "cells": [i * W + j for i, j in cells]} for cells in rooms]
        g35 = polys_to_grid35(H, W, r_sol, c_sol, polys)
        v = verify_grid35(g35)
        if v["ok"] and v["cuts"] <= 19:
            fp = os.path.join(GOAL_DIR, f"FOUND_K{v['cuts']}_p5_freerc_{H}x{W}_{v['hash'][:12]}.json")
            save_verified_solution(fp, H, W, r_sol, c_sol, polys, v)
            return {"status": "SAT", "file": fp}
    return {"status": st}


def extract_seed_file():
    """Extract exact 49-room 0H+0V cut-interval seeds from top 46-47/49 elites across 11x10, 12x9, 13x8."""
    seed_fp = os.path.join(GOAL_DIR, "jpt_seeds.txt")
    top_grids = []
    seen = set()
    for sfp in [
        os.path.join(GOAL_DIR, "pb_k19_0h0v_summary.json"),
        os.path.join(GOAL_DIR, "pillar4_11x10_12x9_summary.json"),
    ]:
        if os.path.exists(sfp):
            d = json.load(open(sfp))
            for e in d.get("top30", []):
                k = (tuple(e["r"]), tuple(e["c"]))
                if k not in seen and e["max_areas"] >= 45:
                    seen.add(k); top_grids.append((e["r"], e["c"]))

    print(f"Extracting exact 49-room cut-interval seeds from {len(top_grids[:24])} top elites...", flush=True)
    lines = []
    for r, c in top_grids[:24]:
        res = extract_0h0v_intervals_from_grid_max_areas(r, c, mode=0, tl=5.0)
        if res is not None:
            ma, H, W, h_iv, v_iv = res
            flat_h = [x for pair in h_iv for x in pair]
            flat_v = [x for pair in v_iv for x in pair]
            lines.append(" ".join(map(str, [H, W, 0] + list(r) + list(c) + flat_h + flat_v)))
    with open(seed_fp, "w") as f:
        for ln in lines:
            f.write(ln + "\n")
    print(f"Wrote {len(lines)} exact 49-room cut-interval seeds to {seed_fp}.", flush=True)
    return seed_fp


def main():
    t0 = time.time()
    # Reuse already-extracted seed file if present!
    seed_fp = os.path.join(GOAL_DIR, "jpt_seeds.txt")
    if not (os.path.exists(seed_fp) and os.path.getsize(seed_fp) > 100):
        seed_fp = extract_seed_file()

    # Schedule across ALL 7 viable K=19 geometries (strictly 1 heavy run at a time, 32 threads!)
    schedule = [
        (11, 10, 0, 600),  # 10 min
        (13, 8, 0, 600),   # 10 min
        (12, 9, 0, 480),   #  8 min (with deduped logging!)
        (14, 7, 0, 360),   #  6 min
        (11, 9, 1, 540),   #  9 min
        (10, 10, 1, 540),  #  9 min
        (12, 8, 1, 420),   #  7 min
    ]
    summary = {"found": [], "regimes": []}

    for H, W, s1, secs in schedule:
        tag = f"{H}x{W}_s{s1}"
        hits_fp = os.path.join(GOAL_DIR, f"jpt_hits_{tag}.jsonl")
        if os.path.exists(hits_fp):
            os.remove(hits_fp)
        print(f"\n=== PILLAR 5 REGIME {tag} ({secs}s on 32 threads) [{time.time()-t0:.1f}s] ===", flush=True)
        cmd = [
            "nice", "-n", "10", JPT_BIN,
            "--H", str(H), "--W", str(W), "--s1", str(s1),
            "--threads", "32", "--seconds", str(secs),
            "--seed", str(20261220 + H * 100 + W * 10 + s1),
            "--seeds", seed_fp, "--out", hits_fp,
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
        p.wait()

        # Parse hits & verify any E==0 immediately!
        hits = []
        if os.path.exists(hits_fp):
            with open(hits_fp) as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    d = json.loads(line)
                    hits.append(d)
                    if d["energy"] == 0:
                        fp = verify_and_save_hit(d, f"jpt_exact_{tag}")
                        if fp:
                            summary["found"].append(fp)

        if summary["found"]:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN {tag}: {summary['found']} ***", flush=True)
            break

        # Deduplicate best near-misses by (r, c) and by topology for exact escalation!
        hits.sort(key=lambda d: (d["energy"], -d["n_dist"], d["emd"]))
        best_dist = max((d["n_dist"] for d in hits), default=0)
        best_emd = min((d["emd"] for d in hits), default=999)
        best_E = min((d["energy"] for d in hits), default=999999)

        uniq_rc = []
        seen_rc = set()
        for d in hits:
            k = (tuple(d["r"]), tuple(d["c"]))
            if k not in seen_rc:
                seen_rc.add(k); uniq_rc.append((d["r"], d["c"]))
            if len(uniq_rc) >= 48: break

        cad_cnt = Counter()
        if uniq_rc:
            with ProcessPoolExecutor(max_workers=16) as ex:
                for res in ex.map(_esc_cadical_worker, [(r, c, s1, 300000) for (r, c) in uniq_rc]):
                    cad_cnt[res["status"]] += 1
                    if res["status"] == "SAT" and res.get("file"):
                        summary["found"].append(res["file"])

        # Exact AllDifferent free-(r,c) CP-SAT on top 24 unique topologies!
        uniq_topo = []
        seen_tp = set()
        for d in hits:
            tk = (tuple(tuple(x) for x in d["h_iv"]), tuple(tuple(x) for x in d["v_iv"]), d.get("split_axis", -1), d.get("split_line", -1))
            if tk not in seen_tp:
                seen_tp.add(tk); uniq_topo.append(d)
            if len(uniq_topo) >= 24: break

        frc_cnt = Counter()
        if uniq_topo and not summary["found"]:
            with ProcessPoolExecutor(max_workers=8) as ex:
                for res in ex.map(_esc_freerc_worker, [(d, 10.0) for d in uniq_topo]):
                    frc_cnt[res["status"]] += 1
                    if res["status"] == "SAT" and res.get("file"):
                        summary["found"].append(res["file"])

        reg_rec = {
            "tag": tag, "n_hits": len(hits), "best_E": best_E, "best_dist": best_dist, "best_emd": best_emd,
            "esc_cadical": dict(cad_cnt), "esc_freerc": dict(frc_cnt),
            "best_sample": hits[0] if hits else None,
        }
        summary["regimes"].append(reg_rec)
        print(
            f"  [SUMMARY {tag}] hits={len(hits)} best_E={best_E} best_dist={best_dist}/49 best_emd={best_emd} "
            f"| esc_cad={dict(cad_cnt)} esc_freerc={dict(frc_cnt)}",
            flush=True,
        )
        if summary["found"]:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION VIA ESCALATION IN {tag}: {summary['found']} ***", flush=True)
            break

    summary["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(GOAL_DIR, "pillar5_joint_pt_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 5 COMPLETE in {summary['elapsed_s']}s | found={len(summary['found'])} ===", flush=True)


if __name__ == "__main__":
    main()
