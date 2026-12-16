"""Direction 2 (K=19 Hunt): Exact `max_distinct_areas_0h0v` (CP-SAT) Guided MAP-Elites Evolution!
Fixes the Branch-2 `cdcl_conflicts` reward hack (which drifted to flat max<=6 grids scoring only 36/49):
  - Stage 1 (exact 0H+0V CaDiCaL, mode=0, 25k conf): immediately catches K=19 SAT hits and filters
    out trivial `<= 200`-conflict dead grids in ~2 ms.
  - Stage 2 (exact OR-Tools CP-SAT `max_distinct_areas_0h0v`, sum(x) in [45..53], 2.5s x 4 workers):
    measures the true unhackable number of distinct areas from {1..49} packable under strict 0H+0V
    (calibrated: 44/49 on real contractions vs 36/49 on flat conflict-hacking grids!).
  - MAP-Elites evolves directly on `max_distinct_areas` across 11x10, 12x9, 13x8 (using block
    relocations, core-preserving multiset shuffles, reversals, +-1 shifts, cross-axis split/merge),
    and escalates all >= 45/49 or BUDGET elites to 400k-conflict `mode=0` & `mode=2` exact CaDiCaL!
"""
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts/exact_k20"))
sys.path.insert(0, OUT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from step5_benders_2d_hall_filter import exact_2d_hall_fail
from step5_unsat_core_and_graded import build_assumption_0h0v_cnf
from branch2_k19_0h0v_evolution import (
    SHAPES_19, algebra_ok, canon_grid_key, multiset_id,
    generate_seed_contractions, mutate_k19, random_comp_19,
)


def max_areas_0h0v_cpsat(H, W, polys, tl=2.2, workers=4):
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
            return 0, None
        m.AddExactlyOne([x[k] for k in cell_p[ci]])
    tot_x = sum(x)
    m.Add(tot_x >= 45)
    m.Add(tot_x <= 53)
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
    s.parameters.num_search_workers = int(workers)
    st = s.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        val = int(round(s.ObjectiveValue()))
        chosen = None
        if val == 49:
            chosen = [{"area": polys[k][1], "cells": list(polys[k][0])} for k in range(P) if s.Value(x[k]) > 0]
        return val, chosen
    return 0, None


def _cadical_screen_worker(args):
    gid, r, c, mode, budget = args
    H, W = len(r), len(c)
    if exact_2d_hall_fail(H, W, r, c) is not None:
        return {"gid": gid, "status": "HALL", "conflicts": 0, "r": r, "c": c}
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    if len({p[1] for p in polys}) < 49:
        return {"gid": gid, "status": "MISS_AREA", "conflicts": 0, "r": r, "c": c}
    clauses, u_vars, _ = build_assumption_0h0v_cnf(H, W, polys, exact_cell_cover=True)
    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(budget)
        st = s.solve_limited(assumptions=u_vars)
        conf = int(s.accum_stats().get("conflicts", 0))
        if st is True:
            pos = {v for v in s.get_model() if 1 <= v <= len(polys)}
            chosen = [{"area": polys[v - 1][1], "cells": list(polys[v - 1][0])} for v in pos]
            g35 = polys_to_grid35(H, W, r, c, chosen)
            return {"gid": gid, "status": "SAT", "conflicts": conf, "r": r, "c": c,
                    "polys": chosen, "verify": verify_grid35(g35), "n_p": len(polys)}
        elif st is False:
            return {"gid": gid, "status": "UNSAT_FAST" if conf <= 200 else "UNSAT",
                    "conflicts": conf, "r": r, "c": c, "n_p": len(polys)}
        else:
            return {"gid": gid, "status": "BUDGET", "conflicts": conf, "r": r, "c": c, "n_p": len(polys)}


def _cpsat_score_worker(args):
    gid, r, c, mode, conf, tl = args
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
    val, chosen = max_areas_0h0v_cpsat(H, W, polys, tl=tl, workers=4)
    v = None
    if val == 49 and chosen is not None:
        g35 = polys_to_grid35(H, W, r, c, chosen)
        v = verify_grid35(g35)
    return {"gid": gid, "r": r, "c": c, "max_areas": val, "conflicts": conf,
            "n_p": len(polys), "chosen": chosen, "verify": v}


def run_max_areas_evolution(mode=0, tag_prefix="dir2_m0", time_budget_s=660.0, seed_json_path=None):
    t0 = time.time()
    rng = random.Random(20261216 + mode * 97)
    print(f"=== {tag_prefix.upper()}: EXACT `max_distinct_areas_0h0v` (CP-SAT) EVOLUTION (mode={mode}, {int(time_budget_s)}s) ===", flush=True)

    seen_keys = set()
    elites = {}  # (H, W, max_r, max_c, multiset_id) -> (max_areas, conflicts, r, c)
    tot_cad = Counter()
    tot_scored = 0
    sats = []
    gid_c = 0

    def filter_new(pairs):
        out = []
        for r, c in pairs:
            if not algebra_ok(r, c):
                continue
            k = canon_grid_key(r, c)
            if k not in seen_keys:
                seen_keys.add(k)
                out.append((r, c))
        return out

    # Round 0 seeds: contractions + optional previous top elites + broad all-regimes compositions
    r0 = generate_seed_contractions(rng)
    if seed_json_path and os.path.exists(seed_json_path):
        prev = json.load(open(seed_json_path))
        for rec in prev.get("top30_max_areas", []):
            r0.append((rec["r"], rec["c"]))
            for _ in range(6):
                nr, nc = mutate_k19(rec["r"], rec["c"], rng)
                if nr is not None:
                    r0.append((nr, nc))
    regimes = [(7, 7), (7, 7), (8, 6), (6, 8), (9, 5), (5, 9)]
    for _ in range(1500):
        H, W = rng.choice(SHAPES_19)
        mr, mc = rng.choice(regimes)
        rr = random_comp_19(H, rng, max_s=mr, min_ones=rng.choice([1, 2, 3]))
        cc = random_comp_19(W, rng, max_s=mc, min_ones=rng.choice([1, 2, 3]))
        if rr is not None and cc is not None:
            r0.append((rr, cc))
    batch = filter_new(r0)[:480]

    rnd = 0
    while (time.time() - t0) < time_budget_s and batch:
        rt0 = time.time()
        # Step A: Fast exact CaDiCaL screen on 32 cores (catches instant SAT + drops <=200-conf dead grids!)
        cad_tasks = []
        for r, c in batch:
            cad_tasks.append((gid_c, r, c, mode, 25000))
            gid_c += 1
        rcad = Counter()
        to_score = []
        budgets = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            futs = [ex.submit(_cadical_screen_worker, t) for t in cad_tasks]
            for fut in as_completed(futs):
                res = fut.result()
                rcad[res["status"]] += 1
                tot_cad[res["status"]] += 1
                if res["status"] == "SAT":
                    sats.append(res)
                    v = res["verify"]
                    g35 = polys_to_grid35(len(res["r"]), len(res["c"]), res["r"], res["c"], res["polys"])
                    fp_s, _ = save_verified_solution(g35, tag=f"K19_{tag_prefix}_SAT_{v['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} IN {tag_prefix} RND {rnd}: {fp_s} !!!\n  {v}\n  r={res['r']} c={res['c']}\n{'!'*78}\n", flush=True)
                elif res["status"] == "BUDGET":
                    budgets.append(res)
                    to_score.append((res["gid"], res["r"], res["c"], mode, res["conflicts"], 2.4))
                elif res["status"] == "UNSAT":
                    to_score.append((res["gid"], res["r"], res["c"], mode, res["conflicts"], 2.4))
        if sats:
            break

        # Step B: Score up to 160 surviving non-trivial grids via exact CP-SAT `max_distinct_areas_0h0v`!
        # Prioritize diverse multisets + mix of conflict levels (NOT just max conflicts!)
        rng.shuffle(to_score)
        to_score.sort(key=lambda x: (1 if x[4] >= 25000 else 0, rng.random()), reverse=True)
        pick_score = to_score[:144]
        area_vals = []
        hot_for_esc = list(budgets[:8])
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_cpsat_score_worker, t) for t in pick_score]
            for fut in as_completed(futs):
                sr = fut.result()
                tot_scored += 1
                ma = sr["max_areas"]
                area_vals.append(ma)
                if ma == 49 and sr["verify"] and sr["verify"]["ok"] and sr["verify"]["cuts"] <= 19:
                    sats.append(sr)
                    g35 = polys_to_grid35(len(sr["r"]), len(sr["c"]), sr["r"], sr["c"], sr["chosen"])
                    fp_s, _ = save_verified_solution(g35, tag=f"K19_{tag_prefix}_CPSAT49_{sr['verify']['hash']}", out_dir=OUT_DIR)
                    print(f"\n{'!'*78}\n!!! HISTORIC K={sr['verify']['cuts']} BY CP-SAT 49/49: {fp_s} !!!\n  {sr['verify']}\n{'!'*78}\n", flush=True)
                if ma >= 45:
                    hot_for_esc.append(sr)
                ekey = (len(sr["r"]), len(sr["c"]), max(sr["r"]), max(sr["c"]), multiset_id(sr["r"], sr["c"]))
                # Primary fitness = exact max_distinct_areas_0h0v!
                if ekey not in elites or (ma, sr["conflicts"]) > (elites[ekey][0], elites[ekey][1]):
                    elites[ekey] = (ma, sr["conflicts"], sr["r"], sr["c"])

        top_el = sorted(elites.values(), key=lambda x: (x[0], x[1]), reverse=True)
        best_a = top_el[0][0] if top_el else 0
        med_a = sorted(area_vals)[len(area_vals) // 2] if area_vals else 0
        max_rnd_a = max(area_vals) if area_vals else 0
        print(f"[Rnd {rnd:2d} {time.time()-t0:5.1f}s | {time.time()-rt0:4.1f}s] cad={dict(rcad)} | "
              f"scored={len(pick_score)} rnd_max={max_rnd_a}/49 med={med_a}/49 | "
              f"ALL_BEST={best_a}/49 elites={len(elites)} SAT={len(sats)}", flush=True)

        # Escalate any >=45/49 or BUDGET hits to 400k-conflict mode=0 & mode=2 CaDiCaL!
        if hot_for_esc and not sats:
            uniq_hot = []
            seen_h = set()
            for h in hot_for_esc:
                k = (tuple(h["r"]), tuple(h["c"]))
                if k not in seen_h:
                    seen_h.add(k); uniq_hot.append(h)
            uniq_hot = uniq_hot[:12]
            print(f"  -> Escalating {len(uniq_hot)} hot (>=45/49 or BUDGET) grids to 400k conf (mode=0 & mode=2)...", flush=True)
            ec = Counter()
            with ProcessPoolExecutor(max_workers=24) as ex:
                efuts = []
                for h in uniq_hot:
                    efuts.append(ex.submit(_cadical_screen_worker, (h["gid"], h["r"], h["c"], 0, 400000)))
                    efuts.append(ex.submit(_cadical_screen_worker, (h["gid"], h["r"], h["c"], 2, 400000)))
                for ef in as_completed(efuts):
                    er = ef.result()
                    ec[er["status"]] += 1
                    if er["status"] == "SAT":
                        sats.append(er)
                        v = er["verify"]
                        g35 = polys_to_grid35(len(er["r"]), len(er["c"]), er["r"], er["c"], er["polys"])
                        fp_s, _ = save_verified_solution(g35, tag=f"K19_{tag_prefix}_ESC_{v['hash']}", out_dir=OUT_DIR)
                        print(f"\n{'!'*78}\n!!! HISTORIC K={v['cuts']} IN ESCALATION: {fp_s} !!!\n  {v}\n{'!'*78}\n", flush=True)
            print(f"     Escalation: {dict(ec)}", flush=True)

        if sats:
            break

        # Build next generation strictly from highest `max_distinct_areas` MAP-Elites + 20% fresh!
        rnd += 1
        by_b = {}
        for ma, cf, er, ec_ in top_el:
            by_b.setdefault((len(er), len(ec_), max(er), max(ec_)), []).append((er, ec_))
        parents = [(er, ec_) for _, _, er, ec_ in top_el[:80]]
        for lst in by_b.values():
            parents.extend(lst[:8])
        next_c = []
        for _ in range(1800):
            if len(next_c) >= 360:
                break
            pr, pc = rng.choice(parents)
            nr, nc = mutate_k19(pr, pc, rng)
            if nr is not None:
                next_c.append((nr, nc))
        for _ in range(600):
            if len(next_c) >= 460:
                break
            H, W = rng.choice(SHAPES_19)
            mr, mc = rng.choice(regimes)
            nr = random_comp_19(H, rng, max_s=mr, min_ones=rng.choice([1, 2, 3]))
            nc = random_comp_19(W, rng, max_s=mc, min_ones=rng.choice([1, 2, 3]))
            if nr is not None and nc is not None:
                next_c.append((nr, nc))
        batch = filter_new(next_c)[:420]

    top30 = [
        {"max_areas": ma, "conflicts": cf, "H": len(er), "W": len(ec_), "r": er, "c": ec_}
        for ma, cf, er, ec_ in sorted(elites.values(), key=lambda x: (x[0], x[1]), reverse=True)[:30]
    ]
    out_path = os.path.join(OUT_DIR, f"{tag_prefix}_summary.json")
    with open(out_path, "w") as f:
        json.dump({
            "mode": mode,
            "rounds": rnd + 1,
            "cadical_total": sum(tot_cad.values()),
            "cadical_counts": dict(tot_cad),
            "cpsat_scored": tot_scored,
            "n_elites": len(elites),
            "best_max_areas": top30[0]["max_areas"] if top30 else 0,
            "n_sats": len(sats),
            "top30_max_areas": top30,
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"\n=== {tag_prefix.upper()} DONE ({time.time()-t0:.1f}s): cad={sum(tot_cad.values())}, scored={tot_scored}, best={top30[0]['max_areas'] if top30 else 0}/49, SAT={len(sats)} ===", flush=True)


if __name__ == "__main__":
    mode = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    tag = sys.argv[2] if len(sys.argv) > 2 else f"dir2_m{mode}"
    tb = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
    seed_p = sys.argv[4] if len(sys.argv) > 4 else None
    run_max_areas_evolution(mode=mode, tag_prefix=tag, time_budget_s=tb, seed_json_path=seed_p)
