"""Option 1 (K=19 Hunt): Graded Free-(r, c) Cut-Interval Topology Basin-Hopping + 67-UNKNOWN Deep Closure!

Upgrades Direction 1B's compact 21-variable free-(r, c) CP-SAT (which recovered the external engineer's
exact K=20 (r, c) from topology alone in 5.02s!) with:
  1. Exact GRADED objective `Maximize(distinct_areas in {1..49})` over ALL integer (r, c) simultaneously:
     for each a in 1..49, y[a] <= sum_r b[r, a] where b[r, a] => room_areas[r] == a!
     Turns topology search from a blind pass/fail walk into a hill-climb (42 -> 45 -> 47 -> 48 -> 49!).
  2. Seeds directly from:
     - Extracted 0H+0V cut-interval topologies of our 47/49 (13x8) and 46/49 (12x9, 13x8) near-misses
       from Directions 2 & 3,
     - Contracted external K=20 interval topologies (11x10 & 12x9),
     - Deep 25s resolution of Direction 1B's 67 UNKNOWN topologies (re-generated deterministically).
  3. Runs MAP-Elites / Basin-Hopping over 0H+0V cut-interval endpoints (h_l, h_r, v_t, v_b) on
     11x10, 12x9, and 13x8 (K <= 19), escalating every topology reaching >= 46/49 to 30s exact
     AllDifferent free-(r, c) CP-SAT!
"""
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from ortools.sat.python import cp_model

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt"

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, OUT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from dir1_constructive_and_compact_cpsat import (
    RECT_TABLE_49, intervals_to_rooms, solve_0h0v_interval_free_rc_cpsat,
    extract_0h0v_intervals_from_ext_k20, generate_k19_0h0v_interval_topologies,
)


def extract_0h0v_intervals_from_grid_max_areas(r, c, mode=2, tl=6.0):
    """Run fixed-(r,c) max_distinct_areas CP-SAT on a near-miss grid and return its 49-room 0H+0V intervals."""
    H, W = len(r), len(c)
    polys = enumerate_polys_zs(H, W, r, c, mode=mode, max_c2_cells=5)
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
    m.Add(sum(x) == 49)  # Exact 49 rooms so topology is a valid 49-room K=19 cut-interval seed!
    p_v = [m.NewBoolVar(f"p{e}") for e in range(ne)]
    s_v = [m.NewBoolVar(f"s{e}") for e in range(ne)]
    for e in range(ne):
        if edge_p[e]:
            m.Add(sum(x[k] for k in edge_p[e]) == p_v[e] + s_v[e])
        else:
            m.Add(p_v[e] == 0); m.Add(s_v[e] == 0)
    for i in range(H - 1):
        for j in range(1, W):
            ep, ec = h_e[(i, j - 1)], h_e[(i, j)]
            m.AddImplication(p_v[ec], p_v[ep]); m.AddImplication(s_v[ep], s_v[ec])
    for j in range(W - 1):
        for i in range(1, H):
            ep, ec = v_e[(i - 1, j)], v_e[(i, j)]
            m.AddImplication(p_v[ec], p_v[ep]); m.AddImplication(s_v[ep], s_v[ec])
    ys = []
    for a in range(1, 50):
        if area_p[a]:
            ya = m.NewBoolVar(f"y{a}")
            m.Add(ya <= sum(x[k] for k in area_p[a]))
            ys.append(ya)
    m.Maximize(sum(ys))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(tl)
    s.parameters.num_search_workers = 8
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    M = [[-1] * W for _ in range(H)]
    rid = 0
    for k in range(P):
        if s.Value(x[k]) > 0:
            for ci in polys[k][0]:
                ri, cj = divmod(ci, W)
                M[ri][cj] = rid
            rid += 1
    h_iv = []
    for i in range(H - 1):
        js = [j for j in range(W) if M[i][j] != M[i + 1][j]]
        h_iv.append((min(js), max(js) + 1) if js else (0, 0))
    v_iv = []
    for j in range(W - 1):
        is_ = [i for i in range(H) if M[i][j] != M[i][j + 1]]
        v_iv.append((min(is_), max(is_) + 1) if is_ else (0, 0))
    return int(round(s.ObjectiveValue())), H, W, h_iv, v_iv


def solve_graded_free_rc_cpsat(H, W, rooms, time_limit_s=3.5, num_workers=4):
    """Exact 21-variable free-(r, c) CP-SAT maximizing distinct areas matched in {1..49} across ALL (r, c)!"""
    m = cp_model.CpModel()
    r = [m.NewIntVar(1, 15, f"r{i}") for i in range(H)]
    c = [m.NewIntVar(1, 15, f"c{j}") for j in range(W)]
    m.Add(sum(r) == 35)
    m.Add(sum(c) == 35)

    col_span_cache = {}
    row_span_cache = {}
    room_areas = []
    min_areas = []
    for ridx, cells in enumerate(rooms):
        min_areas.append(len(cells))
        rs = [i for i, j in cells]; cs = [j for i, j in cells]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if len(cells) == (r1 - r0 + 1) * (c1 - c0 + 1):
            if (r0, r1) not in row_span_cache:
                row_span_cache[(r0, r1)] = r[r0] if r0 == r1 else m.NewIntVar(r1 - r0 + 1, 35, f"rs_{r0}_{r1}")
                if r0 != r1: m.Add(row_span_cache[(r0, r1)] == sum(r[r0:r1 + 1]))
            if (c0, c1) not in col_span_cache:
                col_span_cache[(c0, c1)] = c[c0] if c0 == c1 else m.NewIntVar(c1 - c0 + 1, 35, f"cs_{c0}_{c1}")
                if c0 != c1: m.Add(col_span_cache[(c0, c1)] == sum(c[c0:c1 + 1]))
            ra = m.NewIntVar(len(cells), 49, f"ra_{ridx}")
            m.AddAllowedAssignments([ra, row_span_cache[(r0, r1)], col_span_cache[(c0, c1)]], RECT_TABLE_49)
            room_areas.append(ra)
        else:
            by_row = {}
            for i, j in cells:
                by_row.setdefault(i, []).append(j)
            row_sigs = [(i, tuple(sorted(js))) for i, js in sorted(by_row.items())]
            blocks = []
            for i, jtup in row_sigs:
                if blocks and blocks[-1][1] == i - 1 and blocks[-1][2] == jtup:
                    blocks[-1][1] = i
                else:
                    blocks.append([i, i, jtup])
            terms = []
            for bi, (br0, br1, jtup) in enumerate(blocks):
                if (br0, br1) not in row_span_cache:
                    row_span_cache[(br0, br1)] = r[br0] if br0 == br1 else m.NewIntVar(br1 - br0 + 1, 35, f"rs_{br0}_{br1}")
                    if br0 != br1: m.Add(row_span_cache[(br0, br1)] == sum(r[br0:br1 + 1]))
                runs = []
                s0 = jtup[0]; prev = jtup[0]
                for x in jtup[1:]:
                    if x == prev + 1: prev = x
                    else: runs.append((s0, prev)); s0 = x; prev = x
                runs.append((s0, prev))
                for c0, c1 in runs:
                    if (c0, c1) not in col_span_cache:
                        col_span_cache[(c0, c1)] = c[c0] if c0 == c1 else m.NewIntVar(c1 - c0 + 1, 35, f"cs_{c0}_{c1}")
                        if c0 != c1: m.Add(col_span_cache[(c0, c1)] == sum(c[c0:c1 + 1]))
                    t = m.NewIntVar(1, 49, f"t_{ridx}_{bi}_{c0}")
                    m.AddAllowedAssignments([t, row_span_cache[(br0, br1)], col_span_cache[(c0, c1)]], RECT_TABLE_49)
                    terms.append(t)
            if len(terms) == 1:
                room_areas.append(terms[0])
            else:
                ra = m.NewIntVar(len(cells), 49, f"ra_{ridx}")
                m.Add(ra == sum(terms))
                room_areas.append(ra)

    # Graded objective: maximize number of distinct target areas in {1..49} achieved!
    ys = []
    for a in range(1, 50):
        cands = [ridx for ridx in range(49) if min_areas[ridx] <= a]
        if not cands:
            continue
        ya = m.NewBoolVar(f"y{a}")
        bs = []
        for ridx in cands:
            b = m.NewBoolVar(f"b_{ridx}_{a}")
            m.Add(room_areas[ridx] == a).OnlyEnforceIf(b)
            bs.append(b)
        m.Add(sum(bs) >= ya)
        ys.append(ya)
    m.Maximize(sum(ys))

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(time_limit_s)
    s.parameters.num_search_workers = int(num_workers)
    t0 = time.time()
    st = s.Solve(m)
    dt = time.time() - t0
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        val = int(round(s.ObjectiveValue()))
        rv = [int(s.Value(v)) for v in r]
        cv = [int(s.Value(v)) for v in c]
        areas = [int(s.Value(v)) for v in room_areas]
        return val, s.StatusName(st), (rv, cv, areas), dt
    return 0, s.StatusName(st), None, dt


def mutate_0h0v_intervals(H, W, h_iv, v_iv, rng, max_tries=45):
    """Mutate 1-4 cut-interval endpoints keeping 49 simply-connected rooms and K <= (H-1)+(W-1)."""
    for _ in range(max_tries):
        hi = list(h_iv); vi = list(v_iv)
        n_steps = rng.randint(1, 5)
        for _s in range(n_steps):
            if rng.random() < 0.52:
                idx = rng.randrange(H - 1)
                a, b = hi[idx]
                if rng.random() < 0.5:
                    a = max(0, min(b - 1, a + rng.choice([-2, -1, 1, 2])))
                else:
                    b = max(a + 1, min(W, b + rng.choice([-2, -1, 1, 2])))
                hi[idx] = (a, b)
            else:
                idx = rng.randrange(W - 1)
                a, b = vi[idx]
                if rng.random() < 0.5:
                    a = max(0, min(b - 1, a + rng.choice([-2, -1, 1, 2])))
                else:
                    b = max(a + 1, min(H, b + rng.choice([-2, -1, 1, 2])))
                vi[idx] = (a, b)
            res = intervals_to_rooms(H, W, hi, vi)
            if res is not None:
                rooms, K, X, L, sig = res
                if K <= 19:
                    return hi, vi, rooms, K, X, L, sig
    return None


def _worker_graded(args):
    idx, src, H, W, hi, vi, rooms, K, X, L, sig, tl = args
    val, st, sol, dt = solve_graded_free_rc_cpsat(H, W, rooms, time_limit_s=tl, num_workers=4)
    return idx, src, H, W, hi, vi, rooms, K, X, L, sig, val, st, sol, dt


def _worker_exact_alldiff(args):
    idx, src, H, W, rooms, K, X, L, sig, tl = args
    st, sol, dt = solve_0h0v_interval_free_rc_cpsat(H, W, rooms, time_limit_s=tl, num_workers=4)
    return idx, src, H, W, rooms, K, X, L, sig, st, sol, dt


def main():
    t0 = time.time()
    rng = random.Random(20261216)
    print("=== OPTION 1: GRADED FREE-(r, c) CUT-INTERVAL TOPOLOGY BASIN-HOPPING FOR K = 19 ===", flush=True)

    # 1. Extract valid 49-room 0H+0V cut-interval seeds from our 47/49 & 46/49 near-misses (Dir 2 & Dir 3)!
    seed_topos = []
    seen_sigs = set()
    for path, mode_s in [
        (os.path.join(OUT_DIR, "dir3_m2_summary.json"), 2),
        (os.path.join(OUT_DIR, "dir2_m0_summary.json"), 0),
    ]:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        for idx, rec in enumerate(d.get("top30_max_areas", [])[:8]):
            ex = extract_0h0v_intervals_from_grid_max_areas(rec["r"], rec["c"], mode=mode_s, tl=5.0)
            if ex is None:
                continue
            val, H, W, hi, vi = ex
            res = intervals_to_rooms(H, W, hi, vi)
            if res is not None:
                rooms, K, X, L, sig = res
                if K <= 19 and sig not in seen_sigs:
                    seen_sigs.add(sig)
                    seed_topos.append((f"near{val}_{H}x{W}", H, W, hi, vi, rooms, K, X, L, sig))
    print(f"Extracted {len(seed_topos)} valid 49-room 0H+0V cut-interval seeds from Dir2/Dir3 near-misses ({time.time()-t0:.1f}s).", flush=True)

    # Also add contracted K=20 interval topologies (with their hi, vi!)
    _, _, base_h, base_v = extract_0h0v_intervals_from_ext_k20()
    for drop_r in range(11):
        h0 = [x for idx, x in enumerate(base_h) if idx != drop_r]
        v0 = [(max(0, min(11, a if a <= drop_r else a - 1)), max(0, min(11, b if b <= drop_r else b - 1))) for a, b in base_v]
        for _ in range(120):
            if len(seed_topos) >= 96:
                break
            mres = mutate_0h0v_intervals(11, 10, h0, v0, rng, max_tries=10)
            if mres is not None:
                hi, vi, rooms, K, X, L, sig = mres
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    seed_topos.append((f"contr_r{drop_r}", 11, 10, hi, vi, rooms, K, X, L, sig))
    for drop_c in range(9):
        v0 = [x for idx, x in enumerate(base_v) if idx != drop_c]
        h0 = [(max(0, min(9, a if a <= drop_c else a - 1)), max(0, min(9, b if b <= drop_c else b - 1))) for a, b in base_h]
        for _ in range(100):
            if len(seed_topos) >= 144:
                break
            mres = mutate_0h0v_intervals(12, 9, h0, v0, rng, max_tries=10)
            if mres is not None:
                hi, vi, rooms, K, X, L, sig = mres
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    seed_topos.append((f"contr_c{drop_c}", 12, 9, hi, vi, rooms, K, X, L, sig))

    print(f"Total Round-0 cut-interval topologies: {len(seed_topos)}", flush=True)

    # 2. Graded Free-(r, c) Basin-Hopping across 7 rounds (~8 minutes on 32 cores!)
    elites = {}  # (H, W, L, sig) -> (val, H, W, hi, vi, rooms, K, X, L, sig, sol)
    tot_eval = 0
    hist_vals = Counter()
    hit = None
    batch = list(seed_topos[:96])
    TIME_BUDGET_S = 480.0
    rnd = 0
    while (time.time() - t0) < TIME_BUDGET_S and batch:
        rt0 = time.time()
        tasks = [(i, src, H, W, hi, vi, rooms, K, X, L, sig, 3.5) for i, (src, H, W, hi, vi, rooms, K, X, L, sig) in enumerate(batch)]
        rnd_vals = []
        hot_for_alldiff = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_worker_graded, t) for t in tasks]
            for fut in as_completed(futs):
                idx, src, H, W, hi, vi, rooms, K, X, L, sig, val, st, sol, dt = fut.result()
                tot_eval += 1
                rnd_vals.append(val)
                hist_vals[val] += 1
                if val == 49 and sol is not None:
                    rv, cv, areas = sol
                    chosen = [{"area": a, "cells": [i * W + j for i, j in rm]} for rm, a in zip(rooms, areas)]
                    g35 = polys_to_grid35(H, W, rv, cv, chosen)
                    vz = verify_grid35(g35)
                    if vz["ok"] and vz["cuts"] <= 19:
                        fp_s, _ = save_verified_solution(g35, tag=f"K19_GRADED_FREERC_{vz['hash']}", out_dir=OUT_DIR)
                        print(f"\n{'!'*78}\n!!! HISTORIC K={vz['cuts']} BY GRADED FREE-(r,c) CP-SAT: {fp_s} !!!\n  {vz}\n  r={rv} c={cv}\n{'!'*78}\n", flush=True)
                        hit = {"file": fp_s, "verify": vz, "r": rv, "c": cv}
                        for f in futs:
                            f.cancel()
                        break
                if val >= 44:
                    hot_for_alldiff.append((src, H, W, rooms, K, X, L, sig, val))
                ekey = (H, W, L, sig)
                if ekey not in elites or val > elites[ekey][0]:
                    elites[ekey] = (val, H, W, hi, vi, rooms, K, X, L, sig, sol)

        top_el = sorted(elites.values(), key=lambda x: x[0], reverse=True)
        best_v = top_el[0][0] if top_el else 0
        med_v = sorted(rnd_vals)[len(rnd_vals) // 2] if rnd_vals else 0
        print(f"[Rnd {rnd:2d} {time.time()-t0:5.1f}s | {time.time()-rt0:4.1f}s] n={len(batch):3d} rnd_max={max(rnd_vals) if rnd_vals else 0}/49 "
              f"med={med_v}/49 | ALL_BEST={best_v}/49 hot>=44={len(hot_for_alldiff)} | elites={len(elites)}", flush=True)
        if hit is not None:
            break

        # Escalate top hot topologies (>= 44/49) to 20s hard AllDifferent free-(r,c) CP-SAT!
        if hot_for_alldiff:
            hot_for_alldiff.sort(key=lambda x: x[8], reverse=True)
            pick = hot_for_alldiff[:8]
            ac = Counter()
            with ProcessPoolExecutor(max_workers=min(8, len(pick))) as ex:
                afuts = [ex.submit(_worker_exact_alldiff, (i, s, H, W, rm, K, X, L, sig, 20.0))
                         for i, (s, H, W, rm, K, X, L, sig, _) in enumerate(pick)]
                for af in as_completed(afuts):
                    _, s, H, W, rm, K, X, L, sig, st, sol, dt = af.result()
                    ac[st] += 1
                    if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
                        rv, cv, areas = sol
                        chosen = [{"area": a, "cells": [i * W + j for i, j in rmx]} for rmx, a in zip(rm, areas)]
                        g35 = polys_to_grid35(H, W, rv, cv, chosen)
                        vz = verify_grid35(g35)
                        if vz["ok"] and vz["cuts"] <= 19:
                            fp_s, _ = save_verified_solution(g35, tag=f"K19_EXACT_FREERC_{vz['hash']}", out_dir=OUT_DIR)
                            print(f"\n{'!'*78}\n!!! HISTORIC K={vz['cuts']} BY ESCALATED FREE-(r,c) CP-SAT: {fp_s} !!!\n  {vz}\n{'!'*78}\n", flush=True)
                            hit = {"file": fp_s, "verify": vz, "r": rv, "c": cv}
            print(f"  -> Escalated {len(pick)} hot topologies (20s AllDiff free-(r,c)): {dict(ac)}", flush=True)
            if hit is not None:
                break

        # Next round: mutate top 40 diverse elites across (H, W, L)!
        rnd += 1
        parents = top_el[:40]
        next_b = []
        for _ in range(400):
            if len(next_b) >= 88:
                break
            p = rng.choice(parents)
            _, H, W, hi, vi, _, _, _, _, _, _ = p
            mres = mutate_0h0v_intervals(H, W, hi, vi, rng, max_tries=18)
            if mres is not None:
                nhi, nvi, nrm, nK, nX, nL, nsig = mres
                if nsig not in seen_sigs:
                    seen_sigs.add(nsig)
                    next_b.append((f"mut_r{rnd}", H, W, nhi, nvi, nrm, nK, nX, nL, nsig))
        batch = next_b

    # 3. Also deep-resolve up to 32 of Direction 1B's L=6..7 topologies at 25s exact AllDiff!
    deep_1b_counts = Counter()
    if hit is None:
        print("\n--- Deep 25s AllDifferent Resolution on Top 32 L=6..7 K=19 Interval Topologies ---", flush=True)
        rng1b = random.Random(20261216)
        topos1b = generate_k19_0h0v_interval_topologies(rng1b, target_n=320)
        hard1b = [t for t in topos1b if t[6] >= 6][:32]
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_worker_exact_alldiff, (i, src, H, W, rooms, K, X, L, sig, 25.0))
                    for i, (src, H, W, rooms, K, X, L, sig) in enumerate(hard1b)]
            for fut in as_completed(futs):
                _, src, H, W, rooms, K, X, L, sig, st, sol, dt = fut.result()
                deep_1b_counts[st] += 1
                if st in ("OPTIMAL", "FEASIBLE") and sol is not None:
                    rv, cv, areas = sol
                    chosen = [{"area": a, "cells": [i * W + j for i, j in rm]} for rm, a in zip(rooms, areas)]
                    g35 = polys_to_grid35(H, W, rv, cv, chosen)
                    vz = verify_grid35(g35)
                    if vz["ok"] and vz["cuts"] <= 19:
                        fp_s, _ = save_verified_solution(g35, tag=f"K19_DEEP1B_{vz['hash']}", out_dir=OUT_DIR)
                        print(f"\n{'!'*78}\n!!! HISTORIC K={vz['cuts']} ON DEEP 1B: {fp_s} !!!\n  {vz}\n{'!'*78}\n", flush=True)
                        hit = {"file": fp_s, "verify": vz, "r": rv, "c": cv}
        print(f"  Deep 25s L>=6 resolution ({len(hard1b)} topos): {dict(deep_1b_counts)}", flush=True)

    top15 = [
        {"max_areas": x[0], "H": x[1], "W": x[2], "K": x[6], "X": x[7], "L": x[8], "sig": x[9],
         "best_rc": [x[10][0], x[10][1]] if x[10] else None}
        for x in sorted(elites.values(), key=lambda z: z[0], reverse=True)[:15]
    ]
    with open(os.path.join(OUT_DIR, "opt1_graded_freerc_summary.json"), "w") as f:
        json.dump({
            "rounds": rnd + 1,
            "total_topos_evaluated": tot_eval,
            "best_max_areas_freerc": top15[0]["max_areas"] if top15 else 0,
            "val_hist": {str(k): v for k, v in sorted(hist_vals.items())},
            "deep_1b_counts": dict(deep_1b_counts),
            "hit": hit,
            "top15": top15,
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"\n=== OPTION 1 DONE ({time.time()-t0:.1f}s): {tot_eval} topologies, best_free_rc={top15[0]['max_areas'] if top15 else 0}/49, deep1B={dict(deep_1b_counts)}, hit={hit is not None} ===", flush=True)


if __name__ == "__main__":
    main()
