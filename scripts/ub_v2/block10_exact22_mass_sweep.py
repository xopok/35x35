"""Block 10 Engine: Massive Unbiased 32-Core Direct Exact-{1..49} Pure-Euler C<=22 Oracle Sweep!
Exploits Block 9's breakthrough discovery: Direct Exact-{1..49} Pure-Euler C<=22 feasibility
(ZERO EMD flow vars!) exhaustively decides 11x9 in 1-3s and 12x9/11x10 in 5-30s!

Uses 3 completely diverse grid generators (escaping Family F!):
  Gen A (40%): Fresh Tier-1 Dual-Width-2 + Semiprime Band-Sum {5,8,9,11,13,17,19,23}
  Gen B (30%): Fresh Low-L Prime-Harvester Grids (1-wide border strips -> L drops from 9 to 4..6!)
  Gen C (30%): Mutants & band-merges across ALL 6 independent families A, B, C, D, E, F!

Two-stage cascade:
  Stage 1 (0.15s): Exact Pure-Euler C<=22 LP feasibility screen (kills provably infeasible grids instantly!)
  Stage 2 (30-45s): Exact {1..49} Pure-Euler C<=22 MILP (General_Pool mode=2, max_c2_cells=5)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import random
import time

from fast_enum_zs import enumerate_polys_zs
from highs_direct import solve_grid_milp
from algx_sweeper import sample_profile, score_tier1_profile
from alns_basin_hop import load_all_diverse_seeds
from block8_evo_emd_factory import mutate_rc
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution, grid35_to_induced


def sample_low_L_prime_grid(H, W, rng):
    """Gen B: Include 1-wide strips (2-3 in r, 1-2 in c) so primes 17..31 can be 1xp rectangles (L=4..6!)."""
    def part_with_ones(tot, k, n_ones, max_p=7):
        for _ in range(60):
            rem = tot - n_ones
            rem_k = k - n_ones
            if rem < rem_k * 2:
                return None
            # Sample rem_k parts >= 2 summing to rem
            rem2 = rem - rem_k
            if rem2 < rem_k:
                return None
            cuts = sorted(rng.sample(range(1, rem2), rem_k - 1))
            pts = [0] + cuts + [rem2]
            parts = [pts[i + 1] - pts[i] + 1 for i in range(rem_k)]
            if max(parts) > max_p or parts.count(7) > 1:
                continue
            vec = parts + [1] * n_ones
            rng.shuffle(vec)
            # Put at least one 1 on a border for clean zero-split prime strips
            if 1 in vec and rng.random() < 0.7:
                idx1 = vec.index(1)
                vec[0], vec[idx1] = vec[idx1], vec[0]
            return vec
        return None

    r = part_with_ones(35, H, rng.choice([2, 3]), max_p=7)
    c = part_with_ones(35, W, rng.choice([1, 2]), max_p=7)
    return r, c


def exact22_mass_worker(args):
    wid, duration_sec, seed = args
    rng = random.Random(seed)
    t_end = time.time() + duration_sec
    all49 = list(range(1, 50))

    # Load all 6 families A-F as base seeds for Gen C
    seeds_raw = load_all_diverse_seeds()
    fam_grids = []
    seen_fg = set()
    for _, g, _, _ in seeds_raw:
        H, W, r, c, _ = grid35_to_induced(g)
        if (tuple(r), tuple(c)) not in seen_fg:
            seen_fg.add((tuple(r), tuple(c)))
            fam_grids.append((r, c))

    dims_fast = [(11, 9), (12, 9), (11, 10), (12, 9), (11, 10), (10, 10), (12, 10), (11, 11)]
    tested, lp_ok, mip_infeas, mip_tl, found = 0, 0, 0, 0, 0
    seen_local = set()

    while time.time() < t_end:
        gen_r = rng.random()
        r, c = None, None
        if gen_r < 0.40:
            # Gen A: Fresh Tier-1 Dual-Width-2
            H, W = rng.choice(dims_fast)
            best_sc, best_rc = -1, None
            for _ in range(40):
                rt, ct = sample_profile(H, W, rng, dual_w2=True)
                if rt and ct:
                    sc = score_tier1_profile(rt, ct)
                    if sc > best_sc:
                        best_sc, best_rc = sc, (rt, ct)
            if best_rc and best_sc >= 18:
                r, c = best_rc
        elif gen_r < 0.70:
            # Gen B: Low-L Prime-Harvester (1-strips -> L = 4..6!)
            H, W = rng.choice([(12, 9), (11, 10), (11, 11), (12, 10), (11, 9)])
            rt, ct = sample_low_L_prime_grid(H, W, rng)
            if rt and ct and score_tier1_profile(rt, ct) >= 12:
                r, c = rt, ct
        else:
            # Gen C: Mutated / band-merged across ALL 6 families A-F
            pr, pc = rng.choice(fam_grids)
            rt, ct = list(pr), list(pc)
            for _ in range(rng.randint(1, 3)):
                rt, ct = mutate_rc(rt, ct, rng)
            if rng.random() < 0.3:
                rt, ct = ct, rt
            if 9 <= len(rt) <= 12 and 9 <= len(ct) <= 11 and score_tier1_profile(rt, ct) >= 14:
                r, c = rt, ct

        if r is None or c is None:
            continue
        key = (tuple(r), tuple(c))
        if key in seen_local:
            continue
        seen_local.add(key)

        H, W = len(r), len(c)
        if H * W > 125:
            continue
        polys = enumerate_polys_zs(H, W, r, c, mode=2, max_l_span=20, max_c2_cells=5)
        if len(set(a for _, a, _ in polys)) < 49:
            continue
        cov = set()
        for cl_t, _, _ in polys:
            cov.update(cl_t)
        if len(cov) < H * W:
            continue

        tested += 1
        # Stage 1: Exact Pure-Euler C<=22 LP screen (~0.15s)
        r_lp = solve_grid_milp(
            H, W, polys, target_areas=all49, formulation="euler",
            cut_cap=22, lp_only=True, time_limit=2.0, threads=1,
        )
        if not r_lp["feasible"] or r_lp["obj"] > 22.0 + 1e-4:
            continue
        lp_ok += 1

        # Stage 2: Exact {1..49} Pure-Euler C<=22 MILP!
        tlim = 25.0 if H * W <= 110 else 45.0
        res = solve_grid_milp(
            H, W, polys, target_areas=all49, formulation="euler",
            cut_cap=22, feasibility_mode=True, stop_on_bound=22,
            time_limit=tlim, threads=1, seed=rng.randint(1, 10**9),
            mip_heuristic_effort=0.45,
        )
        if res["feasible"] and len(res["chosen"]) == 49:
            chosen_polys = [(polys[k][0], polys[k][1]) for k in res["chosen"]]
            grid = polys_to_grid35(H, W, r, c, chosen_polys)
            ver = verify_grid35(grid)
            if ver["ok"] and ver["cuts"] <= 22:
                tag = f"mass22_c{ver['cuts']}_{H}x{W}_w{wid}"
                fpath, _ = save_verified_solution(grid, tag=tag)
                found += 1
                print(f"!!! MASS-EXACT22 CHAMPION [{tag}]: {ver['cuts']} cuts ({ver['h_cuts']}H+{ver['v_cuts']}V, X={ver['X']}, L={ver['L']}) r={r} c={c} -> {fpath}", flush=True)
        elif "Infeasible" in res["status"]:
            mip_infeas += 1
        else:
            mip_tl += 1

        if lp_ok % 25 == 0:
            print(f"[Mass22 w{wid}] tested={tested} lp_ok={lp_ok} infeas={mip_infeas} tl={mip_tl} found={found}", flush=True)
    return wid, tested, lp_ok, mip_infeas, mip_tl, found


if __name__ == "__main__":
    import sys
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 5400.0
    n_w = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 20001
    print(f"Launching Block 10 Massive Unbiased Direct Exact-22 Sweep ({n_w} workers, {dur/60:.1f}m)...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        res = pool.map(exact22_mass_worker, [(i, dur, seed0 + i) for i in range(n_w)])
    tot = [sum(x[k] for x in res) for k in range(1, 6)]
    print(f"Block 10 done: tested={tot[0]}, lp_ok={tot[1]}, infeas={tot[2]}, tl={tot[3]}, FOUND={tot[4]}!", flush=True)
