"""0H+0V Block 2 (90 min): Dedicated 12x11 + 13x10 GPU Evolution + 0H+0V Split-Penalized Polish
+ Clean-Anchor mode=2 CaDiCaL LNS + Full-Board mode=2 0H+0V Cube-and-Conquer!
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
OUT_DIR = os.path.join(SAT_DIR, "results_zs00")
CHAMP_DIR = os.path.join(SAT_DIR, "champions_zs00")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHAMP_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L, map_parent_choice_to_child
from zs00_gpu_engine import (
    gpu_zs00_walksat,
    extract_0H0V_clean_anchors,
    prove_or_solve_0H0V_grid,
    _cad_cube_worker,
)

TOTAL_BUDGET_S = 5400.0   # 90 minutes total
STAGE1_END_S = 900.0      # 0..15m: top seeds with gpu_zs00_walksat + clean-anchor LNS
STAGE2_END_S = 4200.0     # 15..70m: guided 12x11 + 13x10 GPU evolution + polish + LNS
# 70..90m: Stage 3 full-board mode=2 exhaustive 0H+0V Cube-and-Conquer on top elites!


def d4_canonical_hash(grid):
    best = None
    g = np.asarray(grid, dtype=np.int32)
    for k in range(4):
        gr = np.rot90(g, k)
        for cand in (gr, np.fliplr(gr)):
            h = hashlib.sha1(np.ascontiguousarray(cand).tobytes()).hexdigest()[:12]
            if best is None or h < best:
                best = h
    return best


def load_existing_d4_hashes():
    hashes = set()
    for p in glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json")) + \
             glob.glob(os.path.join(CHAMP_DIR, "*.json")):
        try:
            d = json.load(open(p))
            g = polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])
            hashes.add(d4_canonical_hash(g))
        except Exception:
            pass
    return hashes


def canonical_grid_key(r, c):
    """Normalize 11x12 -> 12x11 and 10x13 -> 13x10, and pick lexicographically smaller flip."""
    r = list(r)
    c = list(c)
    if len(r) < len(c):
        r, c = c, r
    r = min(r, r[::-1])
    c = min(c, c[::-1])
    return tuple(r), tuple(c)


def check_and_record_hit(H, W, r, c, sol_polys, tag, seen_d4, stats):
    """Verify full 35x35 grid; save if <= 21 OR new D4-unique 22-cut champion! Returns cuts if <= 21 else None."""
    g = polys_to_grid35(H, W, r, c, sol_polys)
    ver = verify_grid35(g)
    if not ver["ok"]:
        return None
    cuts = ver["cuts"]
    if cuts <= 22:
        dh = d4_canonical_hash(g)
        if dh not in seen_d4:
            seen_d4.add(dh)
            fpath, res = save_verified_solution(g, tag=tag, out_dir=CHAMP_DIR)
            if cuts <= 21:
                stats["new_21"] += 1
                print(f"\n{'!'*72}\n!!! NEW VERIFIED {cuts}-CUT CHAMPION ({H}x{W}, {ver['h_splits']}H+{ver['v_splits']}V) !!!\n"
                      f"  Saved: {fpath}\n  Metrics: {ver}\n{'!'*72}\n", flush=True)
                return cuts
            else:
                stats["new_22"] += 1
                print(f"  [NEW D4-UNIQUE 22-CUT!] {tag} ({H}x{W}, {ver['h_splits']}H+{ver['v_splits']}V, L={ver['L']}) -> {os.path.basename(fpath)}", flush=True)
    return None


def random_partition_35(k, rng, max_strip=9):
    """Generate a diverse random integer composition of 35 into k strips >= 1 with at least two 1s or small strips."""
    for _ in range(100):
        # Mix of balanced and skewed profiles
        style = rng.random()
        if style < 0.45:
            # Skewed with several 1s/2s and a few 5..7s (great for small areas 1..7 + large areas 35..49)
            w = [1, 1, 2, 2] + [rng.randint(1, 6) for _ in range(k - 4)]
        elif style < 0.80:
            # Moderate balanced
            w = [1, 2] + [rng.randint(1, 5) for _ in range(k - 2)]
        else:
            # Pure random Dirichlet-like
            cuts = sorted(rng.sample(range(1, 35), k - 1))
            w = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, k - 1)] + [35 - cuts[-1]]
        # Adjust sum to 35
        while sum(w) > 35:
            cands = [i for i, v in enumerate(w) if v > 1]
            if not cands:
                break
            w[rng.choice(cands)] -= 1
        while sum(w) < 35:
            cands = [i for i, v in enumerate(w) if v < max_strip]
            if not cands:
                break
            w[rng.choice(cands)] += 1
        if sum(w) == 35 and max(w) <= max_strip and min(w) >= 1:
            rng.shuffle(w)
            return w
    return None


def generate_fresh_lowL_grid(rng, max_L=6):
    """Generate a fresh non-Family-F 12x11 or 13x10 grid with L_min <= max_L and all 49 areas feasible."""
    H, W = (12, 11) if rng.random() < 0.55 else (13, 10)
    for _ in range(40):
        r = random_partition_35(H, rng, max_strip=8)
        c = random_partition_35(W, rng, max_strip=8)
        if r is None or c is None:
            continue
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min <= max_L:
            return H, W, r, c, ps, L_min
    return None


def mutate_grid(r, c, rng):
    """Mutate a 12x11 or 13x10 grid into a new 12x11 or 13x10 grid."""
    r = list(r)
    c = list(c)
    op = rng.random()
    if op < 0.45:
        # 1-strip shift (+1 / -1) on r or c
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        if arr[i] > 1 and arr[j] < 9:
            arr[i] -= 1
            arr[j] += 1
    elif op < 0.72:
        # Swap two strips (preserves strip spectrum & L_min, changes adjacency!)
        arr = r if rng.random() < 0.5 else c
        i, j = rng.sample(range(len(arr)), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif op < 0.88:
        # Double shift (+1, +1, -2) or (-1, -1, +2)
        arr = r if rng.random() < 0.5 else c
        if rng.random() < 0.5:
            hi = [i for i, v in enumerate(arr) if v >= 3]
            lo = [i for i, v in enumerate(arr) if v <= 8]
            if hi and len(lo) >= 2:
                i = rng.choice(hi)
                j1, j2 = rng.sample([x for x in lo if x != i] if len(lo) > 2 else lo, 2)
                if i != j1 and i != j2:
                    arr[i] -= 2
                    arr[j1] += 1
                    arr[j2] += 1
        else:
            hi = [i for i, v in enumerate(arr) if v >= 2]
            lo = [i for i, v in enumerate(arr) if v <= 7]
            if len(hi) >= 2 and lo:
                j = rng.choice(lo)
                cands = [x for x in hi if x != j]
                if len(cands) >= 2:
                    i1, i2 = rng.sample(cands, 2)
                    arr[i1] -= 1
                    arr[i2] -= 1
                    arr[j] += 2
    else:
        # Cross-flip 12x11 <-> 13x10: merge 2 adjacent on one axis, split 1 strip >= 2 on the other!
        if len(r) == 12 and len(c) == 11:
            # 12x11 -> 13x10: merge 2 adj cols, split 1 row
            ci = rng.randrange(len(c) - 1)
            spl = [i for i, v in enumerate(r) if v >= 2]
            if c[ci] + c[ci + 1] <= 9 and spl:
                ri = rng.choice(spl)
                a = rng.randint(1, r[ri] - 1)
                c = c[:ci] + [c[ci] + c[ci + 1]] + c[ci + 2:]
                r = r[:ri] + [a, r[ri] - a] + r[ri + 1:]
        elif len(r) == 13 and len(c) == 10:
            # 13x10 -> 12x11: merge 2 adj rows, split 1 col
            ri = rng.randrange(len(r) - 1)
            spl = [j for j, v in enumerate(c) if v >= 2]
            if r[ri] + r[ri + 1] <= 9 and spl:
                ci = rng.choice(spl)
                a = rng.randint(1, c[ci] - 1)
                r = r[:ri] + [r[ri] + r[ri + 1]] + r[ri + 2:]
                c = c[:ci] + [a, c[ci] - a] + c[ci + 1:]
    if len(r) < len(c):
        r, c = c, r
    if (len(r), len(c)) not in ((12, 11), (13, 10)):
        return None
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
        return None
    return len(r), len(c), r, c


def run_clean_anchor_0H0V_lns(H, W, r, c, polys_m1, replicas, rng, n_windows=32, tl=3.0, stats=None, seen_d4=None, tag="b2_lns"):
    """Extract strictly 0H+0V-safe anchors from top GPU replicas and solve in mode=2 via 32-core CaDiCaL!"""
    polys_m2 = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
    c2idx_m2 = {tuple(sorted(p[0])): k for k, p in enumerate(polys_m2)}

    # Collect clean anchor pools across up to 4 distinct replicas
    anchor_pools = []
    for rep in replicas[:4]:
        ch = rep[-1]
        clean_m1 = extract_0H0V_clean_anchors(H, W, polys_m1, ch)
        clean_m2 = [c2idx_m2[tuple(sorted(polys_m1[k][0]))] for k in clean_m1 if tuple(sorted(polys_m1[k][0])) in c2idx_m2]
        if len(clean_m2) >= 7:
            anchor_pools.append(clean_m2)
    if not anchor_pools:
        return None

    tasks = []
    for wi in range(n_windows):
        pool = anchor_pools[wi % len(anchor_pools)]
        n_fix = rng.choice([7, 8, 9, 10])
        n_fix = min(n_fix, len(pool))
        fx = tuple(sorted(rng.sample(pool, n_fix)))
        tasks.append((H, W, r, c, 2, fx, tl, 20000 + wi))

    hit_21 = None
    with ProcessPoolExecutor(max_workers=32) as ex:
        for st, full_idxs, dt, cb in ex.map(_cad_cube_worker, tasks):
            if stats is not None:
                stats["lns_solves"] += 1
                if st in ("UNSAT", "TRIV_UNSAT"):
                    stats["lns_unsat"] += 1
                elif st == "UNKNOWN":
                    stats["lns_unk"] += 1
            if st == "SAT" and full_idxs is not None:
                sol = [(polys_m2[k][0], polys_m2[k][1]) for k in full_idxs]
                res21 = check_and_record_hit(H, W, r, c, sol, tag, seen_d4, stats)
                if res21 is not None:
                    hit_21 = res21
    return hit_21


def build_seed_pool(rng):
    """Collect diverse deduplicated 12x11 & 13x10 seed grids from champions, merges/splits, and prior v3 elites."""
    seeds = []
    seen_keys = set()

    def add_seed(r, c, tag, priority, warm_sol=None):
        if len(r) < len(c):
            r, c = c, r
        if (len(r), len(c)) not in ((12, 11), (13, 10)):
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
            return
        key = canonical_grid_key(r, c)
        if key in seen_keys:
            return
        seen_keys.add(key)
        seeds.append({
            "H": len(r), "W": len(c), "r": list(r), "c": list(c),
            "tag": tag, "priority": priority, "warm_sol": warm_sol,
        })

    # 1. Exact 12x11 and 13x10 22-cut champions (highest priority!)
    for p in sorted(glob.glob(os.path.join(REPO, "solutions", "22_cuts", "*.json"))):
        d = json.load(open(p))
        name = os.path.basename(p).replace(".json", "")
        H, W, r, c = d["H"], d["W"], d["r"], d["c"]
        if (H, W) in ((12, 11), (13, 10)):
            add_seed(r, c, f"champ_{name}", 0, warm_sol=(H, W, r, c, d["polys"]))
        elif (H, W) == (13, 11):
            # All 1-row merges -> 12x11, all 1-col merges -> 13x10 from sol22_17 (0H+0V!)
            for i in range(H - 1):
                if r[i] + r[i + 1] <= 9:
                    rm = r[:i] + [r[i] + r[i + 1]] + r[i + 2:]
                    add_seed(rm, c, f"s17_rm{i}", 1, warm_sol=(H, W, r, c, d["polys"]))
            for j in range(W - 1):
                if c[j] + c[j + 1] <= 9:
                    cm = c[:j] + [c[j] + c[j + 1]] + c[j + 2:]
                    add_seed(r, cm, f"s17_cm{j}", 1, warm_sol=(H, W, r, c, d["polys"]))
        elif (H, W) == (12, 10):
            # 1-strip splits of 12x10 champions -> 12x11 or 13x10
            for j in range(W):
                if c[j] >= 4:
                    a = c[j] // 2
                    cm = c[:j] + [a, c[j] - a] + c[j + 1:]
                    add_seed(r, cm, f"{name[:10]}_cs{j}", 3, warm_sol=(H, W, r, c, d["polys"]))
            for i in range(H):
                if r[i] >= 4:
                    a = r[i] // 2
                    rm = r[:i] + [a, r[i] - a] + r[i + 1:]
                    add_seed(rm, c, f"{name[:10]}_rs{i}", 3, warm_sol=(H, W, r, c, d["polys"]))

    # 2. Prior v3_block1/2/5/6 top 12x11 & 13x10 elites (ov <= 4!)
    prior = []
    for fname in ("v3_block6_leaderboard.json", "v3_block1_leaderboard.json",
                  "v3_block5_leaderboard.json", "v3_block2_leaderboard.json"):
        fp = os.path.join(SAT_DIR, "results", fname)
        if not os.path.exists(fp):
            continue
        for item in json.load(open(fp)):
            if {item.get("H"), item.get("W")} in ({12, 11}, {13, 10}) and item.get("best_ov", 99) <= 4:
                prior.append(item)
    prior.sort(key=lambda x: (x.get("best_E", 999), x.get("best_ov", 99), x.get("L_min", 99)))
    for item in prior[:120]:
        add_seed(item["r"], item["c"], f"prior_{item.get('tag', '')[:16]}", 2)

    # 3. 30 fresh non-Family-F low-L (<= 6) seeds
    for idx in range(30):
        g = generate_fresh_lowL_grid(rng, max_L=6)
        if g is not None:
            H, W, r, c, _, Lm = g
            add_seed(r, c, f"fresh_L{Lm}_{idx}", 4)

    seeds.sort(key=lambda x: x["priority"])
    return seeds, seen_keys


def save_checkpoint(elites, proved_list, stats):
    elites_out = []
    for e in sorted(elites, key=lambda x: (x["score"], x["best_ov"], x["best_splits"]))[:200]:
        elites_out.append({k: v for k, v in e.items() if k not in ("best_choice", "polys_m1")})
    with open(os.path.join(OUT_DIR, "zs00_block2_elites.json"), "w") as f:
        json.dump(elites_out, f, indent=2)
    with open(os.path.join(OUT_DIR, "zs00_block2_proved.json"), "w") as f:
        json.dump(proved_list, f, indent=2)
    with open(os.path.join(OUT_DIR, "zs00_block2_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def main():
    t_start = time.time()
    rng = random.Random(20261211)
    seen_d4 = load_existing_d4_hashes()
    print(f"=== 0H+0V BLOCK 2 (90m): Dedicated 12x11 + 13x10 GPU Evo + Clean-Anchor LNS + Full-Board mode=2 Cubing ===", flush=True)
    print(f"Loaded {len(seen_d4)} existing D4-unique champion hashes.", flush=True)

    seeds, seen_grid_keys = build_seed_pool(rng)
    c1211 = sum(1 for s in seeds if (s["H"], s["W"]) == (12, 11))
    c1310 = sum(1 for s in seeds if (s["H"], s["W"]) == (13, 10))
    print(f"Built seed pool: {len(seeds)} unique grids ({c1211} x 12x11, {c1310} x 13x10)", flush=True)

    # Warm up ROCm GPU
    s0 = seeds[0]
    ps0 = enumerate_polys_zs(s0["H"], s0["W"], s0["r"], s0["c"], mode=1, max_c2_cells=5)
    _ = gpu_zs00_walksat(s0["H"], s0["W"], s0["r"], s0["c"], ps0, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

    stats = {
        "stage1_grids": 0, "stage2_grids": 0, "zs00_polishes": 0,
        "lns_solves": 0, "lns_unsat": 0, "lns_unk": 0,
        "stage3_grids": 0, "stage3_proven_unsat": 0, "stage3_partial": 0,
        "best_ov_seen": 99, "best_splits_at_low_ov": 99,
        "new_21": 0, "new_22": 0, "elapsed_s": 0.0,
    }
    elites = []          # list of dicts with best_choice for warm-starting
    proved_keys = set()
    proved_list = []
    last_ckpt = time.time()

    def record_zero_ov_hits(H, W, r, c, ps, hits, tag):
        for v_cu, v_sp, v_ch in hits:
            sol = [(ps[k][0], ps[k][1]) for k in v_ch]
            res21 = check_and_record_hit(H, W, r, c, sol, tag, seen_d4, stats)
            if res21 is not None:
                return res21
        return None

    # =========================================================================
    # STAGE 1 (0..15m): Top seeds evaluated directly with gpu_zs00_walksat!
    # =========================================================================
    print(f"\n--- STAGE 1 (0..15m): Direct Exact-0H+0V GPU Evaluation on Top Seeds ---", flush=True)
    for si, s in enumerate(seeds):
        if time.time() - t_start >= STAGE1_END_S:
            break
        H, W, r, c = s["H"], s["W"], s["r"], s["c"]
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min > 8:
            continue

        warm_ch = None
        if s.get("warm_sol") is not None:
            Hp, Wp, rp, cp, psp_list = s["warm_sol"]
            ps_p = enumerate_polys_zs(Hp, Wp, rp, cp, mode=2, max_c2_cells=5)
            by_c = {tuple(sorted(p[0])): k for k, p in enumerate(ps_p)}
            ch_p = [by_c.get(tuple(sorted(x["cells"])), -1) for x in psp_list]
            if len(ch_p) == 49 and -1 not in ch_p:
                warm_ch = map_parent_choice_to_child(Hp, Wp, rp, cp, ps_p, ch_p, H, W, r, c, ps)

        res = gpu_zs00_walksat(
            H, W, r, c, ps, target_cuts=21, batch_size=4096, n_sweeps=200,
            seed=100 + si, split_weight=3.5, cut_weight=6.0, warm_choice=warm_ch,
        )
        stats["stage1_grids"] += 1
        if res["zero_ov_hits"]:
            if record_zero_ov_hits(H, W, r, c, ps, res["zero_ov_hits"], f"b2_s1_{s['tag'][:12]}") is not None:
                save_checkpoint(elites, proved_list, stats)
                return

        if res["best_ov"] < stats["best_ov_seen"]:
            stats["best_ov_seen"] = res["best_ov"]

        score = res["best_E"]
        entry = {
            "H": H, "W": W, "r": r, "c": c, "tag": s["tag"], "L_min": L_min, "n_p": len(ps),
            "score": score, "best_E": res["best_E"], "best_ov": res["best_ov"],
            "best_splits": res["best_splits"], "best_cuts": res["best_cuts"],
            "best_choice": res["best_choice"],
        }
        elites.append(entry)
        if si < 12 or res["best_ov"] <= 4 or si % 10 == 0:
            print(f"  [S1 #{si:02d} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} {s['tag'][:20]:20s} "
                  f"E={res['best_E']:4.1f} (ov={res['best_ov']}, sp={res['best_splits']}, cu={res['best_cuts']}) "
                  f"dt={res['elapsed']:.1f}s", flush=True)

        # Clean-anchor 0H+0V mode=2 LNS on promising Stage-1 grids!
        if res["best_ov"] <= 5 and res["top_replicas"]:
            hit21 = run_clean_anchor_0H0V_lns(
                H, W, r, c, ps, res["top_replicas"], rng, n_windows=32, tl=3.0,
                stats=stats, seen_d4=seen_d4, tag=f"b2_s1lns_{s['tag'][:10]}",
            )
            if hit21 is not None:
                save_checkpoint(elites, proved_list, stats)
                return

    # Sort elites and keep top 80 active parents
    elites.sort(key=lambda x: (x["score"], x["best_ov"], x["best_splits"]))
    save_checkpoint(elites, proved_list, stats)

    # =========================================================================
    # STAGE 2 (15..70m): Guided Warm-Started 12x11 + 13x10 GPU Evolution!
    # =========================================================================
    print(f"\n--- STAGE 2 (15..70m): Guided Warm-Started 12x11 + 13x10 GPU Evolution ---", flush=True)
    it = 0
    while time.time() - t_start < STAGE2_END_S:
        it += 1
        # 20% fresh random non-Family-F low-L injection, 80% mutation of top 50 elites!
        parent = None
        if rng.random() < 0.20 or not elites:
            g = generate_fresh_lowL_grid(rng, max_L=6)
            if g is None:
                continue
            H, W, r, c, ps, L_min = g
            key = canonical_grid_key(r, c)
            if key in seen_grid_keys:
                continue
            seen_grid_keys.add(key)
            tag = f"evo_fresh_L{L_min}_{it}"
            warm_ch = None
        else:
            top_pool = elites[:min(50, len(elites))]
            # Rank-biased parent selection
            idx = int((rng.random() ** 1.7) * len(top_pool))
            parent = top_pool[idx]
            mut = mutate_grid(parent["r"], parent["c"], rng)
            if mut is None:
                continue
            H, W, r, c = mut
            key = canonical_grid_key(r, c)
            if key in seen_grid_keys:
                continue
            ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            L_min = compute_min_L(ps)
            if L_min > 7:
                continue
            seen_grid_keys.add(key)
            tag = f"evo_{H}x{W}_L{L_min}_{it}"
            warm_ch = None
            if parent.get("best_choice") is not None:
                ps_p = enumerate_polys_zs(parent["H"], parent["W"], parent["r"], parent["c"], mode=1, max_c2_cells=5)
                if len(parent["best_choice"]) == 49 and max(parent["best_choice"]) < len(ps_p):
                    warm_ch = map_parent_choice_to_child(
                        parent["H"], parent["W"], parent["r"], parent["c"], ps_p, parent["best_choice"],
                        H, W, r, c, ps,
                    )

        # Fast screen with gpu_euler_walksat_v3 (~3.2s/grid!)
        res_fast = gpu_euler_walksat_v3(
            H, W, r, c, ps, target_cuts=21, batch_size=4096, n_sweeps=160,
            seed=5000 + it, cut_weight=7.0, swap_every=4, warm_choice=warm_ch,
        )
        stats["stage2_grids"] += 1

        # Check if fast screen itself hit ov == 0 (<= 22 or <= 21)!
        if res_fast["best_ov"] == 0 and res_fast["best_choice"] is not None:
            sol = [(ps[k][0], ps[k][1]) for k in res_fast["best_choice"]]
            if check_and_record_hit(H, W, r, c, sol, f"b2_fast_{tag}", seen_d4, stats) is not None:
                save_checkpoint(elites, proved_list, stats)
                return

        # Promote any strong child (ov <= 3 & C <= 22, OR E <= 10.0, OR L_min <= 4 & ov <= 4) to Exact 0H+0V Polish!
        if (res_fast["best_ov"] <= 3 and res_fast["best_cuts"] <= 22) or res_fast["best_E"] <= 8.5 or (L_min <= 4 and res_fast["best_ov"] <= 4):
            stats["zs00_polishes"] += 1
            res_zs = gpu_zs00_walksat(
                H, W, r, c, ps, target_cuts=21, batch_size=4096, n_sweeps=220,
                seed=9000 + it, split_weight=3.5, cut_weight=6.0, warm_choice=res_fast["best_choice"],
            )
            if res_zs["zero_ov_hits"]:
                if record_zero_ov_hits(H, W, r, c, ps, res_zs["zero_ov_hits"], f"b2_zs_{tag}") is not None:
                    save_checkpoint(elites, proved_list, stats)
                    return

            if res_zs["best_ov"] < stats["best_ov_seen"]:
                stats["best_ov_seen"] = res_zs["best_ov"]
            if res_zs["best_ov"] <= 3 and res_zs["best_splits"] < stats["best_splits_at_low_ov"]:
                stats["best_splits_at_low_ov"] = res_zs["best_splits"]

            elites.append({
                "H": H, "W": W, "r": r, "c": c, "tag": tag, "L_min": L_min, "n_p": len(ps),
                "score": min(res_zs["best_E"], res_fast["best_E"] + 2.0),
                "best_E": res_zs["best_E"], "best_ov": min(res_zs["best_ov"], res_fast["best_ov"]),
                "best_splits": res_zs["best_splits"], "best_cuts": res_zs["best_cuts"],
                "fast_ov": res_fast["best_ov"], "fast_cuts": res_fast["best_cuts"],
                "best_choice": res_zs["best_choice"] or res_fast["best_choice"],
            })
            elites.sort(key=lambda x: (x["score"], x["best_ov"], x["best_splits"]))
            if len(elites) > 160:
                elites = elites[:160]

            print(f"  [S2 PROMOTE #{stats['zs00_polishes']:03d} {time.time()-t_start:5.0f}s] {H}x{W} L={L_min} "
                  f"fast=(ov={res_fast['best_ov']},c={res_fast['best_cuts']}) -> "
                  f"zs00=(E={res_zs['best_E']:.1f},ov={res_zs['best_ov']},sp={res_zs['best_splits']},c={res_zs['best_cuts']})",
                  flush=True)

            # Run 32-core Clean-Anchor 0H+0V mode=2 LNS!
            if res_zs["best_ov"] <= 4 and res_zs["top_replicas"]:
                hit21 = run_clean_anchor_0H0V_lns(
                    H, W, r, c, ps, res_zs["top_replicas"], rng, n_windows=32, tl=3.0,
                    stats=stats, seen_d4=seen_d4, tag=f"b2_s2lns_{tag}",
                )
                if hit21 is not None:
                    save_checkpoint(elites, proved_list, stats)
                    return
        elif res_fast["best_ov"] <= 4:
            # Keep promising fast grids in archive too!
            elites.append({
                "H": H, "W": W, "r": r, "c": c, "tag": tag, "L_min": L_min, "n_p": len(ps),
                "score": res_fast["best_E"] + 4.0,
                "best_E": res_fast["best_E"], "best_ov": res_fast["best_ov"],
                "best_splits": 9, "best_cuts": res_fast["best_cuts"],
                "fast_ov": res_fast["best_ov"], "fast_cuts": res_fast["best_cuts"],
                "best_choice": res_fast["best_choice"],
            })
            elites.sort(key=lambda x: (x["score"], x["best_ov"], x["best_splits"]))
            if len(elites) > 160:
                elites = elites[:160]

        if stats["stage2_grids"] % 40 == 0:
            print(f"  [S2 status {time.time()-t_start:5.0f}s] grids={stats['stage2_grids']}, "
                  f"polishes={stats['zs00_polishes']}, lns={stats['lns_solves']} "
                  f"(unsat={stats['lns_unsat']}, unk={stats['lns_unk']}), "
                  f"new22={stats['new_22']}, top_E={elites[0]['best_E']:.1f} (ov={elites[0]['best_ov']},sp={elites[0]['best_splits']})",
                  flush=True)

        if time.time() - last_ckpt >= 300.0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_checkpoint(elites, proved_list, stats)
            last_ckpt = time.time()

    # =========================================================================
    # STAGE 3 (70..90m): 32-Core Full-Board EXHAUSTIVE mode=2 0H+0V Cubing!
    # =========================================================================
    print(f"\n--- STAGE 3 (70..90m): 32-Core Full-Board EXHAUSTIVE mode=2 0H+0V Cube-and-Conquer ---", flush=True)
    elites.sort(key=lambda x: (x["best_ov"], x["best_splits"], x["score"]))
    for ei, e in enumerate(elites):
        if time.time() - t_start >= TOTAL_BUDGET_S:
            break
        key = canonical_grid_key(e["r"], e["c"])
        if key in proved_keys:
            continue
        proved_keys.add(key)

        H, W, r, c = e["H"], e["W"], e["r"], e["c"]
        st, sol, info = prove_or_solve_0H0V_grid(
            H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=0.0, max_workers=32, max_cubes=192,
        )
        stats["stage3_grids"] += 1
        if st == "SAT" and sol is not None:
            res21 = check_and_record_hit(H, W, r, c, sol, f"b2_s3cube_{e['tag'][:12]}", seen_d4, stats)
            if res21 is not None:
                stats["elapsed_s"] = round(time.time() - t_start, 1)
                save_checkpoint(elites, proved_list, stats)
                return
        elif st == "PROVEN_UNSAT":
            stats["stage3_proven_unsat"] += 1
        else:
            stats["stage3_partial"] += 1

        proved_list.append({
            "H": H, "W": W, "r": r, "c": c, "tag": e["tag"], "L_min": e["L_min"],
            "best_ov": e["best_ov"], "best_splits": e["best_splits"], "best_E": e["best_E"],
            "status": st, **info,
        })
        print(f"  [S3 #{stats['stage3_grids']:02d} {time.time()-t_start:5.0f}s] {H}x{W} L={e['L_min']} "
              f"ov={e['best_ov']} sp={e['best_splits']} {e['tag'][:18]:18s} -> {st:13s} "
              f"(cubes={info['cubes']}, unsat={info['unsat']}, unk={info['unk']}, wall={info['wall']:.1f}s)",
              flush=True)

        if stats["stage3_grids"] % 10 == 0:
            stats["elapsed_s"] = round(time.time() - t_start, 1)
            save_checkpoint(elites, proved_list, stats)

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    save_checkpoint(elites, proved_list, stats)
    print(f"\n=== 0H+0V BLOCK 2 COMPLETE in {stats['elapsed_s']:.1f}s ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
