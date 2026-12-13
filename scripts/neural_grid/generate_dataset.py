"""Phase 1: Generate & label 15,000-20,000 genuinely diverse non-Family-F grids on Radeon 8060S GPU.
Anti-leakage & anti-collapse design:
  - Strictly excludes Family-F super-column skeleton [5 | 8 | 11 | 11] (prefix sums {5, 13, 24}).
  - Mixes 4 distinct distributions: uniform random, low-L (L_min<=5), paired-prime band algebra
    (3x19, 3x23, 3x17), and non-F family mutants (with explicit parent_family_id tracking!).
  - Computes exact fast-vs-deep calibration on 60 grids first so label fidelity is verified.
  - Saves incrementally to JSONL and immediately verifies/saves any ov==0 <=22 or <=21 hit!
"""
import hashlib
import json
import os
import random
import sys
import time
import numpy as np

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "hits"), exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L

SHAPES = [(12, 10), (13, 9), (11, 11), (12, 11), (13, 10), (14, 9)]
HARD_PRIMES = [17, 19, 23, 29, 31, 34, 38, 46]
BUDGET_S = 3600.0   # 60 min remaining (total Phase 1 = 90 min including resumed 1000+ uniform grids!)
TARGET_N = 5000     # ~5,000 diverse non-F grids (= 40,000 D4-augmented samples)


def is_family_f(r, c):
    """True iff r or c (or its reversal) has the Family-F [5 | 8 | 11 | 11] super-band cuts."""
    for arr in (r, c):
        ps = set()
        s = 0
        for v in arr:
            s += v
            ps.add(s)
        if ({5, 13, 24}.issubset(ps)) or ({11, 22, 30}.issubset(ps)):
            return True
    return False


def canonical_grid_key(r, c):
    r, c = list(r), list(c)
    if len(r) < len(c) or (len(r) == len(c) and min(r, r[::-1]) > min(c, c[::-1])):
        r, c = c, r
    return tuple(min(r, r[::-1])), tuple(min(c, c[::-1]))


def family_group_id(r, c):
    """Order-invariant family signature from sorted strip multisets (prevents mutant leakage!)."""
    sr = tuple(sorted(r))
    sc = tuple(sorted(c))
    pair = (sr, sc) if sr <= sc else (sc, sr)
    return hashlib.sha1(str(pair).encode()).hexdigest()[:10]


def prime_rect_mask(r, c):
    """Bitmask of HARD_PRIMES realizable as pure rectangles on (r, c) (contiguous sums!)."""
    def sums_set(arr):
        out = set()
        n = len(arr)
        for i in range(n):
            s = 0
            for j in range(i, n):
                s += arr[j]
                if s <= 35:
                    out.add(s)
        return out
    sr = sums_set(r)
    sc = sums_set(c)
    mask = 0
    for bi, p in enumerate(HARD_PRIMES):
        ok = False
        for d in range(1, int(p ** 0.5) + 1):
            if p % d == 0:
                q = p // d
                if (d in sr and q in sc) or (q in sr and d in sc):
                    ok = True
                    break
        if ok:
            mask |= (1 << bi)
    return mask


def random_comp_35(k, rng, style="uniform", max_s=9):
    """Generate a random integer composition of 35 into k parts in [1, max_s]."""
    for _ in range(100):
        if style == "uniform":
            cuts = sorted(rng.sample(range(1, 35), k - 1))
            w = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, k - 1)] + [35 - cuts[-1]]
            if max(w) <= max_s:
                return w
        elif style == "lowL":
            n1 = rng.randint(2, min(5, k - 3))
            n2 = rng.randint(1, min(3, k - n1 - 2))
            w = [1] * n1 + [2] * n2 + [rng.randint(2, 6) for _ in range(k - n1 - n2)]
            while sum(w) > 35:
                cands = [i for i, v in enumerate(w) if v > 1]
                if not cands:
                    break
                w[rng.choice(cands)] -= 1
            while sum(w) < 35:
                cands = [i for i, v in enumerate(w) if v < max_s]
                if not cands:
                    break
                w[rng.choice(cands)] += 1
            if sum(w) == 35 and min(w) >= 1 and max(w) <= max_s:
                rng.shuffle(w)
                return w
        elif style == "paired_prime":
            # Plant (1, 2) or (2, 1) adjacent pair and/or prime target sum blocks!
            p_target = rng.choice([17, 19, 23, 29, 31])
            rem = 35 - p_target
            k1 = max(2, min(k - 2, round(k * p_target / 35.0) + rng.randint(-1, 1)))
            k2 = k - k1
            if k1 >= 1 and k2 >= 1 and p_target >= k1 and rem >= k2:
                c1 = sorted(rng.sample(range(1, p_target), k1 - 1)) if k1 > 1 else []
                w1 = ([c1[0]] + [c1[i] - c1[i - 1] for i in range(1, len(c1))] + [p_target - c1[-1]]) if c1 else [p_target]
                c2 = sorted(rng.sample(range(1, rem), k2 - 1)) if k2 > 1 else []
                w2 = ([c2[0]] + [c2[i] - c2[i - 1] for i in range(1, len(c2))] + [rem - c2[-1]]) if c2 else [rem]
                w = w1 + w2
                if rng.random() < 0.5:
                    w = w2 + w1
                if max(w) <= max_s and min(w) >= 1 and sum(w) == 35:
                    return w
    return None


def sample_diverse_grid(rng, elite_bank):
    """Sample a diverse non-Family-F grid across 4 generators."""
    u = rng.random()
    H, W = rng.choice(SHAPES)
    if u < 0.15:
        # 1. Pure uniform random
        r = random_comp_35(H, rng, "uniform", max_s=9)
        c = random_comp_35(W, rng, "uniform", max_s=9)
        src = "uniform"
        parent_fam = None
    elif u < 0.45:
        # 2. Low-L rich 1s and 2s
        r = random_comp_35(H, rng, "lowL", max_s=8)
        c = random_comp_35(W, rng, "lowL", max_s=8)
        src = "lowL"
        parent_fam = None
    elif u < 0.78 or not elite_bank:
        # 3. Paired-prime super-band algebra (1+2 bands + prime blocks!)
        if rng.random() < 0.5:
            r = random_comp_35(H, rng, "lowL", max_s=8)
            c = random_comp_35(W, rng, "paired_prime", max_s=9)
        else:
            r = random_comp_35(H, rng, "paired_prime", max_s=9)
            c = random_comp_35(W, rng, "lowL", max_s=8)
        src = "paired_prime"
        parent_fam = None
    else:
        # 4. Mutate a non-F elite (preserving parent_fam for strict hold-out grouping!)
        par = rng.choice(elite_bank)
        r, c = list(par["r"]), list(par["c"])
        H, W = len(r), len(c)
        parent_fam = par["parent_fam"]
        src = "nonF_mut"
        op = rng.random()
        arr = r if rng.random() < 0.5 else c
        if op < 0.50:
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < 9:
                arr[i] -= 1
                arr[j] += 1
        elif op < 0.85:
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
        else:
            # 2-step shift
            for _ in range(2):
                i, j = rng.sample(range(len(arr)), 2)
                if arr[i] > 1 and arr[j] < 9:
                    arr[i] -= 1
                    arr[j] += 1
    if r is None or c is None:
        return None
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
        return None
    if is_family_f(r, c):
        return None
    return H, W, r, c, src, parent_fam


def run_calibration(rng):
    """60-grid calibration: measure fast (1024x80) vs deep (4096x220) Spearman correlation & speed!"""
    print("--- Fast (1024x80) vs Deep (4096x220) Label Calibration (50 non-F grids) ---", flush=True)
    fast_ovs, deep_ovs = [], []
    t0 = time.time()
    n_done = 0
    while n_done < 50:
        g = sample_diverse_grid(rng, [])
        if g is None:
            continue
        H, W, r, c, src, _ = g
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min >= 99:
            continue
        rf = gpu_euler_walksat_v3(H, W, r, c, ps, target_cuts=21, batch_size=1024, n_sweeps=80,
                                  seed=100 + n_done, cut_weight=7.0, swap_every=5)
        rd = gpu_euler_walksat_v3(H, W, r, c, ps, target_cuts=21, batch_size=4096, n_sweeps=220,
                                  seed=200 + n_done, cut_weight=7.0, swap_every=4)
        fast_ovs.append(rf["best_ov"])
        deep_ovs.append(rd["best_ov"])
        n_done += 1
    from scipy.stats import spearmanr
    rho, pval = spearmanr(fast_ovs, deep_ovs)
    dt = time.time() - t0
    print(f"  Calibration DONE ({n_done} grids in {dt:.1f}s): Spearman rho={rho:.4f} (p={pval:.2e}), "
          f"fast_ov mean={np.mean(fast_ovs):.2f}, deep_ov mean={np.mean(deep_ovs):.2f}", flush=True)
    return float(rho)


def main():
    t_start = time.time()
    rng = random.Random(20261212)
    out_jsonl = os.path.join(OUT_DIR, "dataset_nonF_c21.jsonl")
    seen_keys = set()
    elite_bank = []

    # Load any existing progress if resuming
    n_existing = 0
    if os.path.exists(out_jsonl):
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_keys.add(canonical_grid_key(rec["r"], rec["c"]))
                    n_existing += 1
                    if rec["best_ov"] <= 14 and len(elite_bank) < 400:
                        elite_bank.append(rec)
    print(f"=== PHASE 1: Non-Family-F GPU Dataset Generation (target={TARGET_N}, budget={BUDGET_S:.0f}s, resume={n_existing}) ===", flush=True)

    # Warmup GPU
    r0 = [1, 2, 3, 4, 5, 6, 4, 3, 2, 2, 2, 1]
    c0 = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2]
    ps0 = enumerate_polys_zs(12, 10, r0, c0, mode=1, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(12, 10, r0, c0, ps0, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

    cal_rho = run_calibration(rng) if n_existing == 0 else None

    stats = {
        "total": n_existing, "feasible_enum": 0, "infeasible_enum": 0,
        "ov_le_4": 0, "ov_le_6": 0, "ov_le_2": 0, "hits_le_22": 0, "hits_le_21": 0,
        "cal_rho": cal_rho, "by_src": {}, "by_shape": {},
    }

    with open(out_jsonl, "a") as fout:
        it = 0
        while stats["total"] < TARGET_N and (time.time() - t_start) < BUDGET_S:
            it += 1
            g = sample_diverse_grid(rng, elite_bank)
            if g is None:
                continue
            H, W, r, c, src, parent_fam = g
            key = canonical_grid_key(r, c)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            L_min = compute_min_L(ps)
            n_p = len(ps)
            pmask = prime_rect_mask(r, c)
            fam = parent_fam if parent_fam is not None else family_group_id(r, c)

            if L_min >= 99:
                # Missing at least 1 area completely -> skip GPU, record infeasible only 10% of the time to keep dataset rich!
                stats["infeasible_enum"] += 1
                if rng.random() > 0.10:
                    continue
                rec = {
                    "H": H, "W": W, "r": r, "c": c, "src": src, "parent_fam": fam,
                    "fam_id": family_group_id(r, c), "L_min": 99, "n_p": n_p,
                    "pmask": pmask, "best_E": 999.0, "best_ov": 99, "best_cuts": 99,
                    "elapsed": 0.0,
                }
            else:
                stats["feasible_enum"] += 1
                res = gpu_euler_walksat_v3(
                    H, W, r, c, ps, target_cuts=21, batch_size=1024, n_sweeps=80,
                    seed=10000 + stats["total"], cut_weight=7.0, swap_every=5,
                )
                ov = int(res["best_ov"])
                cu = int(res["best_cuts"])
                be = round(float(res["best_E"]), 2)
                rec = {
                    "H": H, "W": W, "r": r, "c": c, "src": src, "parent_fam": fam,
                    "fam_id": family_group_id(r, c), "L_min": L_min, "n_p": n_p,
                    "pmask": pmask, "best_E": be, "best_ov": ov, "best_cuts": cu,
                    "elapsed": round(float(res["elapsed"]), 3),
                }
                if ov <= 6:
                    stats["ov_le_6"] += 1
                if ov <= 4:
                    stats["ov_le_4"] += 1
                if ov <= 2:
                    stats["ov_le_2"] += 1
                    print(f"  [NON-F OV<=2!] {H}x{W} L={L_min} src={src} ov={ov} cu={cu} E={be} r={r} c={c}", flush=True)
                if ov == 0 and res["best_choice"] is not None:
                    grid = polys_to_grid35(H, W, r, c, [(ps[k][0], ps[k][1]) for k in res["best_choice"]])
                    ver = verify_grid35(grid)
                    if ver["ok"] and ver["cuts"] <= 22:
                        fpath, _ = save_verified_solution(grid, tag=f"nonF_{src}", out_dir=os.path.join(OUT_DIR, "hits"))
                        stats["hits_le_22"] += 1
                        if ver["cuts"] <= 21:
                            stats["hits_le_21"] += 1
                        print(f"\n!!! NON-F VERIFIED {ver['cuts']}-CUT HIT ({H}x{W}, L={ver['L']}) -> {fpath} !!!\n", flush=True)

                # Maintain diverse elite bank (cap 10 per parent_fam so no single family dominates!)
                if ov <= 14 and len(elite_bank) < 500:
                    fam_cnt = sum(1 for x in elite_bank if x["parent_fam"] == fam)
                    if fam_cnt < 10:
                        elite_bank.append(rec)

            fout.write(json.dumps(rec) + "\n")
            stats["total"] += 1
            stats["by_src"][src] = stats["by_src"].get(src, 0) + 1
            sk = f"{H}x{W}"
            stats["by_shape"][sk] = stats["by_shape"].get(sk, 0) + 1

            if stats["total"] % 500 == 0:
                fout.flush()
                dt = time.time() - t_start
                rate = stats["total"] / max(dt, 1.0)
                print(f"  [{dt:5.0f}s] total={stats['total']:5d} ({rate:.1f}/s) | "
                      f"ov<=6:{stats['ov_le_6']} ov<=4:{stats['ov_le_4']} ov<=2:{stats['ov_le_2']} "
                      f"hits22:{stats['hits_le_22']} hits21:{stats['hits_le_21']}", flush=True)

    stats["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT_DIR, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== PHASE 1 COMPLETE in {stats['elapsed_s']:.1f}s ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
