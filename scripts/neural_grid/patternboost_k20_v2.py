"""PatternBoost v2 (4.5h): Axial Transformer + MAP-Elites + Sinz-Free Exact K <= 20 Assault!
Upgrades over PatternBoost v1 (which discovered Neural Family N and broke K <= 21):
  1. Bans BOTH Family F ([5|8|11|11]) AND Family N (6+ monotone staircase / [1,5,1,7,6,5,4,3,2,1])
     so the Axial Transformer must invent a 3rd genuinely new strip-algebra super-family.
  2. Restricts strictly to exact K <= 20 grid shapes:
       - h'+v' = 20: (12,10), (11,11), (13,9), (14,8)  [0H+0V == EXACT K <= 20!]
       - h'+v' = 19: (11,10), (12,9), (13,8)           [s<=1  == EXACT K <= 20!]
  3. Trains & scores strictly on target_cuts = 20 in FULL mode=2 (incl. T/Z/U shapes),
     warm-started from v1 Round-7 weights and immediately re-calibrated in Round 0.
  4. Adds dedicated `ultra_low_L` (L_min <= 5) proposal generator explicitly constructing
     contiguous sub-bands summing to 29 and/or 31 (plus paired primes 17, 19, 23) so
     48 - 33 + 5 = 20 (or 48 - 32 + 4 = 20) becomes reachable.
  5. Harvests ANY brand-new non-F/non-N K=21 hit via top_replicas while hunting K <= 20,
     and runs 32-core Sinz-free exact mode=2 CaDiCaL for K <= 20 on every round's Top-10!
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
PB1_DIR = os.path.join(NEURAL_DIR, "patternboost_v1")
PB2_DIR = os.path.join(NEURAL_DIR, "patternboost_k20_v2")
HIT_DIR = os.path.join(PB2_DIR, "hits")
os.makedirs(PB2_DIR, exist_ok=True)
os.makedirs(HIT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, NEURAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, grid35_to_induced, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L, map_parent_choice_to_child
from zs00_gpu_engine import prove_or_solve_0H0V_grid
from s1_sinzfree_sat import solve_s1_full_grid
from generate_dataset import (
    is_family_f, canonical_grid_key, family_group_id,
    prime_rect_mask, random_comp_35,
)
from axial_transformer import AxialGridValueNet, GridDataset, featurize_grid

SHAPES_K20 = [(12, 10), (11, 11), (13, 9), (14, 8), (11, 10), (12, 9), (13, 8)]
SHAPES_K20_SET = set(SHAPES_K20)

TOTAL_BUDGET_S = 16200.0   # 4.5 hours (Round 0 + 10 full rounds)
N_ROUNDS = 10
CANDS_PER_ROUND = 30000
EVAL_ROUND0 = 420
EVAL_PER_ROUND = 320


class DynGridDataset(GridDataset):
    """Top-level picklable dataset with dynamic low-ov quantile targets for K <= 20."""
    def __init__(self, records, q15, q05, augment_d4=True):
        super().__init__(records, augment_d4=augment_d4)
        self.q15 = float(q15)
        self.q05 = float(q05)

    def __getitem__(self, idx):
        rec = self.records[idx]
        r, c = list(rec["r"]), list(rec["c"])
        if self.augment_d4:
            if random.random() < 0.5: r = r[::-1]
            if random.random() < 0.5: c = c[::-1]
            if random.random() < 0.5: r, c = c, r
        cf, vm, gf = featurize_grid(r, c, rec["L_min"], rec["n_p"], rec["pmask"])
        ov = min(float(rec["best_ov"]), 35.0)
        be = min(float(rec["best_E"]), 80.0)
        y1 = 1.0 if ov <= self.q15 else 0.0
        y2 = 1.0 if ov <= self.q05 else 0.0
        return (
            torch.from_numpy(cf), torch.from_numpy(vm), torch.from_numpy(gf),
            torch.tensor([ov, be, y1, y2], dtype=torch.float32),
        )


def is_family_n(r, c):
    """True iff r or c exhibits Neural Family N's descending/ascending 6+ staircase or prefix skeleton."""
    for arr in (r, c):
        # 1. Prefix-sum skeleton of [1, 5, 1, 7, 6, 5, 4, 3, 2, 1] or its reverse
        ps = set()
        s = 0
        for v in arr:
            s += v
            ps.add(s)
        if {7, 14, 20, 25, 29, 32, 34}.issubset(ps) or {1, 3, 6, 10, 15, 21, 28}.issubset(ps):
            return True
        # 2. Any contiguous monotone +-1 run of length >= 5 inside {1..7} (e.g. 7,6,5,4,3 or 6,5,4,3,2)
        run_inc = 1
        run_dec = 1
        for i in range(1, len(arr)):
            if arr[i] == arr[i - 1] + 1:
                run_inc += 1
                run_dec = 1
            elif arr[i] == arr[i - 1] - 1:
                run_dec += 1
                run_inc = 1
            else:
                run_inc = 1
                run_dec = 1
            if run_inc >= 6 or run_dec >= 6:
                return True
    return False


def is_banned_family(r, c):
    return is_family_f(r, c) or is_family_n(r, c)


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
        os.path.join(REPO, "solutions/21_cuts/*.json"),
        os.path.join(REPO, "solutions/22_cuts/*.json"),
        os.path.join(HIT_DIR, "*.json"),
    ):
        for p in glob.glob(pat):
            try:
                d = json.load(open(p))
                s.add(d4_hash(polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])))
            except Exception:
                pass
    return s


def random_comp_sum(total, k, rng, max_s=9, min_ones=0):
    """Random composition of `total` into `k` parts in [1..max_s] with at least `min_ones` unit parts."""
    if k <= 0 or total < k or total > k * max_s:
        return None
    for _ in range(40):
        arr = [1] * k
        rem = total - k
        if min_ones > 0 and min_ones < k:
            # Leave min_ones slots frozen at 1
            active = rng.sample(range(k), k - min_ones)
        else:
            active = list(range(k))
        if rem > len(active) * (max_s - 1):
            continue
        ok = True
        while rem > 0:
            i = rng.choice(active)
            if arr[i] < max_s:
                add = rng.randint(1, min(rem, max_s - arr[i], 4))
                arr[i] += add
                rem -= add
            elif all(arr[j] >= max_s for j in active):
                ok = False
                break
        if ok and sum(arr) == total:
            rng.shuffle(arr)
            return arr
    return None


def generate_ultra_low_L_comp(k, rng, max_s=9):
    """Build a strip composition of 35 into k parts explicitly exposing contiguous sub-bands
    summing to 29 and/or 31 (and 17/19/23) with multiple 1s & 2s for L_min <= 5."""
    mode = rng.random()
    if mode < 0.45:
        # Margin 4 (gives contiguous sum 31!) AND margin 6 (gives contiguous sum 29!)
        # Split 35 into [left_m, middle_band, right_m] where left_m + right_m = 6 (so middle = 29)
        # and e.g. left_m = [2, 2] or [1, 1, 2] and right_m = [2] so dropping left_m gives 31!
        templates = [
            ([1, 1, 2], [2]),       # 35 - 4 = 31 AND 35 - 6 = 29!
            ([2, 2], [2]),          # 35 - 4 = 31 AND 35 - 6 = 29!
            ([1, 3], [2]),          # 35 - 4 = 31 AND 35 - 6 = 29!
            ([1, 2, 1], [1, 1]),    # 35 - 4 = 31 AND 35 - 6 = 29!
            ([1, 1], [1, 3]),       # 35 - 4 = 31 AND 35 - 6 = 29!
            ([2, 1, 1], [2]),       # 35 - 4 = 31 AND 35 - 6 = 29!
            ([1, 5], []),           # 35 - 6 = 29!
            ([2, 4], []),           # 35 - 6 = 29!
            ([1, 2, 3], []),        # 35 - 6 = 29 AND 35 - 3 = 32!
            ([1, 3], []),           # 35 - 4 = 31!
            ([2, 2], []),           # 35 - 4 = 31!
            ([1, 1, 2], []),        # 35 - 4 = 31!
        ]
        left, right = rng.choice(templates)
        left, right = list(left), list(right)
        if rng.random() < 0.5:
            left, right = right, left
        mid_k = k - len(left) - len(right)
        mid_s = 35 - sum(left) - sum(right)
        if mid_k >= 3:
            # Optionally split middle into a prime sub-band (17, 19, or 23) + remainder!
            mid = None
            if rng.random() < 0.55 and mid_k >= 5:
                p_tgt = rng.choice([17, 19, 23])
                if p_tgt < mid_s:
                    k1 = rng.randint(max(2, int(p_tgt // max_s) + 1), min(mid_k - 1, p_tgt))
                    k2 = mid_k - k1
                    a1 = random_comp_sum(p_tgt, k1, rng, max_s=max_s, min_ones=1 if k1 >= 4 else 0)
                    a2 = random_comp_sum(mid_s - p_tgt, k2, rng, max_s=max_s, min_ones=0)
                    if a1 is not None and a2 is not None:
                        mid = (a1 + a2) if rng.random() < 0.5 else (a2 + a1)
            if mid is None:
                mid = random_comp_sum(mid_s, mid_k, rng, max_s=max_s, min_ones=1 if mid_k >= 5 else 0)
            if mid is not None:
                return left + mid + right
    # Fallback: rich unit-strip + paired-prime composition
    return random_comp_35(k, rng, "paired_prime" if rng.random() < 0.5 else "lowL", max_s=max_s)


def mutate_k20_grid(r, c, rng):
    """Apply 1-2 strip mutations keeping (H, W) in SHAPES_K20 and strictly non-F, non-N."""
    r, c = list(r), list(c)
    n_steps = 1 if rng.random() < 0.70 else 2
    for _ in range(n_steps):
        u = rng.random()
        arr = r if rng.random() < 0.5 else c
        if u < 0.45:
            # Shift +-1 between two strips
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < 9:
                arr[i] -= 1; arr[j] += 1
        elif u < 0.72:
            # Swap two strips
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
        elif u < 0.88:
            # Cross-shape split on one axis + merge on the other (keeps h'+v' invariant!)
            if rng.random() < 0.5:
                spl = [i for i, v in enumerate(r) if v >= 2]
                cj = rng.randrange(len(c) - 1)
                if spl and c[cj] + c[cj + 1] <= 9:
                    ri = rng.choice(spl); a = rng.randint(1, r[ri] - 1)
                    r = r[:ri] + [a, r[ri] - a] + r[ri + 1:]
                    c = c[:cj] + [c[cj] + c[cj + 1]] + c[cj + 2:]
            else:
                spl = [j for j, v in enumerate(c) if v >= 2]
                ri = rng.randrange(len(r) - 1)
                if spl and r[ri] + r[ri + 1] <= 9:
                    cj = rng.choice(spl); a = rng.randint(1, c[cj] - 1)
                    c = c[:cj] + [a, c[cj] - a] + c[cj + 1:]
                    r = r[:ri] + [r[ri] + r[ri + 1]] + r[ri + 2:]
        else:
            # Step between h'+v'=20 and h'+v'=19 (1-strip merge or 1-strip split!)
            hv = (len(r) - 1) + (len(c) - 1)
            if hv == 20:
                if rng.random() < 0.5:
                    ri = rng.randrange(len(r) - 1)
                    if r[ri] + r[ri + 1] <= 9:
                        r = r[:ri] + [r[ri] + r[ri + 1]] + r[ri + 2:]
                else:
                    cj = rng.randrange(len(c) - 1)
                    if c[cj] + c[cj + 1] <= 9:
                        c = c[:cj] + [c[cj] + c[cj + 1]] + c[cj + 2:]
            elif hv == 19:
                if rng.random() < 0.5:
                    spl = [i for i, v in enumerate(r) if v >= 2]
                    if spl:
                        ri = rng.choice(spl); a = rng.randint(1, r[ri] - 1)
                        r = r[:ri] + [a, r[ri] - a] + r[ri + 1:]
                else:
                    spl = [j for j, v in enumerate(c) if v >= 2]
                    if spl:
                        cj = rng.choice(spl); a = rng.randint(1, c[cj] - 1)
                        c = c[:cj] + [a, c[cj] - a] + c[cj + 1:]
    if len(r) < len(c):
        r, c = c, r
    if (len(r), len(c)) not in SHAPES_K20_SET:
        return None
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
        return None
    if is_banned_family(r, c):
        return None
    return len(r), len(c), r, c


@torch.no_grad()
def score_batch_axial(model, cands, device="cuda", batch_size=512):
    model.eval()
    n = len(cands)
    scores = np.zeros(n, dtype=np.float32)
    for sym in (0, 1):
        for s0 in range(0, n, batch_size):
            batch = cands[s0:s0 + batch_size]
            cfs, vms, gfs = [], [], []
            for rec in batch:
                r, c = (rec["r"], rec["c"]) if sym == 0 else (rec["r"][::-1], rec["c"][::-1])
                cf, vm, gf = featurize_grid(r, c, rec["L_min"], rec["n_p"], rec["pmask"])
                cfs.append(cf); vms.append(vm); gfs.append(gf)
            out = model(
                torch.from_numpy(np.stack(cfs)).to(device),
                torch.from_numpy(np.stack(vms)).to(device),
                torch.from_numpy(np.stack(gfs)).to(device),
            ).cpu().numpy()
            prob15 = 1.0 / (1.0 + np.exp(-out[:, 2]))
            prob05 = 1.0 / (1.0 + np.exp(-out[:, 3]))
            scores[s0:s0 + batch_size] += (-out[:, 0] + 2.0 * prob15 + 4.0 * prob05) * 0.5
    # Gentle L_min <= 5 preference (helps steer toward 48 - 33 + 5 = 20!)
    for i, rec in enumerate(cands):
        if rec["L_min"] <= 4:
            scores[i] += 0.45
        elif rec["L_min"] == 5:
            scores[i] += 0.20
    return scores


def retrain_axial(model, all_records, device="cuda", epochs=24, lr=7e-4):
    t0 = time.time()
    ovs = np.array([r["best_ov"] for r in all_records], dtype=np.float32)
    q15 = float(np.percentile(ovs, 15))
    q05 = float(np.percentile(ovs, 5))

    ds = DynGridDataset(all_records, q15=q15, q05=q05, augment_d4=True)
    loader = DataLoader(ds, batch_size=128, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        tot = 0.0; nb = 0
        for cf, vm, gf, y in loader:
            cf, vm, gf, y = cf.to(device), vm.to(device), gf.to(device), y.to(device)
            out = model(cf, vm, gf)
            w_tail = torch.where(y[:, 0] <= q05, 3.0, torch.where(y[:, 0] <= q15, 2.0, 1.0))
            loss_ov = (F.smooth_l1_loss(out[:, 0], y[:, 0], reduction="none") * w_tail).mean()
            loss_E = F.smooth_l1_loss(out[:, 1], y[:, 1]) * 0.25
            loss_c1 = F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2]) * 1.5
            loss_c2 = F.binary_cross_entropy_with_logits(out[:, 3], y[:, 3], pos_weight=torch.tensor(4.5, device=device)) * 1.8
            loss = loss_ov + loss_E + loss_c1 + loss_c2
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
    print(f"  Retrained K<=20 AxialTF on {len(all_records):,} non-F/non-N grids (q15={q15:.1f}, q05={q05:.1f}) "
          f"in {time.time()-t0:.1f}s (final loss={tot/nb:.3f})", flush=True)


def main():
    t_start = time.time()
    rng = random.Random(20261220)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seen_d4 = load_existing_d4()
    print("=== PATTERNBOOST v2 (4.5h): K <= 20 AXIAL TRANSFORMER + MAP-ELITES (BANNING FAMILY F & FAMILY N) ===", flush=True)

    # Load pre-trained Axial Transformer weights from PatternBoost v1 Round 7 (warm geometric prior!)
    model = AxialGridValueNet().to(dev)
    w_path = os.path.join(PB1_DIR, "axial_pb_round7.pt")
    if not os.path.exists(w_path):
        w_path = os.path.join(NEURAL_DIR, "axial_value_net.pt")
    model.load_state_dict(torch.load(w_path, map_location=dev))
    print(f"Loaded warm Axial Transformer prior from {os.path.basename(w_path)} on {dev}.", flush=True)

    pb2_jsonl = os.path.join(PB2_DIR, "pb2_k20_records.jsonl")
    all_records = []
    seen_keys = set()
    unsat_fams = {}

    if os.path.exists(pb2_jsonl):
        with open(pb2_jsonl) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    k = canonical_grid_key(rec["r"], rec["c"])
                    if k not in seen_keys and not is_banned_family(rec["r"], rec["c"]):
                        seen_keys.add(k)
                        all_records.append(rec)

    # Seed initial non-F/non-N parents from v1 records that lie in SHAPES_K20 (for Round 0 diversity only; NOT mixed into C20 labels!)
    seed_parents = []
    for p_j in (os.path.join(NEURAL_DIR, "dataset_nonF_c21.jsonl"), os.path.join(PB1_DIR, "pb_records.jsonl")):
        if os.path.exists(p_j):
            with open(p_j) as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    r, c = rec["r"], rec["c"]
                    if len(r) < len(c):
                        r, c = c, r
                    if (len(r), len(c)) in SHAPES_K20_SET and not is_banned_family(r, c) and rec.get("L_min", 99) <= 6:
                        seed_parents.append({
                            "H": len(r), "W": len(c), "r": r, "c": c,
                            "fam_id": family_group_id(r, c), "L_min": rec["L_min"],
                            "best_ov": rec["best_ov"], "best_E": rec["best_E"],
                        })
    seed_parents.sort(key=lambda x: (x["best_ov"], x["L_min"], x["best_E"]))
    # Deduplicate seed_parents by fam_id (max 2 per family)
    dedup_seeds = []
    sf_cnt = {}
    for sp in seed_parents:
        fid = sp["fam_id"]
        if sf_cnt.get(fid, 0) < 2:
            sf_cnt[fid] = sf_cnt.get(fid, 0) + 1
            dedup_seeds.append(sp)
        if len(dedup_seeds) >= 160:
            break
    print(f"Prepared {len(dedup_seeds)} diverse non-F/non-N K20-shape seed parents (existing pb2 records: {len(all_records)}).", flush=True)

    elites = list(all_records)
    elites.sort(key=lambda x: (x["best_ov"], x["best_E"]))

    # GPU Warmup
    r0_w, c0_w = generate_ultra_low_L_comp(12, rng), generate_ultra_low_L_comp(10, rng)
    ps0 = enumerate_polys_zs(12, 10, r0_w, c0_w, mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(12, 10, r0_w, c0_w, ps0, target_cuts=20, batch_size=512, n_sweeps=5, seed=0)

    round_summaries = []
    global_best_ov20 = min([r["best_ov"] for r in all_records], default=99)
    total_hits_20, total_hits_21, total_hits_22 = 0, 0, 0
    total_sat_checks, total_sat_unsat = 0, 0

    def check_and_save(H, W, r, c, sol, tag):
        nonlocal total_hits_20, total_hits_21, total_hits_22
        g = polys_to_grid35(H, W, r, c, sol)
        v = verify_grid35(g)
        if not v["ok"]:
            return None
        if v["cuts"] <= 22:
            dh = d4_hash(g)
            if dh not in seen_d4:
                seen_d4.add(dh)
                fp, _ = save_verified_solution(g, tag=tag, out_dir=HIT_DIR)
                Hi, Wi, ri, ci, _ = grid35_to_induced(g)
                if v["cuts"] <= 20:
                    total_hits_20 += 1
                    print(
                        f"\n{'!'*78}\n"
                        f"!!! HISTORIC NON-F/NON-N VERIFIED {v['cuts']}-CUT CHAMPION ({Hi}x{Wi}, "
                        f"{v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']}) !!!\n"
                        f"  Saved: {fp}\n  r={ri} c={ci}\n  {v}\n{'!'*78}\n",
                        flush=True,
                    )
                    return v["cuts"]
                elif v["cuts"] == 21:
                    total_hits_21 += 1
                    print(
                        f"\n*** BRAND-NEW NON-F/NON-N 21-CUT CHAMPION #{total_hits_21} ({Hi}x{Wi}, "
                        f"{v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']}) ***\n"
                        f"  Saved: {fp}\n  r={ri} c={ci}\n",
                        flush=True,
                    )
                else:
                    total_hits_22 += 1
                    print(
                        f"  [NEW NON-F/NON-N 22-CUT] {tag} ({Hi}x{Wi}, {v['h_cuts']}H+{v['v_cuts']}V, "
                        f"{v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']})",
                        flush=True,
                    )
        return None

    def save_stats():
        with open(os.path.join(PB2_DIR, "pb2_k20_stats.json"), "w") as f:
            json.dump({
                "rounds": round_summaries,
                "global_best_ov20": int(global_best_ov20),
                "hits20": total_hits_20, "hits21": total_hits_21, "hits22": total_hits_22,
                "sat_checks": total_sat_checks, "sat_proven_unsat": total_sat_unsat,
                "elapsed_s": round(time.time() - t_start, 1),
                "top25_k20_elites": [
                    {k: v for k, v in e.items() if k != "best_choice"} for e in elites[:25]
                ],
            }, f, indent=2)

    start_rnd = 0 if len(all_records) < 300 else 1
    for rnd in range(start_rnd, N_ROUNDS + 1):
        if time.time() - t_start >= TOTAL_BUDGET_S - 180.0:
            break
        t_r = time.time()
        n_eval_tgt = EVAL_ROUND0 if rnd == 0 else EVAL_PER_ROUND
        print(f"\n==================== PATTERNBOOST v2 (K<=20) ROUND {rnd}/{N_ROUNDS} (elapsed {t_r-t_start:.0f}s) ====================", flush=True)

        # 1. Generate CANDS_PER_ROUND unseen non-F/non-N SHAPES_K20 proposals!
        cands = []
        cand_seen = set()
        t_gen = time.time()
        parent_pool = (elites[:160] if len(elites) >= 40 else dedup_seeds)
        mut_prob = 0.45 if rnd == 0 else 0.64
        while len(cands) < CANDS_PER_ROUND:
            u = rng.random()
            if u < mut_prob and parent_pool:
                pidx = int((rng.random() ** 1.45) * len(parent_pool))
                par = parent_pool[pidx]
                mut = mutate_k20_grid(par["r"], par["c"], rng)
                if mut is None:
                    continue
                H, W, r, c = mut
                src = "mut"
                par_ref = par
            elif u < mut_prob + 0.30:
                H, W = rng.choice(SHAPES_K20)
                r = generate_ultra_low_L_comp(H, rng, max_s=9)
                c = generate_ultra_low_L_comp(W, rng, max_s=9)
                if r is None or c is None or is_banned_family(r, c):
                    continue
                src = "ulowL"
                par_ref = None
            else:
                H, W = rng.choice(SHAPES_K20)
                r = random_comp_35(H, rng, "lowL", max_s=8)
                c = random_comp_35(W, rng, "paired_prime" if rng.random() < 0.6 else "lowL", max_s=9)
                if r is None or c is None or is_banned_family(r, c):
                    continue
                src = "fresh"
                par_ref = None

            k = canonical_grid_key(r, c)
            if k in seen_keys or k in cand_seen:
                continue
            ps = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
            Lm = compute_min_L(ps)
            if Lm > 6:
                continue
            cand_seen.add(k)
            cands.append({
                "H": H, "W": W, "r": r, "c": c, "src": src,
                "fam_id": family_group_id(r, c), "L_min": Lm, "n_p": len(ps),
                "pmask": prime_rect_mask(r, c), "par_ref": par_ref,
            })
        n_l5 = sum(x["L_min"] <= 5 for x in cands)
        print(f"  Generated {len(cands):,} unseen non-F/non-N K20 proposals ({n_l5:,} with L_min<=5) in {time.time()-t_gen:.1f}s.", flush=True)

        # 2. Score all proposals on GPU with Axial Transformer!
        t_sc = time.time()
        scores = score_batch_axial(model, cands, device=dev)
        # Mild penalty for families already yielding exact UNSAT proofs
        for i, rec in enumerate(cands):
            u_cnt = unsat_fams.get(rec["fam_id"], 0)
            if u_cnt > 0:
                scores[i] -= 1.2 * u_cnt
        order = np.argsort(-scores)
        print(f"  Scored {len(cands):,} proposals on GPU in {time.time()-t_sc:.1f}s.", flush=True)

        # 3. MAP-Elites diverse selection across all 7 SHAPES_K20 shapes!
        selected = []
        fam_cnt = {}
        shape_cnt = {}
        max_per_fam = 2 if rnd == 0 else 3
        max_per_shape = 75 if rnd == 0 else 70
        for idx in order:
            rec = cands[int(idx)]
            fid = rec["fam_id"]
            sk = (rec["H"], rec["W"])
            if fam_cnt.get(fid, 0) >= max_per_fam or shape_cnt.get(sk, 0) >= max_per_shape:
                continue
            fam_cnt[fid] = fam_cnt.get(fid, 0) + 1
            shape_cnt[sk] = shape_cnt.get(sk, 0) + 1
            rec["axial_score"] = round(float(scores[int(idx)]), 3)
            selected.append(rec)
            if len(selected) >= n_eval_tgt:
                break
        sel_l5 = sum(x["L_min"] <= 5 for x in selected)
        print(f"  Selected {len(selected)} diverse candidates across {len(fam_cnt)} families (L_min<=5: {sel_l5}): {shape_cnt}", flush=True)

        # 4. Evaluate selected candidates on Radeon 8060S GPU in FULL mode=2 at target_cuts=20!
        rnd_ovs = []
        rnd_new_recs = []
        rnd_best_ov = 99
        for si, rec in enumerate(selected):
            if time.time() - t_start >= TOTAL_BUDGET_S - 240.0:
                break
            H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
            seen_keys.add(canonical_grid_key(r, c))
            ps = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)

            warm_ch = None
            par = rec.get("par_ref")
            if par is not None and par.get("best_choice") is not None:
                ps_p = enumerate_polys_zs(par["H"], par["W"], par["r"], par["c"], mode=2, max_c2_cells=5)
                if len(par["best_choice"]) == 49 and max(par["best_choice"]) < len(ps_p):
                    warm_ch = map_parent_choice_to_child(par["H"], par["W"], par["r"], par["c"], ps_p, par["best_choice"], H, W, r, c, ps)

            res = gpu_euler_walksat_v3(
                H, W, r, c, ps, target_cuts=20, batch_size=2048, n_sweeps=160,
                seed=rnd * 20000 + si, cut_weight=6.0, swap_every=4, top_k=16, warm_choice=warm_ch,
            )
            ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
            # Effective ov_at_C20 metric (if cu > 20, count extra cuts into effective score for tracking)
            rnd_ovs.append(ov)
            if ov < rnd_best_ov:
                rnd_best_ov = ov
            if ov < global_best_ov20 and cu <= 20:
                global_best_ov20 = ov
                print(f"  *** NEW NON-F/NON-N GLOBAL BEST K<=20 OV={ov} (cu={cu}, E={be})! "
                      f"{H}x{W} L_min={rec['L_min']} r={r} c={c} ***", flush=True)

            # Check BOTH best_choice AND top_replicas for ANY ov==0 hit (K<=20 exits; K=21/22 saves & continues!)
            zero_list = []
            if ov == 0 and res["best_choice"] is not None:
                zero_list.append(res["best_choice"])
            for ov_r, cu_r, ch_r in res.get("top_replicas", []):
                if ov_r == 0 and ch_r is not None:
                    zero_list.append(ch_r)
            for ch_z in zero_list:
                sol = [(ps[k][0], ps[k][1]) for k in ch_z]
                hit = check_and_save(H, W, r, c, sol, f"pb2_r{rnd}_{H}x{W}")
                if hit is not None and hit <= 20:
                    save_stats()
                    return

            clean_rec = {
                "H": H, "W": W, "r": r, "c": c, "src": f"pb2_r{rnd}_{rec['src']}",
                "fam_id": rec["fam_id"], "L_min": rec["L_min"], "n_p": rec["n_p"], "pmask": rec["pmask"],
                "best_ov": ov, "best_cuts": cu, "best_E": be,
                "best_choice": res["best_choice"] if (ov <= 7 and cu <= 21) else None,
            }
            rnd_new_recs.append(clean_rec)
            rec_no_ch = {k: v for k, v in clean_rec.items() if k != "best_choice"}
            all_records.append(rec_no_ch)
            with open(pb2_jsonl, "a") as fpj:
                fpj.write(json.dumps(rec_no_ch) + "\n")

            if (si + 1) % 80 == 0:
                print(
                    f"  [R{rnd} {si+1:3d}/{len(selected)} {time.time()-t_start:5.0f}s] "
                    f"mean_ov={np.mean(rnd_ovs):.2f}, min_ov={rnd_best_ov}, "
                    f"ov<=8:{sum(x<=8 for x in rnd_ovs)}, ov<=6:{sum(x<=6 for x in rnd_ovs)}, ov<=4:{sum(x<=4 for x in rnd_ovs)}",
                    flush=True,
                )

        # Update MAP-Elites archive (keep top 260 diverse elites!)
        elites.extend(rnd_new_recs)
        elites.sort(key=lambda x: (x["best_E"], x["best_ov"], x["L_min"]))
        new_elites = []
        ef_cnt = {}
        for e in elites:
            fid = e["fam_id"]
            if ef_cnt.get(fid, 0) < 4:
                ef_cnt[fid] = ef_cnt.get(fid, 0) + 1
                new_elites.append(e)
            if len(new_elites) >= 260:
                break
        elites = new_elites

        # 5. Deep GPU Polish (mode=2, B=4096x260) + 32-Core Sinz-Free Exact mode=2 CaDiCaL at K <= 20 on Top-10!
        rnd_top = sorted(rnd_new_recs, key=lambda x: (x["best_E"], x["best_ov"], x["L_min"]))[:10]
        print(f"  --- R{rnd} Deep GPU Polish + Sinz-Free Exact K<=20 CaDiCaL on Top-{len(rnd_top)} (best_ov={rnd_top[0]['best_ov']}, E={rnd_top[0]['best_E']}) ---", flush=True)
        for ti, rec in enumerate(rnd_top):
            if time.time() - t_start >= TOTAL_BUDGET_S - 180.0:
                break
            H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
            ps = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
            r_deep = gpu_euler_walksat_v3(
                H, W, r, c, ps, target_cuts=20, batch_size=4096, n_sweeps=260,
                seed=rnd * 70000 + ti * 13, cut_weight=5.5, swap_every=4, top_k=32,
                warm_choice=rec.get("best_choice"),
            )
            deep_zeros = []
            if r_deep["best_ov"] == 0 and r_deep["best_choice"] is not None:
                deep_zeros.append(r_deep["best_choice"])
            for ov_r, cu_r, ch_r in r_deep.get("top_replicas", []):
                if ov_r == 0 and ch_r is not None:
                    deep_zeros.append(ch_r)
            for ch_z in deep_zeros:
                sol = [(ps[k][0], ps[k][1]) for k in ch_z]
                hit = check_and_save(H, W, r, c, sol, f"pb2_deep_r{rnd}_{H}x{W}")
                if hit is not None and hit <= 20:
                    save_stats()
                    return
            if r_deep["best_E"] < rec["best_E"]:
                rec["best_ov"] = int(r_deep["best_ov"])
                rec["best_cuts"] = int(r_deep["best_cuts"])
                rec["best_E"] = round(float(r_deep["best_E"]), 2)
                rec["best_choice"] = r_deep["best_choice"]
                if rec["best_ov"] < global_best_ov20 and rec["best_cuts"] <= 20:
                    global_best_ov20 = rec["best_ov"]

            # Exact zero-anchor mode=2 CaDiCaL for K <= 20!
            total_sat_checks += 1
            hv = (H - 1) + (W - 1)
            if hv == 20:
                st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=6.0, tl_stage2=8.0, max_workers=32, max_cubes=192)
            else:
                st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=6.0, tl_cube=8.0, max_workers=32)
            if st == "SAT" and sol is not None:
                hit = check_and_save(H, W, r, c, sol, f"pb2_sat_r{rnd}_{H}x{W}")
                if hit is not None and hit <= 20:
                    save_stats()
                    return
            elif st == "PROVEN_UNSAT":
                total_sat_unsat += 1
                unsat_fams[rec["fam_id"]] = unsat_fams.get(rec["fam_id"], 0) + 1
            print(
                f"    [R{rnd} Top#{ti+1:2d}] {H}x{W} L_min={rec['L_min']} deep_ov={rec['best_ov']} cu={rec['best_cuts']} E={rec['best_E']:.1f} "
                f"-> K20-SAT:{st:12s} ({info.get('wall',0):.1f}s) r={r} c={c}",
                flush=True,
            )

        # 6. Retrain Axial Transformer purely on growing K <= 20 dataset!
        if rnd < N_ROUNDS and (time.time() - t_start) < TOTAL_BUDGET_S - 600.0:
            retrain_axial(model, all_records, device=dev, epochs=24, lr=7e-4)
            torch.save(model.state_dict(), os.path.join(PB2_DIR, f"axial_pb2_round{rnd}.pt"))

        r_sum = {
            "round": rnd, "n_eval": len(rnd_ovs),
            "mean_ov": round(float(np.mean(rnd_ovs)), 3),
            "min_ov": int(min(rnd_ovs)),
            "ov_le_8": int(sum(x <= 8 for x in rnd_ovs)),
            "ov_le_6": int(sum(x <= 6 for x in rnd_ovs)),
            "ov_le_4": int(sum(x <= 4 for x in rnd_ovs)),
            "global_best_ov20": int(global_best_ov20),
            "hits20": total_hits_20, "hits21": total_hits_21, "hits22": total_hits_22,
            "sat_checks": total_sat_checks, "sat_proven_unsat": total_sat_unsat,
            "round_s": round(time.time() - t_r, 1),
        }
        round_summaries.append(r_sum)
        save_stats()
        print(f"==> ROUND {rnd} SUMMARY: {json.dumps(r_sum)}", flush=True)

    print("\n=== PATTERNBOOST v2 (K <= 20) COMPLETE ===", flush=True)
    save_stats()


if __name__ == "__main__":
    main()
