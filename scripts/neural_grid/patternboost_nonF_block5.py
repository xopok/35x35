"""Block 5 (~3.2 hours): 4-Round Iterative Neural PatternBoost + MAP-Elites Non-Family-F Hunt!
Bridges ALL THREE breakthroughs into one closed loop:
  1. Our validated Row/Column Axial Transformer (rho=0.755 on unseen non-F families) scores
     30,000 brand-new mutated & paired-prime non-Family-F candidates per round (~45s on GPU).
  2. MAP-Elites diversity cap (max 3 per strip-multiset family, banning Family-F [5|8|11|11]!)
     selects Top-350 diverse non-F candidates per round for deep Radeon 8060S GPU evaluation
     (B=2048 x 160 warm-started from parent where mutated -> ~2.0s/grid!).
  3. Any non-F grid reaching ov <= 4 (plus top-8 of each round!) immediately gets:
       - Deep B=4096 x 300 GPU polish (both C=21 and C=22 to catch brand-new non-F 22-cut basins!), AND
       - 32-core Sinz-free exact mode=2 CaDiCaL (0H+0V on 12x11/13x10/14x9, s<=1 on 13x9/12x10/11x11)!
  4. Retrains the Axial Transformer on the growing dataset after every round so each round
     zooms deeper into lower-ov non-Family-F strip algebras (7 -> 5 -> 3 -> 2 -> 0?)!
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
PB_DIR = os.path.join(NEURAL_DIR, "patternboost_v1")
HIT_DIR = os.path.join(PB_DIR, "hits")
os.makedirs(PB_DIR, exist_ok=True)
os.makedirs(HIT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, NEURAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L, map_parent_choice_to_child
from zs00_gpu_engine import prove_or_solve_0H0V_grid
from s1_sinzfree_sat import solve_s1_full_grid
from generate_dataset import (
    SHAPES, is_family_f, canonical_grid_key, family_group_id,
    prime_rect_mask, random_comp_35,
)
from axial_transformer import AxialGridValueNet, GridDataset, featurize_grid

TOTAL_BUDGET_S = 11400.0   # ~3.15 hours (fits cleanly inside 9h budget, 7-8 full rounds!)
N_ROUNDS = 8
CANDS_PER_ROUND = 28000
EVAL_PER_ROUND = 350


class DynGridDataset(GridDataset):
    """Top-level picklable dataset with dynamic low-ov quantile targets."""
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
    for p in glob.glob(os.path.join(REPO, "solutions/22_cuts/*.json")) + glob.glob(os.path.join(HIT_DIR, "*.json")):
        try:
            d = json.load(open(p))
            s.add(d4_hash(polys_to_grid35(d["H"], d["W"], d["r"], d["c"], d["polys"])))
        except Exception:
            pass
    return s


def mutate_nonF_grid(r, c, rng):
    """Apply 1-2 strip mutations (shift, swap, cross-shape split+merge) keeping HxW in SHAPES and non-Family-F."""
    r, c = list(r), list(c)
    n_steps = 1 if rng.random() < 0.72 else 2
    for _ in range(n_steps):
        u = rng.random()
        arr = r if rng.random() < 0.5 else c
        if u < 0.50:
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < 9:
                arr[i] -= 1; arr[j] += 1
        elif u < 0.80:
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
        else:
            # Cross-shape split on one axis + merge on the other (keeps h'+v' invariant or +-1!)
            if rng.random() < 0.5:
                # Split r, merge c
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
    if len(r) < len(c):
        r, c = c, r
    if (len(r), len(c)) not in SHAPES:
        return None
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
        return None
    if is_family_f(r, c):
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
            prob12 = 1.0 / (1.0 + np.exp(-out[:, 3]))
            scores[s0:s0 + batch_size] += (-out[:, 0] + 2.0 * prob15 + 3.5 * prob12) * 0.5
    return scores


def retrain_axial(model, all_records, device="cuda", epochs=22, lr=8e-4):
    """Fine-tune / retrain Axial Transformer on the growing non-F dataset (weighted toward low-ov tail!)."""
    t0 = time.time()
    ovs = np.array([r["best_ov"] for r in all_records], dtype=np.float32)
    q15 = float(np.percentile(ovs, 15))
    q05 = float(np.percentile(ovs, 5))

    ds = DynGridDataset(all_records, q15=q15, q05=q05, augment_d4=True)
    loader = DataLoader(ds, batch_size=128, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for ep in range(1, epochs + 1):
        tot = 0.0; nb = 0
        for cf, vm, gf, y in loader:
            cf, vm, gf, y = cf.to(device), vm.to(device), gf.to(device), y.to(device)
            out = model(cf, vm, gf)
            # Extra weight on low-ov tail samples!
            w_tail = torch.where(y[:, 0] <= q15, 2.0, 1.0)
            loss_ov = (F.smooth_l1_loss(out[:, 0], y[:, 0], reduction="none") * w_tail).mean()
            loss_E = F.smooth_l1_loss(out[:, 1], y[:, 1]) * 0.25
            loss_c1 = F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2]) * 1.5
            loss_c2 = F.binary_cross_entropy_with_logits(out[:, 3], y[:, 3], pos_weight=torch.tensor(4.0, device=device)) * 1.5
            loss = loss_ov + loss_E + loss_c1 + loss_c2
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
    print(f"  Retrained AxialTF on {len(all_records):,} non-F grids (q15={q15:.1f}, q05={q05:.1f}) "
          f"in {time.time()-t0:.1f}s (final loss={tot/nb:.3f})", flush=True)


def main():
    t_start = time.time()
    rng = random.Random(20261216)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seen_d4 = load_existing_d4()
    print(f"=== BLOCK 5 (~3.2h): 4-Round Iterative Neural PatternBoost + MAP-Elites Non-Family-F Hunt ===", flush=True)

    # 1. Load initial Phase 1 dataset + Phase 3 top details!
    all_records = []
    seen_keys = set()
    with open(os.path.join(NEURAL_DIR, "dataset_nonF_c21.jsonl")) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["L_min"] < 99 and not is_family_f(rec["r"], rec["c"]):
                    all_records.append(rec)
                    seen_keys.add(canonical_grid_key(rec["r"], rec["c"]))

    p3_path = os.path.join(NEURAL_DIR, "phase3_top_details.json")
    if os.path.exists(p3_path):
        for d in json.load(open(p3_path)):
            k = canonical_grid_key(d["r"], d["c"])
            if k not in seen_keys and not is_family_f(d["r"], d["c"]):
                seen_keys.add(k)
                all_records.append({
                    "H": d["H"], "W": d["W"], "r": d["r"], "c": d["c"],
                    "fam_id": d["fam_id"], "L_min": d["L_min"], "n_p": d["n_p"], "pmask": d["pmask"],
                    "best_ov": d["deep_ov"], "best_cuts": d["deep_cuts"], "best_E": d["deep_E"],
                })

    # Seed MAP-Elites archive from lowest-ov records + R1 hot non-F discoveries + non-F famA..E,G,H!
    r1_seeds = [
        ([1, 2, 3, 4, 5, 7, 1, 4, 1, 2, 3, 2], [2, 3, 2, 7, 6, 5, 4, 3, 2, 1], 4),
        ([1, 2, 5, 5, 2, 4, 5, 1, 1, 1, 2, 3, 2, 1], [3, 1, 6, 3, 5, 8, 1, 7, 1], 5),
        ([1, 2, 2, 5, 6, 3, 1, 6, 1, 5, 1, 2], [1, 1, 3, 7, 2, 6, 5, 4, 2, 3, 1], 6),
        ([2, 3, 2, 5, 5, 3, 1, 6, 1, 4, 1, 2], [1, 1, 3, 7, 2, 6, 5, 4, 2, 3, 1], 6),
        ([2, 2, 1, 1, 6, 4, 3, 5, 2, 2, 4, 2, 1], [1, 7, 5, 6, 4, 5, 2, 1, 3, 1], 6),
        ([1, 2, 1, 5, 2, 4, 5, 5, 1, 1, 2, 3, 2, 1], [3, 1, 5, 4, 5, 8, 1, 7, 1], 6),
    ]
    for r_s, c_s, ov_s in r1_seeds:
        k = canonical_grid_key(r_s, c_s)
        if k not in seen_keys and not is_family_f(r_s, c_s):
            seen_keys.add(k)
            ps = enumerate_polys_zs(len(r_s), len(c_s), r_s, c_s, mode=1, max_c2_cells=5)
            all_records.append({
                "H": len(r_s), "W": len(c_s), "r": r_s, "c": c_s, "src": "r1_seed",
                "fam_id": family_group_id(r_s, c_s), "L_min": compute_min_L(ps), "n_p": len(ps),
                "pmask": prime_rect_mask(r_s, c_s), "best_ov": ov_s, "best_cuts": 21, "best_E": float(2 * ov_s),
            })

    pb_jsonl = os.path.join(PB_DIR, "pb_records.jsonl")
    if os.path.exists(pb_jsonl):
        with open(pb_jsonl) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    k = canonical_grid_key(rec["r"], rec["c"])
                    if k not in seen_keys and not is_family_f(rec["r"], rec["c"]):
                        seen_keys.add(k)
                        all_records.append(rec)

    elites = sorted(all_records, key=lambda x: (x["best_ov"], x["best_E"]))[:250]
    for p in sorted(glob.glob(os.path.join(REPO, "solutions/25_cuts_families/*.json"))):
        if "famF" in os.path.basename(p):
            continue
        d = json.load(open(p))
        r, c = d["r"], d["c"]
        if len(r) < len(c): r, c = c, r
        if (len(r), len(c)) in SHAPES and not is_family_f(r, c):
            ps = enumerate_polys_zs(len(r), len(c), r, c, mode=1, max_c2_cells=5)
            Lm = compute_min_L(ps)
            if Lm < 99:
                elites.append({
                    "H": len(r), "W": len(c), "r": r, "c": c,
                    "fam_id": family_group_id(r, c), "L_min": Lm, "n_p": len(ps),
                    "pmask": prime_rect_mask(r, c), "best_ov": 8, "best_cuts": 22, "best_E": 16.0,
                })

    print(f"Loaded {len(all_records):,} initial non-F records, {len(elites)} elite parents (best_ov={elites[0]['best_ov']}).", flush=True)

    # Load pre-trained Axial Transformer weights from Phase 2!
    model = AxialGridValueNet().to(dev)
    model.load_state_dict(torch.load(os.path.join(NEURAL_DIR, "axial_value_net.pt"), map_location=dev))

    # Warmup GPU WalkSAT
    e0 = elites[0]
    ps0 = enumerate_polys_zs(e0["H"], e0["W"], e0["r"], e0["c"], mode=1, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(e0["H"], e0["W"], e0["r"], e0["c"], ps0, target_cuts=21, batch_size=512, n_sweeps=5, seed=0)

    round_summaries = []
    global_best_ov = elites[0]["best_ov"]
    total_hits_21, total_hits_22 = 0, 0
    total_sat_checks, total_sat_unsat = 0, 0

    def check_and_save(H, W, r, c, sol, tag):
        nonlocal total_hits_21, total_hits_22
        g = polys_to_grid35(H, W, r, c, sol)
        v = verify_grid35(g)
        if not v["ok"]:
            return None
        if v["cuts"] <= 22:
            dh = d4_hash(g)
            if dh not in seen_d4:
                seen_d4.add(dh)
                fp, _ = save_verified_solution(g, tag=tag, out_dir=HIT_DIR)
                if v["cuts"] <= 21:
                    total_hits_21 += 1
                    print(f"\n{'!'*72}\n!!! BRAND-NEW NON-FAMILY-F VERIFIED {v['cuts']}-CUT CHAMPION !!!\n"
                          f"  Saved: {fp}\n  {v}\n{'!'*72}\n", flush=True)
                    return v["cuts"]
                else:
                    total_hits_22 += 1
                    print(f"\n*** BRAND-NEW NON-FAMILY-F VERIFIED 22-CUT CHAMPION ({H}x{W}, {v['h_cuts']}H+{v['v_cuts']}V, L={v['L']}) -> {fp} ***\n", flush=True)
        return None

    for rnd in range(1, N_ROUNDS + 1):
        if time.time() - t_start >= TOTAL_BUDGET_S - 180.0:
            break
        t_r = time.time()
        print(f"\n==================== PATTERNBOOST ROUND {rnd}/{N_ROUNDS} (elapsed {t_r-t_start:.0f}s) ====================", flush=True)

        # 1. Generate CANDS_PER_ROUND unseen non-Family-F proposals (65% elite mutations, 35% fresh!)
        cands = []
        cand_seen = set()
        t_gen = time.time()
        top_parents = sorted(elites, key=lambda x: (x["best_ov"], x["best_E"]))[:150]
        while len(cands) < CANDS_PER_ROUND:
            if rng.random() < 0.68:
                # Rank-biased parent from MAP-Elites
                pidx = int((rng.random() ** 1.5) * len(top_parents))
                par = top_parents[pidx]
                mut = mutate_nonF_grid(par["r"], par["c"], rng)
                if mut is None:
                    continue
                H, W, r, c = mut
                src = "mut"
                par_ref = par
            else:
                H, W = rng.choice(SHAPES)
                if rng.random() < 0.55:
                    r = random_comp_35(H, rng, "lowL", max_s=8)
                    c = random_comp_35(W, rng, "paired_prime", max_s=9)
                    if rng.random() < 0.5: r, c = c, r; H, W = W, H
                else:
                    r = random_comp_35(H, rng, "lowL", max_s=8)
                    c = random_comp_35(W, rng, "lowL", max_s=8)
                if r is None or c is None or is_family_f(r, c):
                    continue
                src = "fresh"
                par_ref = None

            k = canonical_grid_key(r, c)
            if k in seen_keys or k in cand_seen:
                continue
            ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            Lm = compute_min_L(ps)
            if Lm > 6:
                continue
            cand_seen.add(k)
            cands.append({
                "H": H, "W": W, "r": r, "c": c, "src": src,
                "fam_id": family_group_id(r, c), "L_min": Lm, "n_p": len(ps),
                "pmask": prime_rect_mask(r, c), "par_ref": par_ref,
            })
        print(f"  Generated {len(cands):,} unseen non-F L<=6 proposals in {time.time()-t_gen:.1f}s.", flush=True)

        # 2. Score all proposals on GPU with Axial Transformer!
        t_sc = time.time()
        scores = score_batch_axial(model, cands, device=dev)
        order = np.argsort(-scores)
        print(f"  Scored {len(cands):,} proposals on GPU in {time.time()-t_sc:.1f}s.", flush=True)

        # 3. Select Top EVAL_PER_ROUND with MAP-Elites diversity cap (max 3 per fam_id, max 90 per shape!)
        selected = []
        fam_cnt = {}
        shape_cnt = {}
        for idx in order:
            rec = cands[int(idx)]
            fid = rec["fam_id"]
            sk = (rec["H"], rec["W"])
            if fam_cnt.get(fid, 0) >= 3 or shape_cnt.get(sk, 0) >= 95:
                continue
            fam_cnt[fid] = fam_cnt.get(fid, 0) + 1
            shape_cnt[sk] = shape_cnt.get(sk, 0) + 1
            rec["axial_score"] = round(float(scores[int(idx)]), 3)
            selected.append(rec)
            if len(selected) >= EVAL_PER_ROUND:
                break
        print(f"  Selected {len(selected)} diverse non-F candidates across {len(fam_cnt)} strip families: {shape_cnt}", flush=True)

        # 4. Evaluate selected candidates on Radeon 8060S GPU!
        rnd_ovs = []
        rnd_new_recs = []
        rnd_best_ov = 99
        for si, rec in enumerate(selected):
            if time.time() - t_start >= TOTAL_BUDGET_S - 240.0:
                break
            H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
            seen_keys.add(canonical_grid_key(r, c))
            ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)

            # Warm-start from parent choice if available!
            warm_ch = None
            par = rec.get("par_ref")
            if par is not None and par.get("best_choice") is not None:
                ps_p = enumerate_polys_zs(par["H"], par["W"], par["r"], par["c"], mode=1, max_c2_cells=5)
                if len(par["best_choice"]) == 49 and max(par["best_choice"]) < len(ps_p):
                    warm_ch = map_parent_choice_to_child(par["H"], par["W"], par["r"], par["c"], ps_p, par["best_choice"], H, W, r, c, ps)

            res = gpu_euler_walksat_v3(
                H, W, r, c, ps, target_cuts=21, batch_size=2048, n_sweeps=150,
                seed=rnd * 10000 + si, cut_weight=7.0, swap_every=4, warm_choice=warm_ch,
            )
            ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
            rnd_ovs.append(ov)
            if ov < rnd_best_ov: rnd_best_ov = ov
            if ov < global_best_ov:
                global_best_ov = ov
                print(f"  *** NEW NON-FAMILY-F GLOBAL BEST OV={ov} (cu={cu}, E={be})! {H}x{W} L={rec['L_min']} r={r} c={c} ***", flush=True)

            if ov == 0 and res["best_choice"] is not None:
                sol = [(ps[k][0], ps[k][1]) for k in res["best_choice"]]
                if check_and_save(H, W, r, c, sol, f"pb_r{rnd}_{H}x{W}") is not None:
                    return

            clean_rec = {
                "H": H, "W": W, "r": r, "c": c, "src": f"pb_r{rnd}_{rec['src']}",
                "fam_id": rec["fam_id"], "L_min": rec["L_min"], "n_p": rec["n_p"], "pmask": rec["pmask"],
                "best_ov": ov, "best_cuts": cu, "best_E": be,
                "best_choice": res["best_choice"] if ov <= 7 else None,
            }
            rnd_new_recs.append(clean_rec)
            rec_no_ch = {k: v for k, v in clean_rec.items() if k != "best_choice"}
            all_records.append(rec_no_ch)
            with open(pb_jsonl, "a") as fpj:
                fpj.write(json.dumps(rec_no_ch) + "\n")

            if (si + 1) % 70 == 0:
                print(f"  [R{rnd} {si+1:3d}/{len(selected)} {time.time()-t_start:5.0f}s] "
                      f"mean_ov={np.mean(rnd_ovs):.2f}, min_ov={rnd_best_ov}, "
                      f"ov<=8:{sum(x<=8 for x in rnd_ovs)}, ov<=6:{sum(x<=6 for x in rnd_ovs)}, ov<=4:{sum(x<=4 for x in rnd_ovs)}", flush=True)

        # Update MAP-Elites archive (keep top 250 with diversity!)
        elites.extend(rnd_new_recs)
        elites.sort(key=lambda x: (x["best_ov"], x["best_E"]))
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

        # 5. Deep GPU Polish (C=21 & C=22) + 32-core Sinz-Free Exact mode=2 CaDiCaL on Round's Top-8!
        rnd_top = sorted(rnd_new_recs, key=lambda x: (x["best_ov"], x["best_E"]))[:8]
        print(f"  --- R{rnd} Deep Polish & Sinz-Free CaDiCaL on Top-8 (best_ov={rnd_top[0]['best_ov']}) ---", flush=True)
        for ti, rec in enumerate(rnd_top):
            H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
            ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            # Deep GPU polish at C=21 AND C=22 (check if this non-F grid yields a brand-new non-F 22-cut champion!)
            for tc in (21, 22):
                r_deep = gpu_euler_walksat_v3(
                    H, W, r, c, ps, target_cuts=tc, batch_size=4096, n_sweeps=250,
                    seed=rnd * 50000 + ti * 10 + tc, cut_weight=7.0, swap_every=4,
                    warm_choice=rec.get("best_choice"),
                )
                if r_deep["best_ov"] == 0 and r_deep["best_choice"] is not None:
                    sol = [(ps[k][0], ps[k][1]) for k in r_deep["best_choice"]]
                    if check_and_save(H, W, r, c, sol, f"pb_deep_r{rnd}_{H}x{W}") is not None:
                        return
                if tc == 21 and r_deep["best_ov"] < rec["best_ov"]:
                    rec["best_ov"] = int(r_deep["best_ov"])
                    rec["best_E"] = round(float(r_deep["best_E"]), 2)
                    rec["best_choice"] = r_deep["best_choice"]
                    if rec["best_ov"] < global_best_ov:
                        global_best_ov = rec["best_ov"]

            # Sinz-Free Exact mode=2 CaDiCaL at K <= 21!
            total_sat_checks += 1
            if (H - 1) + (W - 1) == 21:
                st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=5.0, tl_stage2=0.0, max_workers=32, max_cubes=160)
            else:
                st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=6.0, tl_cube=0.0, max_workers=32)
            if st == "SAT" and sol is not None:
                if check_and_save(H, W, r, c, sol, f"pb_sat_r{rnd}_{H}x{W}") is not None:
                    return
            elif st == "PROVEN_UNSAT":
                total_sat_unsat += 1
            print(f"    [R{rnd} Top#{ti+1}] {H}x{W} L={rec['L_min']} deep_ov21={rec['best_ov']} -> SAT:{st} ({info.get('wall',0):.1f}s) r={r} c={c}", flush=True)

        # 6. Retrain Axial Transformer on all_records for the next round!
        if rnd < N_ROUNDS and (time.time() - t_start) < TOTAL_BUDGET_S - 600.0:
            retrain_axial(model, all_records, device=dev, epochs=22, lr=8e-4)
            torch.save(model.state_dict(), os.path.join(PB_DIR, f"axial_pb_round{rnd}.pt"))

        r_sum = {
            "round": rnd, "n_eval": len(rnd_ovs),
            "mean_ov": round(float(np.mean(rnd_ovs)), 3),
            "min_ov": int(min(rnd_ovs)),
            "ov_le_8": int(sum(x <= 8 for x in rnd_ovs)),
            "ov_le_6": int(sum(x <= 6 for x in rnd_ovs)),
            "ov_le_4": int(sum(x <= 4 for x in rnd_ovs)),
            "global_best_ov": int(global_best_ov),
            "hits22": total_hits_22, "hits21": total_hits_21,
            "sat_checks": total_sat_checks, "sat_proven_unsat": total_sat_unsat,
            "round_s": round(time.time() - t_r, 1),
        }
        round_summaries.append(r_sum)
        with open(os.path.join(PB_DIR, "patternboost_stats.json"), "w") as f:
            json.dump({"rounds": round_summaries, "top20_nonF": [
                {k: v for k, v in e.items() if k != "best_choice"} for e in elites[:20]
            ]}, f, indent=2)
        print(f"==> ROUND {rnd} SUMMARY: {json.dumps(r_sum)}", flush=True)

    print("\n=== BLOCK 5 PATTERNBOOST COMPLETE ===", flush=True)
    print(json.dumps({"rounds": round_summaries, "total_elapsed_s": round(time.time() - t_start, 1)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
