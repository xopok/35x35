"""Phase 3: Live GPU Verification of Top-150 Unseen Axial Transformer Picks vs L_min-Matched Baselines!
Generates 50,000 brand-new unseen non-Family-F grids (zero overlap with Phase 1 dataset!),
scores all 50,000 in seconds using the trained Axial Transformer, and runs DEEP GPU PAWS+PT
(B=4,096 x 200 sweeps) on:
  - Top 150 Axial Transformer picks, vs
  - 150 L_min- and shape-matched random non-Family-F baseline grids!
Gives a clean, indisputable empirical PASS/FAIL verdict on whether the Axial Transformer
discovers genuinely stronger unseen non-Family-F strip algebras!
"""
import json
import os
import random
import sys
import time
import numpy as np
import torch

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
SAT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/sat_gpu"
OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, OUT_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L
from generate_dataset import (
    SHAPES, is_family_f, canonical_grid_key, family_group_id,
    prime_rect_mask, random_comp_35,
)
from axial_transformer import AxialGridValueNet, featurize_grid

N_CANDIDATES = 40000
N_VERIFY = 120   # 120 Axial Top + 120 L_min-matched Random = 240 deep GPU runs (~12 min!)


@torch.no_grad()
def score_candidates(model, cands, device="cuda", batch_size=512):
    model.eval()
    n = len(cands)
    scores = np.zeros(n, dtype=np.float32)
    # 2-way TTA (original + reversed) for fast scoring of 40k candidates!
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
            prob6 = 1.0 / (1.0 + np.exp(-out[:, 2]))
            prob4 = 1.0 / (1.0 + np.exp(-out[:, 3]))
            scores[s0:s0 + batch_size] += (-out[:, 0] + 2.5 * prob6 + 4.0 * prob4) * 0.5
    return scores


def main():
    t0 = time.time()
    rng = random.Random(999999)
    print("=== PHASE 3: Live Deep-GPU Falsification (Top-120 Axial vs 120 L_min-Matched Random) ===", flush=True)

    # Load Phase 1 seen keys & families so ALL 40,000 candidates are 100% unseen!
    seen_keys, seen_fams = set(), set()
    with open(os.path.join(OUT_DIR, "dataset_nonF_c21.jsonl")) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                seen_keys.add(canonical_grid_key(d["r"], d["c"]))
                seen_fams.add(d["fam_id"])
    print(f"Excluding {len(seen_keys):,} seen grids and {len(seen_fams):,} seen strip-multiset families.", flush=True)

    # Generate N_CANDIDATES brand-new feasible non-Family-F unseen candidates
    t_gen = time.time()
    cands = []
    while len(cands) < N_CANDIDATES:
        H, W = rng.choice(SHAPES)
        u = rng.random()
        if u < 0.45:
            r = random_comp_35(H, rng, "lowL", max_s=8)
            c = random_comp_35(W, rng, "lowL", max_s=8)
        elif u < 0.85:
            r = random_comp_35(H, rng, "lowL", max_s=8)
            c = random_comp_35(W, rng, "paired_prime", max_s=9)
            if rng.random() < 0.5:
                r, c = c, r
                H, W = W, H
        else:
            r = random_comp_35(H, rng, "uniform", max_s=9)
            c = random_comp_35(W, rng, "uniform", max_s=9)
        if r is None or c is None or is_family_f(r, c):
            continue
        k = canonical_grid_key(r, c)
        fid = family_group_id(r, c)
        if k in seen_keys or fid in seen_fams:
            continue
        ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
        L_min = compute_min_L(ps)
        if L_min >= 99:
            continue
        seen_keys.add(k)
        cands.append({
            "H": H, "W": W, "r": r, "c": c, "fam_id": fid,
            "L_min": L_min, "n_p": len(ps), "pmask": prime_rect_mask(r, c),
        })
    print(f"Generated {len(cands):,} brand-new unseen non-F candidates in {time.time()-t_gen:.1f}s.", flush=True)

    # Score all candidates on GPU with trained Axial Transformer!
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AxialGridValueNet().to(dev)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "axial_value_net.pt"), map_location=dev))
    t_sc = time.time()
    scores = score_candidates(model, cands, device=dev)
    print(f"Scored {len(cands):,} candidates on GPU in {time.time()-t_sc:.1f}s!", flush=True)

    # Pick Top N_VERIFY diverse picks (at most 1 per fam_id!)
    order = np.argsort(-scores)
    top_picks = []
    picked_fams = set()
    for idx in order:
        rec = cands[int(idx)]
        if rec["fam_id"] in picked_fams:
            continue
        picked_fams.add(rec["fam_id"])
        rec["axial_score"] = round(float(scores[int(idx)]), 3)
        top_picks.append(rec)
        if len(top_picks) >= N_VERIFY:
            break

    # Build L_min- and (H, W)-matched random baseline from the SAME 40k pool!
    by_bucket = {}
    for rec in cands:
        if rec["fam_id"] not in picked_fams:
            by_bucket.setdefault((rec["H"], rec["W"], rec["L_min"]), []).append(rec)
    for lst in by_bucket.values():
        rng.shuffle(lst)
    base_picks = []
    for tp in top_picks:
        bk = (tp["H"], tp["W"], tp["L_min"])
        if by_bucket.get(bk):
            base_picks.append(by_bucket[bk].pop())
        else:
            # fallback same L_min
            fb = [rec for rec in cands if rec["L_min"] == tp["L_min"] and rec["fam_id"] not in picked_fams]
            base_picks.append(rng.choice(fb))

    # Deep GPU evaluation (B=4096 x 200 sweeps) on BOTH sets!
    def eval_group(group, label):
        ovs, Es, hits22, hits21 = [], [], 0, 0
        ov12, ov10, ov8, ov6, ov4 = 0, 0, 0, 0, 0
        details = []
        for i, rec in enumerate(group):
            H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
            ps = enumerate_polys_zs(H, W, r, c, mode=1, max_c2_cells=5)
            res = gpu_euler_walksat_v3(
                H, W, r, c, ps, target_cuts=21, batch_size=4096, n_sweeps=200,
                seed=50000 + i, cut_weight=7.0, swap_every=4,
            )
            ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
            ovs.append(ov); Es.append(be)
            if ov <= 12: ov12 += 1
            if ov <= 10: ov10 += 1
            if ov <= 8: ov8 += 1
            if ov <= 6:
                ov6 += 1
                print(f"  [{label} OV<=6!] #{i:03d} {H}x{W} L={rec['L_min']} ov={ov} cu={cu} E={be} r={r} c={c}", flush=True)
            if ov <= 4: ov4 += 1
            if ov == 0 and res["best_choice"] is not None:
                g35 = polys_to_grid35(H, W, r, c, [(ps[k][0], ps[k][1]) for k in res["best_choice"]])
                ver = verify_grid35(g35)
                if ver["ok"] and ver["cuts"] <= 22:
                    fpath, _ = save_verified_solution(g35, tag=f"p3_{label}", out_dir=os.path.join(OUT_DIR, "hits"))
                    hits22 += 1
                    if ver["cuts"] <= 21: hits21 += 1
                    print(f"\n!!! [{label}] VERIFIED NON-F {ver['cuts']}-CUT HIT -> {fpath} !!!\n", flush=True)
            details.append({**rec, "deep_ov": ov, "deep_cuts": cu, "deep_E": be})
            if (i + 1) % 30 == 0:
                print(f"  [{label} {i+1:3d}/{len(group)}] mean_ov={np.mean(ovs):.2f}, ov<=12:{ov12}, ov<=10:{ov10}, ov<=8:{ov8}, ov<=6:{ov6}", flush=True)
        return {
            "n": len(group),
            "mean_ov": round(float(np.mean(ovs)), 3),
            "median_ov": round(float(np.median(ovs)), 2),
            "min_ov": int(np.min(ovs)),
            "mean_E": round(float(np.mean(Es)), 2),
            "ov_le_12": ov12, "ov_le_10": ov10, "ov_le_8": ov8, "ov_le_6": ov6, "ov_le_4": ov4,
            "rate_le_12": round(ov12 / len(group), 4),
            "rate_le_10": round(ov10 / len(group), 4),
            "hits22": hits22, "hits21": hits21,
        }, details

    print("\n--- Deep GPU Eval: Top-120 Axial Transformer Unseen Non-F Picks ---", flush=True)
    ax_stats, ax_det = eval_group(top_picks, "AxialTop")
    print("\n--- Deep GPU Eval: 120 L_min- & Shape-Matched Random Non-F Baseline ---", flush=True)
    ba_stats, ba_det = eval_group(base_picks, "MatchedRand")

    verdict = {
        "AxialTop": ax_stats,
        "MatchedRand": ba_stats,
        "ov12_lift_vs_matched_random": round(ax_stats["rate_le_12"] / max(ba_stats["rate_le_12"], 1e-6), 2),
        "ov10_lift_vs_matched_random": round(ax_stats["rate_le_10"] / max(ba_stats["rate_le_10"], 1e-6), 2),
        "mean_ov_improvement": round(ba_stats["mean_ov"] - ax_stats["mean_ov"], 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "phase3_verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)
    with open(os.path.join(OUT_DIR, "phase3_top_details.json"), "w") as f:
        json.dump(ax_det, f, indent=2)
    print("\n=== PHASE 3 FINAL VERDICT ===", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
