"""Step 6: Retrain Axial Transformer on Graded Exact `0H+0V` Labels (Leak-Free Unseen-Family Hold-Out)!
Replaces heuristic GPU `ov` with exact graded `0H+0V` labels from Step 5 (`graded_0h0v_dataset_1200.json`):
  - Target 0: `log1p(cdcl_conflicts)` (exact 0H+0V refutation hardness across 4 orders of magnitude)
  - Target 1: `is_hard_q75` (top-25% hardest 0H+0V grids to refute)
  - Target 2: `is_nontriv_mus` (1 iff grid survives ALL size-0 and single-area Benders UNSAT cores!)
  - Target 3: `is_size0_dead` (1 iff grid dies immediately with size-0 cell-cover UNSAT core!)
Runs cleanly on CPU (zero GPU contention with user workloads) and evaluates strictly on
UNSEEN strip-multiset families (`fam_id` hold-out) to verify real generalization for search ordering!
"""
import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
NEURAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"
OUT_DIR = os.path.join(EX_DIR, "step5_cores_graded")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, NEURAL_DIR)

from axial_transformer import AxialGridValueNet, featurize_grid


class Graded0H0VDataset(Dataset):
    def __init__(self, records, q75_logc, augment_d4=True):
        self.records = records
        self.q75_logc = float(q75_logc)
        self.augment_d4 = augment_d4

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        r, c = list(rec["r"]), list(rec["c"])
        if self.augment_d4:
            if random.random() < 0.5: r = r[::-1]
            if random.random() < 0.5: c = c[::-1]
            if random.random() < 0.5: r, c = c, r
        L_min_est = max(4, 9 - (r.count(1) + c.count(1)))
        cf, vm, gf = featurize_grid(r, c, L_min_est, rec["n_p"], rec["pmask"])
        logc = float(np.log1p(rec["conflicts"]))
        hard = 1.0 if logc >= self.q75_logc else 0.0
        mus = rec.get("mus")
        nontriv = 1.0 if (rec["status"] == "BUDGET" or (isinstance(mus, list) and len(mus) >= 2)) else 0.0
        dead0 = 1.0 if (isinstance(mus, list) and len(mus) == 0) else 0.0
        return (
            torch.from_numpy(cf), torch.from_numpy(vm), torch.from_numpy(gf),
            torch.tensor([logc, hard, nontriv, dead0], dtype=torch.float32),
        )


def compute_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Exact Mann-Whitney U AUC
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def main():
    t0 = time.time()
    torch.set_num_threads(16)
    random.seed(20261231)
    np.random.seed(20261231)
    torch.manual_seed(20261231)

    ds_path = os.path.join(OUT_DIR, "graded_0h0v_dataset_1200.json")
    raw = json.load(open(ds_path))
    recs = raw["records"]
    print(f"=== STEP 6: RETRAINING AXIAL TRANSFORMER ON {len(recs)} EXACT GRADED 0H+0V LABELS (CPU, LEAK-FREE) ===", flush=True)

    # Strict family-grouped 80/20 split (ZERO strip-multiset leakage between train and val!)
    fams = sorted({r["fam_id"] for r in recs})
    rng = random.Random(20261231)
    rng.shuffle(fams)
    val_fams = set(fams[:max(1, len(fams) // 5)])
    train_recs = [r for r in recs if r["fam_id"] not in val_fams]
    val_recs = [r for r in recs if r["fam_id"] in val_fams]

    train_logc = np.array([np.log1p(r["conflicts"]) for r in train_recs], dtype=np.float32)
    q75 = float(np.percentile(train_logc, 75))
    print(f"Split: {len(train_recs)} train grids ({len(fams)-len(val_fams)} families) | "
          f"{len(val_recs)} strictly unseen val grids ({len(val_fams)} families) | q75_logc={q75:.2f} (~{int(np.expm1(q75))} conflicts)", flush=True)

    tr_ds = Graded0H0VDataset(train_recs, q75_logc=q75, augment_d4=True)
    va_ds = Graded0H0VDataset(val_recs, q75_logc=q75, augment_d4=False)
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=128, shuffle=False, num_workers=0)

    # Warm-start from PatternBoost v2 Round-9 weights (same 853K-param AxialGridValueNet architecture!)
    model = AxialGridValueNet()
    w_init = os.path.join(NEURAL_DIR, "patternboost_k20_v2", "axial_pb2_round9.pt")
    if os.path.exists(w_init):
        model.load_state_dict(torch.load(w_init, map_location="cpu"))
        print(f"Warm-started from {os.path.basename(w_init)}.", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_rho = -9.0
    best_metrics = None
    best_path = os.path.join(OUT_DIR, "axial_graded_0h0v.pt")

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for cf, vm, gf, y in tr_loader:
            out = model(cf, vm, gf)
            loss_c = F.smooth_l1_loss(out[:, 0], y[:, 0])
            loss_h = F.binary_cross_entropy_with_logits(out[:, 1], y[:, 1], pos_weight=torch.tensor(2.5))
            loss_n = F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2], pos_weight=torch.tensor(3.0))
            loss_d = F.binary_cross_entropy_with_logits(out[:, 3], y[:, 3])
            loss = loss_c + 1.2 * loss_h + 1.5 * loss_n + 0.8 * loss_d
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += loss.item(); nb += 1
        sched.step()

        if ep % 4 == 0 or ep == epochs:
            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for cf, vm, gf, y in va_loader:
                    preds.append(model(cf, vm, gf).numpy())
                    trues.append(y.numpy())
            P = np.concatenate(preds, axis=0)
            Y = np.concatenate(trues, axis=0)
            rho_c = float(spearmanr(P[:, 0], Y[:, 0]).statistic)
            mae_c = float(np.mean(np.abs(P[:, 0] - Y[:, 0])))
            auc_hard = compute_auc(Y[:, 1], P[:, 1])
            auc_nontriv = compute_auc(Y[:, 2], P[:, 2])
            auc_dead0 = compute_auc(Y[:, 3], P[:, 3])
            print(f"  [Ep {ep:2d}/{epochs} {time.time()-t0:5.1f}s] loss={tot_loss/nb:.3f} | "
                  f"VAL rho(log_conf)={rho_c:.4f} MAE={mae_c:.2f} | "
                  f"AUC(hard_q75)={auc_hard:.4f} AUC(nontriv_MUS)={auc_nontriv:.4f} AUC(size0_dead)={auc_dead0:.4f}", flush=True)
            if rho_c > best_rho:
                best_rho = rho_c
                best_metrics = {
                    "epoch": ep, "val_n": len(val_recs), "val_fams": len(val_fams),
                    "val_rho_log_conflicts": round(rho_c, 4), "val_mae_log_conflicts": round(mae_c, 3),
                    "val_auc_hard_q75": round(auc_hard, 4),
                    "val_auc_nontriv_mus": round(auc_nontriv, 4),
                    "val_auc_size0_dead": round(auc_dead0, 4),
                }
                torch.save(model.state_dict(), best_path)

    # Compare directly against heuristic `ov` on the PB2 subset of val_recs!
    val_pb = [(r, i) for i, r in enumerate(val_recs) if r["ov_ref"] >= 0]
    if len(val_pb) >= 15:
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
        model.eval()
        preds_all = []
        with torch.no_grad():
            for cf, vm, gf, _ in va_loader:
                preds_all.append(model(cf, vm, gf).numpy())
        P_all = np.concatenate(preds_all, axis=0)
        ov_sub = np.array([-r["ov_ref"] for r, _ in val_pb], dtype=np.float64)  # lower ov = better
        y_sub = np.array([np.log1p(r["conflicts"]) for r, _ in val_pb], dtype=np.float64)
        p_sub = np.array([P_all[i, 0] for _, i in val_pb], dtype=np.float64)
        rho_heur = float(spearmanr(ov_sub, y_sub).statistic)
        rho_ax = float(spearmanr(p_sub, y_sub).statistic)
        best_metrics["val_pb_n"] = len(val_pb)
        best_metrics["val_pb_rho_heuristic_ov"] = round(rho_heur, 4)
        best_metrics["val_pb_rho_graded_axial"] = round(rho_ax, 4)
        print(f"\n  HEAD-TO-HEAD ON UNSEEN PB2 VAL GRIDS (n={len(val_pb)}):", flush=True)
        print(f"    Heuristic -ov -> exact log1p(0H+0V_conflicts): rho = {rho_heur:+.4f}", flush=True)
        print(f"    Graded AxialTF -> exact log1p(0H+0V_conflicts): rho = {rho_ax:+.4f} (GAIN = {rho_ax - rho_heur:+.4f}!)", flush=True)

    with open(os.path.join(OUT_DIR, "step6_graded_axial_eval.json"), "w") as f:
        json.dump(best_metrics, f, indent=2)
    print("\n=== STEP 6 COMPLETE ===", flush=True)
    print(json.dumps(best_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
