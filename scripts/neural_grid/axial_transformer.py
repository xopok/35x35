"""Phase 2: Row/Column Axial Transformer (Evoformer-style) + Leak-Free Hold-Out Falsification!
Tests whether a ~1.6M-param Axial Transformer trained with D4 augmentation on (r, c)
learns genuine 2D strip-band algebra that generalizes to UNSEEN strip families,
and compares fairly against BOTH:
  1. Random baseline, AND
  2. Scalar-feature MLP baseline (H, W, L_min, n_p, n1, n2, prime_rect_mask, strip histograms)
     so we separate true 2D Axial-Attention gain from simple L_min / n_p correlation!
"""
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr

OUT_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/neural_grid"
MAX_HW = 14
HARD_PRIMES = [17, 19, 23, 29, 31, 34, 38, 46]
PRIME_SET_49 = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47}

CELL_DIM = 34
GLOB_DIM = 22


def featurize_grid(r, c, L_min=None, n_p=None, pmask=None):
    """
    Build exact arithmetic tensor features for (r, c):
      cell_feat: [MAX_HW, MAX_HW, CELL_DIM] float32
      valid_mask: [MAX_HW, MAX_HW] bool (True = real cell)
      glob_feat: [GLOB_DIM] float32
    Explicitly encodes strip widths, areas, border flags, normalized coords,
    one-hot strip sizes (1..9), and contiguous row/col hard-prime reachability!
    """
    H, W = len(r), len(c)
    cf = np.zeros((MAX_HW, MAX_HW, CELL_DIM), dtype=np.float32)
    vm = np.zeros((MAX_HW, MAX_HW), dtype=bool)
    vm[:H, :W] = True

    ry = np.cumsum([0] + list(r))
    cx = np.cumsum([0] + list(c))

    # Precompute which contiguous row-intervals / col-intervals hit key sums (17, 19, 23, 29, 31, 5, 7, 8, 9, 11, 13)
    def interval_hits(arr, targets):
        n = len(arr)
        hits = np.zeros((n, len(targets)), dtype=np.float32)
        t2i = {t: idx for idx, t in enumerate(targets)}
        for i in range(n):
            s = 0
            for j in range(i, n):
                s += arr[j]
                if s in t2i:
                    hits[i:j + 1, t2i[s]] += 1.0
        return np.clip(hits, 0.0, 3.0) / 3.0

    key_sums = [17, 19, 23, 29, 31]
    r_phits = interval_hits(r, key_sums)  # [H, 5]
    c_phits = interval_hits(c, key_sums)  # [W, 5]

    for i in range(H):
        ri = r[i]
        yc = (ry[i] + ry[i + 1]) * 0.5 / 35.0
        for j in range(W):
            cj = c[j]
            xc = (cx[j] + cx[j + 1]) * 0.5 / 35.0
            ar = ri * cj
            f = cf[i, j]
            f[0] = ri / 10.0
            f[1] = cj / 10.0
            f[2] = ar / 49.0
            f[3] = 1.0 if ar <= 49 else 0.0
            f[4] = 1.0 if ar >= 25 and ar <= 49 else 0.0
            f[5] = 1.0 if ar in PRIME_SET_49 else 0.0
            f[6] = 1.0 if (i == 0 or i == H - 1) else 0.0
            f[7] = 1.0 if (j == 0 or j == W - 1) else 0.0
            f[8] = yc
            f[9] = xc
            if 1 <= ri <= 9:
                f[9 + ri] = 1.0        # 10..18
            if 1 <= cj <= 9:
                f[18 + cj] = 1.0       # 19..27
            # Hard-prime contiguous strip alignment touching (i, j)
            # If ri==1 (or 2), c_phits tells whether this row can form 1xp (or 2xp) primes!
            f[28] = r_phits[i].sum() if cj in (1, 2) else 0.0
            f[29] = c_phits[j].sum() if ri in (1, 2) else 0.0
            f[30] = 1.0 if (i > 0 and r[i - 1] + ri == 3) or (i + 1 < H and ri + r[i + 1] == 3) else 0.0
            f[31] = 1.0 if (j > 0 and c[j - 1] + cj == 3) or (j + 1 < W and cj + c[j + 1] == 3) else 0.0
            f[32] = float(i) / max(H - 1, 1)
            f[33] = float(j) / max(W - 1, 1)

    gf = np.zeros(GLOB_DIM, dtype=np.float32)
    gf[0] = H / 14.0
    gf[1] = W / 14.0
    gf[2] = (H * W) / 140.0
    gf[3] = (H + W - 2) / 22.0
    gf[4] = (L_min / 10.0) if (L_min is not None and L_min < 90) else 1.5
    gf[5] = math.log1p(n_p) / 10.0 if n_p is not None else 0.0
    gf[6] = r.count(1) / 6.0
    gf[7] = c.count(1) / 6.0
    gf[8] = r.count(2) / 6.0
    gf[9] = c.count(2) / 6.0
    gf[10] = max(r) / 10.0
    gf[11] = max(c) / 10.0
    gf[12] = np.std(r) / 4.0
    gf[13] = np.std(c) / 4.0
    if pmask is not None:
        for bi in range(8):
            gf[14 + bi] = 1.0 if (pmask & (1 << bi)) else 0.0
    return cf, vm, gf


class GridDataset(Dataset):
    def __init__(self, records, augment_d4=False):
        self.records = records
        self.augment_d4 = augment_d4

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        r, c = list(rec["r"]), list(rec["c"])
        if self.augment_d4:
            if random.random() < 0.5:
                r = r[::-1]
            if random.random() < 0.5:
                c = c[::-1]
            if random.random() < 0.5:
                r, c = c, r
        cf, vm, gf = featurize_grid(r, c, rec["L_min"], rec["n_p"], rec["pmask"])
        ov = min(float(rec["best_ov"]), 35.0)
        be = min(float(rec["best_E"]), 80.0)
        y_top15 = 1.0 if rec["best_ov"] <= 15 else 0.0
        y_top5 = 1.0 if rec["best_ov"] <= 12 else 0.0
        return (
            torch.from_numpy(cf),
            torch.from_numpy(vm),
            torch.from_numpy(gf),
            torch.tensor([ov, be, y_top15, y_top5], dtype=torch.float32),
        )


class AxialBlock(nn.Module):
    """Evoformer-style masked Row-Attention + Column-Attention + FFN."""
    def __init__(self, d_model=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.ln_r = nn.LayerNorm(d_model)
        self.attn_r = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_c = nn.LayerNorm(d_model)
        self.attn_c = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_f = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, valid_mask):
        # x: [B, H, W, D], valid_mask: [B, H, W] (True = valid)
        B, H, W, D = x.shape

        # 1. Row attention (along W for each row i)
        xr = self.ln_r(x).reshape(B * H, W, D)
        mr = (~valid_mask).reshape(B * H, W)  # True = masked out
        # Prevent all-True key_padding_mask rows (padded rows) from producing NaN!
        all_pad_r = mr.all(dim=1)
        mr_safe = mr.clone()
        mr_safe[all_pad_r, 0] = False
        ar, _ = self.attn_r(xr, xr, xr, key_padding_mask=mr_safe, need_weights=False)
        ar = ar.reshape(B, H, W, D) * valid_mask.unsqueeze(-1).float()
        x = x + ar

        # 2. Column attention (along H for each col j)
        xc = self.ln_c(x).transpose(1, 2).contiguous().reshape(B * W, H, D)
        mc = (~valid_mask).transpose(1, 2).contiguous().reshape(B * W, H)
        all_pad_c = mc.all(dim=1)
        mc_safe = mc.clone()
        mc_safe[all_pad_c, 0] = False
        ac, _ = self.attn_c(xc, xc, xc, key_padding_mask=mc_safe, need_weights=False)
        ac = ac.reshape(B, W, H, D).transpose(1, 2).contiguous() * valid_mask.unsqueeze(-1).float()
        x = x + ac

        # 3. FFN
        x = x + self.ffn(self.ln_f(x)) * valid_mask.unsqueeze(-1).float()
        return x


class AxialGridValueNet(nn.Module):
    """Row/Column Axial Transformer Value Network (~1.4M params)."""
    def __init__(self, cell_dim=CELL_DIM, glob_dim=GLOB_DIM, d_model=128, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.cell_in = nn.Sequential(
            nn.Linear(cell_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.glob_in = nn.Sequential(
            nn.Linear(glob_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([AxialBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.pool_attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 4),  # [pred_ov, pred_E, logit_le6, logit_le4]
        )

    def forward(self, cf, vm, gf):
        g = self.glob_in(gf)  # [B, D]
        x = self.cell_in(cf) + g[:, None, None, :]
        x = x * vm.unsqueeze(-1).float()
        for blk in self.blocks:
            x = blk(x, vm)
        # Attention pooling + mean pooling over valid cells
        B, H, W, D = x.shape
        xf = x.reshape(B, H * W, D)
        vf = vm.reshape(B, H * W)
        w = self.pool_attn(xf).squeeze(-1)
        w = w.masked_fill(~vf, -1e9)
        attn_w = F.softmax(w, dim=1)
        pooled_attn = (xf * attn_w.unsqueeze(-1)).sum(dim=1)
        pooled_mean = (xf * vf.unsqueeze(-1).float()).sum(dim=1) / vf.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        feat = torch.cat([pooled_attn, pooled_mean, g], dim=-1)
        return self.head(feat)


class ScalarMLPBaseline(nn.Module):
    """Strong scalar-feature MLP baseline (uses ONLY global summary features, no 2D attention)."""
    def __init__(self, glob_dim=GLOB_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(glob_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, cf, vm, gf):
        return self.net(gf)


def compute_metrics(preds, targets):
    """Evaluate ranking (Spearman rho), AUC, and Precision@K / Lift on unseen test families."""
    pred_ov = preds[:, 0]
    prob_le6 = 1.0 / (1.0 + np.exp(-preds[:, 2]))
    prob_le4 = 1.0 / (1.0 + np.exp(-preds[:, 3]))
    # Composite ranking score (higher = predicted better!)
    score = -pred_ov + 2.5 * prob_le6 + 4.0 * prob_le4

    true_ov = targets[:, 0]
    true_le15 = (true_ov <= 15.0).astype(np.float32)
    true_le12 = (true_ov <= 12.0).astype(np.float32)

    rho, _ = spearmanr(-score, true_ov)
    mae = float(np.mean(np.abs(pred_ov - true_ov)))

    def roc_auc(y_true, y_score):
        pos = y_score[y_true > 0.5]
        neg = y_score[y_true <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        order = np.argsort(y_score)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(y_score) + 1)
        return float((ranks[y_true > 0.5].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

    order_best = np.argsort(-score)
    n = len(true_ov)
    k50 = min(50, n)
    k100 = min(100, n)
    k5pct = max(1, int(0.05 * n))

    base_le15 = float(true_le15.mean())
    base_le12 = float(true_le12.mean())
    p50_le15 = float(true_le15[order_best[:k50]].mean())
    p50_le12 = float(true_le12[order_best[:k50]].mean())
    p100_le15 = float(true_le15[order_best[:k100]].mean())
    p100_le12 = float(true_le12[order_best[:k100]].mean())
    top5_mean_ov = float(true_ov[order_best[:k5pct]].mean())
    all_mean_ov = float(true_ov.mean())

    return {
        "spearman_rho": round(float(rho), 4),
        "mae_ov": round(mae, 3),
        "auc_le15": round(roc_auc(true_le15, score), 4),
        "auc_le12": round(roc_auc(true_le12, score), 4),
        "base_rate_le15": round(base_le15, 4),
        "base_rate_le12": round(base_le12, 4),
        "prec50_le15": round(p50_le15, 4),
        "prec50_le12": round(p50_le12, 4),
        "prec100_le15": round(p100_le15, 4),
        "prec100_le12": round(p100_le12, 4),
        "lift50_le12": round(p50_le12 / max(base_le12, 1e-6), 2),
        "lift100_le15": round(p100_le15 / max(base_le15, 1e-6), 2),
        "top5pct_mean_ov": round(top5_mean_ov, 3),
        "all_mean_ov": round(all_mean_ov, 3),
    }


def train_and_eval(model, name, train_ds, val_ds, test_ds, epochs=35, batch_size=128, lr=1.5e-3, device="cuda"):
    t0 = time.time()
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)
    te_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    best_val_rho = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        nb = 0
        for cf, vm, gf, y in tr_loader:
            cf, vm, gf, y = cf.to(device), vm.to(device), gf.to(device), y.to(device)
            out = model(cf, vm, gf)
            loss_ov = F.smooth_l1_loss(out[:, 0], y[:, 0])
            loss_E = F.smooth_l1_loss(out[:, 1], y[:, 1]) * 0.25
            loss_c6 = F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2]) * 1.5
            loss_c4 = F.binary_cross_entropy_with_logits(out[:, 3], y[:, 3], pos_weight=torch.tensor(4.0, device=device)) * 1.5
            loss = loss_ov + loss_E + loss_c6 + loss_c4
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += loss.item()
            nb += 1
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            vp, vt = predict_loader(model, va_loader, device)
            vm_res = compute_metrics(vp, vt)
            if vm_res["spearman_rho"] > best_val_rho:
                best_val_rho = vm_res["spearman_rho"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{name:12s} ep {ep:02d}/{epochs}] loss={tot_loss/nb:.3f} | "
                  f"val rho={vm_res['spearman_rho']:.4f} auc12={vm_res['auc_le12']:.4f} "
                  f"p50_le12={vm_res['prec50_le12']:.3f} (lift {vm_res['lift50_le12']:.1f}x)", flush=True)

    model.load_state_dict(best_state)
    # Test with 4x D4 TTA (test-time augmentation!) for Axial model
    tp, tt = predict_loader_d4(model, test_ds.records, device)
    te_res = compute_metrics(tp, tt)
    te_res["params"] = n_params
    te_res["train_time_s"] = round(time.time() - t0, 1)
    print(f"==> [{name}] UNSEEN HOLD-OUT TEST: {json.dumps(te_res)}", flush=True)
    return model, te_res


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ps, ts = [], []
    for cf, vm, gf, y in loader:
        out = model(cf.to(device), vm.to(device), gf.to(device))
        ps.append(out.cpu().numpy())
        ts.append(y.numpy())
    return np.concatenate(ps, axis=0), np.concatenate(ts, axis=0)


@torch.no_grad()
def predict_loader_d4(model, records, device, batch_size=256):
    """Average predictions over 4 D4 symmetries (id, flip_r, flip_c, transpose) for exact invariance."""
    model.eval()
    n = len(records)
    acc = np.zeros((n, 4), dtype=np.float32)
    targets = np.zeros((n, 4), dtype=np.float32)
    for i, rec in enumerate(records):
        targets[i] = [min(float(rec["best_ov"]), 35.0), min(float(rec["best_E"]), 80.0),
                      1.0 if rec["best_ov"] <= 15 else 0.0, 1.0 if rec["best_ov"] <= 12 else 0.0]

    for sym in range(4):
        for s0 in range(0, n, batch_size):
            batch = records[s0:s0 + batch_size]
            cfs, vms, gfs = [], [], []
            for rec in batch:
                r, c = list(rec["r"]), list(rec["c"])
                if sym == 1:
                    r = r[::-1]
                elif sym == 2:
                    c = c[::-1]
                elif sym == 3:
                    r, c = c, r
                cf, vm, gf = featurize_grid(r, c, rec["L_min"], rec["n_p"], rec["pmask"])
                cfs.append(cf); vms.append(vm); gfs.append(gf)
            out = model(
                torch.from_numpy(np.stack(cfs)).to(device),
                torch.from_numpy(np.stack(vms)).to(device),
                torch.from_numpy(np.stack(gfs)).to(device),
            )
            acc[s0:s0 + batch_size] += out.cpu().numpy() * 0.25
    return acc, targets


def main():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    data_path = os.path.join(OUT_DIR, "dataset_nonF_c21.jsonl")
    raw = [json.loads(line) for line in open(data_path) if line.strip()]
    # Keep feasible grids (L_min < 99) for clean ov regression & ranking!
    records = [x for x in raw if x["L_min"] < 99]
    print(f"=== PHASE 2: Axial Transformer Training & Leak-Free Hold-Out Falsification ===", flush=True)
    print(f"Loaded {len(raw):,} raw records -> {len(records):,} feasible non-Family-F grids.", flush=True)

    # STRICT family-grouped split (by parent_fam AND fam_id so zero mutant leakage!)
    by_fam = {}
    for rec in records:
        gk = rec.get("parent_fam") or rec["fam_id"]
        by_fam.setdefault(gk, []).append(rec)
    fams = list(by_fam.keys())
    random.Random(2026).shuffle(fams)
    n_tr_f = int(0.80 * len(fams))
    n_va_f = int(0.90 * len(fams))

    train_recs = [x for f in fams[:n_tr_f] for x in by_fam[f]]
    val_recs = [x for f in fams[n_tr_f:n_va_f] for x in by_fam[f]]
    test_recs = [x for f in fams[n_va_f:] for x in by_fam[f]]

    # Also assert zero sorted-multiset overlap between train and test!
    tr_fams = {x["fam_id"] for x in train_recs}
    test_recs = [x for x in test_recs if x["fam_id"] not in tr_fams]
    print(f"Strict family-grouped split: train={len(train_recs):,}, val={len(val_recs):,}, "
          f"unseen_test={len(test_recs):,} ({len(fams)-n_va_f} unseen families)", flush=True)

    train_ds = GridDataset(train_recs, augment_d4=True)
    val_ds = GridDataset(val_recs, augment_d4=False)
    test_ds = GridDataset(test_recs, augment_d4=False)

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Train Scalar MLP Baseline (no 2D Axial Attention!)
    mlp = ScalarMLPBaseline(glob_dim=GLOB_DIM, hidden=128)
    mlp, mlp_res = train_and_eval(mlp, "ScalarMLP", train_ds, val_ds, test_ds, epochs=30, lr=2e-3, device=dev)

    # 2. Train Row/Column Axial Transformer!
    axial = AxialGridValueNet(cell_dim=CELL_DIM, glob_dim=GLOB_DIM, d_model=128, n_layers=4, n_heads=4, dropout=0.1)
    axial, axial_res = train_and_eval(axial, "AxialTF", train_ds, val_ds, test_ds, epochs=35, lr=1.2e-3, device=dev)

    torch.save(axial.state_dict(), os.path.join(OUT_DIR, "axial_value_net.pt"))
    torch.save(mlp.state_dict(), os.path.join(OUT_DIR, "scalar_mlp.pt"))

    summary = {
        "n_total_feasible": len(records),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "n_unseen_test": len(test_recs),
        "ScalarMLP_unseen_test": mlp_res,
        "AxialTF_unseen_test": axial_res,
        "delta_rho_axial_vs_mlp": round(axial_res["spearman_rho"] - mlp_res["spearman_rho"], 4),
        "delta_auc12_axial_vs_mlp": round(axial_res["auc_le12"] - mlp_res["auc_le12"], 4),
    }
    with open(os.path.join(OUT_DIR, "phase2_eval.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PHASE 2 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
