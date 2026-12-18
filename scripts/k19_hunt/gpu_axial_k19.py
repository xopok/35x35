"""GPU Row/Column Axial Transformer Trainer & Fast Batch Scorer for K=19 PatternBoost.
Runs inside `/opt/agy_home/ssep/.venv/bin/python3` on AMD Radeon 8060S (ROCm PyTorch).

Multi-task exact K=19 targets (ZERO heuristic `ov` bias!):
  - Head 0: (max_areas - 40.0) / 5.0   (exact CP-SAT max_distinct_areas under K<=19)
  - Head 1: P(max_areas >= 45)         (strong grid classifier)
  - Head 2: P(max_areas >= 46)         (elite grid classifier)
  - Head 3: log1p(conflicts) / 10.0    (auxiliary exact CDCL hardness, low weight)
"""
import argparse
import hashlib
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
sys.path.insert(0, os.path.join(REPO, "scripts/neural_grid"))

from axial_transformer import AxialGridValueNet, featurize_grid


def multiset_fam(r, c):
    sr, sc = tuple(sorted(r)), tuple(sorted(c))
    pair = (sr, sc) if sr <= sc else (sc, sr)
    return hashlib.sha1(str(pair).encode()).hexdigest()[:10]


def fast_grid_feats(r, c):
    L_min = max(4, 9 - (r.count(1) + c.count(1)))
    return featurize_grid(r, c, L_min=L_min, n_p=3000, pmask=0)


class K19ExactDataset(Dataset):
    def __init__(self, records, augment_d4=True):
        self.records = records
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
        cf, vm, gf = fast_grid_feats(r, c)
        ma = float(rec["max_areas"])
        # Gentle tie-break bonus if n_pieces == 49
        n_pcs = int(rec.get("n_pieces", 49))
        ma_adj = ma - 0.05 * abs(n_pcs - 49)
        y0 = (ma_adj - 40.0) / 5.0
        y1 = 1.0 if ma >= 45.0 else 0.0
        y2 = 1.0 if ma >= 46.0 else 0.0
        y3 = float(np.log1p(max(0, rec.get("conflicts", 0)))) / 10.0
        return (
            torch.from_numpy(cf), torch.from_numpy(vm), torch.from_numpy(gf),
            torch.tensor([y0, y1, y2, y3], dtype=torch.float32),
        )


def train_model(args):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    recs = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            r = json.loads(line)
            if r.get("max_areas", 0) > 0:
                recs.append(r)

    # Deduplicate by canonical (r, c), keeping max(max_areas)
    dedup = {}
    for rec in recs:
        tr, tc = tuple(rec["r"]), tuple(rec["c"])
        k = min((tr, tc), (tr[::-1], tc), (tr, tc[::-1]), (tr[::-1], tc[::-1]),
                (tc, tr), (tc[::-1], tr), (tc, tr[::-1]), (tc[::-1], tr[::-1]))
        if k not in dedup or rec["max_areas"] > dedup[k]["max_areas"]:
            dedup[k] = rec
    recs = list(dedup.values())

    # Family-grouped 85/15 split for leak-free validation
    fams = sorted({multiset_fam(r["r"], r["c"]) for r in recs})
    rng = random.Random(args.seed)
    rng.shuffle(fams)
    val_fams = set(fams[:max(1, len(fams) // 7)])
    tr_recs = [r for r in recs if multiset_fam(r["r"], r["c"]) not in val_fams]
    va_recs = [r for r in recs if multiset_fam(r["r"], r["c"]) in val_fams]
    if len(va_recs) < 20:
        tr_recs, va_recs = recs, recs[:min(50, len(recs))]

    tr_loader = DataLoader(K19ExactDataset(tr_recs, augment_d4=True), batch_size=64, shuffle=True, num_workers=4)
    va_loader = DataLoader(K19ExactDataset(va_recs, augment_d4=False), batch_size=128, shuffle=False, num_workers=2)

    model = AxialGridValueNet().to(device)
    if args.init_weights and os.path.exists(args.init_weights):
        model.load_state_dict(torch.load(args.init_weights, map_location=device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pw1 = torch.tensor(3.5, device=device)
    pw2 = torch.tensor(7.0, device=device)

    best_rho = -9.0
    best_ep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for cf, vm, gf, y in tr_loader:
            cf, vm, gf, y = cf.to(device), vm.to(device), gf.to(device), y.to(device)
            out = model(cf, vm, gf)
            l0 = F.smooth_l1_loss(out[:, 0], y[:, 0])
            l1 = F.binary_cross_entropy_with_logits(out[:, 1], y[:, 1], pos_weight=pw1)
            l2 = F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2], pos_weight=pw2)
            l3 = F.smooth_l1_loss(out[:, 3], y[:, 3])
            loss = 2.5 * l0 + 1.0 * l1 + 1.2 * l2 + 0.15 * l3
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            ps, ys = [], []
            with torch.no_grad():
                for cf, vm, gf, y in va_loader:
                    cf, vm, gf = cf.to(device), vm.to(device), gf.to(device)
                    ps.append(model(cf, vm, gf).cpu().numpy())
                    ys.append(y.numpy())
            P = np.concatenate(ps, axis=0)
            Y = np.concatenate(ys, axis=0)
            score = P[:, 0] + 0.35 * (1.0 / (1.0 + np.exp(-P[:, 1]))) + 0.5 * (1.0 / (1.0 + np.exp(-P[:, 2])))
            rho = float(spearmanr(score, Y[:, 0]).statistic)
            if np.isnan(rho): rho = 0.0
            if rho >= best_rho:
                best_rho = rho
                best_ep = ep
                torch.save(model.state_dict(), args.weights)

    print(json.dumps({
        "device": str(device), "n_train": len(tr_recs), "n_val": len(va_recs),
        "best_ep": best_ep, "best_val_rho": round(best_rho, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }), flush=True)


def score_candidates(args):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AxialGridValueNet().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    cands = json.load(open(args.in_file))
    N = len(cands)
    bs = 512
    scores = np.zeros(N, dtype=np.float32)
    pred_ma = np.zeros(N, dtype=np.float32)

    with torch.no_grad():
        for i in range(0, N, bs):
            batch = cands[i:i + bs]
            B = len(batch)
            # 2-view D4 TTA (original + transpose) for robust scoring
            cfs = np.empty((2 * B, 14, 14, 34), dtype=np.float32)
            vms = np.empty((2 * B, 14, 14), dtype=bool)
            gfs = np.empty((2 * B, 22), dtype=np.float32)
            for j, (r, c) in enumerate(batch):
                cf1, vm1, gf1 = fast_grid_feats(r, c)
                cf2, vm2, gf2 = fast_grid_feats(c, r)
                cfs[j], vms[j], gfs[j] = cf1, vm1, gf1
                cfs[B + j], vms[B + j], gfs[B + j] = cf2, vm2, gf2
            out = model(
                torch.from_numpy(cfs).to(device),
                torch.from_numpy(vms).to(device),
                torch.from_numpy(gfs).to(device),
            ).cpu().numpy()
            o = 0.5 * (out[:B] + out[B:])
            pma = o[:, 0] * 5.0 + 40.0
            p45 = 1.0 / (1.0 + np.exp(-np.clip(o[:, 1], -20, 20)))
            p46 = 1.0 / (1.0 + np.exp(-np.clip(o[:, 2], -20, 20)))
            sc = pma + 1.5 * p45 + 2.5 * p46
            scores[i:i + B] = sc
            pred_ma[i:i + B] = pma

    with open(args.out_file, "w") as f:
        json.dump({"scores": [round(float(x), 4) for x in scores], "pred_ma": [round(float(x), 3) for x in pred_ma]}, f)
    print(json.dumps({"scored": N, "device": str(device), "elapsed_s": round(time.time() - t0, 2)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "score"])
    ap.add_argument("--data", type=str)
    ap.add_argument("--weights", required=True, type=str)
    ap.add_argument("--init-weights", type=str, default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--in-file", type=str)
    ap.add_argument("--out-file", type=str)
    args = ap.parse_args()
    if args.mode == "train":
        train_model(args)
    else:
        score_candidates(args)


if __name__ == "__main__":
    main()
