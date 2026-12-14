"""PatternBoost v3 (4.5h): Stage 0 Family N x P Hybrid Sweep + Dedicated 19-Line (h'+v'=19) K <= 20 Assault!
Key Insight from our 73 verified 21-cut champions:
  - ALL 73 21-cut champions use s = 1 (0H+1V split); 0/101 0H+0V grids yielded a 21-cut.
  - PatternBoost v2 spent ~87% of its budget on 20-line grids (where K<=20 forces rigid 0H+0V)
    and only ran exact s<=1 SAT on 4 19-line grids total.
  - On 19-line grids (11x10, 12x9, 13x8), K <= 20 ALLOWS s = 1 (0H+1V or 1H+0V), AND our
    Sinz-free 5-state DFA SAT solver (solve_s1_full_grid) resolves full 19-line grids in ~6-15s!

Structure:
  Stage 0 (~15m): Family N (L=6) x Family P (X=36, 13x9) cross-hybrids + ALL 1-strip merges of
                  all 7 distinct 21-cut champion grids into 11x10, 12x9, 13x8 (GPU v3 mode=2
                  warm-started from champions + 32-core exact K<=20 SAT on Top-16 hybrids).
  Rounds 0..10 (~4.0h): Dedicated 19-line (11x10, 12x9, 13x8) Axial Transformer PatternBoost
                  strictly on target_cuts=20, mode=2, enriched for L_min<=5 (ultra_low_L),
                  with MAP-Elites diversity and 32-core exact s<=1 CaDiCaL (K<=20!) on Top-12
                  every round (120+ full-board zero-anchor exact s<=1 K<=20 SAT checks).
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
PB2_DIR = os.path.join(NEURAL_DIR, "patternboost_k20_v2")
PB3_DIR = os.path.join(NEURAL_DIR, "patternboost_19line_v3")
HIT_DIR = os.path.join(PB3_DIR, "hits")
os.makedirs(PB3_DIR, exist_ok=True)
os.makedirs(HIT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, SAT_DIR)
sys.path.insert(0, NEURAL_DIR)

from fast_enum_zs import enumerate_polys_zs
from verify_grid import polys_to_grid35, verify_grid35, grid35_to_induced, save_verified_solution
from gpu_euler_search_v3 import gpu_euler_walksat_v3, compute_min_L, map_parent_choice_to_child
from zs00_gpu_engine import prove_or_solve_0H0V_grid
from s1_sinzfree_sat import solve_s1_full_grid
from generate_dataset import canonical_grid_key, family_group_id, prime_rect_mask, random_comp_35
from axial_transformer import AxialGridValueNet, GridDataset, featurize_grid
from patternboost_k20_v2 import generate_ultra_low_L_comp

SHAPES_19 = [(11, 10), (12, 9), (13, 8)]
SHAPES_19_SET = set(SHAPES_19)

TOTAL_BUDGET_S = 16200.0   # 4.5 hours total
STAGE0_BUDGET_S = 1050.0   # ~17.5 min for Stage 0 (Family N x P hybrids + 1-strip merges)
N_ROUNDS = 10
CANDS_PER_ROUND = 28000
EVAL_ROUND0 = 400
EVAL_PER_ROUND = 320


class DynGridDataset(GridDataset):
    """Top-level picklable dataset with dynamic low-ov quantile targets for 19-line K <= 20."""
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


def norm_rc(r, c):
    r, c = list(r), list(c)
    if len(r) < len(c):
        r, c = c, r
    return len(r), len(c), r, c


def mutate_19line_grid(r, c, rng):
    """Apply 1-2 strip mutations keeping (H, W) strictly inside SHAPES_19 (h'+v'=19)."""
    r, c = list(r), list(c)
    n_steps = 1 if rng.random() < 0.70 else 2
    for _ in range(n_steps):
        u = rng.random()
        arr = r if rng.random() < 0.5 else c
        if u < 0.48:
            i, j = rng.sample(range(len(arr)), 2)
            if arr[i] > 1 and arr[j] < 9:
                arr[i] -= 1; arr[j] += 1
        elif u < 0.78:
            i, j = rng.sample(range(len(arr)), 2)
            arr[i], arr[j] = arr[j], arr[i]
        else:
            # Cross-shape split on one axis + merge on the other (keeps h'+v'=19 invariant!)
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
    H, W, r, c = norm_rc(r, c)
    if (H, W) not in SHAPES_19_SET:
        return None
    if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
        return None
    return H, W, r, c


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
    print(f"  Retrained 19-line AxialTF on {len(all_records):,} grids (q15={q15:.1f}, q05={q05:.1f}) "
          f"in {time.time()-t0:.1f}s (final loss={tot/nb:.3f})", flush=True)


def build_stage0_hybrids():
    """Build Stage 0 queue:
    1) Family N (L=6) x Family P (X=36, 13x9) direct cross-hybrids (on 12x10, 13x9, 11x11, 11x10, 12x9)
    2) ALL 1-strip merges of the 7 distinct 21-cut champion grids into 11x10, 12x9, 13x8!
    """
    # Load 1 representative verified champion per distinct (r, c) from solutions/21_cuts/
    rep_champs = {}
    for p in sorted(glob.glob(os.path.join(REPO, "solutions/21_cuts/*.json"))):
        d = json.load(open(p))
        k = (tuple(d["r"]), tuple(d["c"]))
        if k not in rep_champs:
            rep_champs[k] = d

    queue = []
    seen_k = set()
    allowed = {(11, 10), (12, 9), (13, 8), (12, 10), (13, 9), (11, 11)}

    def add_q(r, c, tag, prio, par=None):
        H, W, r, c = norm_rc(r, c)
        if (H, W) not in allowed:
            return
        if sum(r) != 35 or sum(c) != 35 or min(r) < 1 or min(c) < 1 or max(r) > 9 or max(c) > 9:
            return
        gk = canonical_grid_key(r, c)
        if gk in seen_k:
            return
        seen_k.add(gk)
        queue.append({"H": H, "W": W, "r": r, "c": c, "tag": tag, "prio": prio, "par": par})

    # 1. Direct Family N x Family P cross-products & shared-[7,6,5,4]-core margin hybrids!
    r_famN = [
        [2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 1, 2],
        [2, 3, 1, 1, 6, 7, 1, 5, 4, 2, 1, 2],
        [2, 3, 1, 1, 6, 1, 7, 5, 4, 2, 2, 1],
    ]
    r_famP = [
        [2, 1, 3, 4, 5, 7, 1, 2, 4, 3, 1, 2],
        [2, 1, 3, 5, 4, 7, 1, 2, 4, 3, 1, 2],
        [2, 1, 3, 1, 3, 5, 7, 1, 2, 4, 3, 1, 2],
    ]
    # Shared core [7,6,5,4] (sum 22) + left sum 7 + right sum 6!
    left7 = [[1, 5, 1], [1, 1, 2, 3], [1, 1, 5], [2, 1, 4], [1, 2, 4], [1, 4, 2], [2, 5], [1, 6]]
    right6 = [[3, 2, 1], [5, 1], [2, 3, 1], [4, 2], [2, 2, 2], [1, 2, 3], [4, 1, 1], [3, 3]]
    c_hybrids = []
    for lf in left7:
        for rf in right6:
            cc = lf + [7, 6, 5, 4] + rf
            if 8 <= len(cc) <= 11:
                c_hybrids.append(cc)

    champ_list = list(rep_champs.values())
    for ri, rr in enumerate(r_famN + r_famP):
        for ci, cc in enumerate(c_hybrids):
            # Prioritize 19-line and exact N x P crosses!
            hv = (len(rr) - 1) + (len(cc) - 1)
            if hv in (19, 20):
                prio = 0 if hv == 19 else 1
                add_q(rr, cc, f"NxP_r{ri}_c{ci}", prio, champ_list[0])

    # 2. ALL 1-strip merges of all 7 distinct 21-cut champion grids into 11x10, 12x9, 13x8!
    for idx, ch in enumerate(champ_list):
        r, c = ch["r"], ch["c"]
        for i in range(len(r) - 1):
            if r[i] + r[i + 1] <= 9:
                add_q(r[:i] + [r[i] + r[i + 1]] + r[i + 2:], c, f"c21_{idx}_rm{i}", 0, ch)
        for j in range(len(c) - 1):
            if c[j] + c[j + 1] <= 9:
                add_q(r, c[:j] + [c[j] + c[j + 1]] + c[j + 2:], f"c21_{idx}_cm{j}", 0, ch)

    queue.sort(key=lambda x: (x["prio"], (x["H"] - 1) + (x["W"] - 1)))
    return queue


def main():
    t_start = time.time()
    rng = random.Random(20261224)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seen_d4 = load_existing_d4()
    print("=== PATTERNBOOST v3 (4.5h): STAGE 0 FAMILY N x P HYBRIDS + DEDICATED 19-LINE (11x10, 12x9, 13x8) K <= 20 ASSAULT ===", flush=True)

    pb3_jsonl = os.path.join(PB3_DIR, "pb3_19line_records.jsonl")
    all_records = []
    seen_keys = set()
    unsat_fams = {}

    if os.path.exists(pb3_jsonl):
        with open(pb3_jsonl) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    k = canonical_grid_key(rec["r"], rec["c"])
                    if k not in seen_keys and (rec["H"], rec["W"]) in SHAPES_19_SET:
                        seen_keys.add(k)
                        all_records.append(rec)

    # Load warm Axial Transformer weights from PatternBoost v2 (already calibrated to K <= 20!)
    model = AxialGridValueNet().to(dev)
    w_path = os.path.join(PB2_DIR, "axial_pb2_round9.pt")
    if not os.path.exists(w_path):
        w_path = os.path.join(NEURAL_DIR, "patternboost_v1", "axial_pb_round7.pt")
    model.load_state_dict(torch.load(w_path, map_location=dev))
    print(f"Loaded warm Axial Transformer weights from {os.path.basename(w_path)} on {dev} (existing 19-line records: {len(all_records)}).", flush=True)

    round_summaries = []
    global_best_ov20 = min([r["best_ov"] for r in all_records], default=99)
    total_hits_20, total_hits_21, total_hits_22 = 0, 0, 0
    total_sat_checks, total_sat_unsat = 0, 0
    stage0_stats = {"gpu_evals": 0, "sat_checks": 0, "sat_unsat": 0, "best_ov20": 99}

    def check_and_save(H, W, r, c, sol, tag):
        nonlocal total_hits_20, total_hits_21, total_hits_22
        g = polys_to_grid35(H, W, r, c, sol)
        v = verify_grid35(g)
        if not v["ok"]:
            return None
        if v["cuts"] <= 21:
            dh = d4_hash(g)
            if dh not in seen_d4:
                seen_d4.add(dh)
                fp, _ = save_verified_solution(g, tag=tag, out_dir=HIT_DIR)
                Hi, Wi, ri, ci, _ = grid35_to_induced(g)
                if v["cuts"] <= 20:
                    total_hits_20 += 1
                    print(
                        f"\n{'!'*78}\n"
                        f"!!! HISTORIC VERIFIED {v['cuts']}-CUT CHAMPION ({Hi}x{Wi}, "
                        f"{v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']}) !!!\n"
                        f"  Saved: {fp}\n  r={ri} c={ci}\n  {v}\n{'!'*78}\n",
                        flush=True,
                    )
                    return v["cuts"]
                else:
                    total_hits_21 += 1
                    print(
                        f"\n*** NEW VERIFIED 21-CUT CHAMPION #{total_hits_21} ({Hi}x{Wi}, "
                        f"{v['h_cuts']}H+{v['v_cuts']}V, {v['h_splits']}H+{v['v_splits']}V, X={v['X']}, L={v['L']}) ***\n"
                        f"  Saved: {fp}\n  r={ri} c={ci}\n",
                        flush=True,
                    )
        return None

    elites = list(all_records)

    def save_stats():
        with open(os.path.join(PB3_DIR, "pb3_19line_stats.json"), "w") as f:
            json.dump({
                "stage0": stage0_stats,
                "rounds": round_summaries,
                "global_best_ov20": int(global_best_ov20),
                "hits20": total_hits_20, "hits21": total_hits_21,
                "sat_checks": total_sat_checks, "sat_proven_unsat": total_sat_unsat,
                "elapsed_s": round(time.time() - t_start, 1),
                "top25_19line_elites": [
                    {k: v for k, v in e.items() if k != "best_choice"} for e in elites[:25]
                ],
            }, f, indent=2)

    # GPU Warmup
    r0_w, c0_w = generate_ultra_low_L_comp(11, rng), generate_ultra_low_L_comp(10, rng)
    ps0 = enumerate_polys_zs(11, 10, r0_w, c0_w, mode=2, max_c2_cells=5)
    _ = gpu_euler_walksat_v3(11, 10, r0_w, c0_w, ps0, target_cuts=20, batch_size=512, n_sweeps=5, seed=0)

    # =========================================================================
    # STAGE 0 (~17m): Family N x P Cross-Hybrids & 1-Strip Merges into 11x10 / 12x9 / 13x8
    # =========================================================================
    print("\n--- STAGE 0 (~17m): Family N x P Cross-Hybrids & 1-Strip Merges of 21-Cut Champions ---", flush=True)
    s0_queue = build_stage0_hybrids()
    print(f"Prepared {len(s0_queue)} Stage 0 hybrid/merge grids ({sum((x['H']-1)+(x['W']-1)==19 for x in s0_queue)} are 19-line).", flush=True)
    s0_elites = []
    par_cache = {}
    for gi, cg in enumerate(s0_queue):
        if time.time() - t_start >= STAGE0_BUDGET_S - 360.0:
            break
        H, W, r, c = cg["H"], cg["W"], cg["r"], cg["c"]
        ps = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
        Lm = compute_min_L(ps)
        if Lm > 6:
            continue

        warm_ch = None
        par = cg.get("par")
        if par is not None:
            pk = (tuple(par["r"]), tuple(par["c"]))
            if pk not in par_cache:
                ps_p = enumerate_polys_zs(par["H"], par["W"], par["r"], par["c"], mode=2, max_c2_cells=5)
                by_c = {tuple(sorted(p[0])): k for k, p in enumerate(ps_p)}
                ch_p = [by_c.get(tuple(sorted(x["cells"])), -1) for x in par["polys"]]
                par_cache[pk] = (ps_p, ch_p if (-1 not in ch_p and len(ch_p) == 49) else None)
            ps_p, ch_p = par_cache[pk]
            if ch_p is not None:
                warm_ch = map_parent_choice_to_child(par["H"], par["W"], par["r"], par["c"], ps_p, ch_p, H, W, r, c, ps)

        res = gpu_euler_walksat_v3(
            H, W, r, c, ps, target_cuts=20, batch_size=3072, n_sweeps=200,
            seed=3000 + gi, cut_weight=5.5, swap_every=4, top_k=32, warm_choice=warm_ch,
        )
        stage0_stats["gpu_evals"] += 1
        ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
        if cu <= 20 and ov < stage0_stats["best_ov20"]:
            stage0_stats["best_ov20"] = ov

        # Check all ov==0 replicas!
        zeros = ([res["best_choice"]] if (ov == 0 and res["best_choice"] is not None) else []) + [
            ch_r for ov_r, _, ch_r in res.get("top_replicas", []) if ov_r == 0 and ch_r is not None
        ]
        for ch_z in zeros:
            sol = [(ps[k][0], ps[k][1]) for k in ch_z]
            hit = check_and_save(H, W, r, c, sol, f"s0_{cg['tag'][:12]}")
            if hit is not None and hit <= 20:
                save_stats()
                return

        rec_s0 = {
            "H": H, "W": W, "r": r, "c": c, "src": f"s0_{cg['tag']}",
            "fam_id": family_group_id(r, c), "L_min": Lm, "n_p": len(ps),
            "pmask": prime_rect_mask(r, c), "best_ov": ov, "best_cuts": cu, "best_E": be,
            "best_choice": res["best_choice"] if ov <= 7 else None,
        }
        s0_elites.append(rec_s0)
        if (H, W) in SHAPES_19_SET:
            gk = canonical_grid_key(r, c)
            if gk not in seen_keys:
                seen_keys.add(gk)
                rec_no_ch = {k: v for k, v in rec_s0.items() if k != "best_choice"}
                all_records.append(rec_no_ch)
                elites.append(rec_s0)
                with open(pb3_jsonl, "a") as fpj:
                    fpj.write(json.dumps(rec_no_ch) + "\n")
                if cu <= 20 and ov < global_best_ov20:
                    global_best_ov20 = ov

        if ov <= 4 or stage0_stats["gpu_evals"] % 30 == 0:
            print(f"  [S0 #{stage0_stats['gpu_evals']:03d} {time.time()-t_start:4.0f}s] {H}x{W} L={Lm} {cg['tag'][:16]:16s} "
                  f"ov={ov} cu={cu} E={be:.1f}", flush=True)

    # Exact K <= 20 SAT on Top-16 Stage 0 hybrids/merges (prioritizing 19-line & lowest E!)
    s0_elites.sort(key=lambda x: (x["best_E"], x["best_ov"], (x["H"] - 1) + (x["W"] - 1)))
    print(f"  --- Stage 0 Exact K<=20 CaDiCaL on Top-16 hybrids/merges (best_ov20={stage0_stats['best_ov20']}) ---", flush=True)
    for ti, rec in enumerate(s0_elites[:16]):
        if time.time() - t_start >= STAGE0_BUDGET_S:
            break
        H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
        hv = (H - 1) + (W - 1)
        total_sat_checks += 1
        stage0_stats["sat_checks"] += 1
        if hv == 19:
            st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=7.0, tl_cube=8.0, max_workers=32)
        else:
            st, sol, info = prove_or_solve_0H0V_grid(H, W, r, c, mode=2, tl_stage1=7.0, tl_stage2=8.0, max_workers=32, max_cubes=192)
        if st == "SAT" and sol is not None:
            hit = check_and_save(H, W, r, c, sol, f"s0_sat_{H}x{W}")
            if hit is not None and hit <= 20:
                save_stats()
                return
        elif st == "PROVEN_UNSAT":
            total_sat_unsat += 1
            stage0_stats["sat_unsat"] += 1
            unsat_fams[rec["fam_id"]] = unsat_fams.get(rec["fam_id"], 0) + 1
        print(f"    [S0-SAT #{ti+1:2d}] {H}x{W} ov={rec['best_ov']} E={rec['best_E']:.1f} -> {st:13s} ({info.get('wall',0):.1f}s) r={r} c={c}", flush=True)

    # Seed initial 19-line parents from Stage 0 + any 19-line records from pb2!
    pb2_j = os.path.join(PB2_DIR, "pb2_k20_records.jsonl")
    if os.path.exists(pb2_j):
        with open(pb2_j) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if (rec["H"], rec["W"]) in SHAPES_19_SET:
                    gk = canonical_grid_key(rec["r"], rec["c"])
                    if gk not in seen_keys:
                        seen_keys.add(gk)
                        all_records.append(rec)
                        elites.append(rec)
    elites.sort(key=lambda x: (x["best_E"], x["best_ov"], x["L_min"]))
    elites = elites[:260]
    print(f"\nEntering Dedicated 19-Line PatternBoost v3 with {len(all_records):,} seed 19-line records (best_ov={elites[0]['best_ov'] if elites else 99}).", flush=True)

    # =========================================================================
    # ROUNDS 0..10: DEDICATED 19-LINE (11x10, 12x9, 13x8) PATTERNBOOST v3!
    # =========================================================================
    start_rnd = 0 if len(all_records) < 350 else 1
    if start_rnd == 1 and len(all_records) >= 350:
        retrain_axial(model, all_records, device=dev, epochs=24, lr=7e-4)

    for rnd in range(start_rnd, N_ROUNDS + 1):
        if time.time() - t_start >= TOTAL_BUDGET_S - 200.0:
            break
        t_r = time.time()
        n_eval_tgt = EVAL_ROUND0 if rnd == 0 else EVAL_PER_ROUND
        print(f"\n==================== PATTERNBOOST v3 (19-LINE K<=20) ROUND {rnd}/{N_ROUNDS} (elapsed {t_r-t_start:.0f}s) ====================", flush=True)

        # 1. Generate CANDS_PER_ROUND unseen 19-line proposals (11x10, 12x9, 13x8)!
        cands = []
        cand_seen = set()
        t_gen = time.time()
        parent_pool = elites[:160]
        mut_prob = 0.45 if (rnd == 0 and len(parent_pool) < 80) else 0.62
        while len(cands) < CANDS_PER_ROUND:
            u = rng.random()
            if u < mut_prob and parent_pool:
                pidx = int((rng.random() ** 1.45) * len(parent_pool))
                par = parent_pool[pidx]
                mut = mutate_19line_grid(par["r"], par["c"], rng)
                if mut is None:
                    continue
                H, W, r, c = mut
                src = "mut"
                par_ref = par
            elif u < mut_prob + 0.25:
                H, W = rng.choice(SHAPES_19)
                r = generate_ultra_low_L_comp(H, rng, max_s=9)
                c = generate_ultra_low_L_comp(W, rng, max_s=9)
                if r is None or c is None:
                    continue
                src = "ulowL"
                par_ref = None
            else:
                H, W = rng.choice(SHAPES_19)
                r = random_comp_35(H, rng, "lowL", max_s=8)
                c = random_comp_35(W, rng, "paired_prime" if rng.random() < 0.6 else "lowL", max_s=9)
                if r is None or c is None:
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
        print(f"  Generated {len(cands):,} unseen 19-line proposals ({n_l5:,} with L_min<=5) in {time.time()-t_gen:.1f}s.", flush=True)

        # 2. Score all proposals on GPU with Axial Transformer!
        t_sc = time.time()
        scores = score_batch_axial(model, cands, device=dev)
        for i, rec in enumerate(cands):
            u_cnt = unsat_fams.get(rec["fam_id"], 0)
            if u_cnt > 0:
                scores[i] -= 1.5 * u_cnt
        order = np.argsort(-scores)
        print(f"  Scored {len(cands):,} proposals on GPU in {time.time()-t_sc:.1f}s.", flush=True)

        # 3. MAP-Elites diverse selection across (11,10), (12,9), (13,8)!
        selected = []
        fam_cnt = {}
        shape_cnt = {}
        max_per_fam = 2 if rnd == 0 else 3
        max_per_shape = 150 if rnd == 0 else 130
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
        print(f"  Selected {len(selected)} diverse 19-line candidates across {len(fam_cnt)} families (L_min<=5: {sel_l5}): {shape_cnt}", flush=True)

        # 4. Evaluate on GPU in FULL mode=2 at target_cuts=20!
        rnd_ovs = []
        rnd_new_recs = []
        rnd_best_ov = 99
        for si, rec in enumerate(selected):
            if time.time() - t_start >= TOTAL_BUDGET_S - 260.0:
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
                seed=rnd * 30000 + si, cut_weight=6.0, swap_every=4, top_k=16, warm_choice=warm_ch,
            )
            ov, cu, be = int(res["best_ov"]), int(res["best_cuts"]), round(float(res["best_E"]), 2)
            rnd_ovs.append(ov)
            if ov < rnd_best_ov:
                rnd_best_ov = ov
            if cu <= 20 and ov < global_best_ov20:
                global_best_ov20 = ov
                print(f"  *** NEW 19-LINE GLOBAL BEST K<=20 OV={ov} (cu={cu}, E={be})! "
                      f"{H}x{W} L_min={rec['L_min']} r={r} c={c} ***", flush=True)

            zeros = ([res["best_choice"]] if (ov == 0 and res["best_choice"] is not None) else []) + [
                ch_r for ov_r, _, ch_r in res.get("top_replicas", []) if ov_r == 0 and ch_r is not None
            ]
            for ch_z in zeros:
                sol = [(ps[k][0], ps[k][1]) for k in ch_z]
                hit = check_and_save(H, W, r, c, sol, f"pb3_r{rnd}_{H}x{W}")
                if hit is not None and hit <= 20:
                    save_stats()
                    return

            clean_rec = {
                "H": H, "W": W, "r": r, "c": c, "src": f"pb3_r{rnd}_{rec['src']}",
                "fam_id": rec["fam_id"], "L_min": rec["L_min"], "n_p": rec["n_p"], "pmask": rec["pmask"],
                "best_ov": ov, "best_cuts": cu, "best_E": be,
                "best_choice": res["best_choice"] if (ov <= 7 and cu <= 21) else None,
            }
            rnd_new_recs.append(clean_rec)
            rec_no_ch = {k: v for k, v in clean_rec.items() if k != "best_choice"}
            all_records.append(rec_no_ch)
            with open(pb3_jsonl, "a") as fpj:
                fpj.write(json.dumps(rec_no_ch) + "\n")

            if (si + 1) % 80 == 0:
                print(
                    f"  [R{rnd} {si+1:3d}/{len(selected)} {time.time()-t_start:5.0f}s] "
                    f"mean_ov={np.mean(rnd_ovs):.2f}, min_ov={rnd_best_ov}, "
                    f"ov<=8:{sum(x<=8 for x in rnd_ovs)}, ov<=6:{sum(x<=6 for x in rnd_ovs)}, ov<=4:{sum(x<=4 for x in rnd_ovs)}",
                    flush=True,
                )

        # Update MAP-Elites archive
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

        # 5. Deep GPU Polish + 32-Core Sinz-Free Exact s <= 1 mode=2 CaDiCaL (EXACT K <= 20!) on Top-12!
        rnd_top = sorted(rnd_new_recs, key=lambda x: (x["best_E"], x["best_ov"], x["L_min"]))[:12]
        print(f"  --- R{rnd} Deep GPU Polish + Sinz-Free Exact s<=1 K<=20 CaDiCaL on Top-{len(rnd_top)} (best_ov={rnd_top[0]['best_ov']}, E={rnd_top[0]['best_E']}) ---", flush=True)
        for ti, rec in enumerate(rnd_top):
            if time.time() - t_start >= TOTAL_BUDGET_S - 180.0:
                break
            H, W, r, c = rec["H"], rec["W"], rec["r"], rec["c"]
            ps = enumerate_polys_zs(H, W, r, c, mode=2, max_c2_cells=5)
            r_deep = gpu_euler_walksat_v3(
                H, W, r, c, ps, target_cuts=20, batch_size=4096, n_sweeps=260,
                seed=rnd * 80000 + ti * 17, cut_weight=5.5, swap_every=4, top_k=32,
                warm_choice=rec.get("best_choice"),
            )
            deep_zeros = ([r_deep["best_choice"]] if (r_deep["best_ov"] == 0 and r_deep["best_choice"] is not None) else []) + [
                ch_r for ov_r, _, ch_r in r_deep.get("top_replicas", []) if ov_r == 0 and ch_r is not None
            ]
            for ch_z in deep_zeros:
                sol = [(ps[k][0], ps[k][1]) for k in ch_z]
                hit = check_and_save(H, W, r, c, sol, f"pb3_deep_r{rnd}_{H}x{W}")
                if hit is not None and hit <= 20:
                    save_stats()
                    return
            if r_deep["best_E"] < rec["best_E"]:
                rec["best_ov"] = int(r_deep["best_ov"])
                rec["best_cuts"] = int(r_deep["best_cuts"])
                rec["best_E"] = round(float(r_deep["best_E"]), 2)
                rec["best_choice"] = r_deep["best_choice"]
                if rec["best_cuts"] <= 20 and rec["best_ov"] < global_best_ov20:
                    global_best_ov20 = rec["best_ov"]

            # Exact zero-anchor s <= 1 mode=2 CaDiCaL (100% EQUIVALENT to K <= 20 on 19-line grids!)
            total_sat_checks += 1
            st, sol, info = solve_s1_full_grid(H, W, r, c, mode=2, tl_per_line=6.0, tl_cube=8.0, max_workers=32)
            if st == "SAT" and sol is not None:
                hit = check_and_save(H, W, r, c, sol, f"pb3_sat_r{rnd}_{H}x{W}")
                if hit is not None and hit <= 20:
                    save_stats()
                    return
            elif st == "PROVEN_UNSAT":
                total_sat_unsat += 1
                unsat_fams[rec["fam_id"]] = unsat_fams.get(rec["fam_id"], 0) + 1
            print(
                f"    [R{rnd} Top#{ti+1:2d}] {H}x{W} L_min={rec['L_min']} deep_ov={rec['best_ov']} cu={rec['best_cuts']} E={rec['best_E']:.1f} "
                f"-> S1-K20-SAT:{st:12s} ({info.get('wall',0):.1f}s) r={r} c={c}",
                flush=True,
            )

        # 6. Retrain Axial Transformer purely on growing 19-line K <= 20 dataset!
        if rnd < N_ROUNDS and (time.time() - t_start) < TOTAL_BUDGET_S - 600.0:
            retrain_axial(model, all_records, device=dev, epochs=24, lr=7e-4)
            torch.save(model.state_dict(), os.path.join(PB3_DIR, f"axial_pb3_round{rnd}.pt"))

        r_sum = {
            "round": rnd, "n_eval": len(rnd_ovs),
            "mean_ov": round(float(np.mean(rnd_ovs)), 3),
            "min_ov": int(min(rnd_ovs)),
            "ov_le_8": int(sum(x <= 8 for x in rnd_ovs)),
            "ov_le_6": int(sum(x <= 6 for x in rnd_ovs)),
            "ov_le_4": int(sum(x <= 4 for x in rnd_ovs)),
            "global_best_ov20": int(global_best_ov20),
            "hits20": total_hits_20, "hits21": total_hits_21,
            "sat_checks": total_sat_checks, "sat_proven_unsat": total_sat_unsat,
            "round_s": round(time.time() - t_r, 1),
        }
        round_summaries.append(r_sum)
        save_stats()
        print(f"==> ROUND {rnd} SUMMARY: {json.dumps(r_sum)}", flush=True)

    print("\n=== PATTERNBOOST v3 (19-LINE K <= 20) COMPLETE ===", flush=True)
    save_stats()


if __name__ == "__main__":
    main()
