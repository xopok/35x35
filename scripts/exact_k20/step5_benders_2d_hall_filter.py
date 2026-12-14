"""Step 5 (Exact Cross-Grid Benders Filter): 2D S25 Bipartite Hall Pruner (100% Exact, ANY K, ALL Shapes!).

Derived directly from the Step 5 Benders `size=0` MUS UNSAT-core discovery (`graded_0h0v_dataset_1200.json`),
where 49.7% (599/1205) of 20-line grids died without forcing a single area demand (median 0 conflicts).

Mathematical Proof (100% sound for ALL 4-connected hole-free polyominoes of ANY cell count and ANY K):
  1. If max(r) * max(c) > 49, some grid cell exceeds the maximum allowed piece area (49) -> UNSAT.
  2. Let S25 = {(i, j) : r[i] * c[j] >= 25}. No two distinct cells in S25 can belong to the same piece
     because 25 + 25 = 50 > 49.
  3. Every cell u = (i, j) in S25 must therefore be assigned to a distinct target area f(u) in {25..49}.
     Either u forms a 1-cell rectangle (f(u) = a_u), or its 4-connected piece contains at least one
     4-neighbor v of u, forcing a_u + min_{v in N4(u)} a_v <= f(u) <= 49.
  4. Therefore, if the bipartite graph S25 -> {25..49} has no matching saturating S25, the grid admits
     NO valid partition into areas {1..49} for ANY K and ANY shape pool (PROVEN_UNSAT_ANY_K_MC49).
"""
import glob
import json
import os
import time
from collections import Counter

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
EX_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/exact_k20"


def exact_2d_hall_fail(H, W, R, C):
    """Returns exact proof tag ('max_cell_gt49', 'gt25_large_cells', 'hall_2d_S25') or None if feasible."""
    if max(R) * max(C) > 49:
        return "max_cell_gt49"
    adj = []
    for i in range(H):
        ri = R[i]
        for j in range(W):
            a = ri * C[j]
            if a >= 25:
                m_nbr = 10**9
                if i > 0:
                    m_nbr = min(m_nbr, R[i - 1] * C[j])
                if i + 1 < H:
                    m_nbr = min(m_nbr, R[i + 1] * C[j])
                if j > 0:
                    m_nbr = min(m_nbr, ri * C[j - 1])
                if j + 1 < W:
                    m_nbr = min(m_nbr, ri * C[j + 1])
                opts = [a]
                if a + m_nbr <= 49:
                    opts.extend(range(a + m_nbr, 50))
                adj.append(opts)
    if len(adj) > 25:
        return "gt25_large_cells"
    match_r = {}

    def dfs(u, vis):
        for v in adj[u]:
            if v in vis:
                continue
            vis.add(v)
            if v not in match_r or dfs(match_r[v], vis):
                match_r[v] = u
                return True
        return False

    for u in range(len(adj)):
        if not dfs(u, set()):
            return "hall_2d_S25"
    return None


def main():
    t0 = time.time()
    # 1. Soundness check on ALL verified champions in solutions/
    sol_files = sorted(
        glob.glob(os.path.join(REPO, "solutions/21_cuts/*.json"))
        + glob.glob(os.path.join(REPO, "solutions/22_cuts/*.json"))
        + glob.glob(os.path.join(REPO, "solutions/23_cuts/*.json"))
        + glob.glob(os.path.join(REPO, "solutions/24_cuts/*.json"))
        + glob.glob(os.path.join(REPO, "solutions/25_cuts_families/*.json"))
    )
    fp = 0
    for fp_json in sol_files:
        d = json.load(open(fp_json))
        res = exact_2d_hall_fail(len(d["r"]), len(d["c"]), d["r"], d["c"])
        if res is not None:
            fp += 1
            print(f"ERROR: false positive on {fp_json}: {res}")
    assert fp == 0, f"Soundness violation: {fp} false positives!"
    print(f"Soundness verified: 0/{len(sol_files)} false positives across all verified 21..25-cut solutions.")

    # 2. Evaluate on all 18,322 Step-2 skeleton grids (if present)
    g_path = os.path.join(EX_DIR, "step2_all18322", "step2_all_18322_grids.json")
    if os.path.exists(g_path):
        gs = json.load(open(g_path))
        cnt = Counter()
        by_case = {"20_0": Counter(), "19_1": Counter()}
        hall_closed = set()
        for idx, g in enumerate(gs):
            H, W, R, C = g["H"], g["W"], g["r"], g["c"]
            k = "20_0" if (H - 1) + (W - 1) == 20 else "19_1"
            res = exact_2d_hall_fail(H, W, R, C)
            if res is not None:
                cnt[res] += 1
                by_case[k][res] += 1
                hall_closed.add(idx)
            else:
                cnt["SURVIVE"] += 1
                by_case[k]["SURVIVE"] += 1
        pb_path = os.path.join(EX_DIR, "step2_all18322", "step2_mc49_ledger.jsonl")
        pb_closed = set()
        if os.path.exists(pb_path):
            for line in open(pb_path):
                rec = json.loads(line)
                if rec.get("status") == "PROVEN_UNSAT_MC49":
                    pb_closed.add(rec["gid"])
        union_closed = hall_closed | pb_closed
        u20 = sum(1 for i in union_closed if (gs[i]["H"] - 1) + (gs[i]["W"] - 1) == 20)
        u19 = sum(1 for i in union_closed if (gs[i]["H"] - 1) + (gs[i]["W"] - 1) == 19)
        print(f"Step-2 18,322 grids exact 2D S25 Hall filter ({time.time()-t0:.2f}s): {dict(cnt)}")
        print(f"  PROVEN_UNSAT_ANY_K_MC49 (Hall only): {len(hall_closed)}/{len(gs)} ({100*len(hall_closed)/len(gs):.2f}%)")
        print(f"  UNION with Phase-B MC49 SAT ({len(pb_closed)}): {len(union_closed)}/{len(gs)} ({100*len(union_closed)/len(gs):.2f}%)")
        print(f"    (20,0): {u20}/10577 ({100*u20/10577:.2f}%) | (19,1): {u19}/7745 ({100*u19/7745:.2f}%)")


if __name__ == "__main__":
    main()
