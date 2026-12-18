"""Pillar 8 (K=19 Goal): Conflict-Directed Joint PAWS+PT Orchestrator across Top 5 K=19 Geometries
+ Immediate Exact `complete_mc49` CaDiCaL & `AllDifferent` Free-(r, c) CP-SAT Escalation!

Calibrated on cold-start 12x10 (K=20): Conflict-Directed PAWS+PT beat uniform PT by +2 distinct areas
and -2 EMD (46/49, EMD=4 in 90s cold-start vs 44/49, EMD=6 in 120s).
Now runs 10+ billion conflict-directed joint moves across 12x9_s0, 11x10_s0, 13x8_s0, 12x8_s1, 11x9_s1,
warm-started with our 46-47/49 cut-interval seeds + cold-start exploration!
Stops immediately upon finding & verifying a K <= 19 solution on the full 35x35 grid!
"""
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

REPO = "/opt/agy_home/.gemini/antigravity-cli/scratch/35x35"
GOAL_DIR = "/opt/agy_home/.gemini/antigravity-cli/scratch/square35_puzzle/k19_hunt/goal_k19"
PAWS_BIN = os.path.join(GOAL_DIR, "joint_paws_k19")

sys.path.insert(0, GOAL_DIR)
from run_pillar5_joint_pt import (
    verify_and_save_hit, _esc_cadical_worker, _esc_freerc_worker,
)


def main():
    t0 = time.time()
    seed_fp = os.path.join(GOAL_DIR, "jpt_seeds.txt")
    schedule = [
        (12, 9, 0, 720),   # 12 min
        (11, 10, 0, 720),  # 12 min
        (13, 8, 0, 720),   # 12 min
        (12, 8, 1, 540),   #  9 min
        (11, 9, 1, 540),   #  9 min
    ]
    summary = {"found": [], "regimes": []}

    for H, W, s1, secs in schedule:
        tag = f"{H}x{W}_s{s1}"
        hits_fp = os.path.join(GOAL_DIR, f"paws_hits_{tag}.jsonl")
        if os.path.exists(hits_fp):
            os.remove(hits_fp)
        print(f"\n=== PILLAR 8 PAWS+PT REGIME {tag} ({secs}s on 32 threads) [{time.time()-t0:.1f}s] ===", flush=True)
        cmd = [
            "nice", "-n", "10", PAWS_BIN,
            "--H", str(H), "--W", str(W), "--s1", str(s1),
            "--threads", "32", "--seconds", str(secs),
            "--seed", str(20261230 + H * 100 + W * 10 + s1),
            "--seeds", seed_fp, "--out", hits_fp,
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
        p.wait()

        hits = []
        if os.path.exists(hits_fp):
            with open(hits_fp) as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    d = json.loads(line)
                    hits.append(d)
                    if d["energy"] == 0:
                        fp = verify_and_save_hit(d, f"paws_exact_{tag}")
                        if fp: summary["found"].append(fp)

        if summary["found"]:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION IN {tag}: {summary['found']} ***", flush=True)
            break

        hits.sort(key=lambda d: (d["energy"], -d["n_dist"], d["emd"]))
        best_dist = max((d["n_dist"] for d in hits), default=0)
        best_emd = min((d["emd"] for d in hits), default=999)
        best_E = min((d["energy"] for d in hits), default=999999)

        uniq_rc, seen_rc = [], set()
        for d in hits:
            k = (tuple(d["r"]), tuple(d["c"]))
            if k not in seen_rc:
                seen_rc.add(k); uniq_rc.append((d["r"], d["c"]))
            if len(uniq_rc) >= 48: break

        cad_cnt = Counter()
        if uniq_rc:
            with ProcessPoolExecutor(max_workers=16) as ex:
                for res in ex.map(_esc_cadical_worker, [(r, c, s1, 350000) for (r, c) in uniq_rc]):
                    cad_cnt[res["status"]] += 1
                    if res["status"] == "SAT" and res.get("file"):
                        summary["found"].append(res["file"])

        uniq_topo, seen_tp = [], set()
        for d in hits:
            tk = (tuple(tuple(x) for x in d["h_iv"]), tuple(tuple(x) for x in d["v_iv"]), d.get("split_axis", -1), d.get("split_line", -1))
            if tk not in seen_tp:
                seen_tp.add(tk); uniq_topo.append(d)
            if len(uniq_topo) >= 24: break

        frc_cnt = Counter()
        if uniq_topo and not summary["found"]:
            with ProcessPoolExecutor(max_workers=8) as ex:
                for res in ex.map(_esc_freerc_worker, [(d, 10.0) for d in uniq_topo]):
                    frc_cnt[res["status"]] += 1
                    if res["status"] == "SAT" and res.get("file"):
                        summary["found"].append(res["file"])

        reg_rec = {
            "tag": tag, "n_hits": len(hits), "best_E": best_E, "best_dist": best_dist, "best_emd": best_emd,
            "esc_cadical": dict(cad_cnt), "esc_freerc": dict(frc_cnt),
            "best_sample": hits[0] if hits else None,
        }
        summary["regimes"].append(reg_rec)
        print(
            f"  [SUMMARY {tag}] hits={len(hits)} best_E={best_E} best_dist={best_dist}/49 best_emd={best_emd} "
            f"| esc_cad={dict(cad_cnt)} esc_freerc={dict(frc_cnt)}",
            flush=True,
        )
        if summary["found"]:
            print(f"*** STOP: FOUND VERIFIED K<=19 SOLUTION VIA ESCALATION IN {tag}: {summary['found']} ***", flush=True)
            break

    summary["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(GOAL_DIR, "pillar8_paws_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PILLAR 8 COMPLETE in {summary['elapsed_s']}s | found={len(summary['found'])} ===", flush=True)


if __name__ == "__main__":
    main()
