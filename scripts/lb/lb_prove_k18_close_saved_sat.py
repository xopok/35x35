"""Close saved SURV_OVER_SAT_CAP pairs directly via ultra-fast OpenMP MRV + CaDiCaL C++ prover.

Reads pairs with `status == 'SURV_OVER_SAT_CAP'` and saved `open_mip_survs` from an input JSONL ledger,
skips any pair already present in the output ledger, and exhaustively refutes every saved
`(fixed_seq, (c1, c2))` via `src/prove_0h0v_cseq_sat --batch <threads>`.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAT_BIN = os.path.join(REPO, "src", "prove_0h0v_cseq_sat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ledger", type=str, required=True)
    ap.add_argument("--out-ledger", type=str, required=True)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    assert os.path.exists(SAT_BIN), f"Missing {SAT_BIN}"
    os.makedirs(os.path.dirname(os.path.abspath(args.out_ledger)), exist_ok=True)

    done = {}
    if os.path.exists(args.out_ledger):
        for l in open(args.out_ledger):
            if l.strip():
                r = json.loads(l)
                done[(tuple(r["rp"]), tuple(r["wp"]))] = r

    src_recs = [json.loads(l) for l in open(args.in_ledger) if l.strip()]
    todo = [
        r for r in src_recs
        if r.get("status") == "SURV_OVER_SAT_CAP"
        and "open_mip_survs" in r
        and (tuple(r["rp"]), tuple(r["wp"])) not in done
    ]
    todo.sort(key=lambda r: r.get("sat_grids", 0))

    print(
        f"=== CLOSING {len(todo)} SAVED SURV_OVER_SAT_CAP PAIRS (resumed={len(done)}, threads={args.threads}) "
        f"| total_grids={sum(r.get('sat_grids', 0) for r in todo):,} ===",
        flush=True,
    )
    t_all = time.time()

    with open(args.out_ledger, "a") as lf:
        for idx, rec in enumerate(todo, 1):
            rp, wp = rec["rp"], rec["wp"]
            ax = rec.get("fixed_axis", "r")
            oth_ms = wp if ax == "r" else rp
            mip_survs = rec["open_mip_survs"]
            oms_csv = ",".join(map(str, oth_ms))
            inp = "".join(f"{','.join(map(str, fseq))} {oms_csv} {cb[0]} {cb[1]}\n" for fseq, cb in mip_survs)

            t0 = time.time()
            proc = subprocess.run(
                [SAT_BIN, "--batch", str(args.threads)],
                input=inp, text=True, capture_output=True, check=True,
            )
            dt = time.time() - t0
            out_lines = [l.strip() for l in proc.stdout.splitlines() if l.strip().startswith("TASK ")]

            tot_n = 0
            tot_cad = 0
            status = "CLOSED"
            detail = ""
            if len(out_lines) != len(mip_survs):
                status = "ERROR"
                detail = f"expected {len(mip_survs)} lines, got {len(out_lines)}"
            else:
                for l in out_lines:
                    parts = l.split()
                    st = parts[2]
                    if st == "SAT":
                        status = "SAT_WITNESS_FOUND"
                        detail = l
                        break
                    if st != "UNSAT":
                        status = f"SURV_SAT_{st}"
                        detail = l
                        break
                    for p in parts:
                        if p.startswith("n_cseq="):
                            tot_n += int(p.split("=")[1])
                        elif p.startswith("cad_fb="):
                            tot_cad += int(p.split("=")[1])

            out_rec = {
                "H": rec["H"], "W": rec["W"],
                "rp": rp, "wp": wp, "fixed_axis": ax,
                "n_seq_mirrorfree": rec["n_seq_mirrorfree"],
                "lp_survs": rec["lp_survs"], "mip_survs": len(mip_survs),
                "sat_grids": tot_n, "cad_fb": tot_cad,
                "status": status, "closed_by": "V4_MIP+MRV_CADICAL_SAT" if status == "CLOSED" else None,
                "t_sat": round(dt, 1), "detail": detail,
            }
            lf.write(json.dumps(out_rec) + "\n")
            lf.flush()
            done[(tuple(rp), tuple(wp))] = out_rec
            rate = tot_n / max(dt, 1e-3)
            st_c = Counter(x["status"] for x in done.values())
            print(
                f"  [{idx:2d}/{len(todo)}] {status:12s} ({ax}) mip={len(mip_survs):3d} grids={tot_n:8,d} "
                f"cad_fb={tot_cad:5d} ({dt:6.1f}s, {rate:7.0f}/s) | tot={dict(st_c)} | rp={rp} wp={wp}",
                flush=True,
            )
            if status == "SAT_WITNESS_FOUND":
                sys.exit(2)

    print(f"\n=== DONE ({time.time()-t_all:.1f}s) | {dict(Counter(x['status'] for x in done.values()))} ===", flush=True)


if __name__ == "__main__":
    main()
