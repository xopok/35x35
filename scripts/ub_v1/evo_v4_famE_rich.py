import os
import sys
import time
import random
import multiprocessing as mp

from evo_v3 import eval_profile_v3, mutate_vec


def random_rich_profile(rng):
    # Focus heavily on Family-E style (max=6 x 7, base=19..22!) and compact 11x10..12x12!
    H, W = rng.choice([
        (12, 11), (11, 11), (12, 10), (11, 10), (13, 10), (12, 9), (11, 12), (10, 11), (12, 12)
    ])
    cap_r, cap_c = rng.choice([(6, 7), (7, 6), (7, 7), (6, 7), (7, 7)])

    def mk(K, cap):
        arr = [1] * K
        rem = 35 - K
        ones = rng.choice([2, 2, 3, 3, 4])
        while ones > 1 and ones + (K - ones) * cap < 35:
            ones -= 1
        if ones + (K - ones) * cap < 35:
            cap = (35 - ones + (K - ones) - 1) // (K - ones)
        while rem > 0:
            i = rng.randint(ones, K - 1)
            if arr[i] < cap:
                arr[i] += 1; rem -= 1
        rng.shuffle(arr)
        return arr

    return mk(H, cap_r), mk(W, cap_c)


def build_v4_seeds(rng):
    # All FIVE 25-cut families as anchors, heavily emphasizing Family E (max=6!) and Family D (12x9, 11x10)!
    anchors = [
        # Family E (12x11, 41 rects, max(r)=6, +4 splits!)
        ([1, 3, 2, 5, 6, 3, 1, 6, 1, 4, 1, 2], [1, 1, 3, 7, 2, 6, 5, 4, 2, 3, 1]),
        ([1, 3, 2, 5, 6, 3, 1, 6, 1, 4, 1, 2], [1, 1, 3, 7, 2, 6, 5, 4, 5, 1]),
        # Family D (12x9 & 11x10)
        ([1, 3, 1, 1, 5, 4, 1, 7, 3, 6, 1, 2], [2, 3, 7, 1, 6, 5, 4, 5, 2]),
        ([1, 3, 2, 5, 4, 1, 7, 3, 6, 1, 2],    [2, 3, 7, 1, 6, 5, 4, 2, 3, 2]),
        # Family C (DblPeak 12x10, 40 rects)
        ([1, 2, 3, 5, 6, 2, 1, 2, 1, 7, 4, 1], [2, 3, 5, 6, 4, 7, 2, 3, 2, 1]),
        # Family B (9x13, H=11)
        ([5, 2, 7, 6, 5, 4, 3, 2, 1],          [1, 2, 1, 2, 4, 5, 7, 1, 2, 1, 2, 3, 4]),
        # Family A (12x10, V=9)
        ([1, 2, 3, 4, 5, 7, 1, 2, 1, 2, 3, 4], [3, 2, 2, 7, 6, 5, 4, 3, 2, 1]),
        # Cross-breeds with Family E's max=6 row!
        ([1, 3, 2, 5, 6, 3, 1, 6, 1, 4, 1, 2], [3, 2, 2, 7, 6, 5, 4, 3, 2, 1]),
        ([1, 3, 2, 5, 6, 3, 1, 6, 1, 4, 1, 2], [2, 3, 5, 6, 4, 7, 2, 3, 2, 1]),
        ([1, 3, 2, 5, 6, 3, 1, 6, 1, 4, 1, 2], [2, 3, 7, 1, 6, 5, 4, 5, 2]),
    ]
    out = []
    for _ in range(90):
        ro, co = rng.choice(anchors)
        ro, co = list(ro), list(co)
        for _ in range(rng.choice([1, 1, 2])):
            if rng.random() < 0.5: ro = mutate_vec(ro, rng, max_cap=7)
            else: co = mutate_vec(co, rng, max_cap=7)
        out.append((ro, co))
    for _ in range(90):
        out.append(random_rich_profile(rng))
    return out


if __name__ == "__main__":
    n_gens = int(sys.argv[1]) if len(sys.argv) > 1 else 28
    batch_sz = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    save_dir = os.path.abspath("evo_v4_sols")
    pool_dir = os.path.abspath("elite_pool")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(pool_dir, exist_ok=True)

    rng = random.Random(444444 + int(time.time()) % 10000)
    ctx = mp.get_context("spawn")
    population = build_v4_seeds(rng)
    rng.shuffle(population)
    population = population[:batch_sz]
    elite = []
    seen = set()
    tid = 0
    t_start = time.time()

    print(f"=== EVO V4 FAMILY-E (max=6x7) & RICH BASE-19..22 HUNTER ({n_gens}x{batch_sz}={n_gens*batch_sz}) ===", flush=True)
    with ctx.Pool(28) as pool:
        for gen in range(1, n_gens + 1):
            t_g = time.time()
            tasks = []
            for r, c in population:
                k = (tuple(r), tuple(c))
                if k in seen: continue
                seen.add(k)
                tid += 1
                tasks.append((tid, r, c, 4000000 + tid * 139, save_dir, pool_dir))
            res_list = [x for x in pool.map(eval_profile_v3, tasks, chunksize=2) if x is not None]
            elite.extend(res_list)
            elite.sort(key=lambda d: (d["cuts"], d["H"] + d["W"], d["init_cuts"]))
            uniq, eseen = [], set()
            for d in elite:
                k = (tuple(d["r"]), tuple(d["c"]))
                if k not in eseen:
                    eseen.add(k); uniq.append(d)
            elite = uniq[:60]

            best_g = min((d["cuts"] for d in res_list), default=99)
            best_all = elite[0]["cuts"] if elite else 99
            n27 = sum(1 for d in res_list if d["cuts"] <= 27)
            print(f"[Gen {gen:2d}/{n_gens}] eval={len(tasks)} feas={len(res_list)} <=27:{n27} gen_best={best_g} all_best={best_all} ({time.time()-t_g:.1f}s, tot={time.time()-t_start:.0f}s)", flush=True)
            for d in elite[:5]:
                print(f"   TOP c={d['cuts']:2d} ({d['hc']:2d}H+{d['vc']:2d}V) {d['H']}x{d['W']} b={d['H']+d['W']-2} max=({max(d['r'])},{max(d['c'])}) r={d['r']} c={d['c']}", flush=True)

            nxt = []
            if elite:
                while len(nxt) < int(batch_sz * 0.65):
                    p1 = rng.choice(elite[:min(30, len(elite))])
                    if rng.random() < 0.35 and len(elite) >= 2:
                        p2 = rng.choice(elite[:min(35, len(elite))])
                        ro, co = list(p1["r"]), list(p2["c"])
                    else:
                        ro, co = list(p1["r"]), list(p1["c"])
                    for _ in range(rng.choice([1, 1, 2])):
                        if rng.random() < 0.5: ro = mutate_vec(ro, rng, 7)
                        else: co = mutate_vec(co, rng, 7)
                    nxt.append((ro, co))
            fresh = build_v4_seeds(rng)
            rng.shuffle(fresh)
            nxt.extend(fresh[:batch_sz - len(nxt)])
            population = nxt

    print(f"\n=== EVO V4 COMPLETE ({time.time()-t_start:.1f}s) ===", flush=True)
    for d in elite[:20]:
        print(f"  cuts={d['cuts']:2d} ({d['hc']}H+{d['vc']}V) {d['H']}x{d['W']} b={d['H']+d['W']-2} r={d['r']} c={d['c']} -> {d['path']}")
