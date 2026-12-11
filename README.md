# Minimum-Cut Partition of a $35 \times 35$ Square into Areas $1 \dots 49$

## Problem Statement

Partition a $35 \times 35$ grid square (total area $1225 = \sum_{k=1}^{49} k$) into **49** 4-connected integer-grid polyominoes with distinct areas $1, 2, \dots, 49$, minimizing the number of **cuts** $K$:
- Every cut line runs along integer grid coordinates.
- Regions need **not** be rectangles (arbitrary simply-connected orthogonal polyominoes are allowed).
- A **cut** is a maximal straight horizontal or vertical interior boundary segment separating distinct regions (perpendicular crossings count as 2 cuts; no dangling interior slits).

The original puzzle post ([Facebook Mathpuz](https://www.facebook.com/share/p/1diSYGHdjr/)) gave a reference solution with **39 cuts** (`25H + 14V`).

---

## Current Best Bounds

| Bound | Value | Status |
|---|---|---|
| **Verified Upper Bound (UB)** | **$K \le 22$ cuts** (`12H + 10V` & `13H + 9V`) | **29 $D_4$-unique verified 22-cut champions across 3 families** — including our first **2 `13H + 9V` (`13×10`, `1H+0V`) champions** (`04891ddf9efe`, `2141ba3d713a`), **4 `0H + 0V` zero-split `13×11` champions** (`def7c383990b`, `0205495c8b0c`, `10dd2eb50da4`, `22cdd63844e9`), **3 `L = 8` (41-rectangle) zero-H-split `13×9` champions** (`c41aa60d5966`, `c1cefb3960a4`, `f32ffed70deb`), **4 `12×11` `1H+0V` champions**, 7 `13×10` `0H+1V` champions, 8 `12×10` `1H+1V` champions, and 1 `12×9` `1H+2V` champion — plus **8 distinct verified 23-cut solutions**, 9 verified 24-cut solutions, and **8 independent 25-cut families (A–H)**. All independently verified on the full $35 \times 35$ grid. |
| **Proven Lower Bound (LB)** | **$K \ge 17$ cuts** | **100% exhaustive proof** that $h' + v' \le 16$ distinct grid lines is impossible (`0` surviving partition pairs). At $h' + v' = 17$, **$7 \times 12$ is 100% proven impossible (`0` survivors)**, and $5.6 \times 10^{14}$ ordered grids are narrowed to **550** unresolved unordered partition pairs (`8×11`: 87, `9×10`: 463; `0 / 7,344` tested 2D realizations feasible). |
| **Closest `< 23` Near-Misses** | **$K \le 21, 22$ at `EMD = 2`** | **79 unique** saved topologies at hard $C \le 22$ and $C \le 21$ with Earth Mover's Distance `EMD = 2` (47 of 49 areas matching $\{1 \dots 49\}$ exactly, off by $\pm 1$ on a single pair), including a **21-cut `13×9` topology at `EMD = 2`**. |

### Flagship Verified 22-Cut Champions (`12H + 10V`)

| **22 Cuts #1** (`12×9`, `1H+2V` splits, `X=35, L=9`) | **22 Cuts #2** (`13×9`, `0H+2V` splits, `X=34, L=8` — **41 rectangles!**) |
| :---: | :---: |
| ![22-cut 12x9 champion](images/sol22_1_12x9_1H2V_ca36247c73c1.png) | ![22-cut 13x9 L=8 champion](images/sol22_2_13x9_0H2V_L8_c41aa60d5966.png) |

All **29 $D_4$-unique verified 22-cut champions** (JSON + PNG, including our first `13H+9V` champions `sol22_18..19` and four `0H+0V` zero-split `13×11` champions `sol22_17`, `sol22_20..22`) are in [`solutions/22_cuts/`](solutions/22_cuts/) and [`images/`](images/), alongside all 8 verified 23-cut solutions in [`solutions/23_cuts/`](solutions/23_cuts/).

---

## Exact Topological Law Governing the Problem

For any simply-connected partition of the $35 \times 35$ square into $F = 49$ orthogonal polyominoes using $K = H + V$ maximal interior cuts, $X$ interior X-crossings, and $L = \sum_{a=1}^{49} r(a)$ interior reflex ($270^\circ$) corners (where $r(p) = 0$ for rectangles, $1$ for L-shapes, $2$ for T/Z/U-shapes):

$$K = 48 - X + L, \qquad H \cdot W - 49 = s + B_{\text{miss}} + S + E_0$$

where $s = K - (h' + v')$ is the total number of split grid lines.
- **Unconditional reflex floor ($L \ge 4$)**: The primes $\{37, 41, 43, 47\} > 35$ can never be rectangles inside $35 \times 35$, so $L \ge 4$ always. With $n_1$ unit-width rows/columns, $L \ge \max(4, 9 - n_1)$.
- **Floating holes strictly hurt**: Any hole component adds $\ge +2$ net cuts.
- **Anatomy of our 23-cut champions**: All 8 verified 23-cut solutions have **$X = 34$, $L = 9$** (40 rectangles + 9 L-shapes `{17, 23, 29, 31, 37, 41, 43, 46, 47}`), so $48 - 34 + 9 = 23$. Five short micro-cuts (combined length 32 units = 6.3% of total interior boundary) consume 5 of the 23 cuts.

---

## Breakthrough Ideas That Moved the Needle

Every major jump in upper bound, lower bound, or solver capability came from a specific structural or algorithmic breakthrough:

### 1. Exact Set-Partitioning MILP + Border-Aware Proxy + Fixed-Grid LNS (`39 → 28 cuts`)
- **Idea**: Fix an induced $H \times W$ grid $(r, c)$, enumerate connected polyominoes of areas $1 \dots 49$, and formulate exact cell + area cover as a HiGHS MILP minimizing exact maximal cut segments via 1D start-edge variables $s_e \ge c_e - c_{e-1}$.
- **Impact**: Immediately crushed the 39-cut reference down to **28 cuts** (`14H + 14V`), and enabled Large Neighborhood Search (LNS) over 18–32 free regions.

### 2. Dynamic $35 \times 35$ Grid-Splitting & Coordinate-Morphing Basin-Hopping (`28 → 25 cuts`)
- **Idea** ([`scripts/ub_v1/basin_hop_25.py`](scripts/ub_v1/basin_hop_25.py)): Escaped fixed-grid local optima by inserting/deleting/shifting grid coordinates locally around windows, paired with `+1/+2` cut-slack escape kicks and step-by-step descent.
- **Impact**: Dropped the upper bound from **28 → 25 cuts** (`15H + 10V`, including a 0-V-split `16H + 9V` solution).

### 3. Fast C++ Polyomino Enumerators + Multi-Island Profile Evolution (`25` across 6 Families A–F)
- **Idea** ([`scripts/ub_v1/fast_enum_rl.cpp`](scripts/ub_v1/fast_enum_rl.cpp), [`scripts/ub_v1/evo_v4_famE_rich.py`](scripts/ub_v1/evo_v4_famE_rich.py)): Moved polyomino enumeration to C++ (`<5 ms` per grid) and evolved `(r, c)` grid profiles across parallel islands.
- **Impact**: Discovered **6 independent 25-cut families**, crucially **Family F** (`12×9`, `c = [2,3,7,1,6,5,4,5,2]`), whose winning structure turned out to be:
  1. **Dual width-2 outer lanes** (`c[0] = 2, c[-1] = 2`, zero border `1`-columns) acting as zero-split L-sinks for 4 primes without perimeter bloat;
  2. **Super-column band algebra** `[5 | 8 | 11 | 11]` hitting all critical semiprime factors `{5, 8, 9, 11, 13, 17, 19}` (7 of 8 hard semiprimes realized as pure rectangles);
  3. **Outer-margin monotone bridges** enabling zero horizontal splits across all 12 H-lines.
- **Paradox discovered**: Family F had the *lowest* raw $1 \times 1$ multiplication-table coverage (`21/49`) of all families — proving raw $1 \times 1$ coverage is a misleading proxy.

### 4. Stub-Shrinking Secondary Gradient + Atomic Sub-Band Morphing (`25 → 24 → 23 cuts`)
- **Idea** ([`scripts/ub_v1/mega_bh_v3_shrink.py`](scripts/ub_v1/mega_bh_v3_shrink.py), [`scripts/ub_v1/grand_finale_24.py`](scripts/ub_v1/grand_finale_24.py)): Added a secondary objective penalizing total cut length weighted **$15\times$ on split lines** (guiding LNS to shrink split stubs before they vanish) combined with atomic sub-band permutations/merges.
- **Impact**: Broke Family F cleanly from **25 → 24** (64s) → **23 cuts** (287s), splitting column `7 → 1+6` (`12×9 → 12×10 / 13×10`) to eliminate 2 splits at the cost of 1 grid line, yielding **8 distinct verified 23-cut solutions** (a $2 \times 2 \times 2$ flip family).

### 5. Order-Independent Exhaustive Partition Elimination + Large-Cell Hall Matching (`LB K ≥ 17`)
- **Idea** ([`scripts/lb/lb_prove.py`](scripts/lb/lb_prove.py)): Any $K$-cut partition induces $h' + v' \le K$ distinct grid lines ($H = h'+1, W = v'+1$). Instead of checking $10^{14}$ ordered grids, test every **unordered** partition pair $(r_p, w_p)$ of $35$ with order-independent necessary conditions: $HW \ge 49$, $\max(r)\max(c) \le 49$, 1/2/3-cell packing counts, and an exact **Hall / Kuhn bipartite matching theorem** on all cells of area $\ge 25$ (no two $\ge 25$ cells can ever share a region!).
- **Impact**: Proved **0 surviving partition pairs** for $h' + v' \le 16$, rigorously establishing **$K \ge 17$**. Follow-up order-independent MILPs ([`lb_prove_v2.py`](scripts/lb/lb_prove_v2.py)–[`lb_prove_v7_sym.py`](scripts/lb/lb_prove_v7_sym.py), [`pilot_lb_v8.py`](scripts/lb/pilot_lb_v8.py)), outer-border branching ([`lb_prove_k18_stage1.py`](scripts/lb/lb_prove_k18_stage1.py)), and exact 1-side-fixed row-slot LP/MIP ([`lb_prove_k18_stage2_rows.py`](scripts/lb/lb_prove_k18_stage2_rows.py)) narrowed $h' + v' = 17$ from $5.6 \times 10^{14}$ ordered grids down to **550** unresolved unordered pairs (**`7×12`: 0 — 100% proven impossible**, `8×11`: 87, `9×10`: 463).

### 10. Dedicated `12×11` & `13×10` Exact `0H + 0V` Zero-Split SAT + Split-Penalized GPU v4 Campaign
- **Idea** ([`scripts/sat_gpu/zs00_sat_solver.py`](scripts/sat_gpu/zs00_sat_solver.py), [`scripts/sat_gpu/zs00_gpu_engine.py`](scripts/sat_gpu/zs00_gpu_engine.py), `zs00_block1`–`zs00_block3`): On any `12×11` or `13×10` induced grid, $h' + v' = (H-1) + (W-1) = 21$, so **$K = 21$ is mathematically equivalent to `0H + 0V` zero splits**. Enforcing monotone prefix/suffix zero-split clauses directly on all 21 gridlines eliminates the `17,000`-variable Sinz cardinality counter completely (`~480` auxiliary vars total), accelerating CaDiCaL 3.1.0 by **~1000×** (solving `free = 39–43` shapes in `0.06–0.79s` and full-board `mode = 2` 2-area cubes in `~12s/grid` on 32 cores!). Paired with a dedicated GPU engine adding an explicit local interior-split penalty GEMM + exact end-of-sweep `h_splits + v_splits`.
- **Results & Learnings (`~3.3h` sequential 3-block campaign on Radeon 8060S + 32 cores)**:
  1. **Expanded verified 22-cut champions from `17 → 29` $D_4$-unique solutions** (`6` new from GPU + `6` from recursive sub-rectangle flip closure), including our **first-ever `13H + 9V` (`13×10`, `1H + 0V`) verified 22-cut champions** (`sol22_18_13x10_H13V9_1H0V_04891ddf9efe`, `sol22_19_13x10_H13V9_1H0V_2141ba3d713a`) — breaking the `12H + 10V` monopoly across all 22 prior champions — plus **3 more `13×11` `0H + 0V` zero-split champions** (`4` total) and **2 more `12×11` `1H + 0V` champions** (`4` total).
  2. **27 entire `12×11` & `13×10` top elite grids 100% mathematically PROVEN UNSAT** for `0H + 0V` (`K = 21`) across ALL `mode = 2` (`Rect + L + U + Ferrers + Z + T`, `max_c2_cells = 5`) shapes via full-board 3-stage recursive Cube-and-Conquer (`11` in Block 2 + `16` in Block 3, zero fixed anchors!). On the `13×10` champion grids `sol22_11`, `sol22_12`, `sol22_14`, `96–98.5%` of the entire `mode = 2` search space was proved UNSAT (`101–135` sub-cubes UNSAT, only `2–4` deep sub-cubes unresolved).
  3. **Massive `12×11` & `13×10` coverage**: `738` distinct `12×11`/`13×10` grids searched on GPU (`43` exact `0H+0V` polishes + `18` ultra-deep `B = 8,192 × 800` `mode = 2` runs reaching `ov = 2, sp = 1, C = 21` and `ov = 3, sp = 0, C = 20`), `26,784` exact `0H + 0V` LNS CaDiCaL solves (`26,669` UNSAT), and `106` full-board `mode = 2` cubed grids — `0` `K \le 21` hits.

### 9. Non-Cartesian 2-Chamber (Guillotine-Split) Pure-Euler GPU v3 + CaDiCaL — 24-Hour Campaign
- **Idea** ([`scripts/sat_gpu/two_chamber_engine.py`](scripts/sat_gpu/two_chamber_engine.py), `tc_block1`–`tc_block6`): Decoupled the global Cartesian grid by splitting $35 \times 35$ along one full guillotine seam ($x = S$ or $y = S$) with independent row/column coordinates on each side (`rA != rB`). Exact Planar Euler $K = 48 + \sum r(a) - (|V_{\text{int}}| - \sum \text{dead}_v)$ remains 100% exact by including aligned seam vertices as X-crossing candidates, hitting **10.44M area-moves/s** on the Radeon 8060S.
- **Results & Structural Learnings (24h across `~5,800` 2-chamber grids + `29,056` CaDiCaL solves)**:
  1. **Expanded verified 22-cut champions from `4 → 9` unique solutions**, including a second **`L = 8`, zero-H-split, 41-rectangle** champion (`sol22_5_13x9_0H2V_L8_H18_c1cefb3960a4`, with a clean full `y = 18` guillotine cut) and 4 new `12×10` `1H+1V` solutions (`d40ce85728a7`, `e33bc0cdb5bd`, `8ac125dea6eb`, `f7ebf526943f`).
  2. **Asymmetric `2/3 : 1/3` seam law**: Center `50:50` splits (`S = 15..20`) stalled at `ov = 12..15` (breaking large areas), while asymmetric `2/3 : 1/3` seams (`V24`, `H26`) produced **300+ non-Cartesian `ov = 2, C = 21` near-misses** (with `H_nonCart` beating `H_Cart`: `ov = 2` vs `ov = 3`).
  3. **Self-alignment pressure at `ov = 0, C = 22`**: Remarkably, every `ov = 0, C = 22` solution found inside staggered non-Cartesian 2-chamber grids collapsed back to a compact global induced grid (`12×10` or `13×9`) — aligning cuts across the seam earns `+1` X-crossing (`-1` cut) per aligned line, creating strong Euler pressure toward global line alignment.
  4. **Local rigidity across all 9 champions & 79 `ov = 2` elites**: `21,504` 2-chamber CaDiCaL LNS solves on the 5 new champions (`19,434` UNSAT) + `7,552` conflict-centered repair solves on `79` `ov = 2, C = 21` `H26`/`V24` elites (`6,465` UNSAT) + `58` ultra-deep `B = 8,192 × 2,500`-sweep (`~1.0B` moves/grid) runs all returned `0` `C <= 21` solutions (`38,560` combined CaDiCaL LNS windows across all 9 champions).

### 8. GPU PAWS+PT v3 (2-Area Beam Swaps + Warm-Start + Full `mode=2` + Low-$L$) — 24-Hour $K \le 21$ Campaign
- **Idea** ([`scripts/sat_gpu/gpu_euler_search_v3.py`](scripts/sat_gpu/gpu_euler_search_v3.py), `v3_block1`–`v3_block6`): Upgraded GPU WalkSAT with vectorized **2-area joint beam swaps** (`K = 6`, executing **`>1.0 billion` improving 2-area swaps** across 24h), **`2.6ms` parent-to-child $35 \times 35$ pixel-overlap warm-starting**, full `mode = 2` (`max_c2_cells = 5..6`, up to `22,000` polys) on `13×9`/`13×10`/`14×9`/`12×10`, and dedicated non-Family-F `L_min <= 6` evolution.
- **Results & Quantitative Learnings (24h across `~8,500` grids + `15,746` CaDiCaL solves)**:
  1. **Quadrupled verified 22-cut champions (`1 → 4`) across 3 distinct families** — including **`sol22_2_13x9_0H2V_L8_c41aa60d5966` (`13×9`, `0` H-splits, `X = 34, L = 8`, 41 rectangles)**, the first 22-cut solution to break the $L = 9$ floor (forming `{17, 23, 29}` as pure rectangles!).
  2. **Smashed the `ov = 3` floor down to `ov = 2, C = 21`** (`83` distinct grids across `12×10`, `13×9`, `13×10`, `14×9`, `12×11`, `13×11`, `12×12`, `14×10`). Because $\sum_{a=1}^{49} a = 1225$ is exact, `ov = 1` is mathematically impossible — `ov = 2` is literally 1 uncovered + 1 doubly-covered cell away from $K = 21$.
  3. **`L_min = 4` strictly dominates `C <= 21`**: Across both Family-F and non-Family-F blocks, **100% of `ov = 2, C = 21` grids had `L_min = 4`** (`L=4 → ov=2`, `L=5 → ov=6`, `L=6 → ov=5..8`, `L=7 → ov=10`).
  4. **18-gridline geometries are cell-capacity starved**: Across `1,210` dedicated 18–19 gridline grids, `11×9` and `11×10` capped at `ov = 4`, `12×8` at `ov = 10`, and `10×10` at `ov = 18`, whereas `12×10` / `13×9` / `13×10` / `14×9` (`117–140` cells) consistently reached `ov = 2`.
  5. **All 4 unique 22-cut champions are locally rigid at `C <= 21`**: `17,056` combined 26–35 shape Pure-Euler CaDiCaL LNS windows (`15,001` proven UNSAT, `2,055` UNKNOWN) + `2,688` conflict-centered repair windows on `ov = 2` elites (`1,812` UNSAT) returned `0` SAT. Full-board cold CaDiCaL (0–2 fixed shapes) timed out (`799/802` UNKNOWN in 30–60s).

### 7. GPU-Parallelized Pure-Euler PAWS+PT WalkSAT + CaDiCaL 3.1.0 CDCL Hybrid (`23 → 22 cuts`)
- **Idea** ([`scripts/sat_gpu/gpu_euler_search.py`](scripts/sat_gpu/gpu_euler_search.py), [`scripts/sat_gpu/euler_sat_encoder.py`](scripts/sat_gpu/euler_sat_encoder.py)): Reformulated the Exact-{1..49} Cover + Exact Planar Euler Cut Cap ($48 + \sum_a r(a) - X \le C$) into two tightly coupled engines with **zero split-line restrictions**:
  1. **AMD Radeon 8060S GPU PAWS+PT WalkSAT** (ROCm 7.2 PyTorch): Evaluates all candidate placements of an area across `4,096` parallel-tempering replicas in **two single GEMMs** (`delta_ov = sign_w @ C_sub.T`, `delta_dead = alive_mask @ D_sub.T`) with PAWS dynamic cell weights and zero per-step CPU sync, achieving **10.26 million area-moves/sec** (~50× faster grid scoring than HiGHS EMD!).
  2. **Ultra-Compact Pure-Euler SAT / CaDiCaL 3.1.0 Window & LNS Driver**: Area-grouped reflex indicators (`b1/b2`) + exact partial-fixing active X-crossing tracking (`--modelalllits=true`), proving SAT/UNSAT on 27–35 free-shape Pure-Euler windows in **0.02–5.0s** across 32 CPU cores.
- **Impact**: In an 8-hour sequential GPU + 32-core SAT campaign (`Blocks A–D`, ~4,600+ grids evaluated on GPU + 15,900+ CaDiCaL window solves):
  - **Broke the 23-cut record down to $K \le 22$ (`12H + 10V`)** on `12×9` (`r = [1,3,1,4,7,2,3,5,4,1,2,2]`, `c = [2,3,1,7,6,5,4,5,2]`, `X = 35, T = 12, L = 9`, `1H + 2V` splits, hash `ca36247c73c1`) — a topology with *both* an H-split and V-splits that every prior zero-split search excluded by construction!
  - Proved local rigidity of the `12×9` 22-cut champion at `C <= 21` across **4,767** 27–35 shape Pure-Euler LNS windows in CaDiCaL, and identified diverse `12×9`, `12×10`, and `13×9` grids reaching `ov = 3` at `C = 20..21`.

### 6. Direct HiGHS 1.12 Engine + Exact Planar Euler & Reflex-Corner MILP Formulations (`LP 13.96 → 20.00`)
- **Bugs fixed** ([`src/highs_direct.py`](src/highs_direct.py)):
  1. **2,184-thread oversubscription**: OpenBLAS (`63` threads) + `scipy.optimize.milp` (`15` HiGHS threads) × `28` workers thrashed 32 cores; fixed via `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` + direct `scipy.optimize._highspy._core._Highs` with `threads=1`.
  2. **Feasibility jitter-noise hang**: Removed random objective jitter on feasibility solves, added native `random_seed`, `mip_detect_symmetry=True`, partial MIP warm-starts (`setSolution`), `mip_abs_gap=0.99`, and `kCallbackMipImprovingSolution` instant capture/interrupt.
- **Tighter MILP formulations** (benchmarked live on 23-cut `12×10`, `n_p = 3,966`):
  - Baseline `s_e >= cut_e - cut_{e-1}`: root LP = **`13.9557`**.
  - **Pure Planar Euler MILP** (zero `cut_e`, zero `s_e`; minimize $48 + \sum_p r(p)x_p - \sum_v x_v$ with tight 4-corner bounds $x_v \le q_c(v)$): **15% fewer nonzeros**, root LP = **`18.7341` (+4.78 cuts)**.
  - **Flow + Reflex-Corner Start/End Cuts + Active-Line `y_l`**: root LP = **`18.9099`** (and **`20.0000`** with active-line lower bounds — closing **67% of the root LP gap**).

### 7. Fixing Silent L-Shape Truncation & Exact Zero-Split Polyomino Classification
- **Bug fixed** ([`src/fast_enum_zs.cpp`](src/fast_enum_zs.cpp)): Legacy `fast_enum_rl.cpp` pruned L-shapes with `box > max_a + 64` (`113`) and `max_l_span = 7`, silently deleting ~1,000 valid thin-arm border L-shapes on `12×10`. Replaced with the exact arm-minimum lower bound.
- **Exact C2 Dichotomy**: Proved `T`-shapes and compact `2×3`/`3×2` `Z`-shapes *always* force $\ge +1$ split line, whereas **Unbounded-L**, **U/C-shapes**, **Ferrers staircases**, and **Tall $3\times 3+$ Z-chairs** are **100% zero-split compatible** (`ZS_Pool`), boosting prime realizations by `+54%–90%` with only ~305 extra columns on `12×10`.

### 8. Hard-Cut (`<= 21, 22`) 1D-EMD Soft-Area MILP + Direct Exact-22 Oracle + Families G & H
- **Hard-Cut EMD** ([`scripts/ub_v2/emd_repair.py`](scripts/ub_v2/emd_repair.py), [`block8_evo_emd_factory.py`](scripts/ub_v2/block8_evo_emd_factory.py)): Locked $C \le 22$ (or $C \le 21$) as a HARD Pure-Euler constraint and minimized exact linear 1D Earth Mover's Distance $\sum_{k=1}^{49} |a_{(k)} - k|$ (110 continuous flow vars). Evolving `(r, c)` directly under this fitness produced **79+ unique `EMD = 2` topologies** (47/49 exact!) across `11×9`, `12×9`, `11×10`, `12×10`, and `13×9` — including a **21-cut `13×9` topology at `EMD = 2`**.
- **Direct Exact `{1..49}` Pure-Euler `C <= 22` Oracle** ([`block9_exact22_parallel.py`](scripts/ub_v2/block9_exact22_parallel.py), [`block10_exact22_mass_sweep.py`](scripts/ub_v2/block10_exact22_mass_sweep.py)): Dropping EMD flow vars turned `11×9` (`1–3s`), `12×9` (`3–30s`), and `11×10` (`18–20s`) into a fast exact oracle, enabling an unbiased sweep of **24,799 diverse grids** (`4,353` LP-feasible, `978` proven infeasible at $\le 22$).
- **Unconstrained Pure-Euler New-Family Factory** ([`block11_new_family_factory.py`](scripts/ub_v2/block11_new_family_factory.py)): Screened **24,142 grids** (`3,613` feasible solutions) and discovered **Family G** (`11×11`, 25 cuts, `X=32, L=9`) and **Family H** (`13×9`, 25 cuts, **`X=30, L=7`** — 2 fewer reflex corners than Family F).

---

## Everything Tried That Did *Not* Break 23 (Negative Results & Lessons Learned)

Documented here so distributed contributors do not repeat dead ends:

| Approach | Scripts | What Happened / Why It Stalled |
|---|---|---|
| **Fixed-Grid Champion-A Surgical Windows** (`Band 4+5`, `Band 3+4+5`, `12×9` zero-split, even with `General_Pool` T/Z/U/Ferrers) | [`pilot_championA.py`](scripts/ub_v2/pilot_championA.py) | **Proven `kInfeasible` at $\le 22$** in `0.2–55s`. Champion A's fixed `(r, c)` is a deep local optimum. |
| **All 40 Top Family-F `EMD = 2` Grids with 6-Cell C2 Shapes** (`4×8`-thread Parallel HiGHS) | [`block6_parallel_highs_emd0.py`](scripts/ub_v2/block6_parallel_highs_emd0.py), [`block9_exact22_parallel.py`](scripts/ub_v2/block9_exact22_parallel.py) | **All 40 proven `kInfeasible` at $\le 22$** (even with `max_c2_cells = 6`), and two proven `EMD = 2` optimal. Family F's column algebra `[2,3,7,1,6,5,4,5,2]` hits an arithmetic wall at `EMD = 2`. |
| **Prime-Double 6-Cut & 8-Cut Border Shells + Tiny `7×7`–`9×9` Cores** | [`pilot_shells.py`](scripts/ub_v2/pilot_shells.py) | Screened `4,398` anti-duplicated cores; only `1` passed Euler LP (`16.64 > 16.0` on `9×9`). Shell pokes + stripped small areas over-constrain the small inner core. |
| **Asymmetric Zero-Duplicate Staircase Core `(1,7,8,9,10)×(1..6)` + Decoupled Remainder** | [`staircase_core_solver.py`](scripts/ub_v2/staircase_core_solver.py) | Locked 26 distinct rects in 10 cuts (`X=18`), leaving 23 areas (heavy in primes `11..47`) in a 694-area L-shaped remainder; 40m on 32 cores found `0` hits at $\le 22$. |
| **Vertical & Horizontal 2-Chamber Decoupled Guillotines** (`K = 21..22`, zero-split) | [`staircase_decoupled.py`](scripts/ub_v2/staircase_decoupled.py), [`block7_decoupled_band5_and_h2cham.py`](scripts/ub_v2/block7_decoupled_band5_and_h2cham.py) | High LP pass rate (~15–26%: ~83,000 tested, ~15,300 LP-ok), but `0` integer hits in 8–25s MIP per chamber pair. |
| **Non-Cartesian Single-Segment Sliding on `EMD = 4..6` Topologies** | [`noncart_seg_polish.py`](scripts/ub_v2/noncart_seg_polish.py) | Sliding walls of length $L \ge 2$ changes areas by $\pm L$, whereas `EMD = 2..4` requires $\pm 1$ transfers. |
| **Pure Blind C++ Simulated Annealing** (trying to hit `area_err == 0` directly) | *(abandoned in v1)* | Cannot navigate the exact `{1..49}` combinatorial constraint without MILP/DLX repair. |
| **C++20 Bitset Algorithm X (`libalgx_euler.so`) on Full 49-Region Boards** | [`src/algx_euler.cpp`](src/algx_euler.cpp), [`algx_sweeper.py`](scripts/ub_v2/algx_sweeper.py) | Ran at ~16k nodes/s/core (MRV scan bottleneck over 49 areas × 130 cells) and lacked CDCL conflict learning on full boards; HiGHS Pure-Euler exact oracle proved much faster (`1–30s`). |
| **1-Side-Fixed Row-Slot Relaxation for $K \ge 18$** (`8×11` & `9×10`) | [`lb_prove_k18_stage1.py`](scripts/lb/lb_prove_k18_stage1.py), [`lb_prove_k18_stage2_rows.py`](scripts/lb/lb_prove_k18_stage2_rows.py) | **Proved all `7×12` impossible** (`0` survivors in 52s) and cut `8×11` from `178 → 87` pairs (`5.46M` checks in 8h on 32 cores), **but** `41,183` of the `142,000` surviving `8×11` tuples are genuinely `feas` in the 1-side-fixed relaxation. Closing the remaining 87 `8×11` + 463 `9×10` pairs requires tighter 2D-coupled / CDCL constraints rather than 1-side relaxation alone. |

---

## Verified Solution Archive

### All 8 Distinct Verified 23-Cut Solutions ([`solutions/23_cuts/`](solutions/23_cuts/))
All 8 share `40 rectangles + 9 L-shapes` (`{17,23,29,31,37,41,43,46,47}`), `X = 34`, `L = 9`, `0` holes, `3`-colorable, `c = [2, 3, 1, 6, 1, 6, 5, 4, 5, 2]`:

| # | File | Grid | Splits (`H+V`) | Row Vector `r` | Local Variant |
|---|---|---|---|---|---|
| 1 | `sol23_1_12x10_1H2V_x6_y33.json` | `12×10` | `1H + 2V` | `[1,3,1,4,7,2,3,5,4,2,1,2]` | `y=21` split, `x=6` stub, `y=33` |
| 2 | `sol23_2_12x10_1H2V_x12_y34.json` | `12×10` | `1H + 2V` | `[1,3,1,4,7,2,3,5,4,2,2,1]` | `y=21` split, `x=12` stub, `y=34` |
| 3 | `sol23_3_12x10_1H2V_x12_y33.json` | `12×10` | `1H + 2V` | `[1,3,1,4,7,2,3,5,4,2,1,2]` | `y=21` split, `x=12` stub, `y=33` |
| 4 | `sol23_4_12x10_1H2V_x6_y34.json` | `12×10` | `1H + 2V` | `[1,3,1,4,7,2,3,5,4,2,2,1]` | `y=21` split, `x=6` stub, `y=34` |
| 5 | `sol23_5_13x10_0H2V_x12_y33.json` | `13×10` | **`0H` + `2V`** | `[1,3,1,4,7,2,3,2,3,4,2,1,2]` | `y=23` stub, `x=12` stub, `y=33` |
| 6 | `sol23_6_13x10_0H2V_x6_y33.json` | `13×10` | **`0H` + `2V`** | `[1,3,1,4,7,2,3,2,3,4,2,1,2]` | `y=23` stub, `x=6` stub, `y=33` |
| 7 | `sol23_7_13x10_0H2V_x6_y34.json` | `13×10` | **`0H` + `2V`** | `[1,3,1,4,7,2,3,2,3,4,2,2,1]` | `y=23` stub, `x=6` stub, `y=34` |
| 8 | `sol23_8_13x10_0H2V_x12_y34.json` | `13×10` | **`0H` + `2V`** | `[1,3,1,4,7,2,3,2,3,4,2,2,1]` | `y=23` stub, `x=12` stub, `y=34` |

### All 8 Independent 25-Cut Topology Families ([`solutions/25_cuts_families/`](solutions/25_cuts_families/))
- **Family A** (`famA_25_12x10_H15_V10.json`, `famA2_25_12x10_H16_V9_zeroVsplit.json`): `12×10`, achieved `0` V-splits (`16H+9V`).
- **Family B** (`famB_25_9x13_H11_V14.json`): `9×13`, `11H+14V`.
- **Family C** (`famC_25_12x10_H12_V13_dblpeak.json`): `12×10` double-peak, 1 H-split.
- **Family D** (`famD_25_H13_V12.json`): `11×10` (`base=19`), lowest interior edge length (`497`).
- **Family E** (`famE_25_H14_V11.json`): `12×11` / `12×12` (`0` V-splits, `L=7..8`).
- **Family F** (`famF_25_12x9_H13_V12.json`): `12×9` (`base=19`) — the family that descended `25 → 24 → 23`.
- **Family G** (`famG_25_11x11_H13_V12.json`): `11×11` (`base=20`, `X=32, L=9`), discovered via Pure-Euler factory.
- **Family H** (`famH_25_13x9_H12_V13_L7.json`): `13×9` (`X=30`, **`L=7`**), discovered via Pure-Euler factory.

---

## Repository Structure & Quick Start

```
.
├── README.md                  # This document
├── Makefile                   # Builds C++20 libraries & verifies all committed solutions
├── src/                       # Core C++20 & Python libraries (HiGHS 1.12 direct, Pure Euler, enumerators, verifier)
├── scripts/
│   ├── ub_v2/                 # v2 16-hour campaign search scripts (EMD, Exact-22 sweep, ALNS, 2-chamber, staircase)
│   ├── ub_v1/                 # v1 8-hour campaign scripts that reached 23 cuts
│   └── lb/                    # Lower-bound proof suite (K >= 17 proof + K >= 18 filters)
├── solutions/
│   ├── 23_cuts/               # All 8 verified 23-cut JSONs
│   ├── 24_cuts/               # All 9 verified 24-cut JSONs
│   ├── 25_cuts_families/      # Representative verified 25-cut JSONs for Families A-H
│   ├── low_emd_21_22/         # 79 unique EMD=2 (and c<=21 EMD=4) near-miss topologies
│   └── lb_survivors/          # h'+v'=17 survivor partition lists (710 -> 681 -> 672)
└── images/                    # Rendered PNGs of all 8 verified 23-cut solutions
```

### Build & Verify

Requirements: `g++` (C++20), Python 3.10+, `numpy`, `scipy >= 1.14` (bundles HiGHS 1.12), `matplotlib` (for PNG rendering).

```bash
# 1. Compile C++20 polyomino enumerator & bitset Algorithm X
make

# 2. Independently verify every committed 23-, 24-, and 25-cut solution on the full 35x35 grid
make verify

# 3. Reproduce the K >= 17 lower-bound proof (~10-30s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 scripts/lb/lb_prove.py
```

> **Important Threading Note**: Always export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` when running multi-process Python workers with HiGHS to avoid severe thread oversubscription.

---

## Most Promising Directions for Distributed Search

If distributing compute across many machines to push **UB `< 23`** or **LB `>= 18`**:

1. **Massive Distributed Pure-Euler Exact-22 Oracle (`scripts/ub_v2/block10_exact22_mass_sweep.py`)**:
   - On `11×9`, `12×9`, and `11×10` grids, Direct Exact `{1..49}` Pure-Euler `C <= 22` feasibility is a **1–30s exact oracle** (`~17%` LP pass rate). Embarrassingly parallel across thousands of CPU-hours with zero coordination needed, especially targeting **non-Family-F** grids with `L <= 6` and semiprime band-sums `{5,8,9,11,13,17,19,23}`.
2. **SAT / CDCL Encoding of Pure Euler (`K <= 22`) on `11×9` / `12×9` / `11×10`**:
   - Our Pure-Euler constraint $\sum x_v - \sum r(p)x_p \ge 26$ needs zero `cut_e`/`s_e` variables (`~6,000` vars, `~40,000` clauses). Plugging this into a modern parallel CDCL solver (CaDiCaL / Kissat / Mallob) should be much faster than MIP on the `77%` of LP-feasible grids where HiGHS timed out.
3. **Root Column Generation (Price-and-Branch) for Arbitrary Non-L Polyominoes**:
   - Every solver so far capped C2 shapes at `5–6` macro-cells and `reflex <= 2`. Pricing arbitrary 7–12 cell shapes via HiGHS LP duals (`row_dual`) would test whether an irregular 7+ cell shape unlocks 22 cuts on our `EMD = 2` grids.
4. **Non-Cartesian Dual-Planar-Face Merging**:
   - Start from a 23-cut skeleton (only 49 faces, not 130 Cartesian cells), insert 2–4 *local* cutting segments (`M ≈ 55–75` elementary planar faces), and solve Pure Euler MILP directly on the planar dual graph $G^*$ to access staggered T-junctions impossible on compact Cartesian grids.
5. **Finishing the Proven Lower Bound $K \ge 18$**:
   - Only **550** unordered partition pairs survive at $h' + v' = 17$ ([`solutions/lb_survivors/surv_17_remaining_550.json`](solutions/lb_survivors/surv_17_remaining_550.json)): **`7×12` is already 100% closed (0 pairs)**, leaving `8×11` (87 pairs) and `9×10` (463 pairs). Because 1-side-fixed relaxations still admit fake `feas` solutions (`41,183` on `8×11`), closing the remaining 550 pairs requires a tighter **2D-coupled / CDCL** obstruction (forbidding disconnected `z_T` cell bags and enforcing 2D column-slot alignment) distributed across those 550 independent pairs.
