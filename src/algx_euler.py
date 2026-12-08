"""Python wrapper for libalgx_euler.so (C++20 192-bit Bitset MRV Algorithm X + O(1) Euler/ZS pruning)."""
import ctypes
import os
import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libalgx_euler.so")
_lib = ctypes.CDLL(_LIB_PATH)
_lib.solve_algx_euler_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_int),
]
_lib.solve_algx_euler_c.restype = ctypes.c_int


def solve_algx_euler(
    H, W, polys, target_areas, target_cuts,
    zs_h_lines=None, zs_v_lines=None, max_nodes=5_000_000,
):
    """
    polys: list of (cells_tuple, area, reflex)
    Returns (status, chosen_indices, nodes):
      status = 1 (SOLVED), 0 (PROVEN INFEASIBLE), -1 (NODE LIMIT)
    """
    target_areas = list(target_areas)
    a2i = {a: i for i, a in enumerate(target_areas)}
    n_areas = len(target_areas)
    n_p = len(polys)
    if n_p == 0:
        return 0, [], 0

    offsets = np.empty(n_p + 1, dtype=np.int32)
    a_idx = np.empty(n_p, dtype=np.int32)
    ref = np.empty(n_p, dtype=np.int32)
    tot_c = sum(len(cl) for cl, _, _ in polys)
    cells_flat = np.empty(tot_c, dtype=np.int32)

    pos = 0
    for k, (cl, ar, rx) in enumerate(polys):
        offsets[k] = pos
        a_idx[k] = a2i[ar]
        ref[k] = rx
        for c in cl:
            cells_flat[pos] = c
            pos += 1
    offsets[n_p] = pos

    zs_h_mask = 0
    if zs_h_lines:
        for i in zs_h_lines:
            zs_h_mask |= (1 << int(i))
    zs_v_mask = 0
    if zs_v_lines:
        for j in zs_v_lines:
            zs_v_mask |= (1 << int(j))

    out_nodes = ctypes.c_uint64(0)
    out_chosen = np.empty(n_areas, dtype=np.int32)
    st = _lib.solve_algx_euler_c(
        int(H), int(W), int(n_areas), int(target_cuts),
        ctypes.c_uint32(zs_h_mask), ctypes.c_uint32(zs_v_mask),
        int(n_p),
        cells_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        a_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ref.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_uint64(max_nodes),
        ctypes.byref(out_nodes),
        out_chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    chosen = out_chosen.tolist() if st == 1 else []
    return int(st), chosen, int(out_nodes.value)


if __name__ == "__main__":
    import json, time
    from fast_enum_zs import enumerate_polys_zs
    from verify_grid import polys_to_grid35, verify_grid35

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, "pool_famF", "elite_23_H12_V11_07173021cb22.json")
    with open(p) as f:
        d = json.load(f)
    H, W, r, c = d["H"], d["W"], d["r"], d["c"]
    polys = enumerate_polys_zs(H, W, r, c, mode=0)
    t0 = time.time()
    # Benchmark node rate on 13x10 with zsH=all, zsV=all except x=12 & x=24, target<=23!
    st, ch, nodes = solve_algx_euler(
        H, W, polys, list(range(1, 50)), target_cuts=23,
        zs_h_lines=set(range(H - 1)), zs_v_lines=set(range(W - 1)) - {4, 6},
        max_nodes=2_000_000,
    )
    dt = time.time() - t0
    print(f"AlgX benchmark: st={st}, nodes={nodes:,} in {dt:.2f}s ({nodes/max(dt,1e-6):,.0f} nodes/s)")
    if st == 1:
        ver = verify_grid35(polys_to_grid35(H, W, r, c, [(polys[k][0], polys[k][1]) for k in ch]))
        print("AlgX verified:", ver)
