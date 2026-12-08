import ctypes
import os
import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast_enum.so")
_lib = ctypes.CDLL(_LIB_PATH)
_lib.enumerate_free_polys_c.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
_lib.enumerate_free_polys_c.restype = ctypes.c_int

_MAX_POLYS = 40000
_MAX_CELLS = 400000
_out_cells = np.empty(_MAX_CELLS, dtype=np.int32)
_out_offsets = np.empty(_MAX_POLYS + 1, dtype=np.int32)
_out_areas = np.empty(_MAX_POLYS, dtype=np.int32)


def enumerate_free_polys_fast(H, W, r, c, free_cells_set, free_areas_set,
                              max_poly_size=5, max_l_span=7, max_polys_keep=18000):
    r_arr = np.ascontiguousarray(r, dtype=np.int32)
    c_arr = np.ascontiguousarray(c, dtype=np.int32)
    fmask = np.zeros(H * W, dtype=np.uint8)
    for cl in free_cells_set:
        fmask[cl] = 1
    amask = np.zeros(50, dtype=np.uint8)
    for a in free_areas_set:
        if 1 <= a <= 49:
            amask[a] = 1

    cnt = _lib.enumerate_free_polys_c(
        H, W,
        r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        fmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        amask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(max_poly_size), int(max_l_span), int(min(max_polys_keep, _MAX_POLYS)),
        _out_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _MAX_CELLS,
        _out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _out_areas.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _MAX_POLYS,
    )
    polys = []
    oo = _out_offsets[:cnt + 1].tolist()
    oc = _out_cells[:oo[-1]].tolist()
    oa = _out_areas[:cnt].tolist()
    for k in range(cnt):
        polys.append((tuple(oc[oo[k]:oo[k + 1]]), oa[k]))
    return polys


if __name__ == "__main__":
    import time
    from refine_35x35 import json_to_grid35, extract_coords, enumerate_free_polys

    grid = json_to_grid35("bh_sol_25_c13.json")
    ys, xs = extract_coords(grid)
    H, W = len(ys) - 1, len(xs) - 1
    r = [ys[i + 1] - ys[i] for i in range(H)]
    c = [xs[j + 1] - xs[j] for j in range(W)]
    free_areas = set(range(1, 26))
    free_cells = {i * W + j for i in range(H) for j in range(W) if int(grid[ys[i], xs[j]]) in free_areas}

    t0 = time.time()
    p_py = enumerate_free_polys(H, W, r, c, free_cells, free_areas, max_poly_size=5)
    t_py = time.time() - t0

    t0 = time.time()
    p_c = enumerate_free_polys_fast(H, W, r, c, free_cells, free_areas, max_poly_size=5, max_l_span=6, max_polys_keep=30000)
    t_c = time.time() - t0

    s_py = set(p_py)
    s_c = set(p_c)
    print(f"Python: {len(s_py)} polys in {t_py*1000:.2f} ms")
    print(f"C++:    {len(s_c)} polys in {t_c*1000:.2f} ms (speedup: {t_py/max(t_c,1e-9):.1f}x)")
    print(f"In Py but not C++: {len(s_py - s_c)}")
    print(f"In C++ but not Py: {len(s_c - s_py)} (expected >=0 because 2-strip allows 10 cells vs 9 & larger L box)")
    assert len(s_py - s_c) == 0, f"MISSING POLYS: {list(s_py - s_c)[:5]}"
    print("EXACTNESS TEST PASSED 100%!")
