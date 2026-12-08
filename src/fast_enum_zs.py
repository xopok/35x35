"""Python wrapper for fast_enum_zs.so (fixed unbounded-L + ZS_Pool + General_Pool + exact reflex count)."""
import ctypes
import os
import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfast_enum_zs.so")
_lib = ctypes.CDLL(_LIB_PATH)
_lib.enumerate_polys_zs_c.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
_lib.enumerate_polys_zs_c.restype = ctypes.c_int

_MAX_POLYS = 120000
_MAX_CELLS = 1200000
_out_cells = np.empty(_MAX_CELLS, dtype=np.int32)
_out_offsets = np.empty(_MAX_POLYS + 1, dtype=np.int32)
_out_areas = np.empty(_MAX_POLYS, dtype=np.int32)
_out_reflex = np.empty(_MAX_POLYS, dtype=np.int32)


def enumerate_polys_zs(
    H, W, r, c,
    free_cells=None,
    free_areas=None,
    mode=1,            # 0=Rect+UnboundedL, 1=ZS_Pool (Rect+L+U+Ferrers+TallZ), 2=General_Pool (+T+2x3Z)
    max_l_span=20,
    max_c2_cells=5,
    max_area_val=49,
):
    """Return list of (cells_tuple, area, reflex_count)."""
    r_arr = np.ascontiguousarray(r, dtype=np.int32)
    c_arr = np.ascontiguousarray(c, dtype=np.int32)
    fmask = np.zeros(H * W, dtype=np.uint8)
    if free_cells is None:
        fmask[:] = 1
    else:
        for cl in free_cells:
            fmask[int(cl)] = 1

    amask = np.zeros(max_area_val + 1, dtype=np.uint8)
    if free_areas is None:
        amask[1:max_area_val + 1] = 1
    else:
        for a in free_areas:
            if 1 <= a <= max_area_val:
                amask[int(a)] = 1

    cnt = _lib.enumerate_polys_zs_c(
        int(H), int(W),
        r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        fmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        amask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(max_area_val),
        int(mode), int(max_l_span), int(max_c2_cells),
        _out_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _MAX_CELLS,
        _out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _out_areas.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _out_reflex.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        _MAX_POLYS,
    )
    oo = _out_offsets[:cnt + 1].tolist()
    oc = _out_cells[:oo[-1]].tolist()
    oa = _out_areas[:cnt].tolist()
    orx = _out_reflex[:cnt].tolist()
    return [(tuple(oc[oo[k]:oo[k + 1]]), oa[k], orx[k]) for k in range(cnt)]


if __name__ == "__main__":
    import json, time
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "pool_famF", "elite_23_H12_V11_10564f8f58d8.json")
    with open(p) as f:
        d = json.load(f)
    for m, name in [(0, "Rect+UnboundedL"), (1, "ZS_Pool"), (2, "General_Pool")]:
        t0 = time.time()
        ps = enumerate_polys_zs(d["H"], d["W"], d["r"], d["c"], mode=m, max_c2_cells=5)
        dt = (time.time() - t0) * 1000
        r0 = sum(1 for _, _, rx in ps if rx == 0)
        r1 = sum(1 for _, _, rx in ps if rx == 1)
        r2 = sum(1 for _, _, rx in ps if rx == 2)
        print(f"mode={m} ({name:15s}): {len(ps):5d} polys (Rect={r0}, L={r1}, C2={r2}) in {dt:.1f} ms")
