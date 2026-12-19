CXX := g++
CXXFLAGS := -O3 -march=native -shared -fPIC -std=c++20
PYTHON ?= python3

.PHONY: all clean verify test

all: src/libfast_enum_zs.so src/libalgx_euler.so src/libcomplete_enum.so

src/libfast_enum_zs.so: src/fast_enum_zs.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

src/libalgx_euler.so: src/algx_euler.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

src/libcomplete_enum.so: scripts/exact_k20/complete_enum.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

verify:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:$$PYTHONPATH $(PYTHON) -c "import glob, json; from verify_grid import polys_to_grid35, verify_grid35; fs = sorted(glob.glob('solutions/20_cuts/*.json') + glob.glob('solutions/21_cuts/*.json') + glob.glob('solutions/22_cuts/*.json') + glob.glob('solutions/23_cuts/*.json') + glob.glob('solutions/24_cuts/*.json') + glob.glob('solutions/25_cuts_families/*.json')); res = [(fp, json.load(open(fp))) for fp in fs]; vs = [(fp, d['cuts'], verify_grid35(polys_to_grid35(d['H'], d['W'], d['r'], d['c'], d['polys']))) for fp, d in res]; bad = [(fp, c, v) for fp, c, v in vs if not (v['ok'] and v['cuts'] == c)]; assert not bad, f'FAIL: {bad[:3]}'; print(f'Verified {len(vs)}/{len(fs)} solutions cleanly on full 35x35 grid!')"

test: all verify
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:$$PYTHONPATH $(PYTHON) scripts/test_ext_k20_regression.py

clean:
	rm -f src/*.so
