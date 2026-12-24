# quiver

HNSW vector search in C++20 with four deletion-maintenance policies under one code base, and a
benchmark that asks what happens to a graph index when its data keeps changing.

**Paper:** [Deletes Are Not Free: Maintaining HNSW Graph Indexes Under Continuous Churn](paper/quiver.pdf)

## Findings

A 100k-vector live window is replaced twice over (20 rounds, 10% deleted and 10% inserted per round),
on GloVe-25, SIFT-128 and a drifting synthetic stream, with 5 seeds each. The metric is single-thread
throughput at matched recall, relative to a fresh rebuild of the same live set.

| Uniform deletions, after 20 rounds | GloVe-25 | SIFT-128 | memory | maintenance / round (SIFT) |
|---|---|---|---|---|
| Tombstone | 0.41 | 0.54 | 3.0x | 3.8 s |
| Tombstone, new points avoid tombstones | 0.34 | 0.46 | 3.0x | 6.8 s |
| Slot reuse (hnswlib `replace_deleted`) | 0.60 | 0.64 | 1.0x | 3.3 s |
| **Batch repair** (FreshDiskANN-style, every layer) | **0.87** | **0.96** | 1.0x | 3.4 s |
| Rebuild every round | 1.00 | 1.00 | 1.0x | 22.0 s |

Throughput is measured at recall@10 = 0.90 relative to the rebuild.

- Tombstones keep getting slower and keep growing. Recall at a fixed `ef` *rises* at the same time,
  which is why fixed-`ef` recall is the wrong metric for this.
- Keeping new points away from tombstones makes things worse, in every seed.
- Slot reuse leaves up to 111 of 100k points unreachable.
- Batch repair wins against tombstones in 5 of 5 seeds on every dataset with uniform deletions.
  It costs about as much per round as inserting into the tombstone graph, and 6–7x less than a
  rebuild.
- Throughput loss tracks the fraction of live edges that point at tombstones (Spearman ρ from
  −0.46 to −0.75). With sliding-window deletions on SIFT that fraction drops back to 0.01, and
  throughput recovers.
- On strongly clustered data, local repair is not enough: it leaves 0.4% of points unreachable.

Static performance (full datasets, M=16, efC=200, 1 search thread):

| | GloVe-25 QPS@0.95 | SIFT-128 QPS@0.95 | build (4 threads) |
|---|---|---|---|
| quiver | 13,353 | 7,959 | 89 s / 122 s |
| faiss `IndexHNSWFlat` | 12,455 | 8,308 | 119 s / 147 s |
| hnswlib | 8,658 | 8,046 | 117 s / 132 s |

## Library

Header-only (`include/quiver/`): AVX2/FMA kernels with a scalar fallback, L2 / inner product / cosine,
thread-safe insertion, `mark_deleted`, `consolidate()` (batch repair), and diagnostics:

- unreachable live points;
- dead-edge fraction;
- self-recall;
- memory.

```cpp
#include <quiver/hnsw.hpp>
quiver::HnswConfig cfg;                    // M = 16, ef_construction = 200, policy = Tombstone
quiver::HnswIndex idx(dim, capacity, quiver::Metric::Cosine, cfg);
idx.add_batch(data, labels, n, /*threads=*/8);
idx.mark_deleted(42);
idx.consolidate(/*threads=*/8);            // repair neighbourhoods, free the deleted slots
auto hits = idx.search(query, /*k=*/10, /*ef=*/64);   // (distance, label) pairs
```

There is also a C ABI (`quiver_c.h`) and a ctypes Python binding (`python/quiver`, finds the
library in `build/` or `$QUIVER_LIB_DIR`).

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build      # C++ tests
pytest tests                # Python binding
```

Options: `-DQUIVER_NATIVE=ON` (`-march=native`), `-DQUIVER_PORTABLE_SCALAR=ON` (no SIMD). CI builds on
Linux (GCC) and Windows (MSVC).

## Reproduce

```bash
pip install numpy h5py pandas pyarrow matplotlib scipy
python scripts/prep_data.py --out data                 # GloVe-25, SIFT-128 (ann-benchmarks), Synth-64
./build/bench_churn --data data/sift128-stream.fbin --dataset sift128 --metric l2 \
  --regime random --policy consolidate --seed 0 --window 100000 --rounds 20 --frac 0.1 \
  --threads 4 --maint-threads 1 --out results/churn/churn-sift128-random-s0.jsonl
python scripts/analyze.py --churn "results/churn/churn-*.jsonl" --static results/static.jsonl
```

The full grid (3 datasets × 2 regimes × 5 seeds × 5 policies, plus the static comparison with faiss
and hnswlib) is in `.github/workflows/experiments.yml`. The raw per-round results used in the paper
are in `results/`.

## Layout

```
include/quiver/   hnsw.hpp (index, policies, repair, diagnostics), distance.hpp, flat.hpp (exact kNN, fbin I/O)
src/, python/     C ABI and Python binding
tools/            bench_churn (churn experiment), bench_static (static sweep)
scripts/          prep_data.py, baseline_static.py (faiss/hnswlib), analyze.py (tables and figures)
paper/            LaTeX source, figures, tables, PDF
```

## License

MIT © Meriem Benalia
