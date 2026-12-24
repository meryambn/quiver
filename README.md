# quiver

HNSW vector search in C++20 with explicit deletion-maintenance strategies, and a benchmark that asks
what happens to a graph index when its data keeps changing.

Work in progress: results and paper are being produced by the `experiments` workflow.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build
```
