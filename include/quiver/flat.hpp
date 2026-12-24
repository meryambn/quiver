// Exact k-NN by brute force (ground truth and the "flat" baseline), plus .fbin I/O.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "quiver/distance.hpp"
#include "quiver/hnsw.hpp"

namespace quiver {

/// Exact top-k for each query over the rows listed in `rows` of `base` (row-major, dim d).
/// Returns, per query, row ids sorted by distance. For cosine, base and queries must be normalised.
inline std::vector<std::vector<uint32_t>> exact_knn(const float* base, const std::vector<uint32_t>& rows,
                                                    const float* queries, std::size_t nq, std::size_t d,
                                                    std::size_t k, Metric m, int threads) {
  std::vector<std::vector<uint32_t>> out(nq);
  parallel_for(nq, threads, [&](std::size_t qi) {
    const float* q = queries + qi * d;
    std::vector<std::pair<float, uint32_t>> heap;  // max-heap of size k
    heap.reserve(k + 1);
    for (uint32_t r : rows) {
      float dd = distance(m, q, base + static_cast<std::size_t>(r) * d, d);
      if (heap.size() < k) {
        heap.emplace_back(dd, r);
        std::push_heap(heap.begin(), heap.end());
      } else if (dd < heap.front().first) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = {dd, r};
        std::push_heap(heap.begin(), heap.end());
      }
    }
    std::sort_heap(heap.begin(), heap.end());
    for (auto& h : heap) out[qi].push_back(h.second);
  }, 4);
  return out;
}

/// big-ann ".fbin": uint32 n, uint32 d, then n*d float32.
struct Matrix {
  std::size_t n = 0, d = 0;
  std::vector<float> data;
  const float* row(std::size_t i) const { return data.data() + i * d; }
};

inline Matrix read_fbin(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  uint32_t hdr[2];
  if (std::fread(hdr, sizeof(uint32_t), 2, f) != 2) throw std::runtime_error("bad header " + path);
  Matrix m;
  m.n = hdr[0];
  m.d = hdr[1];
  m.data.resize(m.n * m.d);
  if (std::fread(m.data.data(), sizeof(float), m.data.size(), f) != m.data.size())
    throw std::runtime_error("short read " + path);
  std::fclose(f);
  return m;
}

/// ".ibin": uint32 n, then n uint32 (an ordering of rows).
inline std::vector<uint32_t> read_ibin(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  uint32_t n;
  if (std::fread(&n, sizeof(uint32_t), 1, f) != 1) throw std::runtime_error("bad header " + path);
  std::vector<uint32_t> v(n);
  if (std::fread(v.data(), sizeof(uint32_t), n, f) != n) throw std::runtime_error("short read " + path);
  std::fclose(f);
  return v;
}

}  // namespace quiver
