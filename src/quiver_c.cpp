#include "quiver/quiver_c.h"

#include <exception>
#include <limits>
#include <string>

#include "quiver/hnsw.hpp"

struct quiver_index {
  quiver::HnswIndex impl;
};

namespace {
thread_local std::string g_err;

template <class F>
auto guard(F&& f, decltype(f()) on_error) -> decltype(f()) {
  try {
    g_err.clear();
    return f();
  } catch (const std::exception& e) {
    g_err = e.what();
  } catch (...) {
    g_err = "unknown error";
  }
  return on_error;
}
}  // namespace

extern "C" {

quiver_index* quiver_create(int dim, size_t capacity, int metric, int M, int ef_construction, uint64_t seed,
                            int policy) {
  return guard(
      [&]() -> quiver_index* {
        if (dim <= 0) throw std::invalid_argument("dim must be positive");
        if (metric < 0 || metric > 2) throw std::invalid_argument("metric must be 0, 1 or 2");
        if (policy < 0 || policy > 2) throw std::invalid_argument("policy must be 0, 1 or 2");
        quiver::HnswConfig cfg{M, ef_construction, seed, static_cast<quiver::DeletePolicy>(policy)};
        return new quiver_index{quiver::HnswIndex(static_cast<size_t>(dim), capacity,
                                                  static_cast<quiver::Metric>(metric), cfg)};
      },
      nullptr);
}

void quiver_free(quiver_index* idx) { delete idx; }

int quiver_add(quiver_index* idx, const float* data, const uint64_t* labels, size_t n, int threads) {
  return guard(
      [&] {
        idx->impl.add_batch(data, labels, n, threads);
        return 0;
      },
      -1);
}

int quiver_mark_deleted(quiver_index* idx, uint64_t label) {
  return guard([&] { return idx->impl.mark_deleted(label) ? 0 : 1; }, -1);
}

long long quiver_consolidate(quiver_index* idx, int threads) {
  return guard([&] { return static_cast<long long>(idx->impl.consolidate(threads)); }, -1LL);
}

int quiver_reserve(quiver_index* idx, size_t capacity) {
  return guard(
      [&] {
        idx->impl.reserve(capacity);
        return 0;
      },
      -1);
}

int quiver_search(const quiver_index* idx, const float* queries, size_t nq, size_t k, size_t ef,
                  uint64_t* labels_out, float* dist_out, int threads) {
  return guard(
      [&] {
        const size_t d = idx->impl.dim();
        quiver::parallel_for(
            nq, threads,
            [&](size_t i) {
              auto r = idx->impl.search(queries + i * d, k, ef);
              for (size_t j = 0; j < k; ++j) {
                bool ok = j < r.size();
                labels_out[i * k + j] = ok ? r[j].second : std::numeric_limits<uint64_t>::max();
                dist_out[i * k + j] = ok ? r[j].first : std::numeric_limits<float>::infinity();
              }
            },
            8);
        return 0;
      },
      -1);
}

size_t quiver_size(const quiver_index* idx) { return idx->impl.size(); }
size_t quiver_slots_used(const quiver_index* idx) { return idx->impl.slots_used(); }
size_t quiver_tombstones(const quiver_index* idx) { return idx->impl.tombstones(); }
size_t quiver_capacity(const quiver_index* idx) { return idx->impl.capacity(); }
size_t quiver_memory_bytes(const quiver_index* idx) { return idx->impl.memory_bytes(); }
const char* quiver_last_error(void) { return g_err.c_str(); }
}
