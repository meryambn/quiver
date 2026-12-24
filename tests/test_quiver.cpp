// Minimal self-contained unit tests (no external framework).
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "quiver/flat.hpp"
#include "quiver/hnsw.hpp"

using namespace quiver;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_fail;                                                           \
      return;                                                             \
    }                                                                     \
  } while (0)

static std::vector<float> random_data(std::size_t n, std::size_t d, uint64_t seed) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd;
  std::vector<float> v(n * d);
  for (auto& x : v) x = nd(g);
  return v;
}

static double recall_at(const HnswIndex& idx, const std::vector<float>& base, const std::vector<float>& qs,
                        std::size_t nq, std::size_t d, std::size_t k, std::size_t ef, Metric m,
                        const std::vector<uint32_t>& live_rows) {
  auto gt = exact_knn(base.data(), live_rows, qs.data(), nq, d, k, m, 4);
  std::size_t hit = 0;
  for (std::size_t i = 0; i < nq; ++i) {
    auto r = idx.search(qs.data() + i * d, k, ef);
    std::set<uint64_t> truth(gt[i].begin(), gt[i].end());
    for (auto& x : r) hit += truth.count(x.second);
  }
  return static_cast<double>(hit) / static_cast<double>(nq * k);
}

static void test_kernels() {
  std::mt19937 g(1);
  std::uniform_real_distribution<float> u(-1, 1);
  for (std::size_t d : {1u, 3u, 7u, 8u, 15u, 16u, 25u, 31u, 64u, 67u, 128u}) {
    std::vector<float> a(d), b(d);
    for (std::size_t i = 0; i < d; ++i) {
      a[i] = u(g);
      b[i] = u(g);
    }
    double l2 = 0, ip = 0;
    for (std::size_t i = 0; i < d; ++i) {
      l2 += (a[i] - b[i]) * (a[i] - b[i]);
      ip += a[i] * b[i];
    }
    CHECK(std::fabs(l2sq(a.data(), b.data(), d) - l2) < 1e-4 * (1 + l2));
    CHECK(std::fabs(dot(a.data(), b.data(), d) - ip) < 1e-4 * (1 + std::fabs(ip)));
  }
  ++g_pass;
}

static void test_recall_l2_single_and_multi_thread() {
  const std::size_t n = 5000, d = 32, nq = 100;
  auto base = random_data(n, d, 2), qs = random_data(nq, d, 3);
  std::vector<uint32_t> rows(n);
  for (std::size_t i = 0; i < n; ++i) rows[i] = static_cast<uint32_t>(i);
  for (int threads : {1, 4}) {
    HnswIndex idx(d, n, Metric::L2, {16, 100, 7, DeletePolicy::Tombstone});
    std::vector<uint64_t> labels(rows.begin(), rows.end());
    idx.add_batch(base.data(), labels.data(), n, threads);
    CHECK(idx.size() == n);
    double r = recall_at(idx, base, qs, nq, d, 10, 128, Metric::L2, rows);
    std::printf("  recall@10 (threads=%d) = %.3f\n", threads, r);
    CHECK(r > 0.95);
    // HNSW graphs are directed and pruned, so a handful of nodes can lose every in-edge even without
    // deletions (a known effect); it must stay rare.
    std::size_t un = idx.unreachable_live();
    std::printf("  unreachable = %zu / %zu\n", un, n);
    CHECK(un < n / 100);
  }
  ++g_pass;
}

static void test_cosine_self_hit() {
  const std::size_t n = 2000, d = 25;
  auto base = random_data(n, d, 4);
  HnswIndex idx(d, n, Metric::Cosine);
  for (std::size_t i = 0; i < n; ++i) idx.add(base.data() + i * d, 1000 + i);
  CHECK(idx.self_recall(500, 1, 64, 1) > 0.99);
  auto v = idx.get(1005);
  double norm = 0;
  for (float x : v) norm += x * x;
  CHECK(std::fabs(norm - 1.0) < 1e-4);
  ++g_pass;
}

static void test_tombstones_never_returned() {
  const std::size_t n = 3000, d = 16;
  auto base = random_data(n, d, 5);
  HnswIndex idx(d, n, Metric::L2);
  for (std::size_t i = 0; i < n; ++i) idx.add(base.data() + i * d, i);
  std::set<uint64_t> dead;
  for (std::size_t i = 0; i < n; i += 3) {
    CHECK(idx.mark_deleted(i));
    dead.insert(i);
  }
  CHECK(!idx.mark_deleted(0));
  CHECK(idx.tombstones() == dead.size());
  CHECK(idx.size() == n - dead.size());
  for (std::size_t i = 0; i < 200; ++i) {
    auto r = idx.search(base.data() + i * d, 20, 64);
    CHECK(r.size() == 20);
    for (auto& x : r) CHECK(!dead.count(x.second));
  }
  ++g_pass;
}

static void test_consolidate_removes_dead_edges_and_frees_slots() {
  const std::size_t n = 4000, d = 24, nq = 100;
  auto base = random_data(2 * n, d, 6), qs = random_data(nq, d, 7);
  HnswIndex idx(d, 2 * n, Metric::L2);
  for (std::size_t i = 0; i < n; ++i) idx.add(base.data() + i * d, i);
  std::mt19937_64 g(8);
  std::vector<uint32_t> live;
  for (std::size_t i = 0; i < n; ++i) {
    if (g() % 10 < 3) idx.mark_deleted(i);
    else live.push_back(static_cast<uint32_t>(i));
  }
  CHECK(idx.tombstone_edge_fraction() > 0.1);
  std::size_t freed = idx.consolidate(4);
  CHECK(freed == n - live.size());
  CHECK(idx.tombstones() == 0);
  CHECK(idx.tombstone_edge_fraction() == 0.0);
  CHECK(idx.slots_used() == live.size());
  double r = recall_at(idx, base, qs, nq, d, 10, 128, Metric::L2, live);
  std::printf("  recall@10 after consolidate = %.3f\n", r);
  CHECK(r > 0.9);
  // New points must land in the freed slots.
  for (std::size_t i = n; i < n + freed; ++i) {
    idx.add(base.data() + i * d, i);
    live.push_back(static_cast<uint32_t>(i));
  }
  CHECK(idx.slots_used() == n);
  r = recall_at(idx, base, qs, nq, d, 10, 128, Metric::L2, live);
  CHECK(r > 0.9);
  ++g_pass;
}

static void test_reuse_policy_keeps_slot_count() {
  const std::size_t n = 2000, d = 16;
  auto base = random_data(2 * n, d, 9);
  HnswIndex idx(d, n, Metric::L2, {16, 100, 1, DeletePolicy::Reuse});
  for (std::size_t i = 0; i < n; ++i) idx.add(base.data() + i * d, i);
  for (std::size_t i = 0; i < n / 2; ++i) idx.mark_deleted(i);
  for (std::size_t i = n; i < n + n / 2 - 1; ++i) idx.add(base.data() + i * d, i);  // capacity == n: must reuse
  CHECK(idx.slots_used() == n);
  CHECK(idx.size() == n - 1);
  for (std::size_t i = n; i < n + 50; ++i) {
    auto r = idx.search(base.data() + i * d, 1, 64);
    CHECK(!r.empty() && r[0].second == i);
  }
  ++g_pass;
}

static void test_tombstone_avoid_links_fewer_dead() {
  const std::size_t n = 3000, d = 16;
  auto base = random_data(2 * n, d, 10);
  double frac[2];
  int k = 0;
  for (auto pol : {DeletePolicy::Tombstone, DeletePolicy::TombstoneAvoid}) {
    HnswIndex idx(d, 2 * n, Metric::L2, {16, 100, 1, pol});
    for (std::size_t i = 0; i < n; ++i) idx.add(base.data() + i * d, i);
    for (std::size_t i = 0; i < n; i += 2) idx.mark_deleted(i);
    for (std::size_t i = n; i < 2 * n; ++i) idx.add(base.data() + i * d, i);
    frac[k++] = idx.tombstone_edge_fraction();
  }
  std::printf("  dead-edge fraction tombstone=%.3f avoid=%.3f\n", frac[0], frac[1]);
  CHECK(frac[1] < frac[0]);
  ++g_pass;
}

static void test_duplicate_label_and_capacity() {
  HnswIndex idx(4, 2, Metric::L2);
  float v[4] = {1, 2, 3, 4};
  idx.add(v, 1);
  bool threw = false;
  try {
    idx.add(v, 1);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  idx.add(v, 2);
  threw = false;
  try {
    idx.add(v, 3);
  } catch (const std::length_error&) {
    threw = true;
  }
  CHECK(threw);
  idx.reserve(3);
  idx.add(v, 3);
  CHECK(idx.size() == 3);
  ++g_pass;
}

int main() {
  std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"kernels", test_kernels},
      {"recall_l2_single_and_multi_thread", test_recall_l2_single_and_multi_thread},
      {"cosine_self_hit", test_cosine_self_hit},
      {"tombstones_never_returned", test_tombstones_never_returned},
      {"consolidate_removes_dead_edges_and_frees_slots", test_consolidate_removes_dead_edges_and_frees_slots},
      {"reuse_policy_keeps_slot_count", test_reuse_policy_keeps_slot_count},
      {"tombstone_avoid_links_fewer_dead", test_tombstone_avoid_links_fewer_dead},
      {"duplicate_label_and_capacity", test_duplicate_label_and_capacity},
  };
  for (auto& [name, fn] : tests) {
    std::printf("[ RUN  ] %s\n", name);
    int before = g_fail;
    fn();
    std::printf("[ %s ] %s\n", g_fail == before ? " OK " : "FAIL", name);
  }
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
