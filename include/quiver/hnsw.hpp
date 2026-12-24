// quiver: a small, readable HNSW index with explicit deletion-maintenance strategies.
//
// Threading model
//   * add()/add_batch() are safe to call concurrently with each other (per-node locks, as in hnswlib).
//   * mark_deleted(), consolidate(), reserve() and add() in slot-reuse mode need exclusive access.
//   * search() is safe concurrently with other searches; not with mutations.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "quiver/distance.hpp"

#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#define QUIVER_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define QUIVER_PREFETCH(p) ((void)0)
#endif

namespace quiver {

using Neighbor = std::pair<float, uint32_t>;  // (distance, internal slot id)

/// How freed (deleted) slots are treated when new points arrive.
enum class DeletePolicy : int {
  Tombstone = 0,       // deleted points stay in the graph as routing nodes; new points get fresh slots
  TombstoneAvoid = 1,  // as Tombstone, but new points never pick a tombstone as a neighbour
  Reuse = 2,           // a new point overwrites a tombstone slot in place, keeping the stale in-edges
};

struct HnswConfig {
  int M = 16;
  int ef_construction = 200;
  uint64_t seed = 42;
  DeletePolicy policy = DeletePolicy::Tombstone;
};

/// Run f(i) for i in [0, n) on `threads` workers (dynamic scheduling in chunks).
template <class F>
void parallel_for(std::size_t n, int threads, F&& f, std::size_t chunk = 64) {
  if (threads <= 1 || n < 2 * chunk) {
    for (std::size_t i = 0; i < n; ++i) f(i);
    return;
  }
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (;;) {
        std::size_t s = next.fetch_add(chunk);
        if (s >= n) return;
        std::size_t e = std::min(n, s + chunk);
        for (std::size_t i = s; i < e; ++i) f(i);
      }
    });
  for (auto& th : pool) th.join();
}

class VisitedList {
 public:
  void reset(std::size_t n) {
    if (tag_.size() < n) tag_.resize(n, 0);
    if (++epoch_ == 0) {
      std::fill(tag_.begin(), tag_.end(), 0u);
      epoch_ = 1;
    }
  }
  bool visit(uint32_t i) {
    if (tag_[i] == epoch_) return false;
    tag_[i] = epoch_;
    return true;
  }

 private:
  std::vector<uint32_t> tag_;
  uint32_t epoch_ = 0;
};

class VisitedPool {
 public:
  std::unique_ptr<VisitedList> get() {
    std::lock_guard<std::mutex> g(m_);
    if (free_.empty()) return std::make_unique<VisitedList>();
    auto v = std::move(free_.back());
    free_.pop_back();
    return v;
  }
  void put(std::unique_ptr<VisitedList> v) {
    std::lock_guard<std::mutex> g(m_);
    free_.push_back(std::move(v));
  }

 private:
  std::mutex m_;
  std::vector<std::unique_ptr<VisitedList>> free_;
};

class HnswIndex {
 public:
  static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

  HnswIndex(std::size_t dim, std::size_t capacity, Metric metric, HnswConfig cfg = {})
      : dim_(dim), metric_(metric), cfg_(cfg), M_(cfg.M), M0_(2 * cfg.M), rng_(cfg.seed) {
    if (cfg.M < 2) throw std::invalid_argument("M must be >= 2");
    mult_ = 1.0 / std::log(static_cast<double>(M_));
    reserve(capacity);
  }

  // ------------------------------------------------------------------ properties
  std::size_t dim() const { return dim_; }
  Metric metric() const { return metric_; }
  const HnswConfig& config() const { return cfg_; }
  std::size_t capacity() const { return capacity_; }
  /// Slots holding a point (live or tombstone): the memory actually occupied by the graph.
  std::size_t slots_used() const { return high_water_ - free_.size(); }
  std::size_t size() const { return slots_used() - tombstones_; }
  std::size_t tombstones() const { return tombstones_; }
  int max_level() const { return max_level_; }
  bool contains(uint64_t label) const { return label_to_id_.count(label) > 0; }

  /// Grow the slot arrays. Not thread-safe.
  void reserve(std::size_t capacity) {
    if (capacity <= capacity_) return;
    data_.resize(capacity * dim_);
    l0_.resize(capacity * (M0_ + 1), 0);
    upper_.resize(capacity);
    level_.resize(capacity, -1);
    label_.resize(capacity, 0);
    deleted_.resize(capacity, 0);
    auto locks = std::make_unique<std::mutex[]>(capacity);
    locks_ = std::move(locks);
    capacity_ = capacity;
  }

  // ------------------------------------------------------------------ insertion
  void add(const float* vec, uint64_t label) {
    uint32_t id;
    bool reused = false;
    int level;
    {
      std::lock_guard<std::mutex> g(alloc_mutex_);
      if (label_to_id_.count(label)) throw std::invalid_argument("duplicate label");
      if (cfg_.policy == DeletePolicy::Reuse && !reusable_.empty()) {
        id = reusable_.front();
        reusable_.pop_front();
        reused = true;
        --tombstones_;
      } else if (!free_.empty()) {
        id = free_.back();
        free_.pop_back();
      } else {
        if (high_water_ >= capacity_) throw std::length_error("index full: call reserve()");
        id = static_cast<uint32_t>(high_water_++);
      }
      label_to_id_[label] = id;
      level = reused ? level_[id] : random_level();
    }
    float* dst = &data_[static_cast<std::size_t>(id) * dim_];
    std::memcpy(dst, vec, dim_ * sizeof(float));
    if (metric_ == Metric::Cosine) normalize(dst, dim_);
    {
      std::lock_guard<std::mutex> g(locks_[id]);
      label_[id] = label;
      deleted_[id] = 0;
      level_[id] = level;
      links0(id)[0] = 0;
      upper_[id].assign(static_cast<std::size_t>(level) * (M_ + 1), 0);
    }
    insert_links(id, level, reused);
  }

  void add_batch(const float* data, const uint64_t* labels, std::size_t n, int threads) {
    if (n == 0) return;
    std::size_t start = 0;
    if (entry_ == kNone) {  // seed the graph single-threaded
      add(data, labels[0]);
      start = 1;
    }
    parallel_for(n - start, threads, [&](std::size_t i) { add(data + (start + i) * dim_, labels[start + i]); }, 16);
  }

  // ------------------------------------------------------------------ deletion
  /// Tombstone a point: it keeps routing searches but is never returned. Not thread-safe.
  bool mark_deleted(uint64_t label) {
    auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) return false;
    uint32_t id = it->second;
    label_to_id_.erase(it);
    deleted_[id] = 1;
    ++tombstones_;
    if (cfg_.policy == DeletePolicy::Reuse && id != entry_) reusable_.push_back(id);
    return true;
  }

  /// Batch repair (FreshDiskANN-style consolidation adapted to every HNSW layer): each live node that
  /// points at a tombstone gets a new neighbour list chosen with the HNSW heuristic from its live
  /// neighbours plus the live neighbours of its deleted neighbours. Afterwards no edge points at a
  /// tombstone and the slots are freed for reuse. Returns the number of slots freed. Not thread-safe
  /// w.r.t. other calls; parallel internally.
  std::size_t consolidate(int threads) {
    if (tombstones_ == 0) return 0;
    const std::size_t n = high_water_;
    parallel_for(n, threads, [&](std::size_t p) {
      if (level_[p] < 0 || deleted_[p]) return;
      for (int l = 0; l <= level_[p]; ++l) repair(static_cast<uint32_t>(p), l);
    });
    if (entry_ != kNone && deleted_[entry_]) {
      uint32_t best = kNone;
      int bl = -1;
      for (std::size_t p = 0; p < n; ++p)
        if (level_[p] > bl && !deleted_[p]) {
          bl = level_[p];
          best = static_cast<uint32_t>(p);
        }
      entry_ = best;
      max_level_ = bl;
    }
    std::size_t freed = 0;
    for (std::size_t p = 0; p < n; ++p)
      if (level_[p] >= 0 && deleted_[p]) {
        deleted_[p] = 0;
        level_[p] = -1;
        links0(static_cast<uint32_t>(p))[0] = 0;
        upper_[p].clear();
        upper_[p].shrink_to_fit();
        free_.push_back(static_cast<uint32_t>(p));
        ++freed;
      }
    tombstones_ = 0;
    reusable_.clear();
    return freed;
  }

  // ------------------------------------------------------------------ search
  /// k nearest live points: (distance, label), closest first.
  std::vector<std::pair<float, uint64_t>> search(const float* query, std::size_t k, std::size_t ef) const {
    std::vector<std::pair<float, uint64_t>> out;
    if (entry_ == kNone) return out;
    std::vector<float> qbuf;
    const float* q = prepare_query(query, qbuf);
    uint32_t ep = greedy_descent(q, entry_, max_level_, 0);
    auto res = search_layer<false>(q, ep, std::max(ef, k), 0, true, kNone);
    for (std::size_t i = 0; i < res.size() && i < k; ++i) out.emplace_back(res[i].first, label_[res[i].second]);
    return out;
  }

  // ------------------------------------------------------------------ diagnostics
  /// Live points not reachable from the entry point along graph edges of any layer (tombstones may
  /// relay). A search can enter level 0 wherever the upper layers lead, so all layers count.
  std::size_t unreachable_live() const {
    if (entry_ == kNone) return 0;
    std::vector<uint8_t> seen(high_water_, 0);
    std::vector<uint32_t> stack{entry_};
    seen[entry_] = 1;
    while (!stack.empty()) {
      uint32_t c = stack.back();
      stack.pop_back();
      for (int l = 0; l <= level_[c]; ++l) {
        const uint32_t* ln = links(c, l);
        for (uint32_t j = 1; j <= ln[0]; ++j)
          if (!seen[ln[j]]) {
            seen[ln[j]] = 1;
            stack.push_back(ln[j]);
          }
      }
    }
    std::size_t miss = 0;
    for (std::size_t p = 0; p < high_water_; ++p)
      if (level_[p] >= 0 && !deleted_[p] && !seen[p]) ++miss;
    return miss;
  }

  /// Fraction of a sample of live points that are found among their own top-k (with ef).
  double self_recall(std::size_t sample, std::size_t k, std::size_t ef, uint64_t seed) const {
    std::vector<uint32_t> live;
    for (std::size_t p = 0; p < high_water_; ++p)
      if (level_[p] >= 0 && !deleted_[p]) live.push_back(static_cast<uint32_t>(p));
    if (live.empty()) return 1.0;
    std::mt19937_64 g(seed);
    std::shuffle(live.begin(), live.end(), g);
    std::size_t m = std::min(sample, live.size()), hit = 0;
    for (std::size_t i = 0; i < m; ++i) {
      uint32_t p = live[i];
      auto r = search(vector(p), k, ef);
      for (auto& x : r)
        if (x.second == label_[p]) {
          ++hit;
          break;
        }
    }
    return static_cast<double>(hit) / static_cast<double>(m);
  }

  /// Fraction of live points' level-0 out-edges that point at tombstones.
  double tombstone_edge_fraction() const {
    std::size_t tot = 0, dead = 0;
    for (std::size_t p = 0; p < high_water_; ++p) {
      if (level_[p] < 0 || deleted_[p]) continue;
      const uint32_t* ln = links0(static_cast<uint32_t>(p));
      tot += ln[0];
      for (uint32_t j = 1; j <= ln[0]; ++j) dead += deleted_[ln[j]];
    }
    return tot ? static_cast<double>(dead) / static_cast<double>(tot) : 0.0;
  }

  /// Approximate resident bytes of vectors + adjacency for the occupied slots.
  std::size_t memory_bytes() const {
    std::size_t up = 0;
    for (std::size_t p = 0; p < high_water_; ++p) up += upper_[p].size() * sizeof(uint32_t);
    return slots_used() * (dim_ * sizeof(float) + (M0_ + 1) * sizeof(uint32_t)) + up;
  }

  /// Copy of the stored (normalised for cosine) vector of a live label.
  std::vector<float> get(uint64_t label) const {
    auto it = label_to_id_.find(label);
    if (it == label_to_id_.end()) throw std::out_of_range("unknown label");
    const float* v = vector(it->second);
    return {v, v + dim_};
  }

  /// Live labels, unordered.
  std::vector<uint64_t> labels() const {
    std::vector<uint64_t> out;
    out.reserve(label_to_id_.size());
    for (auto& kv : label_to_id_) out.push_back(kv.first);
    return out;
  }

 private:
  // ---- storage helpers
  uint32_t* links0(uint32_t id) { return &l0_[static_cast<std::size_t>(id) * (M0_ + 1)]; }
  const uint32_t* links0(uint32_t id) const { return &l0_[static_cast<std::size_t>(id) * (M0_ + 1)]; }
  uint32_t* links(uint32_t id, int l) {
    return l == 0 ? links0(id) : &upper_[id][static_cast<std::size_t>(l - 1) * (M_ + 1)];
  }
  const uint32_t* links(uint32_t id, int l) const {
    return l == 0 ? links0(id) : &upper_[id][static_cast<std::size_t>(l - 1) * (M_ + 1)];
  }
  std::size_t max_links(int l) const { return l == 0 ? M0_ : M_; }
  const float* vector(uint32_t id) const { return &data_[static_cast<std::size_t>(id) * dim_]; }
  float dist(const float* q, uint32_t id) const { return distance(metric_, q, vector(id), dim_); }
  float dist(uint32_t a, uint32_t b) const { return distance(metric_, vector(a), vector(b), dim_); }

  const float* prepare_query(const float* q, std::vector<float>& buf) const {
    if (metric_ != Metric::Cosine) return q;
    buf.assign(q, q + dim_);
    normalize(buf.data(), dim_);
    return buf.data();
  }

  int random_level() {  // caller holds alloc_mutex_
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng_);
    if (r <= 0) r = 1e-12;
    return static_cast<int>(-std::log(r) * mult_);
  }

  // ---- search primitives
  uint32_t greedy_descent(const float* q, uint32_t ep, int from, int to, bool lock = false) const {
    uint32_t cur = ep;
    float cd = dist(q, cur);
    std::vector<uint32_t> buf;
    for (int l = from; l > to; --l) {
      bool changed = true;
      while (changed) {
        changed = false;
        copy_links(cur, l, buf, lock);
        for (uint32_t n : buf) {
          float d = dist(q, n);
          if (d < cd) {
            cd = d;
            cur = n;
            changed = true;
          }
        }
      }
    }
    return cur;
  }

  void copy_links(uint32_t id, int l, std::vector<uint32_t>& buf, bool lock) const {
    if (lock) {
      std::lock_guard<std::mutex> g(locks_[id]);
      const uint32_t* ln = links(id, l);
      buf.assign(ln + 1, ln + 1 + ln[0]);
    } else {
      const uint32_t* ln = links(id, l);
      buf.assign(ln + 1, ln + 1 + ln[0]);
    }
  }

  /// Best-first search on one layer. `live_only` keeps tombstones out of the result set (they are
  /// still expanded), `exclude` is never returned. Result sorted closest first.
  template <bool kLock>
  std::vector<Neighbor> search_layer(const float* q, uint32_t ep, std::size_t ef, int level, bool live_only,
                                     uint32_t exclude) const {
    auto vl = visited_.get();
    vl->reset(capacity_);  // not high_water_: concurrent inserts may hand out new ids mid-search
    std::priority_queue<Neighbor> top;
    std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> cand;
    auto admissible = [&](uint32_t id) { return id != exclude && !(live_only && deleted_[id]); };
    float d0 = dist(q, ep);
    vl->visit(ep);
    cand.emplace(d0, ep);
    float lower = std::numeric_limits<float>::infinity();
    if (admissible(ep)) {
      top.emplace(d0, ep);
      lower = d0;
    }
    std::vector<uint32_t> buf;
    while (!cand.empty()) {
      auto [cd, c] = cand.top();
      if (cd > lower && top.size() >= ef) break;
      cand.pop();
      copy_links(c, level, buf, kLock);
      for (std::size_t j = 0; j < buf.size(); ++j) {
        if (j + 1 < buf.size()) QUIVER_PREFETCH(vector(buf[j + 1]));
        uint32_t nb = buf[j];
        if (!vl->visit(nb)) continue;
        float dn = dist(q, nb);
        if (top.size() < ef || dn < lower) {
          cand.emplace(dn, nb);
          if (admissible(nb)) {
            top.emplace(dn, nb);
            if (top.size() > ef) top.pop();
            lower = top.top().first;
          }
        }
      }
    }
    visited_.put(std::move(vl));
    std::vector<Neighbor> res(top.size());
    for (std::size_t i = res.size(); i-- > 0;) {
      res[i] = top.top();
      top.pop();
    }
    return res;
  }

  /// HNSW neighbour-selection heuristic (Malkov & Yashunin, Alg. 4, no extension, no pruned fill).
  std::vector<Neighbor> select_neighbors(const std::vector<Neighbor>& sorted, std::size_t m) const {
    std::vector<Neighbor> out;
    for (const auto& c : sorted) {
      if (out.size() >= m) break;
      bool good = true;
      for (const auto& r : out)
        if (dist(c.second, r.second) < c.first) {
          good = false;
          break;
        }
      if (good) out.push_back(c);
    }
    return out;
  }

  void insert_links(uint32_t id, int level, bool reused) {
    std::unique_lock<std::mutex> glock(entry_mutex_);
    if (entry_ == kNone) {
      entry_ = id;
      max_level_ = level;
      return;
    }
    int maxl = max_level_;
    uint32_t ep = entry_;
    if (level <= maxl) glock.unlock();

    const float* q = vector(id);
    const bool avoid = cfg_.policy == DeletePolicy::TombstoneAvoid;
    uint32_t cur = ep;
    if (level < maxl) cur = greedy_descent(q, ep, maxl, level, true);
    for (int l = std::min(level, maxl); l >= 0; --l) {
      auto W = search_layer<true>(q, cur, cfg_.ef_construction, l, avoid, id);
      if (W.empty()) continue;
      auto nbrs = select_neighbors(W, M_);
      {
        std::lock_guard<std::mutex> g(locks_[id]);
        uint32_t* ln = links(id, l);
        ln[0] = static_cast<uint32_t>(nbrs.size());
        for (std::size_t j = 0; j < nbrs.size(); ++j) ln[j + 1] = nbrs[j].second;
      }
      for (const auto& nb : nbrs) connect(nb.second, id, l);
      cur = W.front().second;
    }
    if (level > maxl) {  // still holding glock
      entry_ = id;
      max_level_ = level;
    }
    (void)reused;
  }

  /// Add edge src -> dst at layer l, pruning src's list with the heuristic if it overflows.
  void connect(uint32_t src, uint32_t dst, int l) {
    std::lock_guard<std::mutex> g(locks_[src]);
    uint32_t* ln = links(src, l);
    const std::size_t mx = max_links(l);
    for (uint32_t j = 1; j <= ln[0]; ++j)
      if (ln[j] == dst) return;
    if (ln[0] < mx) {
      ln[++ln[0]] = dst;
      return;
    }
    std::vector<Neighbor> c;
    c.reserve(ln[0] + 1);
    c.emplace_back(dist(src, dst), dst);
    for (uint32_t j = 1; j <= ln[0]; ++j) c.emplace_back(dist(src, ln[j]), ln[j]);
    std::sort(c.begin(), c.end());
    auto keep = select_neighbors(c, mx);
    ln[0] = static_cast<uint32_t>(keep.size());
    for (std::size_t j = 0; j < keep.size(); ++j) ln[j + 1] = keep[j].second;
  }

  void repair(uint32_t p, int l) {
    uint32_t* ln = links(p, l);
    bool dirty = false;
    for (uint32_t j = 1; j <= ln[0]; ++j) dirty |= deleted_[ln[j]] != 0;
    if (!dirty) return;
    std::vector<uint32_t> cand;
    for (uint32_t j = 1; j <= ln[0]; ++j) {
      uint32_t n = ln[j];
      if (!deleted_[n]) {
        cand.push_back(n);
        continue;
      }
      if (level_[n] < l) continue;
      const uint32_t* dn = links(n, l);
      for (uint32_t k = 1; k <= dn[0]; ++k)
        if (!deleted_[dn[k]] && dn[k] != p) cand.push_back(dn[k]);
    }
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    std::vector<Neighbor> c;
    c.reserve(cand.size());
    for (uint32_t n : cand) c.emplace_back(dist(p, n), n);
    std::sort(c.begin(), c.end());
    auto keep = select_neighbors(c, max_links(l));
    ln[0] = static_cast<uint32_t>(keep.size());
    for (std::size_t j = 0; j < keep.size(); ++j) ln[j + 1] = keep[j].second;
  }

  // ---- state
  std::size_t dim_;
  Metric metric_;
  HnswConfig cfg_;
  std::size_t M_, M0_;
  double mult_;
  std::mt19937_64 rng_;

  std::size_t capacity_ = 0;
  std::size_t high_water_ = 0;  // slots ever handed out
  std::vector<float> data_;
  std::vector<uint32_t> l0_;
  std::vector<std::vector<uint32_t>> upper_;
  std::vector<int> level_;  // -1 = free slot
  std::vector<uint64_t> label_;
  std::vector<uint8_t> deleted_;
  std::unique_ptr<std::mutex[]> locks_;

  std::unordered_map<uint64_t, uint32_t> label_to_id_;
  std::vector<uint32_t> free_;
  std::deque<uint32_t> reusable_;
  std::size_t tombstones_ = 0;

  uint32_t entry_ = kNone;
  int max_level_ = -1;
  std::mutex alloc_mutex_, entry_mutex_;
  mutable VisitedPool visited_;
};

}  // namespace quiver
