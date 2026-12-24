// Churn experiment: a live window of W vectors over a stream; each round deletes f*W points and
// inserts f*W new ones, then measures recall@10 / QPS / graph health. One JSON object per round.
//
//   bench_churn --data X.fbin --metric cosine --regime window --policy consolidate --seed 0 --out r.jsonl
//
// Regimes
//   random : stream order shuffled; deletions are uniform over the live set   (no drift)
//   window : stream kept in file order (sorted by a drift key); deletions are FIFO -> sliding window
// Policies
//   tombstone | avoid | reuse   -> HnswIndex DeletePolicy of the same name
//   consolidate                 -> tombstone, then batch repair + slot freeing every round
//   rebuild                     -> rebuild the index from the live set every round (upper bound)
#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "quiver/flat.hpp"
#include "quiver/hnsw.hpp"

using namespace quiver;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

struct Args {
  std::map<std::string, std::string> kv;
  std::string get(const std::string& k, const std::string& def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  double num(const std::string& k, double def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : std::stod(it->second);
  }
};

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) throw std::invalid_argument("expected --key value, got " + k);
    a.kv[k.substr(2)] = argv[i + 1];
  }
  return a;
}

int main(int argc, char** argv) try {
  Args a = parse(argc, argv);
  const std::string data_path = a.get("data", "");
  const std::string regime = a.get("regime", "random");
  const std::string policy = a.get("policy", "tombstone");
  const std::string dataset = a.get("dataset", "data");
  const Metric metric = a.get("metric", "l2") == "cosine" ? Metric::Cosine : Metric::L2;
  const std::size_t W = static_cast<std::size_t>(a.num("window", 100000));
  const int rounds = static_cast<int>(a.num("rounds", 10));
  const double frac = a.num("frac", 0.1);
  const int M = static_cast<int>(a.num("M", 16));
  const int efc = static_cast<int>(a.num("efc", 200));
  const uint64_t seed = static_cast<uint64_t>(a.num("seed", 0));
  const std::size_t nq = static_cast<std::size_t>(a.num("nq", 1000));
  const int threads = static_cast<int>(a.num("threads", 8));             // ground truth
  const int build_threads = static_cast<int>(a.num("build-threads", 1));  // 1 = deterministic initial graph
  const int maint_threads = static_cast<int>(a.num("maint-threads", 1));  // timed maintenance
  const std::size_t qstride = static_cast<std::size_t>(a.num("qstride", 20));
  const std::string out_path = a.get("out", "churn.jsonl");
  const std::vector<std::size_t> efs = {10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
  const int reps = static_cast<int>(a.num("reps", 3));  // QPS = best of reps timings
  const std::size_t K = 10;

  Matrix X = read_fbin(data_path);
  const std::size_t d = X.d;
  if (metric == Metric::Cosine)
    for (std::size_t i = 0; i < X.n; ++i) normalize(&X.data[i * d], d);

  // Split rows: every qstride-th row is a held-out query, the rest is the stream (file order = drift order).
  std::vector<uint32_t> qpool, stream;
  for (std::size_t i = 0; i < X.n; ++i) (i % qstride == qstride / 2 ? qpool : stream).push_back(static_cast<uint32_t>(i));
  std::mt19937_64 rng(seed * 7919 + 1);
  if (regime == "random") std::shuffle(stream.begin(), stream.end(), rng);
  const std::size_t step = static_cast<std::size_t>(frac * static_cast<double>(W));
  if (W + step * rounds > stream.size()) throw std::runtime_error("stream too short for window/rounds");

  DeletePolicy pol = DeletePolicy::Tombstone;
  if (policy == "avoid") pol = DeletePolicy::TombstoneAvoid;
  if (policy == "reuse") pol = DeletePolicy::Reuse;
  const bool grows = policy == "tombstone" || policy == "avoid";
  // reuse never recycles a deleted entry point, so leave a few spare slots
  const std::size_t cap = grows ? W + step * rounds : W + static_cast<std::size_t>(rounds) + 8;
  HnswConfig cfg{M, efc, seed + 1, pol};

  auto build = [&](const std::vector<uint32_t>& rows, int th) {
    auto idx = std::make_unique<HnswIndex>(d, std::max(cap, rows.size() + 1), metric, cfg);
    std::vector<float> buf(rows.size() * d);
    std::vector<uint64_t> lab(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      std::copy(X.row(rows[i]), X.row(rows[i]) + d, buf.begin() + static_cast<std::ptrdiff_t>(i * d));
      lab[i] = rows[i];
    }
    idx->add_batch(buf.data(), lab.data(), rows.size(), th);
    return idx;
  };

  std::deque<uint32_t> live(stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(W));
  std::size_t next = W;
  auto t0 = Clock::now();
  auto index = build({live.begin(), live.end()}, build_threads);
  double build_s = secs(t0, Clock::now());

  std::ofstream out(out_path, std::ios::app);
  std::vector<uint32_t> fixed_queries;  // random regime: one fixed query sample
  {
    std::vector<uint32_t> q = qpool;
    std::shuffle(q.begin(), q.end(), rng);
    fixed_queries.assign(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(std::min(nq, q.size())));
  }

  double maint_s = 0.0;
  for (int r = 0; r <= rounds; ++r) {
    // ---- queries for this round
    std::vector<uint32_t> qrows;
    if (regime == "window") {
      // queries drawn from the same stretch of the drift order as the live window
      uint32_t lo = *std::min_element(live.begin(), live.end()), hi = *std::max_element(live.begin(), live.end());
      std::vector<uint32_t> cand;
      for (uint32_t q : qpool)
        if (q >= lo && q <= hi) cand.push_back(q);
      std::mt19937_64 qr(seed * 31 + static_cast<uint64_t>(r));
      std::shuffle(cand.begin(), cand.end(), qr);
      qrows.assign(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(std::min(nq, cand.size())));
    } else {
      qrows = fixed_queries;
    }
    std::vector<float> Q(qrows.size() * d);
    for (std::size_t i = 0; i < qrows.size(); ++i) std::copy(X.row(qrows[i]), X.row(qrows[i]) + d, Q.begin() + static_cast<std::ptrdiff_t>(i * d));
    std::vector<uint32_t> live_rows(live.begin(), live.end());
    auto gt = exact_knn(X.data.data(), live_rows, Q.data(), qrows.size(), d, K, metric, threads);

    std::ostringstream js;
    js << "{\"dataset\":\"" << dataset << "\",\"regime\":\"" << regime << "\",\"policy\":\"" << policy
       << "\",\"seed\":" << seed << ",\"round\":" << r << ",\"window\":" << W << ",\"frac\":" << frac
       << ",\"M\":" << M << ",\"efc\":" << efc << ",\"build_s\":" << build_s << ",\"maint_s\":" << maint_s
       << ",\"live\":" << index->size() << ",\"slots\":" << index->slots_used()
       << ",\"tombstones\":" << index->tombstones() << ",\"mem_mb\":" << index->memory_bytes() / 1e6
       << ",\"unreachable\":" << index->unreachable_live() << ",\"dead_edge_frac\":" << index->tombstone_edge_fraction()
       << ",\"self_recall\":" << index->self_recall(1000, K, 40, seed + static_cast<uint64_t>(r));
    std::ostringstream er, rr, qq;
    for (std::size_t e = 0; e < efs.size(); ++e) {
      std::size_t hit = 0;
      std::vector<std::vector<std::pair<float, uint64_t>>> res(qrows.size());
      double el = 1e30;
      for (int rep = 0; rep < reps; ++rep) {
        auto ts = Clock::now();
        for (std::size_t i = 0; i < qrows.size(); ++i) res[i] = index->search(Q.data() + i * d, K, efs[e]);
        el = std::min(el, secs(ts, Clock::now()));
      }
      for (std::size_t i = 0; i < qrows.size(); ++i) {
        std::set<uint64_t> truth(gt[i].begin(), gt[i].end());
        for (auto& x : res[i]) hit += truth.count(x.second);
      }
      er << (e ? "," : "") << efs[e];
      rr << (e ? "," : "") << static_cast<double>(hit) / static_cast<double>(qrows.size() * K);
      qq << (e ? "," : "") << static_cast<double>(qrows.size()) / el;
    }
    js << ",\"ef\":[" << er.str() << "],\"recall\":[" << rr.str() << "],\"qps\":[" << qq.str() << "]}";
    out << js.str() << "\n";
    out.flush();
    std::cerr << dataset << " " << regime << " " << policy << " seed " << seed << " round " << r << " recall "
              << rr.str() << "\n";
    if (r == rounds) break;

    // ---- churn step (timed)
    std::vector<uint32_t> dels;
    if (regime == "window") {
      for (std::size_t i = 0; i < step; ++i) {
        dels.push_back(live.front());
        live.pop_front();
      }
    } else {
      std::vector<uint32_t> v(live.begin(), live.end());
      std::shuffle(v.begin(), v.end(), rng);
      std::set<uint32_t> ds(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(step));
      dels.assign(ds.begin(), ds.end());
      std::deque<uint32_t> keep;
      for (uint32_t x : live)
        if (!ds.count(x)) keep.push_back(x);
      live.swap(keep);
    }
    std::vector<uint32_t> ins(stream.begin() + static_cast<std::ptrdiff_t>(next), stream.begin() + static_cast<std::ptrdiff_t>(next + step));
    next += step;
    for (uint32_t x : ins) live.push_back(x);

    auto tm = Clock::now();
    if (policy == "rebuild") {
      index = build({live.begin(), live.end()}, maint_threads);
    } else {
      for (uint32_t x : dels) index->mark_deleted(x);
      if (policy == "consolidate") index->consolidate(maint_threads);
      for (uint32_t x : ins) index->add(X.row(x), x);
    }
    maint_s = secs(tm, Clock::now());
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
