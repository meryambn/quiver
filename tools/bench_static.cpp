// Static benchmark: build once on all rows of base.fbin, then recall@10 / single-thread QPS over an
// ef sweep for the queries in queries.fbin. Ground truth is computed exactly. JSON lines to --out.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "quiver/flat.hpp"
#include "quiver/hnsw.hpp"

using namespace quiver;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
  std::map<std::string, std::string> kv;
  for (int i = 1; i + 1 < argc; i += 2) kv[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto get = [&](const std::string& k, const std::string& def) { return kv.count(k) ? kv[k] : def; };
  const Metric metric = get("metric", "l2") == "cosine" ? Metric::Cosine : Metric::L2;
  const int M = std::stoi(get("M", "16")), efc = std::stoi(get("efc", "200")), threads = std::stoi(get("threads", "8"));
  const std::string dataset = get("dataset", "data");

  Matrix B = read_fbin(get("base", "")), Q = read_fbin(get("queries", ""));
  const std::size_t d = B.d, K = 10;
  if (metric == Metric::Cosine) {
    for (std::size_t i = 0; i < B.n; ++i) normalize(&B.data[i * d], d);
    for (std::size_t i = 0; i < Q.n; ++i) normalize(&Q.data[i * d], d);
  }
  std::vector<uint32_t> rows(B.n);
  std::vector<uint64_t> labels(B.n);
  for (std::size_t i = 0; i < B.n; ++i) rows[i] = static_cast<uint32_t>(labels[i] = i);

  auto t0 = Clock::now();
  auto gt = exact_knn(B.data.data(), rows, Q.data.data(), Q.n, d, K, metric, threads);
  double gt_s = std::chrono::duration<double>(Clock::now() - t0).count();

  HnswIndex idx(d, B.n, metric, {M, efc, 1, DeletePolicy::Tombstone});
  t0 = Clock::now();
  idx.add_batch(B.data.data(), labels.data(), B.n, threads);
  double build_s = std::chrono::duration<double>(Clock::now() - t0).count();
  std::cerr << "built " << B.n << " in " << build_s << " s (" << threads << " threads); exact GT " << gt_s << " s\n";

  std::ofstream out(get("out", "static.jsonl"), std::ios::app);
  for (std::size_t ef : {10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512}) {
    std::size_t hit = 0;
    std::vector<std::vector<std::pair<float, uint64_t>>> res(Q.n);
    double el = 1e30;
    for (int rep = 0; rep < 3; ++rep) {  // best of 3 timings
      t0 = Clock::now();
      for (std::size_t i = 0; i < Q.n; ++i) res[i] = idx.search(Q.row(i), K, ef);
      el = std::min(el, std::chrono::duration<double>(Clock::now() - t0).count());
    }
    for (std::size_t i = 0; i < Q.n; ++i) {
      std::set<uint64_t> truth(gt[i].begin(), gt[i].end());
      for (auto& x : res[i]) hit += truth.count(x.second);
    }
    double rec = static_cast<double>(hit) / static_cast<double>(Q.n * K);
    out << "{\"system\":\"quiver\",\"dataset\":\"" << dataset << "\",\"n\":" << B.n << ",\"M\":" << M << ",\"efc\":" << efc
        << ",\"threads\":" << threads << ",\"build_s\":" << build_s << ",\"mem_mb\":" << idx.memory_bytes() / 1e6
        << ",\"ef\":" << ef << ",\"recall\":" << rec << ",\"qps\":" << Q.n / el << "}\n";
    std::cerr << "ef " << ef << " recall " << rec << " qps " << Q.n / el << "\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
