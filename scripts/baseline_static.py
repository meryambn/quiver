"""Static recall/QPS baselines (FAISS HNSWFlat, hnswlib) with the same data, M, efC and ef sweep as
bench_static. Build uses --threads; search is single-threaded (best of 3 timings over the query batch)."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from prep_data import read_fbin

EFS = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]


def exact_gt(base: np.ndarray, q: np.ndarray, k: int, ip: bool, threads: int) -> np.ndarray:
    import faiss

    faiss.omp_set_num_threads(threads)
    flat = faiss.IndexFlatIP(base.shape[1]) if ip else faiss.IndexFlatL2(base.shape[1])
    flat.add(base)
    return flat.search(q, k)[1]


def recall(found: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / gt.shape[1] for a, b in zip(found, gt)]))


def timed(fn) -> tuple[float, object]:
    best, out = 1e30, None
    for _ in range(3):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--metric", default="l2", choices=["l2", "cosine"])
    ap.add_argument("--dataset", default="data")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--systems", default="faiss,hnswlib")
    ap.add_argument("--out", default="static.jsonl")
    a = ap.parse_args()
    base, q = read_fbin(a.base), read_fbin(a.queries)
    cos = a.metric == "cosine"
    if cos:
        base = base / (np.linalg.norm(base, axis=1, keepdims=True) + 1e-12)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    base, q = np.ascontiguousarray(base, np.float32), np.ascontiguousarray(q, np.float32)
    gt = exact_gt(base, q, 10, cos, a.threads)
    rows = []
    for system in a.systems.split(","):
        if system == "faiss":
            import faiss

            faiss.omp_set_num_threads(a.threads)
            idx = faiss.IndexHNSWFlat(base.shape[1], a.M, faiss.METRIC_INNER_PRODUCT if cos else faiss.METRIC_L2)
            idx.hnsw.efConstruction = a.efc
            t = time.perf_counter()
            idx.add(base)
            build = time.perf_counter() - t
            faiss.omp_set_num_threads(1)

            def run(ef, idx=idx):
                idx.hnsw.efSearch = ef
                return idx.search(q, 10)[1]
        elif system == "hnswlib":
            import hnswlib

            idx = hnswlib.Index(space="cosine" if cos else "l2", dim=base.shape[1])
            idx.init_index(max_elements=len(base), ef_construction=a.efc, M=a.M, random_seed=1)
            idx.set_num_threads(a.threads)
            t = time.perf_counter()
            idx.add_items(base, np.arange(len(base)))
            build = time.perf_counter() - t
            idx.set_num_threads(1)

            def run(ef, idx=idx):
                idx.set_ef(max(ef, 10))
                return idx.knn_query(q, k=10)[0]
        else:
            raise ValueError(system)
        print(f"{system}: built {len(base)} in {build:.1f}s")
        for ef in EFS:
            el, found = timed(lambda ef=ef: run(ef))
            r = recall(np.asarray(found), gt)
            rows.append(
                {
                    "system": system,
                    "dataset": a.dataset,
                    "n": len(base),
                    "M": a.M,
                    "efc": a.efc,
                    "threads": a.threads,
                    "build_s": build,
                    "ef": ef,
                    "recall": r,
                    "qps": len(q) / el,
                }
            )
            print(f"  ef {ef} recall {r:.4f} qps {len(q) / el:.0f}")
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
