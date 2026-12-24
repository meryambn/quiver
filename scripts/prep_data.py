"""Prepare benchmark files (.fbin) for quiver.

For each dataset this writes into --out:
  <name>-stream.fbin   rows ordered by a drift key (first principal component, or cluster index for the
                       synthetic random walk). bench_churn shuffles it for the `random` regime and keeps
                       the order for the `window` regime.
  <name>-base.fbin     full training set   (static benchmark)
  <name>-query.fbin    first 1000 test queries (static benchmark)

Datasets: ann-benchmarks HDF5 files (glove-25-angular, sift-128-euclidean) and a synthetic
random-walk mixture of Gaussians (`synth-64`), whose cluster means drift along the stream.
"""

from __future__ import annotations

import argparse
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ANN = "http://ann-benchmarks.com/{}.hdf5"


def write_fbin(path: Path, x: np.ndarray) -> None:
    x = np.ascontiguousarray(x, dtype=np.float32)
    with open(path, "wb") as f:
        np.array(x.shape, dtype=np.uint32).tofile(f)
        x.tofile(f)
    print(f"wrote {path} {x.shape}")


def read_fbin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32, count=int(n) * int(d)).reshape(int(n), int(d))


def drift_order(x: np.ndarray, seed: int) -> np.ndarray:
    """Order rows by their projection on the first principal component (fitted on a sample)."""
    rng = np.random.default_rng(seed)
    s = x[rng.choice(len(x), size=min(50_000, len(x)), replace=False)]
    mu = s.mean(0)
    _, _, vt = np.linalg.svd(s - mu, full_matrices=False)
    key = (x - mu) @ vt[0]
    return np.argsort(key, kind="stable")


HF_MIRROR = "https://huggingface.co/datasets/open-vdb/{}/resolve/main/{}/{}-00001-of-00001.parquet"


def _mirror(name: str, raw_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Same vectors from the open-vdb Hugging Face mirror (Parquet: idx, emb), in original row order."""
    import pandas as pd

    out = []
    for split in ("train", "test"):
        path = raw_dir / f"{name}-{split}.parquet"
        if not path.exists():
            urllib.request.urlretrieve(HF_MIRROR.format(name, split, split), path)
        df = pd.read_parquet(path).sort_values("idx")
        out.append(np.stack(df["emb"].to_numpy()).astype(np.float32))
    return out[0], out[1]


def ann_dataset(name: str, raw_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """ann-benchmarks HDF5; some networks (e.g. CI runners) get HTTP 403, so fall back to a mirror."""
    path = raw_dir / f"{name}.hdf5"
    if not path.exists():
        print(f"downloading {name} ...")
        req = urllib.request.Request(ANN.format(name), headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except urllib.error.URLError as e:
            print(f"ann-benchmarks unavailable ({e}); using the Hugging Face mirror")
            path.unlink(missing_ok=True)
            return _mirror(name, raw_dir)
    import h5py

    with h5py.File(path, "r") as f:
        return np.asarray(f["train"], dtype=np.float32), np.asarray(f["test"], dtype=np.float32)


def synth_random_walk(n: int, d: int, clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cluster means follow a random walk; points are emitted cluster by cluster (that is the drift)."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1.0, size=(clusters, d)) / np.sqrt(d) * 3.0
    means = np.cumsum(steps, axis=0)
    per = n // clusters
    xs, keys = [], []
    for j in range(clusters):
        xs.append(means[j] + rng.normal(0, 0.35, size=(per, d)) / np.sqrt(d) * 3.0)
        keys.append(j + rng.uniform(-1.5, 1.5, size=per))  # neighbouring clusters interleave a little
    x = np.concatenate(xs).astype(np.float32)
    order = np.argsort(np.concatenate(keys), kind="stable")
    x = x[order]
    q = x[rng.choice(len(x), 1000, replace=False)] + rng.normal(0, 0.05, size=(1000, d)).astype(np.float32)
    return x, q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--datasets", default="glove-25-angular,sift-128-euclidean,synth-64")
    ap.add_argument("--stream-rows", type=int, default=330_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(os.environ.get("QUIVER_RAW", out))
    raw.mkdir(parents=True, exist_ok=True)

    for name in args.datasets.split(","):
        short = {"glove-25-angular": "glove25", "sift-128-euclidean": "sift128", "synth-64": "synth64"}[name]
        if name == "synth-64":
            stream, test = synth_random_walk(args.stream_rows, 64, 300, args.seed)
            write_fbin(out / f"{short}-stream.fbin", stream)
            write_fbin(out / f"{short}-base.fbin", stream)
            write_fbin(out / f"{short}-query.fbin", test)
            continue
        train, test = ann_dataset(name, raw)
        if "angular" in name:  # cosine: store unit vectors so exact search and the index agree
            train /= np.linalg.norm(train, axis=1, keepdims=True) + 1e-12
            test /= np.linalg.norm(test, axis=1, keepdims=True) + 1e-12
        rng = np.random.default_rng(args.seed)
        sub = train[rng.choice(len(train), size=min(args.stream_rows, len(train)), replace=False)]
        write_fbin(out / f"{short}-stream.fbin", sub[drift_order(sub, args.seed)])
        write_fbin(out / f"{short}-base.fbin", train)
        write_fbin(out / f"{short}-query.fbin", test[:1000])


if __name__ == "__main__":
    main()
