"""Tests for the ctypes binding (run after building libquiver_c)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import quiver  # noqa: E402


def exact(base, q, k):
    d = ((q[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    return np.argsort(d, axis=1)[:, :k]


def test_recall_and_shapes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 16)).astype(np.float32)
    q = rng.normal(size=(50, 16)).astype(np.float32)
    idx = quiver.Index(16, 3000, "l2", M=16, ef_construction=100)
    idx.add(x, threads=2)
    labels, dists = idx.search(q, k=10, ef=100)
    assert labels.shape == (50, 10) and dists.shape == (50, 10)
    assert np.all(np.diff(dists, axis=1) >= 0)
    gt = exact(x, q, 10)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(labels.astype(np.int64), gt)])
    assert recall > 0.95


def test_delete_consolidate_and_errors():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 8)).astype(np.float32)
    idx = quiver.Index(8, 1000, "cosine")
    idx.add(x)
    for i in range(0, 1000, 2):
        assert idx.delete(i)
    assert not idx.delete(0)
    assert idx.stats["tombstones"] == 500
    labels, _ = idx.search(x[:20], k=5)
    assert np.all(labels % 2 == 1)
    assert idx.consolidate(threads=2) == 500
    s = idx.stats
    assert (s["live"], s["slots"], s["tombstones"]) == (500, 500, 0)
    idx.add(x[:500], labels=np.arange(2000, 2500))  # lands in freed slots, no capacity error
    assert len(idx) == 1000
    with pytest.raises(RuntimeError, match="duplicate"):
        idx.add(x[:1], labels=np.array([2000]))
    with pytest.raises(RuntimeError, match="full"):
        idx.add(x[:1], labels=np.array([9999]))
