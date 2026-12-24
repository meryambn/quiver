"""ctypes binding for quiver's C ABI (libquiver_c.so / .dll / .dylib)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

__all__ = ["Index", "METRICS", "POLICIES"]

METRICS = {"l2": 0, "cosine": 1, "ip": 2}
POLICIES = {"tombstone": 0, "avoid": 1, "reuse": 2}
_NO_LABEL = np.iinfo(np.uint64).max


def _load() -> ctypes.CDLL:
    names = ["libquiver_c.so", "libquiver_c.dll", "libquiver_c.dylib"]
    dirs = [os.environ.get("QUIVER_LIB_DIR", ""), Path(__file__).parent, Path(__file__).parents[2] / "build"]
    for d in dirs:
        for n in names:
            p = Path(d) / n
            if d and p.exists():
                return ctypes.CDLL(str(p))
    raise OSError("libquiver_c not found: build with CMake or set QUIVER_LIB_DIR")


_lib = _load()
_p, _sz, _u64, _f = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)
_lib.quiver_create.restype = _p
_lib.quiver_create.argtypes = [ctypes.c_int, _sz, ctypes.c_int, ctypes.c_int, ctypes.c_int, _u64, ctypes.c_int]
_lib.quiver_free.argtypes = [_p]
_lib.quiver_add.argtypes = [_p, _f, ctypes.POINTER(_u64), _sz, ctypes.c_int]
_lib.quiver_mark_deleted.argtypes = [_p, _u64]
_lib.quiver_consolidate.restype = ctypes.c_longlong
_lib.quiver_consolidate.argtypes = [_p, ctypes.c_int]
_lib.quiver_reserve.argtypes = [_p, _sz]
_lib.quiver_search.argtypes = [_p, _f, _sz, _sz, _sz, ctypes.POINTER(_u64), _f, ctypes.c_int]
for _fn in ("quiver_size", "quiver_slots_used", "quiver_tombstones", "quiver_capacity", "quiver_memory_bytes"):
    getattr(_lib, _fn).restype = _sz
    getattr(_lib, _fn).argtypes = [_p]
_lib.quiver_last_error.restype = ctypes.c_char_p


def _check(rc: int) -> int:
    if rc < 0:
        raise RuntimeError(_lib.quiver_last_error().decode())
    return rc


class Index:
    """HNSW index with explicit delete maintenance.

    >>> idx = Index(dim=8, capacity=1000, metric="cosine")
    >>> idx.add(np.random.rand(10, 8).astype("float32"))
    >>> labels, dists = idx.search(np.random.rand(2, 8).astype("float32"), k=3)
    """

    def __init__(
        self,
        dim: int,
        capacity: int,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 200,
        seed: int = 42,
        policy: str = "tombstone",
    ) -> None:
        self.dim = dim
        h = _lib.quiver_create(dim, capacity, METRICS[metric], M, ef_construction, seed, POLICIES[policy])
        if not h:
            raise RuntimeError(_lib.quiver_last_error().decode())
        self._h = ctypes.c_void_p(h)
        self._next_label = 0

    def __del__(self) -> None:
        h = getattr(self, "_h", None)
        if h:
            _lib.quiver_free(h)
            self._h = None

    def __len__(self) -> int:
        return _lib.quiver_size(self._h)

    def add(self, x: np.ndarray, labels: np.ndarray | None = None, threads: int = 1) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, self.dim)
        if labels is None:
            labels = np.arange(self._next_label, self._next_label + len(x), dtype=np.uint64)
        labels = np.ascontiguousarray(labels, dtype=np.uint64)
        if len(labels) != len(x):
            raise ValueError("labels and vectors differ in length")
        _check(_lib.quiver_add(self._h, x.ctypes.data_as(_f), labels.ctypes.data_as(ctypes.POINTER(_u64)), len(x), threads))
        self._next_label = max(self._next_label, int(labels.max()) + 1 if len(labels) else 0)
        return labels

    def search(self, q: np.ndarray, k: int = 10, ef: int = 64, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Labels (uint64, -1 cast to max where fewer than k) and distances, shape (nq, k)."""
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1, self.dim)
        labels = np.empty((len(q), k), dtype=np.uint64)
        dists = np.empty((len(q), k), dtype=np.float32)
        _check(
            _lib.quiver_search(
                self._h,
                q.ctypes.data_as(_f),
                len(q),
                k,
                ef,
                labels.ctypes.data_as(ctypes.POINTER(_u64)),
                dists.ctypes.data_as(_f),
                threads,
            )
        )
        return labels, dists

    def delete(self, label: int) -> bool:
        return _check(_lib.quiver_mark_deleted(self._h, label)) == 0

    def consolidate(self, threads: int = 1) -> int:
        return _check(_lib.quiver_consolidate(self._h, threads))

    def reserve(self, capacity: int) -> None:
        _check(_lib.quiver_reserve(self._h, capacity))

    @property
    def stats(self) -> dict[str, int]:
        return {
            "live": _lib.quiver_size(self._h),
            "slots": _lib.quiver_slots_used(self._h),
            "tombstones": _lib.quiver_tombstones(self._h),
            "capacity": _lib.quiver_capacity(self._h),
            "memory_bytes": _lib.quiver_memory_bytes(self._h),
        }
