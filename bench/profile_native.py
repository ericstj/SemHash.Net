"""Diagnostic: Python ctypes calls the exact C ABI DLL used by .NET; not an upstream timing substitute."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".oracle-deps"))
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"


class Options(c.Structure):
    _fields_ = [("metric", c.c_uint), ("function", c.c_void_p), ("quantization", c.c_uint),
                ("dimension", c.c_size_t), ("connectivity", c.c_size_t), ("add", c.c_size_t),
                ("search", c.c_size_t), ("multi", c.c_ubyte)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=2048)
    args = parser.parse_args()
    import numpy as np
    from usearch.index import Index
    tier = next(tier for tier in json.loads(args.input.read_text())["tiers"] if tier["count"] == args.count)
    unique = dict(zip(reversed(tier["records"]), reversed(tier["vectors"])))
    records = list(dict.fromkeys(tier["records"]))
    vectors = np.asarray([unique[record] for record in records], dtype=np.float32)
    lib = c.CDLL(str(args.library.resolve()))
    lib.usearch_version.restype = c.c_char_p
    assert lib.usearch_version() == b"2.26.6"
    error_p = c.POINTER(c.c_char_p)
    lib.usearch_init.argtypes, lib.usearch_init.restype = [c.POINTER(Options), error_p], c.c_void_p
    lib.usearch_reserve.argtypes = [c.c_void_p, c.c_size_t, error_p]
    lib.usearch_add.argtypes = [c.c_void_p, c.c_ulonglong, c.c_void_p, c.c_uint, error_p]
    lib.usearch_search.argtypes = [c.c_void_p, c.c_void_p, c.c_uint, c.c_size_t, c.c_void_p, c.c_void_p, error_p]
    lib.usearch_search.restype = c.c_size_t
    lib.usearch_free.argtypes = [c.c_void_p, error_p]
    lib.usearch_save.argtypes = [c.c_void_p, c.c_char_p, error_p]
    options = Options(1, None, 1, 64, 16, 128, 64, 0)
    error = c.c_char_p()

    def check():
        if error.value:
            raise RuntimeError(error.value.decode())

    pointers = [vector.ctypes.data for vector in vectors]
    samples = []
    nearest = None
    graph_hash = None
    for iteration in range(7):
        start = time.perf_counter_ns()
        handle = lib.usearch_init(c.byref(options), c.byref(error))
        check()
        try:
            lib.usearch_reserve(handle, len(vectors), c.byref(error))
            check()
            for key, pointer in enumerate(pointers):
                lib.usearch_add(handle, key, pointer, 1, c.byref(error))
                check()
            build_ms = (time.perf_counter_ns() - start) / 1e6
            keys, distances = np.empty(100, np.uint64), np.empty(100, np.float32)
            hits = []
            start = time.perf_counter_ns()
            for pointer in pointers:
                found = lib.usearch_search(handle, pointer, 1, 100, keys.ctypes.data, distances.ctypes.data, c.byref(error))
                check()
                hits.append(keys[:found].tolist())
            self_ms = (time.perf_counter_ns() - start) / 1e6
            nearest = hits
            if iteration == 6:
                graph_path = ROOT / "artifacts" / "native-profile.usearch"
                lib.usearch_save(handle, os.fsencode(graph_path), c.byref(error))
                check()
                graph_hash = hashlib.sha256(graph_path.read_bytes()).hexdigest()
                graph_path.unlink()
            if iteration >= 2:
                samples.append(dict(build_ms=build_ms, search_ms=self_ms))
        finally:
            lib.usearch_free(handle, c.byref(error))
            check()

    official = []
    for rowwise in (False, True):
        timings = []
        for iteration in range(7):
            start = time.perf_counter_ns()
            index = Index(ndim=64, metric="cos", dtype="f32", connectivity=16, expansion_add=128, expansion_search=64)
            if rowwise:
                for key, vector in enumerate(vectors):
                    index.add(key, vector, threads=1)
            else:
                index.add(np.arange(len(vectors), dtype=np.uint64), vectors, threads=1)
            build_ms = (time.perf_counter_ns() - start) / 1e6
            start = time.perf_counter_ns()
            result = index.search(vectors, 100, threads=1)
            search_ms = (time.perf_counter_ns() - start) / 1e6
            if iteration >= 2:
                timings.append(dict(build_ms=build_ms, search_ms=search_ms))
            del index
        official.append(dict(rowwise=rowwise, samples=timings))
    args.output.write_text(json.dumps(dict(library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        count=len(vectors), samples=samples, official=official,
        note="ctypes timings include ctypes/error-check/result-copy overhead; official direct Index timings exclude SemHash preprocessing/canonical selection",
        graph_sha256=graph_hash,
        nearest_sha256=hashlib.sha256(json.dumps(nearest).encode()).hexdigest()), indent=2) + "\n")
    for label, rows in [("same DLL ctypes", samples)] + [(f"official Python rowwise={row['rowwise']}", row["samples"]) for row in official]:
        print(label, {key: statistics.median(sample[key] for sample in rows) for key in rows[0]})


if __name__ == "__main__":
    main()
