"""Matched public-runtime comparison. Run both workers serially inside the caller's validation gate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "c9fb22432be95adfc471964c59dcf2ce7fe07dfd"
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path[:0] = [str(ROOT / ".upstream"), str(ROOT / ".oracle-deps")]


def signature(result):
    return dict(selected=result.selected, filtered=[dict(record=hit.record, duplicate_of=hit.duplicate_of,
                                                       exact=bool(hit.exact), score=float(hit.score))
                                                   for hit in result.filtered])


def python_worker(input_path, output_path):
    import numpy as np
    import semhash
    from semhash import SemHash
    from semhash.semhash import _DEFAULT_MODEL
    import usearch
    from usearch.index import Index
    import vicinity.backends.usearch as backend_module
    from threadpoolctl import threadpool_info, threadpool_limits

    assert str(Path(semhash.__file__).resolve()).startswith(str((ROOT / ".upstream").resolve()))
    assert usearch.__version__ == "2.26.6"
    default_storage = str(Index(ndim=64, metric="cos").dtype)

    class ConfiguredIndex(Index):
        # Vicinity doesn't forward dtype or thread settings. Configure the official binding, not its algorithm.
        def __init__(self, **kwargs):
            super().__init__(dtype="f32", **kwargs)

        def add(self, *args, **kwargs):
            return super().add(*args, **dict(kwargs, threads=1))

        def search(self, *args, **kwargs):
            return super().search(*args, **dict(kwargs, threads=1))

    backend_module.UsearchIndex = ConfiguredIndex
    data = json.loads(input_path.read_text())
    rows = []
    kernel = None
    with threadpool_limits(limits=1):
        pools = [{key: pool.get(key) for key in ("internal_api", "version", "num_threads", "architecture")}
                 for pool in threadpool_info()]
        assert all(pool["num_threads"] == 1 for pool in pools)
        for tier in data["tiers"]:
            vectors = np.asarray(tier["vectors"], dtype=np.float32)
            queries = np.asarray(tier["query_vectors"], dtype=np.float32)
            lookup = dict(zip(tier["queries"], queries))

            class LookupEncoder:
                def encode(self, texts):
                    return np.stack([lookup[text] for text in texts])

            def measure(operation):
                samples = []
                for iteration in range(data["warmups"] + data["repetitions"]):
                    gc.collect()
                    start = time.perf_counter_ns()
                    result = operation()
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if iteration >= data["warmups"]:
                        samples.append(elapsed)
                    del result
                return dict(milliseconds=samples)

            for backend in ("basic", "usearch"):
                def fit():
                    return SemHash.from_embeddings(vectors, tier["records"], model=LookupEncoder(), ann_backend=backend)

                stages = dict(build=measure(fit))
                fitted = fit()
                stages["self"] = measure(lambda: fitted.self_deduplicate(threshold=data["threshold"]))
                stages["cross"] = measure(lambda: fitted.deduplicate(tier["queries"], threshold=data["threshold"]))
                nearest = [[fitted.index.items[int(key)][0]["text"] for key in keys]
                           for keys, _ in fitted.index.backend.query(queries[np.arange(32) * len(queries) // 32], 10)]
                if backend == "usearch":
                    kernel = fitted.index.backend.index.hardware_acceleration
                    assert "f32" in str(fitted.index.backend.index.dtype).lower()
                rows.append(dict(backend=backend, count=tier["count"], dimension=vectors.shape[1],
                                 query_count=len(queries), stages=stages,
                                 self=signature(fitted.self_deduplicate(threshold=data["threshold"])),
                                 cross=signature(fitted.deduplicate(tier["queries"], threshold=data["threshold"])),
                                 nearest=nearest))
                del fitted
    output_path.write_text(json.dumps(dict(runtime=platform.python_version(),
        versions={package: importlib.metadata.version(package) for package in ("numpy", "vicinity", "usearch", "pyversity")},
        semhash_commit=COMMIT, semhash_default_model=_DEFAULT_MODEL, upstream_default_storage=default_storage,
        uses_numkong=bool(usearch.USES_NUMKONG), uses_openmp=bool(usearch.USES_OPENMP),
        native_kernel=kernel, numerical_threadpools=pools, results=rows), indent=2) + "\n")


def identities(result):
    return Counter([("keep", record) for record in result["selected"]] +
                   [("drop", hit["record"], hit["duplicate_of"], hit["exact"]) for hit in result["filtered"]])


def compare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "bench" / "results" / "windows-x64-optimized.json")
    args = parser.parse_args()
    assert subprocess.check_output(["git", "-C", str(ROOT / ".upstream"), "rev-parse", "HEAD"], text=True).strip() == COMMIT
    assert not subprocess.check_output(["git", "-C", str(ROOT / ".upstream"), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    import numpy as np
    rng = np.random.default_rng(20261211)
    tiers = []
    for count in (128, 512, 2048):
        centers = rng.normal(size=(count // 4, 64)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        vectors = centers[np.arange(count) // 4] + rng.normal(0, .02, (count, 64)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        records = [f"r{i}" for i in range(count)]
        for i in range(31, count, 31):
            records[i], vectors[i] = records[i - 1], vectors[i - 1]
        query_count = min(256, count // 2)
        queries = rng.normal(size=(query_count, 64)).astype(np.float32)
        queries[:query_count // 2] = centers[np.arange(query_count // 2) % len(centers)] + rng.normal(
            0, .03, (query_count // 2, 64)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        names = [f"q{i}" for i in range(query_count)]
        names[0], queries[0] = records[0], vectors[0]
        names[1], queries[1] = records[count // 2], vectors[count // 2]
        names[-1], queries[-1] = names[-2], queries[-2]
        tiers.append(dict(count=count, records=records, vectors=vectors.tolist(), queries=names, query_vectors=queries.tolist()))
    work = ROOT / "artifacts" / "comparison" / args.output.stem
    work.mkdir(parents=True, exist_ok=True)
    input_path = work / "input.json"
    input_path.write_text(json.dumps(dict(seed=20261211, warmups=2, repetitions=7, threshold=.9, tiers=tiers)))
    python_output, dotnet_output = work / "python.json", work / "dotnet.json"
    subprocess.run([sys.executable, str(Path(__file__)), "--worker", str(input_path), str(python_output)], check=True)
    subprocess.run(["dotnet", str(args.assembly.resolve()), str(input_path), str(dotnet_output)], check=True)
    outputs = dict(python=json.loads(python_output.read_text()), dotnet=json.loads(dotnet_output.read_text()))
    baseline = {row["count"]: row for row in outputs["python"]["results"] if row["backend"] == "basic"}
    summary = []
    for runtime, output in outputs.items():
        for row in output["results"]:
            reference = baseline[row["count"]]
            quality = {}
            for operation in ("self", "cross"):
                expected, actual = identities(reference[operation]), identities(row[operation])
                quality[operation + "_decision_agreement"] = sum((expected & actual).values()) / sum(expected.values())
                quality[operation + "_ordered_results_equal"] = (reference[operation]["selected"] == row[operation]["selected"] and
                    [(hit["record"], hit["duplicate_of"], hit["exact"]) for hit in reference[operation]["filtered"]] ==
                    [(hit["record"], hit["duplicate_of"], hit["exact"]) for hit in row[operation]["filtered"]])
            quality["recall_at_10"] = (sum(len(set(a) & set(b)) for a, b in zip(row["nearest"], reference["nearest"])) / 320
                                       if row["nearest"] is not None else None)
            stages = {}
            for stage, samples in row["stages"].items():
                median = float(np.median(samples["milliseconds"]))
                items = row["query_count"] if stage == "cross" else row["count"]
                stages[stage] = dict(median_ms=median, p95_ms=float(np.percentile(samples["milliseconds"], 95)),
                                     records_per_second=items * 1000 / median)
                if "allocated_bytes" in samples:
                    stages[stage]["median_managed_allocated_bytes"] = float(np.median(samples["allocated_bytes"]))
            summary.append(dict(runtime=runtime, backend=row["backend"], count=row["count"], query_count=row["query_count"],
                                self_selected=len(row["self"]["selected"]), cross_selected=len(row["cross"]["selected"]),
                                quality=quality, stages=stages))
    metadata = {runtime: {key: value for key, value in output.items() if key != "results"} for runtime, output in outputs.items()}
    provenance = work / "provenance.json"
    current_runner = ROOT / "bench" / "SemHash.Comparison" / "bin" / "Release" / "net10.0" / "SemHash.Comparison.dll"
    subprocess.run(["dotnet", str(current_runner), "--provenance", str(args.assembly.resolve().parent), str(provenance)], check=True)
    hashes = {name: hashlib.sha256((args.assembly.parent / name).read_bytes()).hexdigest()
              for name in (args.assembly.name, "SemHash.Net.dll", "SemHash.USearch.dll", "SemHash.Hnsw.dll", "Hnsw.Net.dll")}
    native = (args.assembly.parent / "runtimes" / "win-x64" / "native" / "libusearch_c.dll" if sys.platform == "win32"
              else args.assembly.parent / "runtimes" / "linux-x64" / "native" / "libusearch_c.so")
    hashes[native.relative_to(args.assembly.parent).as_posix()] = hashlib.sha256(native.read_bytes()).hexdigest()
    report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), cpu="Intel Core i7-13800H", os=platform.platform(),
                  seed=20261211, dimension=64, threshold=.9, warmups=2, repetitions=7, metadata=metadata, assembly_sha256=hashes,
                  input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(), summary=summary,
                  compiled_source_documents=json.loads(provenance.read_text()),
                  native_source_sha256=hashlib.sha256((ROOT / ".upstream-usearch" / "c" / "lib.cpp").read_bytes()).hexdigest(),
                  samples={runtime: [dict(backend=row["backend"], count=row["count"], stages=row["stages"]) for row in output["results"]]
                           for runtime, output in outputs.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for row in summary:
        times = " / ".join(f"{row['stages'][stage]['median_ms']:.3f}" for stage in ("build", "self", "cross"))
        print(f"{row['count']:4} {row['runtime']:6} {row['backend']:7} build/self/cross ms: {times}; quality: {row['quality']}")
    print(f"Saved timings, samples, quality and provenance: {args.output}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        python_worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        compare()
