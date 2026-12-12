"""Generate official Python USEARCH 2.26.6 precision oracles; no substitute search algorithm."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".oracle-deps"))
import numpy as np
import usearch
from usearch.index import Index

assert usearch.__version__ == "2.26.6"
rng = np.random.default_rng(42)
vectors = rng.normal(size=(64, 16)).astype(np.float32)
index = Index(ndim=16, metric="cos", dtype="f32", connectivity=16, expansion_add=128, expansion_search=64)
for i, vector in enumerate(vectors):
    index.add(i, vector)
queries = []
for vector in rng.normal(size=(8, 16)).astype(np.float32):
    matches = index.search(vector, 5)
    queries.append(dict(vector=vector.tolist(), keys=matches.keys.tolist(), distances=matches.distances.tolist()))
result = dict(usearch=usearch.__version__, commit="a985f77553d2d58d5ef1516eafaae81480bb3c30", dtype="f32",
              vectors=vectors.tolist(), queries=queries)
result["quantization_cases"] = []
for dtype in ("f64", "f16", "bf16", "i8"):
    index = Index(ndim=16, metric="cos", dtype=dtype, connectivity=16, expansion_add=128, expansion_search=64)
    for i, vector in enumerate(vectors):
        index.add(i, vector, threads=1)
    cases = []
    for query in queries:
        matches = index.search(np.asarray(query["vector"], dtype=np.float32), 5, threads=1)
        cases.append(dict(vector=query["vector"], keys=matches.keys.tolist(), distances=matches.distances.tolist()))
    result["quantization_cases"].append(dict(dtype=dtype, queries=cases))
(pathlib.Path(__file__).parent / "usearch-oracle.json").write_text(json.dumps(result, indent=2) + "\n")
print("Executed official Python USEARCH: wrote eight queries for each of five storage precisions")
