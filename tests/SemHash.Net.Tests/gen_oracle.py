r"""Run pinned upstream (not a reimplementation). Run from the repository root.

python -m pip install --target .oracle-deps .\.upstream
python tests\SemHash.Net.Tests\gen_oracle.py
"""
import dataclasses
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMIT = "c9fb22432be95adfc471964c59dcf2ce7fe07dfd"
assert subprocess.check_output(["git", "-C", str(ROOT / ".upstream"), "rev-parse", "HEAD"], text=True).strip() == COMMIT
sys.path[:0] = [str(ROOT / ".upstream"), str(ROOT / ".oracle-deps")]
import numpy as np
import pyversity
import vicinity
from semhash import SemHash


class Encoder:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, inputs):
        return np.array([self.mapping[value] for value in inputs], dtype=np.float32)


def result_dict(result):
    return {f.name: getattr(result, f.name) for f in dataclasses.fields(result) if not f.name.startswith("_")}


cases = []


def add(name, records, vectors, operation, *, queries=None, query_vectors=None, columns=None, encoding=None, **options):
    mapping = encoding if encoding is not None else (dict(zip(records, vectors)) if columns is None else {})
    if queries is not None and columns is None:
        mapping.update(zip(queries, query_vectors))
    model = Encoder(mapping)
    if encoding is not None:
        index = SemHash.from_records(records, model=model, columns=columns, ann_backend="basic")
    else:
        index = SemHash.from_embeddings(np.array(vectors, dtype=np.float32), records, model=model,
                                        columns=columns, ann_backend="basic")
    args = {} if queries is None else {"records": queries}
    result = getattr(index, operation)(**args, **options)
    entry = dict(name=name, records=records, vectors=vectors, operation=operation, options=options,
                 queries=queries, query_vectors=query_vectors, columns=columns, encoding=encoding, expected=result_dict(result))
    if operation == "self_deduplicate":
        result.rethreshold(max(options.get("threshold", 0.9), 0.95))
        entry["rethresholded"] = result_dict(result)
    cases.append(entry)


records = ["a", "b", "b", "c", "zero", "zero", "a"]
vectors = [[1, 0], [0.76604444, 0.64278764], [0, -1], [0.5, 0.8660254], [0, 0], [1, 1], [0, -1]]
for threshold in [-1.0, 0.0, 0.7, 0.8, 0.9, 1.0, 1.01]:
    add(f"chain-zero-duplicates-{threshold}", records, vectors, "self_deduplicate", threshold=threshold)
for percentage in [0, 0.1, 0.5, 1]:
    add(f"outlier-duplicates-{percentage}", records, vectors, "self_filter_outliers", outlier_percentage=percentage)
add("singleton-outlier", ["a"], [[0, 0]], "self_filter_outliers", outlier_percentage=0)
for threshold in [0, 0.8, 1.01]:
    add(f"cross-leakage-{threshold}", ["train", "train", "other"], [[1, 0], [0, 1], [0, -1]], "deduplicate",
        queries=["novel", "train", "near", "novel", "zero"], query_vectors=[[0, 1], [1, 0], [0.9, 0.1], [0, 1], [0, 0]],
        threshold=threshold)
add("metadata-exact-groups", [{"text": "a", "id": 1}, {"text": "a", "id": 2},
                             {"text": "b", "id": 3}, {"text": "b", "id": 4}],
    [[1, 0], [0, 1], [0.9, 0.1], [0, -1]], "self_deduplicate", columns=["text"], threshold=0.8)
add("duplicate-columns", [{"x": "a", "y": "b"}, {"x": "a", "y": "c"}, {"x": "a", "y": "b"}],
    [[1, 0, 1], [1, 1, 0], [0, 0, 1]], "self_deduplicate", columns=["x", "x", "y"], threshold=0.7)
add("multicolumn-featurization", [{"x": "heavy", "y": "light", "id": 1},
                                 {"x": "heavy", "y": "light", "id": 2},
                                 {"x": "heavy", "y": "other", "id": 3}], [], "self_deduplicate",
    columns=["x", "x", "y"], encoding={"heavy": [10, 0], "light": [0, 1], "other": [1, 0]}, threshold=0.99)
for operation in ["self_filter_outliers", "self_find_representative"]:
    add(f"stable-ties-{operation}", ["a", "b", "c", "d"], [[1, 0], [0, 1], [-1, 0], [0, -1]], operation)
rng = np.random.default_rng(42)
vectors = rng.normal(size=(125, 6)).astype(np.float32).tolist()
add("top100-ranking", [f"r{i}" for i in range(125)], vectors, "self_filter_outliers", outlier_percentage=0.17)
add("dense-cluster", [f"r{i}" for i in range(1005)], [[1, 0]] * 1005, "self_deduplicate", threshold=0.9)
for seed in range(3):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(11, 8)).astype(np.float32).tolist()
    records = [f"r{i}" for i in range(len(vectors))]
    queries = [f"q{i}" for i in range(6)]
    query_vectors = rng.normal(size=(6, 8)).astype(np.float32).tolist()
    add(f"random-self-{seed}", records, vectors, "self_deduplicate", threshold=0.3)
    add(f"random-cross-outlier-{seed}", records, vectors, "filter_outliers", queries=queries,
        query_vectors=query_vectors, outlier_percentage=0.3)
    for strategy in ["mmr", "msd", "cover", "dpp", "ssd"]:
        for diversity in [0.0, 0.4, 1.0]:
            add(f"representative-{seed}-{strategy}-{diversity}", records, vectors, "self_find_representative",
                selection_size=4, candidate_limit=8, diversity=diversity, strategy=strategy)
        add(f"cross-representative-{seed}-{strategy}", records, vectors, "find_representative", queries=queries,
            query_vectors=query_vectors, selection_size=3, candidate_limit=5, diversity=0.4, strategy=strategy)
add("empty-selection", ["a", "b"], [[1, 0], [0, 1]], "self_find_representative", selection_size=0)
add("zero-candidates", ["a", "b"], [[1, 0], [0, 1]], "self_find_representative", candidate_limit=0)


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if dataclasses.is_dataclass(value): return clean(dataclasses.asdict(value))
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else "NaN"
    return value


output = dict(commit=COMMIT, numpy=np.__version__, pyversity=pyversity.__version__,
              vicinity=vicinity.__version__, backend="basic", cases=cases)
(ROOT / "tests" / "SemHash.Net.Tests" / "oracle.json").write_text(json.dumps(clean(output), indent=2) + "\n")
print(f"Wrote {len(cases)} upstream oracle cases")
