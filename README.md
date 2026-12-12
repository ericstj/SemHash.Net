# SemHash.Net

Unofficial **net10.0** runtime port with a dependency-free exact core and optional
managed HNSW/native USEARCH search satellites, derived from
[MinishLab SemHash](https://github.com/MinishLab/semhash), pinned to
[`c9fb22432be95adfc471964c59dcf2ce7fe07dfd`](https://github.com/MinishLab/semhash/tree/c9fb22432be95adfc471964c59dcf2ce7fe07dfd).
Not affiliated with or endorsed by MinishLab.

- Self and cross-dataset semantic deduplication with exact-match groups and
  inspectable direct-match explanations.
- Self and cross-dataset outlier filtering and representative sampling.
- MMR (default), MSD, COVER, DPP and SSD strategies with upstream defaults.
- Strings, multi-column records, generic records, custom/multimodal encoders,
  and precomputed vectors.
- Dependency-free core; SIMD dot products, copied fitted vectors, read-only
  results, and cached thread-safe self-rankings.
- Optional **SemHash.Model2Vec** adapter uses published **Model2Vec.Net 0.1.3**;
  no sibling checkout, Python process, ONNX or native runtime is needed.
- Optional **SemHash.Hnsw** uses published **Hnsw.Net 0.1.4**. Optional
  **SemHash.USearch** runs genuine native **USEARCH 2.26.6**, built from pinned
  official source. Neither is referenced by the exact core or enabled by default.

## Quick start: precomputed embeddings

```csharp
using SemHashNet;

var index = SemHash.FromEmbeddings(
    new[] { "cat", "kitten", "dog", "cat" },
    new float[][] { [1, 0], [0.98f, 0.02f], [0, 1], [1, 0] });

var result = index.SelfDeduplicate(threshold: 0.9f);
foreach (var duplicate in result.Filtered)
    Console.WriteLine($"{duplicate.Record} -> {duplicate.DuplicateOf}: {duplicate.Score} (exact={duplicate.Exact})");

// Leakage detection against the reference set, not deduplication within queries.
var cross = index.Deduplicate(["new", "kitten", "new"], embeddings: [[0, -1], [1, 0], [0, -1]]);
var outliers = index.SelfFilterOutliers(outlierPercentage: 0.25);
var representatives = index.SelfFindRepresentative(selectionSize: 2, strategy: SelectionStrategy.Mmr);
var stricter = result.WithThreshold(0.99f); // Returns a new result; original is unchanged.
```

For new text, provide an encoder at construction. Without one, self operations
work and cross operations accept explicit `embeddings`. Exact reference matches
do not require encoding.

## Local Model2Vec models

Reference `SemHash.Model2Vec` as well as `SemHash.Net`:

```csharp
var encoder = Model2VecEncoder.Load(@"C:\models\blink-8M-int8");
var index = SemHash.FromStrings(["Hello world", "Hello world!", "Goodbye"], encoder);
var result = index.SelfDeduplicate(0.9f);
```

Upstream defaults to `minishlab/blink-8M-int8`. This port **never downloads a
default model**; pass a local folder with `model.safetensors`, `tokenizer.json`
and `config.json`, respecting that checkpoint's separate terms. Tokenizer and
quantization support is determined by Model2Vec.Net. No pretrained checkpoint
is bundled or required by the normal tests.

An existing text model can be wrapped with
`new DelegateEncoder(inputs => myModel.Encode(inputs.Cast<string>().ToArray()))`.
`IEncoder` receives one batch per column; primitives become invariant text
(booleans use `True`/`False`), while complex objects reach the encoder unchanged.
It must return one finite, consistently sized vector per input.

## Records and columns

```csharp
IReadOnlyDictionary<string, object?>[] rows =
[
    new Dictionary<string, object?> { ["title"] = "Cats", ["body"] = "Small pets", ["id"] = 1 },
    new Dictionary<string, object?> { ["title"] = "Cats", ["body"] = "Small pets", ["id"] = 2 }
];
var index = SemHash.FromRecords(rows, ["title", "body"], encoder);
var result = index.SelfDeduplicate();
```

Columns are **encoded separately and concatenated**, without per-column
normalization. A repeated column contributes repeatedly to the vector but only
once to exact-match keys. Non-comparison metadata is retained and ignored for
grouping. Only the first vector of each exact group is used. Use
`SemHash<T>.FromRecords(records, columns, (record, column) => ..., encoder)`
or `FromEmbeddings` for your own record type. Selected values retain the
original record objects; do not mutate them after fitting. Primitive arrays in exact keys
are compared by their exact bytes including element type and shape (signed zero
and NaN payloads remain distinct), matching upstream NumPy keys; arbitrary objects
use .NET equality, not Python's repr/MD5 fallback. Exotic Python object hashing
and Python-specific primitive formatting are not a cross-language wire format.

## Runtime semantics

These follow `semhash/records.py`, `utils.py`, `datamodels.py`, `index.py`, and
`semhash.py` at the pinned commit:

- Exact groups and selected records preserve first occurrence. Self-selection
  considers canonical representatives of earlier matching groups, rescores
  them with exact cosine, and chooses the highest score (earliest canonical
  wins a tie). Transitive-only matches are never removed.
- The threshold comparison is inclusive (`score >= threshold`). Like the
  BASIC backend, candidate discovery compares cosine distance with
  `1 - threshold`, then self-selection checks the returned similarity and
  rescores. Floating-point rounding still matters at a boundary.
- Exact cosine rescoring treats zero vectors as similarity zero, not one,
  including with another zero vector. ANN retrieval/ranking retains backend
  conventions (native USEARCH reports distance zero between two zero vectors).
  Exact textual/record duplicates are still removed with score one. Self-group
  copies of a semantically filtered group are marked **semantic**, not exact,
  and all point directly to the selected canonical.
- Cross-deduplication reports exact reference matches first, then semantic
  matches in query order. It does **not** remove query-query duplicates or add
  queries to the reference set. The reference match can be inspected through
  `DuplicateOf`; it need not appear in the query's `Selected` collection.
- Ranking averages the top **100** cosine neighbor scores; self-ranking asks
  for 101 and drops the first neighbor, just like upstream (even a zero vector
  is handled by dropping the first result). Ties in the ranking preserve input
  order. A singleton self-ranking has a `NaN` score, matching NumPy's empty mean.
- Outlier counts use `ceil(n * percentage)` and outputs remain in descending
  relevance order. Self-outliers expand exact groups, preserving all fitted
  occurrences; self-representatives consider only the first of each group.
- Automatic candidate count is `min(max(floor(n*.1), size, 100), 1000, n)`.
  Only those top candidates appear in representative results; the tail is
  **not** included in `Filtered`. Size is clamped to `[0, candidate count]`.
  `ScoresSelected` holds diversification gains, whereas `ScoresFiltered` holds
  original average-neighbor relevance. These are not interchangeable scores.
- `WithThreshold` can only increase the threshold. For self-results it reruns
  selection, so a newly selected group can become a canonical for later groups.
  For cross-results it promotes pairs below threshold, appending them in
  filtered order. It is the immutable counterpart of Python's `rethreshold`.
- `SelectedWithDuplicates`, duplicate ratios and least-similar duplicate
  inspection preserve occurrences. Empty input datasets, missing/null columns,
  and malformed embeddings are rejected; empty selections are valid.

## Search backends and scope

The default remains deterministic **exhaustive cosine search**, matching
small-data Vicinity **BASIC** baselines rather than pretending to reproduce the
upstream default **USEARCH** approximate backend. No ANN index implementation is copied.
Self deduplication/ranking costs roughly `O(n²d)`; cross operations `O(mnd)`.
Use the exact core for modest datasets and validation; it does not allocate an
all-pairs similarity matrix. Ranking also orders neighbors. ANN reduces candidate
retrieval work but is data- and tuning-dependent, without guaranteed sublinear
complexity or perfect recall. All backends retain original fitted vectors for
exact rescoring, so memory is still `O(nd)` plus the ANN graph. No large-scale
performance claim is made.

Reference the chosen optional package and supply its factory:

```csharp
using SemHashNet;

using var managed = SemHash.FromEmbeddings(
    ["cat", "kitten", "dog"], [[1, 0], [0.99f, 0.01f], [0, 1]],
    backend: new HnswBackend(connectivity: 16, expansionAdd: 128, expansionSearch: 64));
using var native = SemHash.FromEmbeddings(
    ["cat", "kitten", "dog"], [[1, 0], [0.99f, 0.01f], [0, 1]],
    backend: new USearchBackend(connectivity: 16, expansionAdd: 128, expansionSearch: 64,
        quantization: USearchQuantization.Float32));
Console.WriteLine(string.Join(", ", native.SelfDeduplicate().Selected)); // cat, dog
```

`SemHash.Hnsw` is entirely managed and needs no native assets. `SemHash.USearch`
is the only package containing/loading native binaries. Dispose fitted indexes
when finished; existing self-results retain everything needed for rethresholding.
The public `IVectorIndexFactory`/`IVectorIndex` contracts also allow custom search
implementations without dependencies in the core. Group ids refer to unique
comparison keys, not original row offsets.

Backend distinctions deliberately follow upstream rather than forcing identical
results across approximate algorithms:

- HNSW uses cosine, deterministic insertion with seed 42, and Vicinity HNSW's
  strict distance cutoff (`distance < 1-threshold`). It is not USEARCH.
- Native USEARCH uses official C ABI **v2.26.6**, commit
  `a985f77553d2d58d5ef1516eafaae81480bb3c30`, cosine, **F32 storage by default**, serial
  insertion, and Vicinity's strict distance cutoff (`distance < 1-threshold`).
  Thus two different records with identical vectors are not semantic duplicates
  at threshold **1** on either ANN backend; exact comparison-key copies still are.
  The original exact default remains inclusive. Native search order is preserved
  for cross-match ties; self-canonical ties still prefer the earliest group.
- Both ANN paths retrieve 100 threshold candidates, retry capped qualifying
  rows with 1000, and implement SemHash's selected-canonical fallback when the
  1000-match cap could hide an earlier representative. Scores are rescored with
  original F32 cosine for deduplication; rankings use backend distances and drop
  the first self-neighbor, as upstream does.
- ANN recall, quantization, ties, graph construction, CPU kernels, and caps can
  change outputs. Python USEARCH/Vicinity auto-selects storage precision based on
  hardware; this satellite makes storage precision explicit and disables optional
  NumKong kernels. `USearchQuantization` supports F32, F64, F16, BF16 and I8;
  use `quantization: USearchQuantization.Float16` for F16 storage. Inputs and
  deduplication rescoring still use original F32 vectors; outlier/representative
  rankings use the selected native precision. Reduced precision can change recall
  and selection. This is compatible official USEARCH graph execution, **not bitwise
  parity with every Python default configuration**. The official Python F32
  oracles validate all five exposed precisions. Persistence, non-cosine metrics,
  hardware-auto precision and other Vicinity backends are not exposed.

### Native source builds and deployment

`pwsh eng\build-native.ps1` fetches the pinned official release into ignored
`.upstream-usearch`, verifies the commit and clean source, then builds its actual
`usearch_c` target with CMake and C++ build tools. It does not retrieve a NuGet
package via an alternate feed. Windows needs Visual Studio C++ tools; Linux needs
CMake and a C++ compiler. No NumKong submodule/toolchain downloads are needed.
Windows links the C++ runtime statically; Linux requires system libstdc++/libc
compatible with the build host (CI uses Ubuntu 22.04).
Release metric compilation matches upstream Python's floating-point optimization
mode (`/fp:fast` on MSVC, `-ffast-math` on GCC/Clang), without requiring AVX2 or a
particular CPU. This permits compiler vectorization of native cosine reductions.
Managed finite-value validation and original-F32 deduplication rescoring remain
unchanged; native results are numerically checked, not promised bitwise portable.

Actual local native/.NET execution has been checked on Windows x64 and existing
Ubuntu 26.04 x64 under WSL, including all five storage precision oracles. The
local Linux binary was compiled with GCC 15.2 on Ubuntu 26.04; this is not evidence
that that binary runs on Ubuntu 22.04 or older libc/libstdc++. CI builds its own
Ubuntu 22.04 binary. Distribution-built .NET runtimes with Ubuntu-specific RIDs
resolve the portable `linux-x64` project-output asset; musl is not supported.

Assets land in ignored `native-assets\<rid>\native` and are packed only by the
native satellite. Supported build hosts are **win-x64** and **linux-x64**.
A local package contains only the RIDs actually built locally; inspect its
`runtimes` directory before deployment. The CI definition builds/tests both platforms,
then assembles one package with both RID assets; CI execution is not assumed to
have happened. Packing the native satellite without built assets fails clearly,
instead of producing a native-free placeholder. Other platforms are unsupported.

Stable input-order ties are used throughout managed selection. NumPy's unstable
`argsort` in the pure-relevance COVER/DPP/SSD shortcuts can choose a different
ordering of exactly tied scores. Floating-point BLAS/SIMD accumulation is not
bitwise portable; oracle numerical checks use `1e-4` relative/absolute tolerance,
while checking record order, selection, explanations and exact flags exactly.
The broader pyversity API (custom metrics, COVER gamma, SSD recent context,
window, bias options, DPP scale) is not part of upstream SemHash's public API
and is not exposed. Training, model downloads, and index serialization are
outside this runtime's scope.

## Build, test and package

```pwsh
pwsh eng\build-native.ps1
dotnet build SemHash.Net.sln -c Release
dotnet test SemHash.Net.sln -c Release --no-build
dotnet format SemHash.Net.sln --verify-no-changes --no-restore
dotnet pack SemHash.Net.sln -c Release --no-build -o artifacts
dotnet run --project examples\SemHash.Example -c Release
dotnet run --project examples\SemHash.Backends.Example -c Release -- hnsw
dotnet run --project examples\SemHash.Backends.Example -c Release -- usearch
```

Core-only users can build/test `tests\SemHash.Net.Tests\SemHash.Net.Tests.csproj`
without a compiler, native binaries or optional ANN packages.

`tests\SemHash.Net.Tests\oracle.json` contains 90 cases generated by executing the exact pinned
Python source, Vicinity 0.4.6 BASIC and pyversity 0.2.0, not a local imitation.
It includes thresholds, zero vectors, duplicate metadata/columns, non-transitive
selection/rethresholding, cross leakage detection, dense groups, top-100 ranking,
outlier expansion, and all five representative strategies. Synthetic vectors
validate runtime semantics, **not pretrained model quality**.
The original, tiny synthetic Model2Vec fixture additionally checks the adapter's
embeddings and deduplication against real Python Model2Vec/SemHash. Regenerate it
with `python tests\SemHash.Net.Tests\gen_model_fixture.py`; it is not pretrained.
`tests\SemHash.Backends.Tests` executes both actual ANN engines, checks grouping,
threshold boundaries, self-neighbor removal, capped searches and recall on fixed
small data. Its native oracle is generated by executing official Python USEARCH
2.26.6 in F32/F64/F16/BF16/I8 with
`python tests\SemHash.Backends.Tests\gen_usearch_oracle.py`.

To regenerate (Python 3.12 with NumPy):

```pwsh
git clone https://github.com/MinishLab/semhash .upstream
git -C .upstream checkout c9fb22432be95adfc471964c59dcf2ce7fe07dfd
python -m pip install --target .oracle-deps .\.upstream numpy==2.5.5 vicinity==0.4.6 pyversity==0.2.0 frozendict==2.5.1
python tests\SemHash.Net.Tests\gen_oracle.py
```

`bench\SemHash.Net.Benchmarks` contains a BenchmarkDotNet harness for synthetic
precomputed-vector fitting, deduplication and representative selection. Run with
`dotnet run --project bench\SemHash.Net.Benchmarks -c Release -- --filter '*'`.
For reproducible head-to-head runtime measurements against pinned Python SemHash,
the repository's `bench\README.md` documents the methodology and measured results
in `bench\results`. Those measurements use precomputed vectors, not pretrained
encoder inference.

CI restores, builds, tests, verifies formatting and packs all four packages; it does
not publish. No signing key, icon, nonexistent package baseline or parent-directory
dependency is required. The core/managed adapters are MIT; the native satellite
also carries USEARCH's Apache-2.0 terms. See [LICENSE](LICENSE) and
[third-party notices](THIRD-PARTY-NOTICES.md).
