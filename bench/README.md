# Runtime comparison

`compare.py` executes the actual pinned Python SemHash source and the Release
`SemHash.Comparison` public-API runner against identical deterministic F32 arrays.
It is separate from the BenchmarkDotNet microbenchmark harness. No downloaded
checkpoint, tokenizer, pretrained encoding or model quality is measured.

## Reproduce

Prepare `.upstream` and `.oracle-deps` as described in the main README, including
official `usearch==2.26.6` and `threadpoolctl`. Build the native asset, then:

```pwsh
dotnet build bench\SemHash.Comparison -c Release
python bench\compare.py --assembly bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll
```

Run without concurrent CPU-heavy work. If coordinating multiple validation jobs,
hold the same machine-wide validation gate around the entire Python command;
it starts both workers synchronously, never concurrently. The comparison runner
does not acquire another gate. Each run writes an output-labelled subdirectory
of ignored `artifacts\comparison` and the specified persisted result file. The
default output is `results\windows-x64-optimized.json`; the original baseline
`results\windows-x64.json` is retained. Inputs are generated
with NumPy 2.5.5 seed **20261211**; the report records their SHA-256 and assembly
hashes so results can be tied to the exact built implementation. Portable PDB
document checksums record the actual compiled sources, including when a preserved
baseline assembly is supplied; the native C ABI source SHA-256 is also recorded.

For local Hnsw.Net source validation, pass
`-p:HnswNetProject="C:\path\to\Hnsw.Net.csproj"` consistently to restore, build
and test commands. This replaces only the optional satellite's package reference;
normal builds still use published Hnsw.Net 0.1.4. Packing with this override is
rejected to avoid an accidental unpublished dependency. Restore and rebuild
without the property before producing normal packages. Keep source-override
benchmark output separate from the preserved package-based reports.
`dotnet format` does not accept MSBuild `-p:` arguments; use a process-local
`HnswNetProject` environment variable instead and remove it before normal builds.
The report records the loaded Hnsw.Net assembly version/hash and source checksums
when its matching portable PDB is available. PDB identity is checked against the
DLL, avoiding stale source checksums when switching dependency variants.
To compare graph/search identity separately
from timing, run each runner with
`--hnsw-topology <shared-input.json> <output.json>`. This hashes the complete
serialized index and ordered, F32-distance top-100 results for every fitted and
cross-query vector at all three tiers; it does not enter the timed operations.

## Workloads and timing

- **128 / 512 / 2048** records, **64** dimensions, cosine, threshold **0.9**.
  Unit-length random centers have four noisy neighbors each. Every 31st record
  repeats the previous comparison key and vector. Query sets contain **64 / 256 /
  256** records, half near existing centers and half independent random vectors,
  including two exact reference matches and one repeated novel query. This tests
  both semantic filtering and query-query non-deduplication.
- **Build:** public `FromEmbeddings` / `from_embeddings`, including grouping,
  validation/normalization and index construction; input parsing and disposal
  excluded. Throughput divides original row count by elapsed time, not unique rows.
- **Self:** public self-deduplication on an already built index, including
  candidate retrieval, exact rescoring, canonical selection and result allocation.
- **Cross:** public cross-deduplication on an already built reference index.
  Both custom encoders look up the same precomputed vectors by record string;
  batch assembly and the runtimes' own validation/featurization are included.
  This is table lookup, **not text embedding inference**. Throughput uses query rows.
- Each stage has **2** warmups and **7** measured in-process repetitions.
  Full collection is requested before each repetition, outside the timer; any
  collection triggered during an operation remains included. JSON/I/O, quality
  checks, process startup and JIT/import startup are excluded. Reported p95 is
  the linear-interpolated percentile of seven samples, not a robust tail-latency
  estimate. Raw samples are retained.
- BLAS/OpenMP limits are set to **1** before imports, enforced with
  `threadpoolctl`, and reported from loaded numerical libraries. Official Python
  USEARCH add/search explicitly use **1** thread. Managed operations and C ABI
  calls are serial. .NET uses workstation GC and disables tiered compilation.
  Implementations run sequentially inside one parent process orchestration.

## Backend equivalence and caveats

- Exact compares the .NET exhaustive backend against **actual Vicinity BASIC**
  invoked through pinned SemHash, not a hand-translated Python baseline. NumPy
  uses batched BLAS; .NET uses SIMD dot products without an all-pairs matrix.
- Native compares **actual USEARCH 2.26.6 F32**, cosine, connectivity **16**, add
  expansion **128**, search expansion **64**, serial insertion. The only Python
  configuration shim subclasses the official `Index` to set F32 and one thread;
  Vicinity does not forward these settings. SemHash, Vicinity and USEARCH search
  algorithms are unchanged. Both SemHash paths use the 100/1000 candidate policy
  and strict native distance cutoffs.
- The report records the Python wheel's kernel and NumKong/OpenMP build flags.
  In the recorded Windows run, **both** builds used generic native metrics
  (`kernel="serial"`) without NumKong/OpenMP; compiler auto-vectorization can
  still apply. BASIC used single-thread OpenBLAS. The .NET native
  satellite uses `USEARCH_USE_NUMKONG=OFF`. These are separately compiled native
  binaries with different bindings/batching and potentially different compiler
  optimizations, **not an isolated binding/language-overhead benchmark**. A wheel
  with accelerated kernels would be a different configuration, not silently
  interchangeable with these results.
- **Hnsw.Net 0.1.4** is an additional managed algorithm, not an upstream USEARCH
  replacement baseline. It has the same 16/128/64 parameters, cosine, seed 42,
  threshold and caps; graph construction/search details are different.
- Quality compares selected occurrences and `(record, canonical, exact)` pairs
  with Python BASIC, also checking ordering. ANN **recall@10** uses 32 evenly
  spaced shared query vectors (covering both near and novel queries) against
  BASIC's actual top ten unique groups. It is not
  corpus-wide recall or a general quality guarantee. Exact .NET has no public
  raw-neighbor API, so only its full deduplication decisions are compared.
- Managed allocation figures count .NET current-thread allocations during an
  operation; they exclude native allocations, runtime/background work and the
  already loaded dataset. No cross-language memory ratio, RSS or peak memory
  measurement is claimed.
- CPU affinity and clock frequency are OS-managed; no machine power/affinity
  configuration is changed. Short timings can be sensitive to scheduling.

Measured results: [original Windows x64 baseline](results/windows-x64.md), with
all samples and machine/runtime/quality metadata in [JSON](results/windows-x64.json).
See [the optimization investigation](results/optimization.md) for before/after
phase attribution, compiler vectorization evidence and the full repeated matrix.
The [source Hnsw.Net storage comparison](results/hnsw-storage.md) records the
subsequent local-only dependency validation, complete graph/search hashes and
another full cached-package/source matrix; it does not change the public package
dependency or supersede the historical measurements.
The [final source-search comparison](results/hnsw-final.md) preserves another
complete three-way package/growth-only/final-source window, including unchanged
graph/hit hashes, query-allocation savings and residual latency losses.
