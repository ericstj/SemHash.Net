# Final Hnsw.Net source-consumer comparison

The final frozen dependency was measured against **both** preserved alternatives:
published Hnsw.Net 0.1.4 and the earlier growth-only source build. No previous
window was overwritten. Normal package metadata still requires **0.1.4**;
development source is selected only through the local `HnswNetProject` override,
which cannot be packed.

The immediate growth-only baseline available in this checkout has SHA-256
`4901e755dd3605c9509b25c7f945beb627033b7270835fa3b00926da7e9a0ea4`;
the final dependency is
`7181fccd32071de58ad57970c3ab8034c13cdd34e340d09f4ab986ec30a69c17`.
Both identify actual loaded DLLs; portable-PDB document checksums accompany the
reports. The source change pools classic-search query snapshots, avoids an
unfiltered closure and redundant construction sorting, and preserves result
ordering. The underlying library's L2 microbenchmark regression is **not**
measured here: SemHash uses **cosine exclusively**. These results cannot resolve
whether L2 assignment regresses in another consumer.

## Protocol and complete results

One shared machine-validation lock covered the final source build and all three
full matrices, in the declared order **package → growth-only → final-search**.
Each matrix reran actual pinned Python BASIC/USEARCH and .NET exact/USEARCH/HNSW,
at all original tiers. No repeat-until-win or residual rerun was performed.
The [existing methodology](../README.md) is unchanged: i7-13800H / Windows x64,
64D shared F32 inputs, seed 20261211, threshold 0.9, 16/128/64 graph settings,
100/1000 candidate caps, serial numerical/native calls, workstation GC, tiered
compilation disabled, two warmups and seven measured repetitions.

Each cell is **build / self / cross median milliseconds**. Parsing, process
startup and disposal are excluded; fit includes validation/grouping; self/cross
use a fitted index. This remains a precomputed-table workload, not pretrained
embedding inference. Raw samples, p95, throughput, managed allocations and
provenance:
[package](windows-x64-hnsw-final-package.json),
[growth-only](windows-x64-hnsw-final-growth.json),
[final-search](windows-x64-hnsw-final-search.json).

| Rows | Runtime / backend | Package window | Growth-only window | Final-search window |
|---:|:---|---:|---:|---:|
| 128 | Python BASIC | 0.396 / 1.643 / 1.600 | 0.394 / 1.563 / 1.516 | 0.392 / 1.684 / 1.652 |
| 128 | .NET exact | 0.140 / 0.122 / 0.160 | 0.126 / 0.117 / 0.136 | 0.150 / 0.131 / 0.165 |
| 128 | Python USEARCH | 1.705 / 3.506 / 2.507 | 1.593 / 3.156 / 2.556 | 1.812 / 3.484 / 2.315 |
| 128 | .NET USEARCH | 1.530 / 1.921 / 1.094 | 1.310 / 1.624 / 0.903 | 1.520 / 2.038 / 1.108 |
| 128 | .NET HNSW | 25.921 / 2.418 / 1.280 | 7.113 / 2.089 / 1.130 | 7.953 / 2.161 / 1.217 |
| 512 | Python BASIC | 1.040 / 6.852 / 6.429 | 0.923 / 6.119 / 5.778 | 1.000 / 6.927 / 6.009 |
| 512 | .NET exact | 0.506 / 1.503 / 1.702 | 0.415 / 1.428 / 1.382 | 0.440 / 1.542 / 1.415 |
| 512 | Python USEARCH | 17.454 / 22.111 / 15.707 | 15.278 / 19.204 / 13.008 | 16.059 / 19.388 / 12.601 |
| 512 | .NET USEARCH | 16.700 / 15.651 / 8.147 | 13.543 / 12.824 / 7.021 | 14.009 / 13.562 / 7.650 |
| 512 | .NET HNSW | 72.026 / 14.367 / 7.617 | 47.119 / 13.375 / 7.514 | 52.609 / 14.754 / 7.824 |
| 2048 | Python BASIC | 3.808 / 40.598 / 10.135 | 3.360 / 35.181 / 9.301 | 4.003 / 36.322 / 9.210 |
| 2048 | .NET exact | 1.651 / 20.785 / 4.676 | 1.616 / 21.940 / 4.619 | 1.693 / 25.692 / 6.336 |
| 2048 | Python USEARCH | 127.111 / 124.156 / 22.953 | 110.733 / 117.914 / 20.217 | 115.026 / 126.140 / 21.300 |
| 2048 | .NET USEARCH | 112.939 / 102.139 / 15.276 | 104.388 / 92.782 / 13.777 | 156.396 / 108.069 / 15.836 |
| 2048 | .NET HNSW | 279.995 / 82.464 / 11.754 | 275.170 / 81.388 / 11.556 | 285.301 / 80.945 / 11.337 |

## Allocation effects and remaining performance gaps

Current-thread managed allocations during the public HNSW operations:

| Rows | Fit bytes package → growth → final | Self bytes growth → final | Cross bytes growth → final |
|---:|---:|---:|---:|
| 128 | 268,871,320 → 497,536 → 497,536 | 463,720 → 425,032 | 322,328 → 302,984 |
| 512 | 270,147,680 → 1,970,552 → 1,970,552 | 1,852,120 → 1,697,368 | 1,311,608 → 1,232,360 |
| 2048 | 275,278,208 → 7,881,640 → 7,881,640 | 7,397,968 → 6,779,584 | 1,311,608 → 1,232,360 |

The query-allocation reduction is demonstrated end-to-end. Fit allocations are
unchanged from growth-only. These numbers are not RSS/native/live-memory
measurements, and do not imply that all allocations have disappeared.

**No broad latency improvement over growth-only is established.** At 128/512,
all three HNSW medians are slower in the final window. At 2048, build is
**275.170 → 285.301 ms**, self **81.388 → 80.945 ms**, and cross
**11.556 → 11.337 ms**. All values are retained. The final implementation's
128/512 fit medians remain substantially below the original package, but large
construction/neighbor selection is still costly and HNSW is a distinct graph
algorithm from upstream USEARCH.

The exact core, managed USEARCH wrapper and native DLL have **identical hashes
in all three windows**. Their movements provide evidence that the sequential
windows experienced changing scheduling/clocks, not proof that any particular
HNSW slowdown is noise. For example, unchanged native build at 2048 changes
**104.388 → 156.396 ms** between growth/final windows. The final native build
also loses to matched Python **115.026 ms**; its self/cross still win.
Exact remains below BASIC in all nine final cells. Native wins eight of nine,
not universal dominance. No further reruns were selected to remove the loss.

## Exact graph/search and correctness checks

The [final topology diagnostic](hnsw-topology-final-search.json), compared with
both [original package](hnsw-topology-package.json) and
[growth-only](hnsw-topology-source.json), retains byte-identical complete
serialized indexes for **all three tiers**. The ordered `(id, F32 distance)`
top-100 hashes for **every** fitted and cross-query vector are also identical.
The input hash is unchanged throughout.

All three full matrices retain **100% ordered deduplication decision agreement**
with pinned upstream BASIC. Recall@10 is unchanged:
HNSW **100% / 100% / 99.375%**;
USEARCH **100% / 99.0625% / 100%**.
No dtype, candidate budget, numerical tolerance or quality criterion changed.
The final source-consuming Release solution passed all **121 tests**, zero
skipped, and formatting verification.
Normal Hnsw.Net **0.1.4** references were then restored. The portable Release
solution build, all **121 tests**, formatting verification, four 0.1.0 package
builds and diff whitespace check completed. Existing NU1507 source-mapping
warnings remain; no commits, publishing or remote CI execution were required.

## Reproduce

Preserve complete runner outputs when switching dependencies. Inside one shared
validation acquisition, build the final source variant and run:

```pwsh
dotnet build SemHash.Net.sln -c Release -p:HnswNetProject="C:\path\to\Hnsw.Net.csproj"
python bench\compare.py --assembly artifacts\hnsw-package-baseline\SemHash.Comparison.dll --output bench\results\windows-x64-hnsw-final-package.json
python bench\compare.py --assembly artifacts\hnsw-source-frozen\SemHash.Comparison.dll --output bench\results\windows-x64-hnsw-final-growth.json
python bench\compare.py --assembly bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --output bench\results\windows-x64-hnsw-final-search.json
dotnet bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --hnsw-topology artifacts\comparison\windows-x64-hnsw-final-search\input.json bench\results\hnsw-topology-final-search.json
dotnet test SemHash.Net.sln -c Release --no-build --no-restore -p:HnswNetProject="C:\path\to\Hnsw.Net.csproj"
```

Use new output filenames for another run; do not overwrite preserved windows.
