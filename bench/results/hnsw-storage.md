# Hnsw.Net source storage comparison

This is **local source-consumer validation**, not a released dependency update.
Normal SemHash.Hnsw builds still reference published **Hnsw.Net 0.1.4**. A
`HnswNetProject` override selects frozen development source whose assembly
version is **0.1.5.0**, SHA-256
`4901e755dd3605c9509b25c7f945beb627033b7270835fa3b00926da7e9a0ea4`.
The source build uses bounded geometric heap-vector growth instead of reserving
an approximately 256 MiB first chunk. Packing with the override is rejected.

The [original baseline](windows-x64.md), [native optimization report](optimization.md)
and their raw results are preserved. These new runs repeat **all 15 original
runtime/backend/tier configurations** with the same seed, data, F32 storage,
16/128/64 settings, threshold, caps, threads, workstation GC, disabled tiered
compilation and 2-warmup/7-repetition protocol on the same i7-13800H / Windows x64.
Cached-package and frozen-source runs occurred sequentially under **one shared
validation lock**, including the intervening source build. No pretrained model
or encoder inference is measured. See [methodology](../README.md).

## Construction memory and time

Managed bytes count current-thread allocation during the complete public fit,
including grouping and validation. They are **not** RSS, native memory or live
retained storage. Allocation improvements are deterministic in these samples;
latency is subject to clock/scheduling variation.

| Original rows | Hnsw.Net 0.1.4 fit bytes | Frozen source fit bytes | Before fit median ms | Source fit median ms |
|---:|---:|---:|---:|---:|
| 128 | 268,871,320 | 497,536 | 25.1643 | 7.7593 |
| 512 | 270,147,680 | 1,970,552 | 74.9724 | 52.1821 |
| 2048 | 275,279,104 | 7,881,640 | 282.8049 | 286.4351 |

The small-index allocation problem is removed, with improved 128/512-row fit
medians. **The 2048-row fit did not improve**, and self/cross medians did not
improve in this window. This is not a general HNSW speedup claim. Graph building
and neighbor-selection work remain substantial; Hnsw.Net is also a different
algorithm from USEARCH, not a way to claim equal-algorithm upstream superiority.

## Complete repeated matrix

Each cell is **build / self / cross median milliseconds**. Full p95, throughput,
managed allocations, seven samples, versions, input/binary hashes and compiled
source checksums are retained in [cached-package JSON](windows-x64-hnsw-package-rerun.json)
and [frozen-source JSON](windows-x64-hnsw-source.json). All losing/noisy cells are
included. The input SHA-256 is identical.

| Rows | Runtime / backend | Cached-package window | Frozen-source window |
|---:|:---|---:|---:|
| 128 | Python BASIC | 0.434 / 1.772 / 1.638 | 0.396 / 1.682 / 1.620 |
| 128 | .NET exact | 0.150 / 0.116 / 0.152 | 0.139 / 0.135 / 0.164 |
| 128 | Python USEARCH F32 | 1.840 / 3.850 / 2.546 | 1.807 / 3.916 / 2.578 |
| 128 | .NET USEARCH F32 | 1.440 / 1.837 / 1.017 | 1.687 / 1.955 / 1.084 |
| 128 | .NET Hnsw.Net | 25.164 / 2.221 / 1.152 | 7.759 / 2.278 / 1.230 |
| 512 | Python BASIC | 0.954 / 6.201 / 5.941 | 1.000 / 6.901 / 6.397 |
| 512 | .NET exact | 0.451 / 1.393 / 1.414 | 0.451 / 1.713 / 1.551 |
| 512 | Python USEARCH F32 | 15.600 / 24.494 / 16.566 | 15.172 / 20.951 / 13.946 |
| 512 | .NET USEARCH F32 | 14.615 / 14.256 / 8.417 | 14.907 / 15.067 / 8.487 |
| 512 | .NET Hnsw.Net | 74.972 / 15.989 / 8.625 | 52.182 / 16.137 / 8.890 |
| 2048 | Python BASIC | 4.215 / 44.558 / 11.343 | 3.543 / 39.033 / 9.815 |
| 2048 | .NET exact | 1.927 / 22.419 / 5.119 | 2.083 / 30.515 / 6.398 |
| 2048 | Python USEARCH F32 | 120.151 / 122.493 / 21.328 | 121.094 / 150.000 / 22.585 |
| 2048 | .NET USEARCH F32 | 109.879 / 101.545 / 13.750 | 127.425 / 112.062 / 16.349 |
| 2048 | .NET Hnsw.Net | 282.805 / 88.283 / 11.872 | 286.435 / 89.940 / 12.354 |

**Exact core, managed USEARCH wrapper and native DLL hashes are unchanged**
between these windows. Their timing movements are not effects of Hnsw.Net's
storage change. The exact core still beats BASIC in all nine cells. Native
USEARCH beats matched Python USEARCH in eight of nine source-window medians,
but its 2048-row build is **127.425 versus 121.094 ms**. The earlier native
optimization window had nine wins; that historical result must not be presented
as a universal or current-run guarantee. Unchanged exact self time likewise
moves from **22.419 to 30.515 ms** at 2048 rows. Neither unchanged implementation
nor any losing tier is removed from the comparison.

## Graph, numerical and decision identity

Separate [cached-package](hnsw-topology-package.json) and
[source](hnsw-topology-source.json) diagnostics construct the same unique-group
indexes through Hnsw.Net's public API, with the satellite's exact parameters.
For **all three tiers** they have identical:

- Complete serialized-index SHA-256: vectors, graph links and index metadata.
- Ordered top-100 `(id, F32 distance)` byte hashes for **every** fitted vector
  and every cross-query vector, not only the 32 recall probes.

The corpus has 124/496/1982 unique groups. Hashes and the loaded dependency
assembly version/hash are included in those diagnostics. The source matrix also
records portable-PDB checksums for its 12 underlying Hnsw.Net source documents.
These are actual compiled-source checksums, not a claim that a version string
alone pins unpublished working-tree code.

All ordered deduplication identities, canonical targets and exact flags retain
**100%** agreement with actual upstream BASIC. Hnsw.Net recall@10 stays
**100% / 100% / 99.375%**; USEARCH stays **100% / 99.0625% / 100%**. The full
upstream numerical fixtures retain their original tolerances. No changed
topology, reduced search budget, precision change or weaker quality criterion
was used for the allocation improvement.

## Reproduce the source-consumer variant

Run the complete package/source window serially under the same validation gate.
Build the package variant first and preserve its complete runner output in
`artifacts\hnsw-package-baseline`, then build with an explicit project path.
The raw inputs can be regenerated byte-for-byte by `compare.py`.

```pwsh
dotnet build SemHash.Net.sln -c Release
New-Item -ItemType Directory -Force artifacts\hnsw-package-baseline | Out-Null
Copy-Item bench\SemHash.Comparison\bin\Release\net10.0\* artifacts\hnsw-package-baseline -Recurse -Force
python bench\compare.py --assembly artifacts\hnsw-package-baseline\SemHash.Comparison.dll --output bench\results\windows-x64-hnsw-package-rerun.json
dotnet artifacts\hnsw-package-baseline\SemHash.Comparison.dll --hnsw-topology artifacts\comparison\windows-x64-hnsw-package-rerun\input.json bench\results\hnsw-topology-package.json
dotnet build SemHash.Net.sln -c Release -p:HnswNetProject="C:\path\to\Hnsw.Net.csproj"
python bench\compare.py --assembly bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --output bench\results\windows-x64-hnsw-source.json
dotnet bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --hnsw-topology artifacts\comparison\windows-x64-hnsw-source\input.json bench\results\hnsw-topology-source.json
dotnet test SemHash.Net.sln -c Release --no-build --no-restore -p:HnswNetProject="C:\path\to\Hnsw.Net.csproj"
```

Do not publish the source-consuming satellite or describe these source results
as the performance of its unchanged public 0.1.4 dependency. Consume a reviewed
Hnsw.Net release before changing normal package metadata.

## Validation

The source-consuming Release solution passed all **121 tests**, zero skipped,
and formatting verification. Packing with `HnswNetProject` was explicitly
checked to fail without producing a package. Normal package references were
then restored; the portable Release build, **121 tests**, formatting verification
and packing all four 0.1.0 packages completed. Existing NU1507 source-mapping
warnings remain. No production core, native interop, native binary or public
package-version change was required for this source-consumer comparison.
