# USEARCH performance investigation

The [original report](windows-x64.md) and [raw samples](windows-x64.json) are
preserved. The follow-up uses the same pinned source, seed, F32 arrays, three
tiers, 16/128/64 graph settings, threshold, 100/1000 candidate policy, thread
limits and 2-warmup/7-repetition protocol. Precomputed-table encoding remains
explicit; no pretrained inference is involved.

## Attribution before changing the implementation

`SemHash.Comparison --profile` times the real public runtime, wrapping backend
construction/search to separate them from managed preprocessing/selection. It
counts current-thread managed allocations, not native memory. A sampled .NET
thread-stack trace also locates the native-call boundary and Hnsw.Net's
`SelectNeighbors`, `SearchLayer` and `DotProduct`. That trace includes waiting
finalizer/monitor stacks: its percentages are **sampled thread time, not CPU
percentages**. The phase measurements below are the quantitative attribution.

At 2048 records (1982 exact groups), backend calls consumed about **98%** of
USEARCH construction/self time. Repeated normalization, selection and
deduplication bookkeeping together were a few milliseconds, not the main gap.
`profile_native.py` also calls the **identical native DLL** through Python
ctypes. The initial same-DLL construction median was **159.382 ms**, versus
**158.342 ms** inside the .NET factory. Official Python direct Index construction
was **107.658 ms** batched and **112.913 ms** row-at-a-time. These diagnostics
exclude SemHash preprocessing and are **not replacements for the upstream
end-to-end benchmark**. They isolate native implementation/compiler cost rather
than assuming P/Invoke is the bottleneck.

## Targeted changes

1. **Native cosine vectorization.** Upstream `setup.py` builds its Windows Python
   extension with `/O2 /fp:fast`; the CMake C ABI build previously used MSVC's
   default precise floating-point mode. The production build now matches
   upstream's `/fp:fast`, keeping portable x64 code and NumKong/OpenMP disabled.
   MSVC **19.51.36231** `/Qvec-report:2` confirms the actual cosine reduction in
   `index_plugins.hpp:2308`: **C5002, reason 1105, not vectorized** with
   `/fp:precise`; **C5001, loop vectorized** with `/fp:fast`. Linux CMake already
   enabled `-ffast-math`. No upstream source/algorithm, storage precision, query
   expansion or native dependency was changed.
2. **Native wrapper allocations.** Validate supplied memory slices directly and
   pin spans for synchronous insertion rather than cloning each vector twice.
   Native USEARCH still copies stored data. Search uses bounded stack scratch
   for up to 256 neighbors and pooled scratch for larger requests; returned
   neighbors remain independently owned arrays. Explicit pointer interop avoids
   array marshalling, and result conversion is a simple loop. SafeHandle
   ownership, per-index locking, finite checks, dimensions and errors are retained.
3. **No speculative core rewrite.** The exact core's dot product already uses
   `Vector<float>` (AVX2 on this PC). Instrumentation did not justify adding a
   TensorPrimitives dependency or changing its working reduction/selection code.
   Cached Hnsw.Net 0.1.4's internal graph build/search dominates its wrapper;
   its implementation and public parameters are unchanged.

## Instrumented phase medians

These are separate five-sample diagnostic windows with two warmups, not the
seven-sample main benchmark. Build diagnostics include disposal. Scheduler/clock
variation is visible: allocation-only changes do not demonstrate a timing win.

| USEARCH phase | Original ms | Wrapper-only ms, original DLL | Full optimization ms | Managed bytes before → after |
|:---|---:|---:|---:|---:|
| Build | 160.609 | 162.516 | 115.439 | 6,176,728 → 5,066,752 |
| Self | 149.148 | 155.496 | 105.813 | 6,303,904 → 3,465,680 |
| Cross | 20.205 | 21.576 | 15.155 | 1,171,400 → 807,672 |

Inside the factory specifically, build allocations fell **1,110,368 → 392 bytes**;
self-search allocations fell **4,471,392 → 1,633,168 bytes**. This does not count
native graph memory. Full raw phase samples: [before](profile-before.json),
[wrapper-only](profile-managed-only.json), [after](profile-after.json).

A same-window native diagnostic repeated the old/new C ABI binaries through the
same ctypes harness: construction **173.002 → 104.014 ms**, all fitted-row
100-neighbor searches **176.956 → 102.588 ms**. Raw results:
[before](native-before-rerun.json), [after](native-after.json). This is compiler
and native-kernel evidence, not an isolated C#/Python language speedup.

## Numerical and topology checks

All five official Python precision oracles retain their original **1e-5**
distance tolerance and exact expected keys. The managed core's original source
oracles are unchanged. Added tests check sliced input ownership, non-finite query
rejection and retained large-query results across scratch reuse and disposal.

The original and optimized native diagnostics serialize to the **same complete
index bytes**, SHA-256
`4d4be70b9e958bc818cdea8cee585dae8390476cfdfdb47076a1b498d0f75382`:
the 1982-row F32 vectors and graph topology are byte-identical. Some raw top-100
search outputs nevertheless change under floating-point reassociation; this is
not a claim of bitwise raw-neighbor parity. Full benchmark decision agreement
and recall are checked separately against actual upstream BASIC.

The 128/512-row diagnostics likewise retain byte-identical complete indexes
(124/496 exact groups), and their raw search-output hashes are unchanged:
[128 before](native-before-128.json), [128 after](native-after-128.json),
[512 before](native-before-512.json), [512 after](native-after-512.json).

## Full repeated matrix

The preserved binary snapshot and current implementation were rerun, together
with the unchanged Python upstream, in **one serialized performance window**.
Each cell is **build / self / cross median milliseconds**, with every original
tier/mode retained. Complete p95, throughput, managed allocations, seven raw
samples, native DLL hashes and compiled-source PDB checksums are in
[before rerun](windows-x64-before-rerun.json) and
[optimized rerun](windows-x64-optimized.json). The generated input SHA-256 agrees.

| Rows | Runtime / backend | Before rerun | After rerun |
|---:|:---|---:|---:|
| 128 | Python BASIC | 0.527 / 1.932 / 1.877 | 0.422 / 1.597 / 1.636 |
| 128 | .NET exact | 0.157 / 0.103 / 0.142 | 0.136 / 0.123 / 0.161 |
| 128 | Python USEARCH F32 | 1.924 / 3.546 / 2.878 | 1.719 / 3.595 / 2.597 |
| 128 | .NET USEARCH F32 | 2.011 / 2.085 / 1.115 | 1.436 / 1.723 / 0.989 |
| 128 | .NET Hnsw.Net | 24.345 / 2.284 / 1.173 | 23.242 / 2.193 / 1.208 |
| 512 | Python BASIC | 1.123 / 8.332 / 7.197 | 1.030 / 7.096 / 6.011 |
| 512 | .NET exact | 0.467 / 1.506 / 1.601 | 0.476 / 1.694 / 1.563 |
| 512 | Python USEARCH F32 | 15.427 / 19.295 / 13.871 | 15.775 / 20.106 / 12.972 |
| 512 | .NET USEARCH F32 | 21.650 / 20.576 / 10.820 | 15.156 / 13.988 / 8.359 |
| 512 | .NET Hnsw.Net | 86.567 / 14.312 / 7.793 | 69.312 / 15.039 / 8.457 |
| 2048 | Python BASIC | 3.722 / 38.855 / 9.202 | 3.420 / 36.267 / 10.318 |
| 2048 | .NET exact | 1.850 / 21.438 / 5.177 | 1.724 / 24.130 / 5.101 |
| 2048 | Python USEARCH F32 | 172.623 / 211.079 / 35.997 | 179.284 / 205.284 / 36.941 |
| 2048 | .NET USEARCH F32 | 256.764 / 234.771 / 32.312 | 161.098 / 145.338 / 19.898 |
| 2048 | .NET Hnsw.Net | 498.272 / 150.581 / 20.457 | 508.357 / 133.401 / 17.468 |

Optimized .NET USEARCH medians were below matched Python USEARCH in all nine
measured cells. The 512-row build margin is small, not a universal guarantee.
The exact core remains faster than BASIC in every measured cell. Neither result
establishes dominance for every dataset, CPU, dtype or graph configuration.

All ordered deduplication identities/targets/flags still agree **100%** with
upstream BASIC. Native recall@10 stays **100% / 99.0625% / 100%** and Hnsw.Net
stays **100% / 100% / 99.375%**, exactly as before. No smaller candidate budget,
changed topology, checkpoint/dtype switch or skipped tier was used to obtain
the measured native improvement.

There is substantial environmental variation: unchanged Python USEARCH's
2048-row build was originally **124.083 ms**, and is **179.284 ms** in this
rerun. The unchanged exact/Hnsw.Net assemblies also move in both directions;
exact self time at 2048 is **21.438 → 24.130 ms**, and Hnsw.Net build is
**498.272 → 508.357 ms**. These regressions are retained, not removed as outliers.
Clock/affinity are OS-managed. Cross-window timing differences must not all be
attributed to code changes; the native compiler diagnostics and deterministic
allocation reductions provide independent evidence for the targeted fixes.

### Remaining alternative-backend cost

Hnsw.Net is a different graph algorithm and does not uniformly beat upstream.
The phase profile attributes roughly **274 / 277 ms** of its build to the
underlying backend, with **270,212,880** managed bytes inside the factory at
2048 rows. Even 128-row main-benchmark construction allocates **268,871,320**
bytes overall. Its wrapper is not the dominant cost, and its dependency was not
modified. The concrete next step is reducing Hnsw.Net's internal storage/build
allocations and neighbor-selection work in that library, then consuming a
reviewed package release and repeating this matrix with recall/topology checks.
Changing this wrapper to exact search or another backend to manufacture a win
would not be an equivalent optimization.

## Correctness and packaging validation

After the full matrix, Release build and all **121 Windows tests** completed
with zero failures/skips. The updated pointer/scratch implementation also
completed all **21 Linux backend tests**. Existing upstream fixture tolerances
were not relaxed. Formatting verification and packing all four 0.1.0 packages
completed; the build retains the machine's existing NU1507 source-mapping
warnings. Final Windows commands:

```pwsh
dotnet build SemHash.Net.sln -c Release --no-restore --verbosity quiet
dotnet test SemHash.Net.sln -c Release --no-build --no-restore --verbosity quiet
dotnet format SemHash.Net.sln --verify-no-changes --no-restore --verbosity quiet
dotnet pack SemHash.Net.sln -c Release --no-build --no-restore -o artifacts --verbosity quiet
```

## Reproduce diagnostics

Run all commands serially inside the same validation gate as other workloads:

```pwsh
dotnet build bench\SemHash.Comparison -c Release
python bench\compare.py --assembly artifacts\performance-baseline\SemHash.Comparison.dll --output bench\results\windows-x64-before-rerun.json
python bench\compare.py --assembly bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --output bench\results\windows-x64-optimized.json
dotnet bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --profile artifacts\performance-baseline\input.json bench\results\profile-after.json
dotnet-trace collect --providers Microsoft-DotNETCore-SampleProfiler --duration 00:00:30 --output artifacts\profile-after.nettrace -- dotnet bench\SemHash.Comparison\bin\Release\net10.0\SemHash.Comparison.dll --profile artifacts\performance-baseline\input.json bench\results\profile-after.json
python bench\profile_native.py --library native-assets\win-x64\native\libusearch_c.dll --input artifacts\performance-baseline\input.json --output bench\results\native-after.json
```

The input can also be regenerated byte-for-byte by `compare.py`. Native loop
diagnostics compile the unchanged `c\lib.cpp` with `/c /std:c++17 /O2 /Ob2 /MT
/DNDEBUG /DUSEARCH_USE_NUMKONG=0 /DUSEARCH_USE_OPENMP=0 /Qvec-report:2` and compare
`/fp:precise` with `/fp:fast`. They do not replace the packaged DLL. Raw traces,
compiler logs and the original binary snapshot remain ignored local artifacts.
