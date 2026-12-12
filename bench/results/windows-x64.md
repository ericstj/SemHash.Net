# Windows x64 runtime comparison

Measured **2026-12-11**, Intel **Core i7-13800H**, 20 logical processors,
Windows 11 build 26200. Python **3.12.10**, .NET **10.0.16**, NumPy **2.5.5**,
single-thread OpenBLAS **0.3.34.237.2** (Haswell), Vicinity **0.4.6**,
pyversity **0.2.0**, Hnsw.Net **0.1.4**. SemHash source is pinned to
`c9fb22432be95adfc471964c59dcf2ce7fe07dfd`; both genuine USEARCH builds are
**2.26.6**, F32, serial scalar kernels, **NumKong/OpenMP disabled**.

The upstream default model is `minishlab/blink-8M-int8`; the Python wheel chose
**BF16** storage by default on this PC. Neither default is used for these tests:
both implementations explicitly use shared precomputed **F32** vectors, not
pretrained model encoding. This comparison does not imply parity to automatic
BF16 retrieval or measure checkpoint quality.

See [methodology and reproduction](../README.md) and [raw samples/metadata](windows-x64.json).
Dimension **64**, seed **20261211**, cosine threshold **0.9**, graph **16/128/64**,
**2** warmups and **7** measured repetitions. All implementations ran sequentially
under the shared validation gate. Timing excludes parsing, startup and index
disposal. Cross timings include matching precomputed-table encoder lookups.

## Elapsed milliseconds: median / p95

| Rows | Runtime / backend | Build | Self dedup | Cross dedup |
|---:|:---|---:|---:|---:|
| 128 | Python BASIC | 0.437 / 0.477 | 1.814 / 2.078 | 1.698 / 2.035 |
| 128 | .NET exact | 0.147 / 0.232 | 0.118 / 0.125 | 0.163 / 0.187 |
| 128 | Python USEARCH F32 | 1.836 / 2.310 | 3.504 / 4.254 | 2.516 / 2.854 |
| 128 | .NET USEARCH F32 | 2.018 / 2.088 | 2.215 / 2.330 | 1.200 / 1.370 |
| 128 | .NET Hnsw.Net | 27.314 / 27.967 | 2.511 / 2.693 | 1.438 / 1.901 |
| 512 | Python BASIC | 1.043 / 1.099 | 6.843 / 7.568 | 6.413 / 6.936 |
| 512 | .NET exact | 0.599 / 0.612 | 1.750 / 2.026 | 1.784 / 1.956 |
| 512 | Python USEARCH F32 | 16.280 / 16.575 | 26.502 / 28.099 | 14.517 / 15.680 |
| 512 | .NET USEARCH F32 | 23.206 / 24.449 | 20.295 / 20.692 | 10.826 / 11.025 |
| 512 | .NET Hnsw.Net | 73.444 / 75.064 | 15.445 / 15.750 | 8.817 / 9.180 |
| 2048 | Python BASIC | 3.801 / 4.179 | 39.313 / 39.621 | 10.039 / 10.821 |
| 2048 | .NET exact | 1.898 / 2.041 | 22.168 / 23.386 | 5.650 / 6.056 |
| 2048 | Python USEARCH F32 | 124.083 / 135.325 | 149.179 / 165.135 | 24.100 / 39.084 |
| 2048 | .NET USEARCH F32 | 271.330 / 287.838 | 179.530 / 211.759 | 23.949 / 25.790 |
| 2048 | .NET Hnsw.Net | 305.673 / 316.945 | 85.931 / 90.937 | 11.977 / 12.371 |

Query counts are **64 / 256 / 256**, respectively. p95 from seven samples is a
descriptive interpolated percentile, not a statistically strong tail estimate.

## Throughput at 2048 fitted rows

| Runtime / backend | Self rows/s | Cross query rows/s |
|:---|---:|---:|
| Python BASIC | 52,094 | 25,500 |
| .NET exact | 92,386 | 45,310 |
| Python USEARCH F32 | 13,728 | 10,622 |
| .NET USEARCH F32 | 11,408 | 10,689 |
| .NET Hnsw.Net | 23,833 | 21,373 |

All three tiers' build/self/cross throughput and .NET managed allocations are
in the JSON. Native allocations, RSS and cross-language memory ratios were
not measured.

## Observed quality

Every implementation produced **100% identical ordered selections and duplicate
identities/targets/exact flags** to Python BASIC. Numerical scores are checked by
the separate source-executed oracles, not claimed bitwise equal here.
Self kept **32 / 128 /
512** records; cross kept **32 / 128 / 128** query occurrences, including repeated
novel queries. Approximate retrieval can still differ beyond these decisions:

| Rows | Python USEARCH recall@10 | .NET USEARCH recall@10 | .NET Hnsw.Net recall@10 |
|---:|---:|---:|---:|
| 128 | 100% | 100% | 100% |
| 512 | 99.0625% | 99.0625% | 100% |
| 2048 | 100% | 100% | 99.375% |

Recall uses 32 evenly spaced near/novel queries and ten unique reference groups
per query, against actual BASIC retrieval. Exact .NET's public runtime exposes
deduplication decisions, not raw neighbors, so its ANN-style recall is not reported.

These are modest clustered datasets: exhaustive search was faster than either
ANN path here. They do **not** locate an ANN crossover point or predict
large-corpus scaling. Hnsw.Net is a distinct alternative graph algorithm, not a
USEARCH implementation. Native build times were higher through this .NET source
build/binding; the .NET USEARCH path was not uniformly faster. Separate native
compilers/binaries, per-query C ABI calls versus Python batch calls, SIMD versus
scalar kernels and result/encoder overhead preclude a language-only conclusion.
