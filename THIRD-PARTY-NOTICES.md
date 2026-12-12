# Third-party notices

## SemHash

The managed runtime is derived from [MinishLab/semhash](https://github.com/MinishLab/semhash),
commit `c9fb22432be95adfc471964c59dcf2ce7fe07dfd` (2026-11-28).
The exact upstream license is reproduced below.

MIT License

Copyright (c) 2024 The Minish Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## pyversity

`Diversification.cs` derives the default MMR, MSD, COVER, DPP and SSD selection
algorithms from [Pringled/pyversity](https://github.com/Pringled/pyversity),
release 0.2.0. SemHash delegates selection to this dependency. Its exact license:

MIT License

Copyright (c) 2025 Thomas van Dongen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Optional dependencies and models

SemHash.Model2Vec references the published Model2Vec.Net 0.1.3 package (MIT),
not sibling source trees. Its transitive packages retain their own licenses.
No pretrained model weights are distributed. A model's checkpoint license and
usage terms are separate from these source licenses; review them before use.

## Hnsw.Net and native USEARCH

SemHash.Hnsw references published Hnsw.Net 0.1.4 (MIT). Its HNSW implementation
is consumed through its public API, not copied into this repository.

SemHash.USearch includes a native build of official
[unum-cloud/USearch v2.26.6](https://github.com/unum-cloud/USearch/tree/a985f77553d2d58d5ef1516eafaae81480bb3c30),
commit `a985f77553d2d58d5ef1516eafaae81480bb3c30`. Its Apache-2.0 license is
reproduced unmodified in `licenses/USEARCH-LICENSE` in the native satellite.
The upstream C and C# binding sources were consulted for the C ABI declarations;
this package exposes only the small subset needed for immutable cosine search.
Official Cloud.Unum.USearch was not cached locally, so the satellite builds
official C++ source and uses that C ABI directly, without downloading a NuGet
package from an alternative source. Upstream source is unmodified. Build
configuration disables optional NumKong/OpenMP/Jemalloc dependencies and uses
the real USEARCH graph implementation with scalar cosine kernels. Windows
builds link the MSVC runtime statically. No NumKong or other submodule code is
incorporated by this configuration.
