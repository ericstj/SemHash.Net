using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text.Json;
using SemHashNet;

internal static class PhaseProfile
{
    internal static void Run(string input, string output)
    {
        JsonSerializerOptions options = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower, WriteIndented = true };
        Dataset data = JsonSerializer.Deserialize<Dataset>(File.ReadAllText(input), options)!;
        Tier tier = data.Tiers.Single(tier => tier.Count == 2048);
        var lookup = tier.Queries.Zip(tier.QueryVectors).GroupBy(pair => pair.First)
            .ToDictionary(group => group.Key, group => group.First().Second);
        DelegateEncoder encoder = new(inputs => inputs.Select(input => lookup[(string)input]).ToArray());
        List<object> samples = [];
        foreach (bool native in new[] { true, false })
        {
            var factory = new TimedFactory(native ? new USearchBackend() : new HnswBackend());
            SemHash<string> Fit() => SemHashNet.SemHash.FromEmbeddings(tier.Records, tier.Vectors, encoder, factory);
            for (int i = 0; i < 7; i++)
            {
                Measure("build", () => { using var fitted = Fit(); });
                using var fitted = Fit();
                Measure("self", () => fitted.SelfDeduplicate(data.Threshold));
                Measure("cross", () => fitted.Deduplicate(tier.Queries, data.Threshold));

                void Measure(string stage, Action action)
                {
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                    factory.Reset();
                    long allocated = GC.GetAllocatedBytesForCurrentThread();
                    long start = Stopwatch.GetTimestamp();
                    action();
                    double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    long bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
                    if (i >= 2) samples.Add(new
                    {
                        backend = native ? "usearch" : "hnsw",
                        stage,
                        elapsed_ms = elapsed,
                        allocated_bytes = bytes,
                        backend_ms = factory.Milliseconds,
                        backend_allocated_bytes = factory.AllocatedBytes,
                        backend_calls = factory.Calls
                    });
                }
            }
        }
        File.WriteAllText(output, JsonSerializer.Serialize(new
        {
            runtime = RuntimeInformation.FrameworkDescription,
            vector128 = Vector128.IsHardwareAccelerated,
            vector256 = Vector256.IsHardwareAccelerated,
            vector512 = Vector512.IsHardwareAccelerated,
            count = tier.Count,
            dimension = tier.Vectors[0].Length,
            description = "Instrumented wall-clock/managed allocations; backend time includes wrapper/native work. Build also includes disposal. Two warmups, five measured repetitions.",
            samples
        }, options));
    }

    private sealed class TimedFactory(IVectorIndexFactory factory) : IVectorIndexFactory
    {
        internal double Milliseconds;
        internal long AllocatedBytes;
        internal int Calls;
        internal void Reset() { Milliseconds = 0; AllocatedBytes = 0; Calls = 0; }

        public IVectorIndex Build(IReadOnlyList<ReadOnlyMemory<float>> vectors)
        {
            long allocated = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            var index = factory.Build(vectors);
            Milliseconds += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            AllocatedBytes += GC.GetAllocatedBytesForCurrentThread() - allocated;
            Calls++;
            return new TimedIndex(index, this);
        }

        private sealed class TimedIndex(IVectorIndex index, TimedFactory factory) : IVectorIndex
        {
            public bool InclusiveThreshold => index.InclusiveThreshold;
            public IReadOnlyList<VectorNeighbor> Search(float[] vector, int count)
            {
                long allocated = GC.GetAllocatedBytesForCurrentThread();
                long start = Stopwatch.GetTimestamp();
                var hits = index.Search(vector, count);
                factory.Milliseconds += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                factory.AllocatedBytes += GC.GetAllocatedBytesForCurrentThread() - allocated;
                factory.Calls++;
                return hits;
            }
            public void Dispose() => index.Dispose();
        }
    }
}
