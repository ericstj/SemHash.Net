using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using SemHashNet;

if (args.Length == 3 && args[0] == "--profile") { PhaseProfile.Run(args[1], args[2]); return; }
if (args.Length == 3 && args[0] == "--provenance") { SourceProvenance.Write(args[1], args[2]); return; }
if (args.Length == 3 && args[0] == "--hnsw-topology") { HnswTopology.Write(args[1], args[2]); return; }
if (args.Length != 2) throw new ArgumentException("Supply shared input JSON and output JSON paths.");
JsonSerializerOptions options = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower, WriteIndented = true };
Dataset data = JsonSerializer.Deserialize<Dataset>(File.ReadAllText(args[0]), options)!;
List<object> results = [];
foreach (Tier tier in data.Tiers)
{
    var lookup = tier.Queries.Zip(tier.QueryVectors).GroupBy(pair => pair.First)
        .ToDictionary(group => group.Key, group => group.First().Second);
    DelegateEncoder encoder = new(inputs => inputs.Select(input => lookup[(string)input]).ToArray());
    foreach (string backend in new[] { "basic", "usearch", "hnsw" })
    {
        IVectorIndexFactory? factory = backend switch { "usearch" => new USearchBackend(), "hnsw" => new HnswBackend(), _ => null };
        SemHash<string> Fit() => SemHashNet.SemHash.FromEmbeddings(tier.Records, tier.Vectors, encoder, factory);
        Dictionary<string, Samples> stages = [];
        stages["build"] = Measure(Fit, index => index.Dispose());
        using var fitted = Fit();
        stages["self"] = Measure(() => fitted.SelfDeduplicate(data.Threshold));
        stages["cross"] = Measure(() => fitted.Deduplicate(tier.Queries, data.Threshold));
        string[][]? nearest = null;
        if (factory is not null)
        {
            var unique = tier.Records.Zip(tier.Vectors).DistinctBy(pair => pair.First).ToArray();
            using var index = factory.Build(unique.Select(pair => (ReadOnlyMemory<float>)pair.Second).ToArray());
            nearest = Enumerable.Range(0, 32).Select(i => tier.QueryVectors[i * tier.QueryVectors.Length / 32]).Select(query => index.Search(query, 10)
                .Select(hit => unique[hit.Index].First).ToArray()).ToArray();
        }
        results.Add(new
        {
            backend,
            tier.Count,
            dimension = tier.Vectors[0].Length,
            query_count = tier.Queries.Length,
            stages,
            self = Signature(fitted.SelfDeduplicate(data.Threshold)),
            cross = Signature(fitted.Deduplicate(tier.Queries, data.Threshold)),
            nearest
        });
    }
}
File.WriteAllText(args[1], JsonSerializer.Serialize(new
{
    runtime = RuntimeInformation.FrameworkDescription,
    architecture = RuntimeInformation.ProcessArchitecture.ToString(),
    logical_processors = Environment.ProcessorCount,
    thread_policy = "Serial managed operations and native C ABI calls; workstation GC; tiered compilation disabled",
    native_kernel = "USEARCH 2.26.6, USEARCH_USE_NUMKONG=OFF",
    hnsw_assembly_version = typeof(HnswNet.HnswIndex).Assembly.GetName().Version!.ToString(),
    results
}, options));

Samples Measure<T>(Func<T> operation, Action<T>? cleanup = null)
{
    List<double> timings = [];
    List<long> allocations = [];
    for (int i = 0; i < data.Warmups + data.Repetitions; i++)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        T value = operation();
        double milliseconds = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
        if (i >= data.Warmups) { timings.Add(milliseconds); allocations.Add(allocated); }
        cleanup?.Invoke(value);
    }
    return new(timings.ToArray(), allocations.ToArray());
}

static object Signature(DeduplicationResult<string> result) => new
{
    selected = result.Selected,
    filtered = result.Filtered.Select(hit => new { record = hit.Record, duplicate_of = hit.DuplicateOf, exact = hit.Exact, score = hit.Score }).ToArray()
};

internal sealed record Tier(int Count, string[] Records, float[][] Vectors, string[] Queries, float[][] QueryVectors);
internal sealed record Dataset(int Seed, int Warmups, int Repetitions, float Threshold, Tier[] Tiers);
internal sealed record Samples(double[] Milliseconds, long[] AllocatedBytes);
