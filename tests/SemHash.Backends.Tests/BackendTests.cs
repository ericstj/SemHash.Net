using System.Text.Json;
using SemHashNet;
using Xunit;

namespace SemHash.Backends.Tests;

public class BackendTests
{
    private static IVectorIndexFactory Factory(bool native) => native ? new USearchBackend() : new HnswBackend();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ActualBackendsPreserveGroupsExplanationsAndCrossDatasetIsolation(bool native)
    {
        using var index = SemHashNet.SemHash.FromEmbeddings(["a", "a", "b", "c", "zero"],
            [[1, 0], [0, -1], [0.99f, 0.01f], [0, 1], [0, 0]], backend: Factory(native));
        var result = index.SelfDeduplicate(0.9f);
        Assert.Equal(new[] { "a", "c", "zero" }, result.Selected);
        Assert.Equal(new[] { "a", "b" }, result.Filtered.Select(hit => hit.Record));
        Assert.True(result.Filtered[0].Exact);
        Assert.False(result.Filtered[1].Exact);
        Assert.Equal("a", result.Filtered[1].DuplicateOf);
        Assert.Equal(new[] { "a", "c", "zero" }, result.WithThreshold(0.99f).Selected);
        var cross = index.Deduplicate(["new", "a", "near", "new"], 0.9f,
            [[0, -1], [0, 1], [1, 0], [0, -1]]);
        Assert.Equal(new[] { "new", "new" }, cross.Selected);
        Assert.Equal(new[] { "a", "near" }, cross.Filtered.Select(hit => hit.Record));
        Assert.Equal(5, index.SelfFilterOutliers(0).Selected.Count);
        Assert.Equal(2, index.SelfFindRepresentative(2).Selected.Count);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ThresholdBoundaryMatchesBackendConvention(bool native)
    {
        using var index = SemHashNet.SemHash.FromEmbeddings(["x", "y"], [[1, 0], [0, 1]], backend: Factory(native));
        var result = index.SelfDeduplicate(0);
        Assert.Equal(2, result.Selected.Count);
        using var equalVectors = SemHashNet.SemHash.FromEmbeddings(["a", "b"], [[1, 0], [1, 0]], backend: Factory(native));
        Assert.Equal(2, equalVectors.SelfDeduplicate(1).Selected.Count);
        using var exact = SemHashNet.SemHash.FromEmbeddings(["x", "y"], [[1, 0], [0, 1]]);
        Assert.Single(exact.SelfDeduplicate(0).Selected);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SelfRankingDropsFirstNeighborAndRankTiesKeepInputOrder(bool native)
    {
        using var index = SemHashNet.SemHash.FromEmbeddings(["a", "b", "c"], [[1, 0], [1, 0], [1, 0]], backend: Factory(native));
        var ranking = index.SelfFilterOutliers(0);
        Assert.Equal(new[] { "a", "b", "c" }, ranking.Selected);
        using var backend = Factory(native).Build(new ReadOnlyMemory<float>[] { new float[] { 1, 0 }, new float[] { 1, 0 }, new float[] { 1, 0 } });
        float similarity = 1 - backend.Search([1, 0], 3)[1].Distance;
        Assert.All(ranking.ScoresSelected, score => Assert.Equal(similarity, score));
        using var singleton = SemHashNet.SemHash.FromEmbeddings(["a"], [[1, 0]], backend: Factory(native));
        Assert.True(float.IsNaN(Assert.Single(singleton.SelfFilterOutliers(0).ScoresSelected)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DenseClustersAndRetainedSelfResultsSurviveDisposal(bool native)
    {
        string[] records = Enumerable.Range(0, 1005).Select(i => $"r{i}").ToArray();
        using var index = SemHashNet.SemHash.FromEmbeddings(records, records.Select(_ => new float[] { 1, 0 }).ToArray(), backend: Factory(native));
        var result = index.SelfDeduplicate(0.9f);
        Assert.Single(result.Selected);
        Assert.Equal(1004, result.Filtered.Count);
        index.Dispose();
        Assert.Throws<ObjectDisposedException>(() => index.SelfDeduplicate());
        Assert.Single(result.WithThreshold(0.95f).Selected);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SearchReturnsValidOrderedNeighborsAndHighRecallOnSmallDeterministicData(bool native)
    {
        Random random = new(42);
        float[][] vectors = Enumerable.Range(0, 128).Select(_ => Enumerable.Range(0, 16).Select(_ => random.NextSingle() - 0.5f).ToArray()).ToArray();
        using var backend = Factory(native).Build(vectors.Select(vector => (ReadOnlyMemory<float>)vector).ToArray());
        int recovered = 0;
        foreach (float[] query in vectors.Take(20))
        {
            var hits = backend.Search(query, 10);
            Assert.Equal(10, hits.Count);
            Assert.Equal(hits.OrderBy(hit => hit.Distance), hits);
            Assert.Equal(10, hits.Select(hit => hit.Index).Distinct().Count());
            var expected = vectors.Select((vector, i) => (Index: i, Score: Cosine(vector, query)))
                .OrderByDescending(hit => hit.Score).Take(10).Select(hit => hit.Index).ToHashSet();
            recovered += hits.Count(hit => expected.Contains(hit.Index));
        }
        Assert.True(recovered >= 190, $"Observed recall@10: {recovered}/200; expected at least 95% for this fixture.");
    }

    [Fact]
    public void NativeSearchMatchesOfficialPythonUsearchF32Oracle()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "usearch-oracle.json")));
        var root = document.RootElement;
        float[][] vectors = root.GetProperty("vectors").Deserialize<float[][]>()!;
        using var backend = new USearchBackend().Build(vectors.Select(vector => (ReadOnlyMemory<float>)vector).ToArray());
        foreach (var test in root.GetProperty("queries").EnumerateArray())
        {
            var hits = backend.Search(test.GetProperty("vector").Deserialize<float[]>()!, 5);
            Assert.Equal(test.GetProperty("keys").Deserialize<int[]>(), hits.Select(hit => hit.Index));
            float[] distances = test.GetProperty("distances").Deserialize<float[]>()!;
            for (int i = 0; i < hits.Count; i++) Assert.InRange(Math.Abs(distances[i] - hits[i].Distance), 0, 1e-5f);
        }
    }

    private static float Cosine(float[] a, float[] b) => a.Zip(b).Sum(pair => pair.First * pair.Second) /
        MathF.Sqrt(a.Sum(x => x * x) * b.Sum(x => x * x));

    [Fact]
    public void NativeBuildCopiesOnlySuppliedMemorySlices()
    {
        float[] storage = [float.NaN, 1, 0, float.NaN, 0, 1, float.NaN];
        using var backend = new USearchBackend().Build(new ReadOnlyMemory<float>[]
        {
            storage.AsMemory(1, 2), storage.AsMemory(4, 2)
        });
        Array.Fill(storage, float.NaN);
        Assert.Equal(0, backend.Search([1, 0], 1)[0].Index);
        Assert.Equal(1, backend.Search([0, 1], 1)[0].Index);
        Assert.Throws<ArgumentException>(() => backend.Search([float.NaN, 0], 1));
    }

    [Fact]
    public void NativeLargeSearchResultsOwnTheirStorageAcrossCallsAndDisposal()
    {
        var vectors = Enumerable.Range(0, 300).Select(i =>
            (ReadOnlyMemory<float>)new float[] { MathF.Cos(i), MathF.Sin(i) }).ToArray();
        using var backend = new USearchBackend().Build(vectors);
        var first = backend.Search([1, 0], 300);
        var snapshot = first.ToArray();
        Assert.Equal(300, first.Count);
        _ = backend.Search([0, 1], 300);
        _ = backend.Search([-1, 0], 10);
        backend.Dispose();
        Assert.Equal(snapshot, first);
    }

    [Theory]
    [InlineData(USearchQuantization.Float64, "f64")]
    [InlineData(USearchQuantization.Float16, "f16")]
    [InlineData(USearchQuantization.BFloat16, "bf16")]
    [InlineData(USearchQuantization.Int8, "i8")]
    public void NativeQuantizationMatchesOfficialPythonOracle(USearchQuantization quantization, string dtype)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "usearch-oracle.json")));
        var root = document.RootElement;
        var vectors = root.GetProperty("vectors").Deserialize<float[][]>()!;
        using var backend = new USearchBackend(quantization: quantization).Build(
            vectors.Select(vector => (ReadOnlyMemory<float>)vector).ToArray());
        var cases = root.GetProperty("quantization_cases").EnumerateArray().Single(test => test.GetProperty("dtype").GetString() == dtype);
        foreach (var test in cases.GetProperty("queries").EnumerateArray())
        {
            var hits = backend.Search(test.GetProperty("vector").Deserialize<float[]>()!, 5);
            Assert.Equal(test.GetProperty("keys").Deserialize<int[]>(), hits.Select(hit => hit.Index));
            var distances = test.GetProperty("distances").Deserialize<float[]>()!;
            for (int i = 0; i < hits.Count; i++) Assert.InRange(Math.Abs(distances[i] - hits[i].Distance), 0, 1e-5f);
        }
    }

    [Fact]
    public void InvalidNativeStoragePrecisionIsRejectedBeforeLoading()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new USearchBackend(quantization: (USearchQuantization)999)
            .Build(new ReadOnlyMemory<float>[] { new float[] { 1, 0 } }));
    }

    [Fact]
    public void NativeIndexesSupportConcurrentConstructionAndSerializedSearch()
    {
        Parallel.For(0, 8, _ =>
        {
            using var index = SemHashNet.SemHash.FromEmbeddings(["a", "b"], [[1, 0], [0.99f, 0.01f]], backend: new USearchBackend());
            Parallel.For(0, 8, _ => Assert.Single(index.SelfDeduplicate().Selected));
        });
    }

    [Fact]
    public void NativeZeroDistanceDoesNotBypassExactCosineRescoring()
    {
        ReadOnlyMemory<float>[] vectors = [new float[] { 0, 0 }, new float[] { 0, 0 }, new float[] { 1, 0 }];
        using var backend = new USearchBackend().Build(vectors);
        Assert.Equal(new float[] { 0, 0, 1 }, backend.Search([0, 0], 3).Select(hit => hit.Distance));
        using var index = SemHashNet.SemHash.FromEmbeddings(["zero-a", "zero-b", "x"],
            vectors.Select(vector => vector.ToArray()).ToArray(), backend: new USearchBackend());
        Assert.Equal(new[] { "zero-a", "zero-b", "x" }, index.SelfDeduplicate().Selected);
        Assert.Equal(new float[] { 0.5f, 0.5f, 0 }, index.SelfFilterOutliers(0).ScoresSelected);
    }

    [Fact]
    public void CappedThresholdSearchRetriesAndFallsBackToSelectedCanonicals()
    {
        var factory = new CappedFactory();
        string[] records = Enumerable.Range(0, 1002).Select(i => $"r{i}").ToArray();
        using var index = SemHashNet.SemHash.FromEmbeddings(records,
            records.Select((_, i) => new float[] { 1, i * 1e-8f }).ToArray(), backend: factory);
        var result = index.SelfDeduplicate();
        Assert.Single(result.Selected);
        Assert.Contains(100, factory.Queries);
        Assert.Contains(1000, factory.Queries);
        int calls = factory.Queries.Count;
        index.Dispose();
        Assert.Single(result.WithThreshold(0.95f).Selected);
        Assert.Equal(calls, factory.Queries.Count);
    }

    private sealed class CappedFactory : IVectorIndexFactory, IVectorIndex
    {
        internal List<int> Queries { get; } = [];
        public bool InclusiveThreshold => true;
        public IVectorIndex Build(IReadOnlyList<ReadOnlyMemory<float>> vectors) => this;
        public IReadOnlyList<VectorNeighbor> Search(float[] vector, int count)
        {
            Queries.Add(count);
            return Enumerable.Range(2, Math.Min(count, 1000)).Select(i => new VectorNeighbor(i, 0)).ToArray();
        }
        public void Dispose() { }
    }
}
