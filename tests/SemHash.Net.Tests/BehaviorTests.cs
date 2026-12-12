using SemHashNet;
using Xunit;

namespace SemHash.Net.Tests;

public class BehaviorTests
{
    [Fact]
    public void EmptyAndInvalidInputsAreRejected()
    {
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings([], []));
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(["a"], []));
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(["a"], [[]]));
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(["a", "b"], [[1], [1, 2]]));
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(["a"], [[float.NaN]]));
        var index = SemHashNet.SemHash.FromEmbeddings(["a"], [[1]]);
        Assert.Throws<ArgumentException>(() => index.Deduplicate([]));
        Assert.Throws<ArgumentException>(() => index.FilterOutliers([]));
        Assert.Throws<ArgumentException>(() => index.FindRepresentative([]));
        Assert.Throws<ArgumentException>(() => index.Deduplicate(["b"], embeddings: [[1, 2]]));
        Assert.Throws<InvalidOperationException>(() => index.Deduplicate(["b"]));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.SelfFilterOutliers(-0.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.SelfFilterOutliers(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.FilterOutliers(["b"], -0.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.SelfFindRepresentative(diversity: 1.1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.SelfDeduplicate(float.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.SelfDeduplicate().WithThreshold(0.8f));
    }

    [Fact]
    public void ColumnsAreEncodedSeparatelyConcatenatedAndNotNormalizedIndividually()
    {
        List<object[]> calls = [];
        IEncoder encoder = new DelegateEncoder(inputs =>
        {
            calls.Add(inputs.ToArray());
            return inputs.Select(value => (string)value switch
            {
                "heavy" => new float[] { 10, 0 },
                "light" => [0, 1],
                _ => [1, 0]
            }).ToArray();
        });
        IReadOnlyDictionary<string, object?>[] rows =
        [
            new Dictionary<string, object?> { ["x"] = "heavy", ["y"] = "light", ["metadata"] = 1 },
            new Dictionary<string, object?> { ["x"] = "heavy", ["y"] = "light", ["metadata"] = 2 },
            new Dictionary<string, object?> { ["x"] = "heavy", ["y"] = "other", ["metadata"] = 3 }
        ];
        var index = SemHashNet.SemHash.FromRecords(rows, ["x", "x", "y"], encoder);
        Assert.Equal(6, index.Dimension);
        Assert.Equal(3, calls.Count);
        Assert.All(calls, batch => Assert.Equal(2, batch.Length));
        Assert.Equal(new object[] { "heavy", "heavy" }, calls[0]);
        Assert.Equal(new object[] { "light", "other" }, calls[2]);
        var result = index.SelfDeduplicate(0.99f);
        Assert.Single(result.Selected);
        Assert.True(result.Filtered[0].Exact);
        Assert.False(result.Filtered[1].Exact);
        Assert.Equal(200f / 201, result.Filtered[1].Score, 6);
        Assert.Same(rows[1], result.Filtered[0].Record);
    }

    [Fact]
    public void PrimitivesAreCoercedButComplexValuesReachCustomEncoderUnchanged()
    {
        float[] image = [1, 2];
        List<object[]> calls = [];
        var encoder = new DelegateEncoder(inputs =>
        {
            calls.Add(inputs.ToArray());
            return inputs.Select(_ => new float[] { 1, 0 }).ToArray();
        });
        object[] records = [7, "7", true, "True", image, new float[] { 1, 2 }, new double[] { 1, 2 }];
        var index = SemHash<object>.FromRecords(records, ["value"], (row, _) => row, encoder);
        object[][] captured = calls.ToArray();
        Assert.Equal(4, index.UniqueCount);
        Assert.Equal("7", captured[0][0]);
        Assert.Equal("True", captured[0][1]);
        Assert.Same(image, captured[0][2]);
        Assert.IsType<double[]>(captured[0][3]);
        Assert.Equal(3, index.SelfDeduplicate(1.01f).Filtered.Count);
    }

    [Fact]
    public void MissingNullAndEmptyColumnsAreRejected()
    {
        IReadOnlyDictionary<string, object?>[] records = [new Dictionary<string, object?> { ["x"] = null }];
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(records, [[1]], ["missing"]));
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(records, [[1]], ["x"]));
        Assert.Throws<ArgumentException>(() => SemHashNet.SemHash.FromEmbeddings(records, [[1]], []));
    }

    [Fact]
    public void ArrayKeysIncludeShapeElementTypeAndExactNumericBits()
    {
        object[] records = [new float[] { 0 }, new float[] { -0f }, new float[] { 0 },
            new double[] { 0 }, new float[,] { { 0 } }];
        var index = SemHash<object>.FromEmbeddings(records, records.Select(_ => new float[] { 1 }).ToArray(),
            ["array"], (row, _) => row);
        Assert.Equal(4, index.UniqueCount);
        Assert.Single(index.SelfDeduplicate(1.01f).Filtered);
    }

    [Fact]
    public void SelfRethresholdCanReplaceAnExistingCanonical()
    {
        var index = SemHashNet.SemHash.FromEmbeddings(["a", "b", "c"],
            [[1, 0], [0.76604444f, 0.64278764f], [0.5f, 0.8660254f]]);
        var original = index.SelfDeduplicate(0.7f);
        Assert.Equal(new[] { "a", "c" }, original.Selected);
        var raised = original.WithThreshold(0.8f);
        Assert.Equal(new[] { "a", "b" }, raised.Selected);
        Assert.Equal("b", Assert.Single(raised.Filtered).DuplicateOf);
        Assert.Equal(new[] { "a", "c" }, original.Selected);
    }

    [Fact]
    public void CrossDatasetDoesNotDeduplicateWithinQueryAndExactMatchesAreReportedFirst()
    {
        var index = SemHashNet.SemHash.FromEmbeddings(["reference"], [[1, 0]]);
        var result = index.Deduplicate(["new", "near", "reference", "new"], 0.8f,
            [[0, 1], [1, 0], [0, 1], [0, 1]]);
        Assert.Equal(new[] { "new", "new" }, result.Selected);
        Assert.Equal(new[] { "reference", "near" }, result.Filtered.Select(x => x.Record));
        Assert.True(result.Filtered[0].Exact);
        Assert.Equal(0.5, result.DuplicateRatio);
        Assert.Equal(0.25, result.ExactDuplicateRatio);
        Assert.All(result.SelectedWithDuplicates, row => Assert.Empty(row.Duplicates));
        Assert.Equal(new[] { "new", "new", "reference", "near" }, result.WithThreshold(1.1f).Selected);
    }

    [Fact]
    public void EqualSemanticMatchesUseEarliestCanonicalAndExplanationsPreserveOccurrences()
    {
        var index = SemHashNet.SemHash.FromEmbeddings(["a", "b", "c", "c"], [[1, 0], [0, 1], [1, 1], [-1, 0]]);
        var result = index.SelfDeduplicate(0.7f);
        Assert.Equal(new[] { "a", "b" }, result.Selected);
        Assert.All(result.Filtered, row => Assert.Equal("a", row.DuplicateOf));
        Assert.All(result.Filtered, row => Assert.False(row.Exact));
        Assert.Equal(2, result.SelectedWithDuplicates[0].Duplicates.Count);
        Assert.Empty(result.SelectedWithDuplicates[1].Duplicates);
        Assert.Single(result.GetLeastSimilarFromDuplicates());
        Assert.Single(result.GetLeastSimilarFromDuplicates(-1));
        Assert.Equal(new[] { "a", "b", "c" }, result.WithThreshold(0.9f).Selected);
    }

    [Fact]
    public void PrecomputedVectorsAreCopiedAndOperationsCanRunConcurrently()
    {
        float[][] vectors = [[1, 0], [0.9f, 0.1f], [0, 1]];
        var index = SemHashNet.SemHash.FromEmbeddings(["a", "b", "c"], vectors);
        vectors[0][0] = 0;
        Parallel.For(0, 32, _ =>
        {
            Assert.Equal(new[] { "a", "c" }, index.SelfDeduplicate(0.9f).Selected);
            Assert.Equal(3, index.SelfFilterOutliers(0).Selected.Count);
        });
    }
}
