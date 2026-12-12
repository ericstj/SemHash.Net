using System.Text.Json;
using SemHashNet;
using Xunit;

namespace SemHash.Net.Tests;

public class Model2VecTests
{
    [Fact]
    public void LocalAdapterMatchesPythonEncodingAndSemHash()
    {
        string fixtures = Path.Combine(AppContext.BaseDirectory, "fixtures");
        var encoder = Model2VecEncoder.Load(Path.Combine(fixtures, "tiny-model"));
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(fixtures, "model-oracle.json")));
        JsonElement oracle = document.RootElement;
        string[] records = oracle.GetProperty("records").Deserialize<string[]>()!;
        float[][] expected = oracle.GetProperty("embeddings").Deserialize<float[][]>()!;
        float[][] actual = encoder.Encode(records.Cast<object>().ToArray());
        for (int i = 0; i < expected.Length; i++)
            for (int j = 0; j < expected[i].Length; j++)
                Assert.InRange(Math.Abs(expected[i][j] - actual[i][j]), 0, 1e-6f);
        var result = SemHashNet.SemHash.FromStrings(records, encoder).SelfDeduplicate();
        Assert.Equal(oracle.GetProperty("selected").Deserialize<string[]>(), result.Selected);
        var duplicates = oracle.GetProperty("filtered").EnumerateArray().ToArray();
        Assert.Equal(duplicates.Length, result.Filtered.Count);
        for (int i = 0; i < duplicates.Length; i++)
        {
            Assert.Equal(duplicates[i].GetProperty("record").GetString(), result.Filtered[i].Record);
            Assert.Equal(duplicates[i].GetProperty("duplicate_of").GetString(), result.Filtered[i].DuplicateOf);
            Assert.Equal(duplicates[i].GetProperty("exact").GetBoolean(), result.Filtered[i].Exact);
            Assert.InRange(Math.Abs(duplicates[i].GetProperty("score").GetSingle() - result.Filtered[i].Score), 0, 1e-6f);
        }
        Assert.Throws<ArgumentException>(() => encoder.Encode([new object()]));
    }
}
