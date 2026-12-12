using System.Text.Json;
using SemHashNet;
using Xunit;

namespace SemHash.Net.Tests;

public class OracleTests
{
    public static IEnumerable<object[]> Cases()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        return document.RootElement.GetProperty("cases").EnumerateArray().Select(x => new object[]
            { x.GetProperty("name").GetString()!, x.Clone() }).ToArray();
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesPinnedUpstream(string name, JsonElement test)
    {
        _ = name;
        if (test.GetProperty("columns").ValueKind == JsonValueKind.Null)
        {
            string[] records = test.GetProperty("records").Deserialize<string[]>()!;
            float[][] vectors = test.GetProperty("vectors").Deserialize<float[][]>()!;
            string[]? queries = test.GetProperty("queries").Deserialize<string[]>();
            float[][]? queryVectors = test.GetProperty("query_vectors").Deserialize<float[][]>();
            var mapping = records.Zip(vectors).GroupBy(x => x.First).ToDictionary(x => x.Key, x => x.First().Second);
            if (queries is not null)
                foreach (var (query, vector) in queries.Zip(queryVectors!)) mapping[query] = vector;
            IEncoder encoder = new DelegateEncoder(inputs => inputs.Select(x => mapping[(string)x]).ToArray());
            Run(SemHashNet.SemHash.FromEmbeddings(records, vectors, encoder), test, queries);
        }
        else
        {
            JsonElement[] records = test.GetProperty("records").EnumerateArray().ToArray();
            string[] columns = test.GetProperty("columns").Deserialize<string[]>()!;
            var index = test.TryGetProperty("encoding", out var encoding) && encoding.ValueKind != JsonValueKind.Null ?
                SemHash<JsonElement>.FromRecords(records, columns, (row, column) => row.GetProperty(column).GetString(),
                    new DelegateEncoder(inputs => inputs.Select(input => encoding.GetProperty((string)input).Deserialize<float[]>()!).ToArray())) :
                SemHash<JsonElement>.FromEmbeddings(records, test.GetProperty("vectors").Deserialize<float[][]>()!,
                    columns, (row, column) => row.GetProperty(column).GetString());
            Run(index, test, null);
        }
    }

    private static void Run<T>(SemHash<T> index, JsonElement test, T[]? queries)
    {
        JsonElement options = test.GetProperty("options");
        string operation = test.GetProperty("operation").GetString()!;
        if (operation.Contains("deduplicate"))
        {
            float threshold = options.GetProperty("threshold").GetSingle();
            var result = operation == "self_deduplicate" ? index.SelfDeduplicate(threshold) : index.Deduplicate(queries!, threshold);
            CompareDedup(result, test.GetProperty("expected"));
            if (test.TryGetProperty("rethresholded", out JsonElement rethresholded))
                CompareDedup(result.WithThreshold(rethresholded.GetProperty("threshold").GetSingle()), rethresholded);
            Assert.Equal(result.Selected.Count, result.SelectedWithDuplicates.Count);
        }
        else
        {
            FilterResult<T> result;
            if (operation.Contains("outlier"))
            {
                double percentage = options.TryGetProperty("outlier_percentage", out var percentageValue) ? percentageValue.GetDouble() : 0.1;
                result = operation.StartsWith("self_") ? index.SelfFilterOutliers(percentage) : index.FilterOutliers(queries!, percentage);
            }
            else
            {
                int size = options.TryGetProperty("selection_size", out var sizeValue) ? sizeValue.GetInt32() : 10;
                int? limit = options.TryGetProperty("candidate_limit", out var limitValue) ? limitValue.GetInt32() : null;
                float diversity = options.TryGetProperty("diversity", out var diversityValue) ? diversityValue.GetSingle() : 0.5f;
                SelectionStrategy strategy = options.TryGetProperty("strategy", out var strategyValue) ?
                    Enum.Parse<SelectionStrategy>(strategyValue.GetString()!, true) : SelectionStrategy.Mmr;
                result = operation.StartsWith("self_") ? index.SelfFindRepresentative(size, limit, diversity, strategy) :
                    index.FindRepresentative(queries!, size, limit, diversity, strategy);
            }
            JsonElement expected = test.GetProperty("expected");
            CompareRecords(expected.GetProperty("selected"), result.Selected);
            CompareRecords(expected.GetProperty("filtered"), result.Filtered);
            CompareScores(expected.GetProperty("scores_selected"), result.ScoresSelected);
            CompareScores(expected.GetProperty("scores_filtered"), result.ScoresFiltered);
        }
    }

    private static void CompareDedup<T>(DeduplicationResult<T> actual, JsonElement expected)
    {
        CompareRecords(expected.GetProperty("selected"), actual.Selected);
        JsonElement[] duplicates = expected.GetProperty("filtered").EnumerateArray().ToArray();
        Assert.Equal(duplicates.Length, actual.Filtered.Count);
        for (int i = 0; i < duplicates.Length; i++)
        {
            Assert.Equal(JsonSerializer.Serialize(duplicates[i].GetProperty("record")), JsonSerializer.Serialize(actual.Filtered[i].Record));
            Assert.Equal(JsonSerializer.Serialize(duplicates[i].GetProperty("duplicate_of")), JsonSerializer.Serialize(actual.Filtered[i].DuplicateOf));
            Assert.Equal(duplicates[i].GetProperty("exact").GetBoolean(), actual.Filtered[i].Exact);
            Close(duplicates[i].GetProperty("score").GetSingle(), actual.Filtered[i].Score);
        }
    }

    private static void CompareRecords<T>(JsonElement expected, IReadOnlyList<T> actual) =>
        Assert.Equal(expected.EnumerateArray().Select(x => JsonSerializer.Serialize(x)), actual.Select(x => JsonSerializer.Serialize(x)));

    private static void CompareScores(JsonElement expected, IReadOnlyList<float> actual)
    {
        JsonElement[] scores = expected.EnumerateArray().ToArray();
        Assert.Equal(scores.Length, actual.Count);
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i].ValueKind == JsonValueKind.String) Assert.True(float.IsNaN(actual[i]));
            else Close(scores[i].GetSingle(), actual[i]);
        }
    }

    private static void Close(float expected, float actual) =>
        Assert.True(Math.Abs(expected - actual) <= 1e-4f * Math.Max(1, Math.Abs(expected)), $"Expected {expected:R}, got {actual:R}");
}
