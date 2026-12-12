using System.Security.Cryptography;
using System.Text.Json;
using HnswNet;

internal static class HnswTopology
{
    internal static void Write(string input, string output)
    {
        JsonSerializerOptions options = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower, WriteIndented = true };
        Dataset data = JsonSerializer.Deserialize<Dataset>(File.ReadAllText(input), options)!;
        List<object> tiers = [];
        foreach (Tier tier in data.Tiers)
        {
            var unique = tier.Records.Zip(tier.Vectors).DistinctBy(pair => pair.First).ToArray();
            using var index = new HnswIndex(tier.Vectors[0].Length, DistanceMetric.Cosine, 16, 128, 42) { Ef = 64 };
            for (int i = 0; i < unique.Length; i++) index.Add(i, unique[i].Second.AsMemory());
            using var serialized = new MemoryStream();
            index.Save(serialized);
            using var searches = new MemoryStream();
            using (var writer = new BinaryWriter(searches, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                foreach (float[] query in unique.Select(pair => pair.Second).Concat(tier.QueryVectors))
                {
                    var neighbors = index.Search(query.AsSpan(), Math.Min(100, unique.Length));
                    writer.Write(neighbors.Count);
                    foreach (var hit in neighbors) { writer.Write(hit.Id); writer.Write(hit.Distance); }
                }
            }
            tiers.Add(new
            {
                tier.Count,
                unique_count = unique.Length,
                complete_index_sha256 = Convert.ToHexStringLower(SHA256.HashData(serialized.ToArray())),
                fitted_and_cross_top100_sha256 = Convert.ToHexStringLower(SHA256.HashData(searches.ToArray()))
            });
        }
        File.WriteAllText(output, JsonSerializer.Serialize(new
        {
            assembly_sha256 = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(typeof(HnswIndex).Assembly.Location))),
            assembly_version = typeof(HnswIndex).Assembly.GetName().Version!.ToString(),
            input_sha256 = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(input))),
            tiers
        }, options));
    }
}
