using SemHashNet;

IVectorIndexFactory? backend = args.FirstOrDefault() switch
{
    "hnsw" => new HnswBackend(),
    "usearch" => new USearchBackend(),
    null or "exact" => null,
    _ => throw new ArgumentException("Choose exact, hnsw or usearch.")
};
using var index = SemHash.FromEmbeddings(["cat", "kitten", "dog", "cat"],
    [[1, 0], [0.99f, 0.01f], [0, 1], [1, 0]], backend: backend);
var result = index.SelfDeduplicate();
Console.WriteLine($"Selected: {string.Join(", ", result.Selected)}");
foreach (var duplicate in result.Filtered)
    Console.WriteLine($"{duplicate.Record} -> {duplicate.DuplicateOf}, exact={duplicate.Exact}");
