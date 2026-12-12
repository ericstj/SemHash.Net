using SemHashNet;

string[] records = ["cat", "kitten", "dog", "cat"];
var index = args.Length > 0
    ? SemHash.FromStrings(records, Model2VecEncoder.Load(args[0]))
    : SemHash.FromEmbeddings(records, [[1, 0], [0.98f, 0.02f], [0, 1], [1, 0]]);

var result = index.SelfDeduplicate(0.9f);
Console.WriteLine($"Selected: {string.Join(", ", result.Selected)}");
foreach (var duplicate in result.Filtered)
    Console.WriteLine($"{duplicate.Record} -> {duplicate.DuplicateOf}: {duplicate.Score:F4}, exact={duplicate.Exact}");
Console.WriteLine($"Representatives: {string.Join(", ", index.SelfFindRepresentative(2).Selected)}");
