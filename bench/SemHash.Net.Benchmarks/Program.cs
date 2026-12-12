using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Running;
using SemHashNet;

BenchmarkSwitcher.FromAssembly(typeof(RuntimeBenchmarks).Assembly).Run(args);

[MemoryDiagnoser]
public class RuntimeBenchmarks
{
    private string[] _records = null!;
    private float[][] _vectors = null!;
    private SemHash<string> _index = null!;

    [Params(128, 1024)]
    public int Count { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Random random = new(42);
        _records = Enumerable.Range(0, Count).Select(i => $"record-{i}").ToArray();
        _vectors = _records.Select(_ => Enumerable.Range(0, 32).Select(_ => random.NextSingle() - 0.5f).ToArray()).ToArray();
        _index = SemHash.FromEmbeddings(_records, _vectors);
    }

    [Benchmark]
    public SemHash<string> Fit() => SemHash.FromEmbeddings(_records, _vectors);

    [Benchmark]
    public DeduplicationResult<string> SelfDeduplicate() => _index.SelfDeduplicate();

    [Benchmark]
    public FilterResult<string> Representatives() => _index.SelfFindRepresentative(10);
}
