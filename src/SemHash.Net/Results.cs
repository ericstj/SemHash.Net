namespace SemHashNet;

public sealed record DuplicateRecord<T>(T Record, bool Exact, T DuplicateOf, float Score);

public sealed record SelectedWithDuplicates<T>(T Record, IReadOnlyList<(T Record, float Score)> Duplicates);

/// <summary>Immutable result. Raising the threshold reruns self-selection, not just pair filtering.</summary>
public sealed class DeduplicationResult<T>
{
    private readonly Func<float, DeduplicationResult<T>>? _reselect;
    private readonly Func<T, RecordKey> _key;

    internal DeduplicationResult(IEnumerable<T> selected, IEnumerable<DuplicateRecord<T>> filtered,
        float threshold, IReadOnlyList<string> columns, Func<T, RecordKey> key,
        Func<float, DeduplicationResult<T>>? reselect = null)
    {
        Selected = Array.AsReadOnly(selected.ToArray());
        Filtered = Array.AsReadOnly(filtered.ToArray());
        Threshold = threshold;
        Columns = columns;
        _key = key;
        _reselect = reselect;
    }

    public IReadOnlyList<T> Selected { get; }
    public IReadOnlyList<DuplicateRecord<T>> Filtered { get; }
    public float Threshold { get; }
    public IReadOnlyList<string> Columns { get; }
    public double DuplicateRatio => Total == 0 ? 0 : 1 - (double)Selected.Count / Total;
    public double ExactDuplicateRatio => Total == 0 ? 0 : (double)Filtered.Count(x => x.Exact) / Total;
    private int Total => Selected.Count + Filtered.Count;

    public IReadOnlyList<SelectedWithDuplicates<T>> SelectedWithDuplicates
    {
        get
        {
            var buckets = Filtered.ToLookup(duplicate => _key(duplicate.DuplicateOf));
            return Array.AsReadOnly(Selected.Select(record => new SelectedWithDuplicates<T>(record,
                Array.AsReadOnly(buckets[_key(record)].Select(x => (x.Record, x.Score)).ToArray()))).ToArray());
        }
    }

    public IReadOnlyList<DuplicateRecord<T>> GetLeastSimilarFromDuplicates(int n = 1) =>
        Array.AsReadOnly(Filtered.OrderBy(x => x.Score).Take(n < 0 ? Math.Max(0, Filtered.Count + n) : n).ToArray());

    public DeduplicationResult<T> WithThreshold(float threshold)
    {
        if (threshold < Threshold || float.IsNaN(threshold))
        {
            throw new ArgumentOutOfRangeException(nameof(threshold), "Threshold may only increase.");
        }

        return _reselect is not null ? _reselect(threshold) : new DeduplicationResult<T>(
            Selected.Concat(Filtered.Where(x => x.Score < threshold).Select(x => x.Record)),
            Filtered.Where(x => x.Score >= threshold), threshold, Columns, _key);
    }
}

public sealed class FilterResult<T>
{
    internal FilterResult(IEnumerable<T> selected, IEnumerable<T> filtered,
        IEnumerable<float> scoresSelected, IEnumerable<float> scoresFiltered)
    {
        Selected = Array.AsReadOnly(selected.ToArray());
        Filtered = Array.AsReadOnly(filtered.ToArray());
        ScoresSelected = Array.AsReadOnly(scoresSelected.ToArray());
        ScoresFiltered = Array.AsReadOnly(scoresFiltered.ToArray());
    }

    public IReadOnlyList<T> Selected { get; }
    public IReadOnlyList<T> Filtered { get; }
    public IReadOnlyList<float> ScoresSelected { get; }
    public IReadOnlyList<float> ScoresFiltered { get; }
    public double FilterRatio => Selected.Count + Filtered.Count == 0 ? 0 :
        (double)Filtered.Count / (Selected.Count + Filtered.Count);
    public double SelectedRatio => 1 - FilterRatio;
}
