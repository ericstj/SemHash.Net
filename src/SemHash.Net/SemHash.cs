namespace SemHashNet;

/// <summary>Convenience factories for strings and column-oriented records.</summary>
public static class SemHash
{
    public static SemHash<string> FromStrings(IReadOnlyList<string> records, IEncoder encoder, IVectorIndexFactory? backend = null) =>
        SemHash<string>.FromRecords(records, ["text"], static (record, _) => record, encoder, backend);

    public static SemHash<string> FromEmbeddings(IReadOnlyList<string> records, IReadOnlyList<float[]> embeddings,
        IEncoder? encoder = null, IVectorIndexFactory? backend = null) => SemHash<string>.FromEmbeddings(records, embeddings, ["text"], static (record, _) => record, encoder, backend);

    public static SemHash<IReadOnlyDictionary<string, object?>> FromRecords(
        IReadOnlyList<IReadOnlyDictionary<string, object?>> records, IReadOnlyList<string> columns, IEncoder encoder, IVectorIndexFactory? backend = null) =>
        SemHash<IReadOnlyDictionary<string, object?>>.FromRecords(records, columns, GetColumn, encoder, backend);

    public static SemHash<IReadOnlyDictionary<string, object?>> FromEmbeddings(
        IReadOnlyList<IReadOnlyDictionary<string, object?>> records, IReadOnlyList<float[]> embeddings,
        IReadOnlyList<string> columns, IEncoder? encoder = null, IVectorIndexFactory? backend = null) =>
        SemHash<IReadOnlyDictionary<string, object?>>.FromEmbeddings(records, embeddings, columns, GetColumn, encoder, backend);

    private static object? GetColumn(IReadOnlyDictionary<string, object?> record, string column) =>
        record.GetValueOrDefault(column);
}

/// <summary>
/// Exact cosine SemHash runtime. Fitted vectors are copied, and operations do not mutate the index.
/// Callers must not mutate record values and must supply a thread-safe encoder for concurrent encoding.
/// </summary>
public sealed class SemHash<T> : IDisposable
{
    private readonly T[][] _groups;
    private readonly float[][] _vectors;
    private readonly float[][] _units;
    private readonly Func<T, string, object?> _getValue;
    private readonly IEncoder? _encoder;
    private readonly Dictionary<RecordKey, int> _keys;
    private readonly Lazy<Ranked[]> _ranking;
    private readonly IVectorIndex? _backend;
    private bool _disposed;

    private SemHash(T[][] groups, float[][] vectors, IReadOnlyList<string> columns,
        Func<T, string, object?> getValue, IEncoder? encoder, IVectorIndexFactory? backend)
    {
        _groups = groups;
        _vectors = vectors;
        _units = vectors.Select(vector => Vectors.Normalize(vector)).ToArray();
        Columns = Array.AsReadOnly(columns.ToArray());
        _getValue = getValue;
        _encoder = encoder;
        _keys = groups.Select((group, i) => (Key: Key(group[0]), Index: i)).ToDictionary(x => x.Key, x => x.Index);
        _backend = backend?.Build(vectors.Select(vector => (ReadOnlyMemory<float>)(float[])vector.Clone()).ToArray());
        _ranking = new Lazy<Ranked[]>(() => Rank(_groups.Select(x => x[0]).ToArray(), _vectors, self: true));
    }

    public IReadOnlyList<string> Columns { get; }
    public int UniqueCount => _groups.Length;
    public int RecordCount => _groups.Sum(x => x.Length);
    public int Dimension => _vectors[0].Length;

    public static SemHash<T> FromRecords(IReadOnlyList<T> records, IReadOnlyList<string> columns,
        Func<T, string, object?> getValue, IEncoder encoder, IVectorIndexFactory? backend = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        var (groups, _) = Group(records, columns, getValue);
        float[][] vectors = Featurize(groups.Select(x => x[0]).ToArray(), columns, getValue, encoder);
        return new(groups, vectors, columns, getValue, encoder, backend);
    }

    public static SemHash<T> FromEmbeddings(IReadOnlyList<T> records, IReadOnlyList<float[]> embeddings,
        IReadOnlyList<string> columns, Func<T, string, object?> getValue, IEncoder? encoder = null, IVectorIndexFactory? backend = null)
    {
        var (groups, indices) = Group(records, columns, getValue);
        float[][] vectors = Vectors.Validate(embeddings, records.Count);
        return new(groups, indices.Select(i => vectors[i]).ToArray(), columns, getValue, encoder, backend);
    }

    public DeduplicationResult<T> SelfDeduplicate(float threshold = 0.9f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CheckThreshold(threshold);
        IReadOnlyList<VectorNeighbor>[]? neighbors = _backend is null ? null :
            _vectors.Select(vector => ThresholdNeighbors(vector, threshold)).ToArray();
        return SelectCanonicals(threshold, neighbors);
    }

    private DeduplicationResult<T> SelectCanonicals(float threshold, IReadOnlyList<VectorNeighbor>[]? neighbors)
    {
        List<T> selected = [];
        List<DuplicateRecord<T>> filtered = [];
        int[] canonicals = new int[_groups.Length];
        for (int i = 0; i < _groups.Length; i++)
        {
            // Use the canonicals of earlier matching groups, then rescore directly: never chain duplicates.
            int[] matches = neighbors is null ? Enumerable.Range(0, i)
                .Where(j => ReachesBackendThreshold(i, j, threshold)).ToArray() :
                neighbors[i].Where(hit => 1 - hit.Distance >= threshold).Select(hit => hit.Index).ToArray();
            int[] candidates = matches.Where(j => j < i)
                .Select(j => canonicals[j]).Distinct().Order().ToArray();
            int canonical = i;
            float score = float.NegativeInfinity;
            foreach (int candidate in candidates)
            {
                float similarity = Vectors.Dot(_units[i], _units[candidate]);
                if (similarity >= threshold && similarity > score)
                {
                    canonical = candidate;
                    score = similarity;
                }
            }
            if (canonical == i && neighbors is not null && matches.Length >= 1000)
            {
                foreach (int candidate in Enumerable.Range(0, i).Where(j => canonicals[j] == j))
                {
                    float similarity = Vectors.Dot(_units[i], _units[candidate]);
                    if (similarity >= threshold && similarity > score)
                    {
                        canonical = candidate;
                        score = similarity;
                    }
                }
            }
            canonicals[i] = canonical;
            bool kept = canonical == i;
            if (kept)
            {
                selected.Add(_groups[i][0]);
                score = 1;
            }
            foreach (T record in _groups[i].Skip(kept ? 1 : 0))
            {
                filtered.Add(new(record, kept, _groups[canonical][0], score));
            }
        }
        return new(selected, filtered, threshold, Columns, Key, value => SelectCanonicals(value, neighbors));
    }

    public DeduplicationResult<T> Deduplicate(IReadOnlyList<T> records, float threshold = 0.9f,
        IReadOnlyList<float[]>? embeddings = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateRecords(records, Columns, _getValue);
        CheckThreshold(threshold);
        float[][]? supplied = embeddings is null ? null : Vectors.Validate(embeddings, records.Count, Dimension);
        List<DuplicateRecord<T>> filtered = [];
        List<T> remaining = [];
        List<int> remainingIndices = [];
        for (int i = 0; i < records.Count; i++)
        {
            T record = records[i];
            if (_keys.TryGetValue(Key(record), out int group))
                filtered.Add(new(record, true, _groups[group][0], 1));
            else
            {
                remaining.Add(record);
                remainingIndices.Add(i);
            }
        }
        List<T> selected = [];
        if (remaining.Count > 0)
        {
            float[][] vectors = supplied is null ? Encode(remaining) : remainingIndices.Select(i => supplied[i]).ToArray();
            for (int i = 0; i < remaining.Count; i++)
            {
                float[] unit = Vectors.Normalize(vectors[i]);
                int best = -1;
                float bestScore = float.NegativeInfinity;
                IEnumerable<int> candidates = _backend is null ? Enumerable.Range(0, _groups.Length) :
                    ThresholdNeighbors(vectors[i], threshold).Select(hit => hit.Index);
                foreach (int j in candidates)
                {
                    float score = Vectors.Dot(unit, _units[j]);
                    if ((_backend is not null || 1 - score <= 1 - threshold) && score >= threshold && score > bestScore)
                    {
                        best = j;
                        bestScore = score;
                    }
                }
                if (best < 0) selected.Add(remaining[i]);
                else filtered.Add(new(remaining[i], false, _groups[best][0], bestScore));
            }
        }
        return new(selected, filtered, threshold, Columns, Key);
    }

    public FilterResult<T> SelfFilterOutliers(double outlierPercentage = 0.1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateOutlierPercentage(outlierPercentage);
        return SplitOutliers(_ranking.Value.SelectMany(row => _groups[row.Group].Select(record => row with { Record = record })).ToArray(),
            outlierPercentage);
    }

    public FilterResult<T> FilterOutliers(IReadOnlyList<T> records, double outlierPercentage = 0.1,
        IReadOnlyList<float[]>? embeddings = null)
    {
        ValidateOutlierPercentage(outlierPercentage);
        return SplitOutliers(RankQuery(records, embeddings), outlierPercentage);
    }

    public FilterResult<T> SelfFindRepresentative(int selectionSize = 10, int? candidateLimit = null,
        float diversity = 0.5f, SelectionStrategy strategy = SelectionStrategy.Mmr)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Select(_ranking.Value, selectionSize, candidateLimit, diversity, strategy);
    }

    public FilterResult<T> FindRepresentative(IReadOnlyList<T> records, int selectionSize = 10,
        int? candidateLimit = null, float diversity = 0.5f, SelectionStrategy strategy = SelectionStrategy.Mmr,
        IReadOnlyList<float[]>? embeddings = null) =>
        Select(RankQuery(records, embeddings), selectionSize, candidateLimit, diversity, strategy);

    public static int ComputeCandidateLimit(int total, int selectionSize) =>
        Math.Min(Math.Min(Math.Max(Math.Max((int)(total * 0.1), selectionSize), 100), 1000), total);

    private FilterResult<T> Select(Ranked[] ranking, int size, int? candidateLimit, float diversity, SelectionStrategy strategy)
    {
        int limit = candidateLimit ?? ComputeCandidateLimit(ranking.Length, size);
        if (limit < 0) limit = Math.Max(0, ranking.Length + limit);
        Ranked[] candidates = ranking.Take(limit).ToArray();
        if (candidates.Length == 0) return new([], [], [], []);
        var picks = Diversification.Select(candidates.Select(x => x.Vector).ToArray(), candidates.Select(x => x.Score).ToArray(),
            size, diversity, strategy);
        HashSet<int> selected = picks.Select(x => x.Index).ToHashSet();
        return new(picks.Select(x => candidates[x.Index].Record),
            candidates.Where((_, i) => !selected.Contains(i)).Select(x => x.Record),
            picks.Select(x => x.Score), candidates.Where((_, i) => !selected.Contains(i)).Select(x => x.Score));
    }

    private static FilterResult<T> SplitOutliers(Ranked[] ranking, double percentage)
    {
        int count = ranking.Length - (int)Math.Ceiling(ranking.Length * percentage);
        return new(ranking.Take(count).Select(x => x.Record), ranking.Skip(count).Select(x => x.Record),
            ranking.Take(count).Select(x => x.Score), ranking.Skip(count).Select(x => x.Score));
    }

    private Ranked[] RankQuery(IReadOnlyList<T> records, IReadOnlyList<float[]>? embeddings)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateRecords(records, Columns, _getValue);
        return Rank(records, embeddings is null ? Encode(records) : Vectors.Validate(embeddings, records.Count, Dimension), false);
    }

    private Ranked[] Rank(IReadOnlyList<T> records, float[][] vectors, bool self)
    {
        return records.Select((record, i) =>
        {
            float[] unit = Vectors.Normalize(vectors[i]);
            IEnumerable<float> similarities = _backend is null ?
                _units.Select(other => 1 - (1 - Vectors.Dot(unit, other))).OrderDescending().Take(self ? 101 : 100) :
                _backend.Search(vectors[i], self ? 101 : 100).Select(hit => 1 - hit.Distance);
            float[] scores = similarities.Skip(self ? 1 : 0).ToArray();
            float average = scores.Length == 0 ? float.NaN : scores.Sum() / scores.Length;
            return new Ranked(record, vectors[i], average, i);
        }).OrderByDescending(x => x.Score).ToArray();
    }

    private bool ReachesBackendThreshold(int i, int j, float threshold)
    {
        float distance = 1 - Vectors.Dot(_units[i], _units[j]);
        return distance <= 1 - threshold && 1 - distance >= threshold;
    }

    private IReadOnlyList<VectorNeighbor> ThresholdNeighbors(float[] vector, float threshold)
    {
        VectorNeighbor[] Query(int count) => _backend!.Search(vector, count).Where(hit =>
            _backend.InclusiveThreshold ? hit.Distance <= 1 - threshold : hit.Distance < 1 - threshold).ToArray();
        VectorNeighbor[] neighbors = Query(100);
        return neighbors.Length >= 100 ? Query(1000) : neighbors;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _backend?.Dispose();
    }

    private float[][] Encode(IReadOnlyList<T> records) => Vectors.Validate(Featurize(records, Columns, _getValue,
        _encoder ?? throw new InvalidOperationException("Provide an encoder or precomputed query embeddings.")), records.Count, Dimension);

    private RecordKey Key(T record) => Key(record, Columns, _getValue);

    private static RecordKey Key(T record, IReadOnlyList<string> columns, Func<T, string, object?> getValue) =>
        new(columns.Distinct(StringComparer.Ordinal).Select(column => RecordKey.Hashable(RecordKey.Coerce(
            getValue(record, column) ?? throw new ArgumentException($"Missing or null column '{column}'.")))).ToArray());

    private static (T[][] Groups, int[] Indices) Group(IReadOnlyList<T> records, IReadOnlyList<string> columns,
        Func<T, string, object?> getValue)
    {
        ValidateRecords(records, columns, getValue);
        Dictionary<RecordKey, List<T>> groups = [];
        List<int> indices = [];
        for (int i = 0; i < records.Count; i++)
        {
            RecordKey key = Key(records[i], columns, getValue);
            if (!groups.TryGetValue(key, out List<T>? group))
            {
                group = [];
                groups.Add(key, group);
                indices.Add(i);
            }
            group.Add(records[i]);
        }
        return (groups.Values.Select(x => x.ToArray()).ToArray(), indices.ToArray());
    }

    private static void ValidateRecords(IReadOnlyList<T> records, IReadOnlyList<string> columns, Func<T, string, object?> getValue)
    {
        ArgumentNullException.ThrowIfNull(records);
        ArgumentNullException.ThrowIfNull(columns);
        ArgumentNullException.ThrowIfNull(getValue);
        if (records.Count == 0) throw new ArgumentException("Records must not be empty.", nameof(records));
        if (columns.Count == 0 || columns.Any(string.IsNullOrEmpty))
            throw new ArgumentException("At least one named column is required.", nameof(columns));
        foreach (T record in records)
        {
            if (record is null) throw new ArgumentException("Records must not be null.", nameof(records));
            foreach (string column in columns)
                if (getValue(record, column) is null) throw new ArgumentException($"Missing or null column '{column}'.", nameof(records));
        }
    }

    private static float[][] Featurize(IReadOnlyList<T> records, IReadOnlyList<string> columns,
        Func<T, string, object?> getValue, IEncoder encoder)
    {
        float[][][] batches = columns.Select(column => Vectors.Validate(encoder.Encode(records.Select(record =>
            RecordKey.Coerce(getValue(record, column)!)).ToArray()), records.Count)).ToArray();
        return Enumerable.Range(0, records.Count).Select(i => batches.SelectMany(batch => batch[i]).ToArray()).ToArray();
    }

    private static void CheckThreshold(float threshold)
    {
        if (float.IsNaN(threshold)) throw new ArgumentOutOfRangeException(nameof(threshold));
    }

    private static void ValidateOutlierPercentage(double percentage)
    {
        if (!double.IsFinite(percentage) || percentage < 0 || percentage > 1)
            throw new ArgumentOutOfRangeException(nameof(percentage));
    }

    private sealed record Ranked(T Record, float[] Vector, float Score, int Group);
}
