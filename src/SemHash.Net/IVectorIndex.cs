namespace SemHashNet;

/// <summary>A group index and cosine distance returned by a search backend.</summary>
public readonly record struct VectorNeighbor(int Index, float Distance);

/// <summary>Builds an owned, read-only search index. Row ids correspond to exact-match groups.</summary>
public interface IVectorIndexFactory
{
    IVectorIndex Build(IReadOnlyList<ReadOnlyMemory<float>> vectors);
}

/// <summary>Optional cosine search backend. Search results must be in ascending distance order.</summary>
public interface IVectorIndex : IDisposable
{
    /// <summary>Controls the distance cutoff boundary. Vicinity HNSW and USEARCH both use a strict cutoff.</summary>
    bool InclusiveThreshold { get; }

    /// <summary>Returns up to count neighbors, with group ids in the range [0, fitted row count).</summary>
    IReadOnlyList<VectorNeighbor> Search(float[] vector, int count);
}
