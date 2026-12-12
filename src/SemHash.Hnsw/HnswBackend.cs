using HnswNet;

namespace SemHashNet;

/// <summary>Managed HNSW candidate retrieval. Defaults mirror Vicinity construction/search breadth.</summary>
public sealed class HnswBackend(int connectivity = 16, int expansionAdd = 128, int expansionSearch = 64, int seed = 42) : IVectorIndexFactory
{
    public IVectorIndex Build(IReadOnlyList<ReadOnlyMemory<float>> vectors)
    {
        if (vectors.Count == 0) throw new ArgumentException("Vectors must not be empty.", nameof(vectors));
        if (expansionSearch <= 0) throw new ArgumentOutOfRangeException(nameof(expansionSearch));
        var index = new HnswIndex(vectors[0].Length, DistanceMetric.Cosine, connectivity, expansionAdd, seed)
        {
            Ef = expansionSearch
        };
        try
        {
            for (int i = 0; i < vectors.Count; i++) index.Add(i, vectors[i]);
            return new SearchIndex(index, vectors.Count);
        }
        catch
        {
            index.Dispose();
            throw;
        }
    }

    private sealed class SearchIndex(HnswIndex index, int count) : IVectorIndex
    {
        public bool InclusiveThreshold => false;
        public IReadOnlyList<VectorNeighbor> Search(float[] vector, int k) =>
            index.Search(vector.AsSpan(), Math.Min(k, count)).Select(hit => new VectorNeighbor(checked((int)hit.Id), hit.Distance)).ToArray();
        public void Dispose() => index.Dispose();
    }
}
