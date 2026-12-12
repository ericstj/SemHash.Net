using System.Numerics;

namespace SemHashNet;

internal static class Vectors
{
    internal static float Dot(float[] left, float[] right)
    {
        int i = 0;
        Vector<float> sum = Vector<float>.Zero;
        for (; i <= left.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            sum += new Vector<float>(left, i) * new Vector<float>(right, i);
        }
        float result = Vector.Sum(sum);
        for (; i < left.Length; i++) result += left[i] * right[i];
        return result;
    }

    internal static float[] Normalize(float[] vector, float minimumNorm = 0)
    {
        float norm = Math.Max(MathF.Sqrt(Dot(vector, vector)), minimumNorm);
        return vector.Select(x => norm == 0 ? x : x / norm).ToArray();
    }

    internal static float[][] Validate(IReadOnlyList<float[]> vectors, int count, int? dimension = null)
    {
        if (vectors.Count != count) throw new ArgumentException("Embedding count must match record count.", nameof(vectors));
        int dim = dimension ?? vectors[0]?.Length ?? 0;
        if (dim == 0) throw new ArgumentException("Embeddings must have a positive dimension.", nameof(vectors));
        return vectors.Select(vector => vector is null || vector.Length != dim || vector.Any(x => !float.IsFinite(x))
            ? throw new ArgumentException("Embeddings must have consistent dimensions and finite values.", nameof(vectors))
            : (float[])vector.Clone()).ToArray();
    }
}
