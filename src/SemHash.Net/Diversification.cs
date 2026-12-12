namespace SemHashNet;

public enum SelectionStrategy { Mmr, Msd, Cover, Dpp, Ssd }

// Ports the default strategy parameters exposed by SemHash, not pyversity's wider configuration API.
internal static class Diversification
{
    private const float Epsilon = 1.1920929e-7f;
    internal readonly record struct Pick(int Index, float Score);

    internal static Pick[] Select(float[][] vectors, float[] relevance, int size, float diversity, SelectionStrategy strategy)
    {
        if (!float.IsFinite(diversity) || diversity < 0 || diversity > 1)
            throw new ArgumentOutOfRangeException(nameof(diversity));
        if (!Enum.IsDefined(strategy)) throw new ArgumentOutOfRangeException(nameof(strategy));
        int k = Math.Clamp(size, 0, vectors.Length);
        if (k == 0) return [];
        float[][] units = vectors.Select(vector => Vectors.Normalize(vector, Epsilon)).ToArray();
        if (diversity == 0 && strategy is SelectionStrategy.Cover or SelectionStrategy.Dpp or SelectionStrategy.Ssd)
            return relevance.Select((score, i) => new Pick(i, score)).OrderByDescending(x => x.Score).Take(k).ToArray();
        return strategy switch
        {
            SelectionStrategy.Mmr or SelectionStrategy.Msd => Greedy(units, relevance, k, diversity, strategy),
            SelectionStrategy.Cover => Cover(units, relevance, k, diversity),
            SelectionStrategy.Dpp => Dpp(units, relevance, k, diversity),
            SelectionStrategy.Ssd => Ssd(units, relevance, k, diversity),
            _ => throw new ArgumentOutOfRangeException(nameof(strategy))
        };
    }

    private static Pick[] Greedy(float[][] vectors, float[] relevance, int k, float diversity, SelectionStrategy strategy)
    {
        bool[] selected = new bool[vectors.Length];
        float[] penalties = new float[vectors.Length];
        if (strategy == SelectionStrategy.Mmr) Array.Fill(penalties, float.NegativeInfinity);
        Pick[] picks = new Pick[k];
        int best = Best(relevance, selected);
        picks[0] = new(best, (1 - diversity) * relevance[best]);
        selected[best] = true;
        for (int step = 1; step < k; step++)
        {
            float[] scores = new float[vectors.Length];
            for (int i = 0; i < vectors.Length; i++)
            {
                float dot = Vectors.Dot(vectors[i], vectors[best]);
                if (strategy == SelectionStrategy.Mmr)
                {
                    penalties[i] = Math.Max(penalties[i], Math.Clamp(dot, 0, 1));
                    scores[i] = (1 - diversity) * relevance[i] - diversity * penalties[i];
                }
                else
                {
                    penalties[i] += 1 - Math.Clamp(dot, -1, 1);
                    scores[i] = (1 - diversity) * relevance[i] + diversity * penalties[i];
                }
            }
            best = Best(scores, selected);
            picks[step] = new(best, scores[best]);
            selected[best] = true;
        }
        return picks;
    }

    private static Pick[] Cover(float[][] vectors, float[] relevance, int k, float diversity)
    {
        int n = vectors.Length;
        float[][] similarities = vectors.Select(left => vectors.Select(right =>
            Math.Clamp(Vectors.Dot(left, right), 0, 1)).ToArray()).ToArray();
        float[] coverage = new float[n];
        bool[] selected = new bool[n];
        Pick[] picks = new Pick[k];
        for (int step = 0; step < k; step++)
        {
            float before = coverage.Sum(MathF.Sqrt);
            float[] scores = Enumerable.Range(0, n).Select(i =>
                (1 - diversity) * relevance[i] + diversity *
                (Enumerable.Range(0, n).Sum(j => MathF.Sqrt(similarities[j][i] + coverage[j])) - before)).ToArray();
            int best = Best(scores, selected);
            picks[step] = new(best, scores[best]);
            selected[best] = true;
            for (int i = 0; i < n; i++) coverage[i] += similarities[i][best];
        }
        return picks;
    }

    private static Pick[] Dpp(float[][] vectors, float[] relevance, int k, float diversity)
    {
        int n = vectors.Length;
        float mean = relevance.Sum() / n;
        float std = MathF.Sqrt(relevance.Sum(x => (x - mean) * (x - mean)) / n) + Epsilon;
        float[] weights = relevance.Select(x => MathF.Exp((1 - diversity) * (x - mean) / std)).ToArray();
        float[] variance = weights.Select(x => x * x + Epsilon).ToArray();
        float[,] components = new float[n, k];
        bool[] selected = new bool[n];
        Pick[] picks = new Pick[k];
        for (int step = 0; step < k; step++)
        {
            int best = Best(variance, selected);
            float score = variance[best];
            picks[step] = new(best, score);
            selected[best] = true;
            if (step == k - 1) break;
            for (int i = 0; i < n; i++)
            {
                float projected = 0;
                for (int j = 0; j < step; j++) projected += components[i, j] * components[best, j];
                float similarity = weights[i] * Vectors.Dot(vectors[i], vectors[best]) * weights[best];
                float update = (similarity - projected) / (MathF.Sqrt(score) + Epsilon);
                components[i, step] = update;
                variance[i] = Math.Max(variance[i] - update * update, 0);
            }
        }
        return picks;
    }

    private static Pick[] Ssd(float[][] vectors, float[] relevance, int k, float diversity)
    {
        bool hasBias = vectors.All(vector => Math.Abs(vector[^1] - 1) <= 1e-6f);
        float[][] features = vectors.Select(vector => hasBias ? vector : vector.Append(1f).ToArray()).ToArray();
        float[][] residuals = features.Select(vector => (float[])vector.Clone()).ToArray();
        float[] norms = residuals.Select(vector => Vectors.Dot(vector, vector)).ToArray();
        float mean = relevance.Sum() / relevance.Length;
        float std = MathF.Sqrt(relevance.Sum(x => (x - mean) * (x - mean)) / relevance.Length);
        float[] scores = relevance.Select(x => std > 0 ? (x - mean) / std : x - mean).ToArray();
        bool[] selected = new bool[vectors.Length];
        Pick[] picks = new Pick[k];
        int best = Best(scores, selected);
        for (int step = 0; step < k; step++)
        {
            if (step > 0)
            {
                scores = relevance.Select((_, i) => (1 - diversity) *
                    (std > 0 ? (relevance[i] - mean) / std : relevance[i] - mean) + diversity * MathF.Sqrt(norms[i])).ToArray();
                best = Best(scores, selected);
            }
            float score = step == 0 ? (1 - diversity) * scores[best] + diversity * MathF.Sqrt(norms[best]) : scores[best];
            picks[step] = new(best, score);
            selected[best] = true;
            float[] basis = residuals[best];
            float basisNorm = Vectors.Dot(basis, basis);
            for (int i = 0; i < vectors.Length; i++)
            {
                if (selected[i]) continue;
                float projection = Vectors.Dot(residuals[i], basis);
                float coefficient = projection / (basisNorm + Epsilon);
                norms[i] = Math.Max(norms[i] - coefficient * (2 * projection - coefficient * basisNorm), 0);
                for (int j = 0; j < basis.Length; j++) residuals[i][j] -= coefficient * basis[j];
            }
        }
        return picks;
    }

    private static int Best(float[] scores, bool[] selected)
    {
        int best = -1;
        for (int i = 0; i < scores.Length; i++)
            if (!selected[i] && (best < 0 || scores[i] > scores[best])) best = i;
        return best;
    }
}
