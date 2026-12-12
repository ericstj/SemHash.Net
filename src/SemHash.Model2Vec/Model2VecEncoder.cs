using Model2VecNet;

namespace SemHashNet;

/// <summary>Explicit, local-only Model2Vec adapter. No model is downloaded automatically.</summary>
public sealed class Model2VecEncoder(Model2VecModel model) : IEncoder
{
    public const string UpstreamDefaultModel = "minishlab/blink-8M-int8";

    public static Model2VecEncoder Load(string modelDirectory) => new(Model2VecModel.Load(modelDirectory));

    public float[][] Encode(IReadOnlyList<object> inputs) => model.Encode(inputs.Select(value =>
        value as string ?? throw new ArgumentException("Model2Vec requires text inputs.", nameof(inputs))).ToArray());
}
