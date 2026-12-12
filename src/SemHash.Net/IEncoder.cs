namespace SemHashNet;

/// <summary>Batch encoder. Primitives are coerced to text; other values are passed through.</summary>
public interface IEncoder
{
    float[][] Encode(IReadOnlyList<object> inputs);
}

/// <summary>Adapts an existing batch encoder without taking ownership of it.</summary>
public sealed class DelegateEncoder(Func<IReadOnlyList<object>, float[][]> encode) : IEncoder
{
    public float[][] Encode(IReadOnlyList<object> inputs) => encode(inputs);
}
