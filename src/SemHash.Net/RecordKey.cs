using System.Globalization;

namespace SemHashNet;

internal sealed class RecordKey(object[] values) : IEquatable<RecordKey>
{
    public bool Equals(RecordKey? other) => other is not null && values.SequenceEqual(other.Values);
    private object[] Values => values;
    public override bool Equals(object? obj) => obj is RecordKey other && Equals(other);
    public override int GetHashCode()
    {
        HashCode hash = new();
        foreach (object value in values)
        {
            hash.Add(value);
        }
        return hash.ToHashCode();
    }

    internal static object Coerce(object value) => value switch
    {
        bool boolean => boolean ? "True" : "False",
        float number => FloatText(number, number.ToString("R", CultureInfo.InvariantCulture)),
        double number => FloatText(number),
        sbyte or byte or short or ushort or int or uint or long or ulong =>
            ((IFormattable)value).ToString(null, CultureInfo.InvariantCulture),
        _ => value
    };

    private static string FloatText(double value, string? representation = null)
    {
        if (double.IsNaN(value)) return "nan";
        if (double.IsPositiveInfinity(value)) return "inf";
        if (double.IsNegativeInfinity(value)) return "-inf";
        string text = (representation ?? value.ToString("R", CultureInfo.InvariantCulture)).ToLowerInvariant();
        return text.Contains('.') || text.Contains('e') ? text : text + ".0";
    }

    internal static object Hashable(object value) => value is Array array ? new ArrayKey(array) : value;

    private sealed class ArrayKey
    {
        private readonly Type _type;
        private readonly int[] _shape;
        private readonly object[] _items;
        private readonly byte[]? _bytes;

        public ArrayKey(Array array)
        {
            _type = array.GetType();
            _shape = Enumerable.Range(0, array.Rank).Select(array.GetLength).ToArray();
            Type element = _type.GetElementType()!;
            if (element.IsPrimitive && element != typeof(nint) && element != typeof(nuint))
            {
                _bytes = new byte[Buffer.ByteLength(array)];
                Buffer.BlockCopy(array, 0, _bytes, 0, _bytes.Length);
                _items = [];
            }
            else
            {
                _items = array.Cast<object>().Select(Hashable).ToArray();
            }
        }

        public override bool Equals(object? obj) => obj is ArrayKey key && _type == key._type &&
            _shape.SequenceEqual(key._shape) && (_bytes is not null ? key._bytes is not null &&
                _bytes.SequenceEqual(key._bytes) : key._bytes is null && _items.SequenceEqual(key._items));

        public override int GetHashCode()
        {
            HashCode hash = new();
            hash.Add(_type);
            foreach (int length in _shape) hash.Add(length);
            foreach (object item in _items) hash.Add(item);
            if (_bytes is not null)
                foreach (byte value in _bytes) hash.Add(value);
            return hash.ToHashCode();
        }
    }
}
