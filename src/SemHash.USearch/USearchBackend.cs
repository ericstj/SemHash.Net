using System.Buffers;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace SemHashNet;

/// <summary>Vector storage precision in the official USEARCH index. Queries and exact rescoring remain F32.</summary>
public enum USearchQuantization
{
    Float32 = 1,
    Float64 = 2,
    Float16 = 3,
    Int8 = 4,
    BFloat16 = 6
}

/// <summary>Official USEARCH 2.26.6 cosine graph search via its C ABI, with explicit storage precision and serial insertion.</summary>
public sealed class USearchBackend(int connectivity = 16, int expansionAdd = 128, int expansionSearch = 64,
    USearchQuantization quantization = USearchQuantization.Float32) : IVectorIndexFactory
{
    public IVectorIndex Build(IReadOnlyList<ReadOnlyMemory<float>> vectors)
    {
        if (vectors.Count == 0) throw new ArgumentException("Vectors must not be empty.", nameof(vectors));
        if (connectivity < 2) throw new ArgumentOutOfRangeException(nameof(connectivity));
        if (expansionAdd < connectivity) throw new ArgumentOutOfRangeException(nameof(expansionAdd));
        if (expansionSearch < 1) throw new ArgumentOutOfRangeException(nameof(expansionSearch));
        if (!Enum.IsDefined(quantization)) throw new ArgumentOutOfRangeException(nameof(quantization));
        int dimension = vectors[0].Length;
        if (dimension == 0)
            throw new ArgumentException("Vectors must have consistent positive dimensions and finite elements.", nameof(vectors));
        foreach (var vector in vectors)
            if (vector.Length != dimension || !IsFinite(vector.Span))
                throw new ArgumentException("Vectors must have consistent positive dimensions and finite elements.", nameof(vectors));
        return new SearchIndex(vectors, dimension, connectivity, expansionAdd, expansionSearch, quantization);
    }

    private static bool IsFinite(ReadOnlySpan<float> vector)
    {
        foreach (float value in vector)
            if (!float.IsFinite(value)) return false;
        return true;
    }

    private sealed unsafe class SearchIndex : IVectorIndex
    {
        private readonly Native.Handle _handle;
        private readonly object _gate = new();
        private readonly int _count;
        private readonly int _dimension;
        private bool _disposed;

        internal SearchIndex(IReadOnlyList<ReadOnlyMemory<float>> vectors, int dimension, int connectivity, int add, int search,
            USearchQuantization quantization)
        {
            if (Native.Version != "2.26.6") throw new NotSupportedException("USEARCH native ABI must be version 2.26.6.");
            Native.Options options = new()
            {
                Metric = 1,
                Quantization = (uint)quantization,
                Dimensions = (nuint)dimension,
                Connectivity = (nuint)connectivity,
                ExpansionAdd = (nuint)add,
                ExpansionSearch = (nuint)search
            };
            IntPtr pointer = Native.Init(ref options, out IntPtr error);
            Native.Check(error);
            if (pointer == IntPtr.Zero) throw new InvalidOperationException("USEARCH returned a null handle.");
            _handle = new Native.Handle(pointer);
            _count = vectors.Count;
            _dimension = dimension;
            try
            {
                Native.Reserve(_handle, (nuint)_count, out error);
                Native.Check(error);
                for (int i = 0; i < _count; i++)
                {
                    fixed (float* vector = vectors[i].Span)
                        Native.Add(_handle, (ulong)i, vector, 1, out error);
                    Native.Check(error);
                }
            }
            catch
            {
                _handle.Dispose();
                throw;
            }
        }

        public bool InclusiveThreshold => false;

        public IReadOnlyList<VectorNeighbor> Search(float[] vector, int count)
        {
            if (vector.Length != _dimension || !IsFinite(vector))
                throw new ArgumentException("Invalid query dimension or non-finite element.", nameof(vector));
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count));
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                int k = Math.Min(count, _count);
                ulong[]? rentedKeys = null;
                float[]? rentedDistances = null;
                Span<ulong> keys = k <= 256 ? stackalloc ulong[k] : (rentedKeys = ArrayPool<ulong>.Shared.Rent(k));
                Span<float> distances = k <= 256 ? stackalloc float[k] : (rentedDistances = ArrayPool<float>.Shared.Rent(k));
                try
                {
                    nuint found;
                    fixed (float* query = vector)
                    fixed (ulong* keyPointer = keys)
                    fixed (float* distancePointer = distances)
                    {
                        found = Native.Search(_handle, query, 1, (nuint)k, keyPointer, distancePointer, out IntPtr error);
                        Native.Check(error);
                    }
                    VectorNeighbor[] hits = new VectorNeighbor[checked((int)found)];
                    for (int i = 0; i < hits.Length; i++) hits[i] = new(checked((int)keys[i]), distances[i]);
                    return hits;
                }
                finally
                {
                    if (rentedKeys is not null) ArrayPool<ulong>.Shared.Return(rentedKeys);
                    if (rentedDistances is not null) ArrayPool<float>.Shared.Return(rentedDistances);
                }
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                _handle.Dispose();
            }
        }
    }

    // Signatures and layout follow c/usearch.h at a985f77553d2d58d5ef1516eafaae81480bb3c30.
    private static unsafe class Native
    {
        private const string Library = "libusearch_c";

        static Native()
        {
            NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, (name, _, _) =>
            {
                if (name != Library) return IntPtr.Zero;
                string filename = OperatingSystem.IsWindows() ? "libusearch_c.dll" : "libusearch_c.so";
                string architecture = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
                // Distribution-built .NET runtimes can report a nonportable RID, such as ubuntu.26.04-x64.
                string rid = OperatingSystem.IsWindows() ? $"win-{architecture}" :
                    OperatingSystem.IsLinux() && !RuntimeInformation.RuntimeIdentifier.Contains("musl", StringComparison.Ordinal) ?
                    $"linux-{architecture}" : RuntimeInformation.RuntimeIdentifier;
                string path = Path.Combine(AppContext.BaseDirectory, "runtimes", rid, "native", filename);
                return File.Exists(path) ? NativeLibrary.Load(path) : IntPtr.Zero;
            });
            Version = Marshal.PtrToStringUTF8(VersionPointer()) ?? "";
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct Options
        {
            internal uint Metric;
            internal IntPtr MetricFunction;
            internal uint Quantization;
            internal nuint Dimensions, Connectivity, ExpansionAdd, ExpansionSearch;
            internal byte Multi;
        }

        internal sealed class Handle : SafeHandleZeroOrMinusOneIsInvalid
        {
            internal Handle(IntPtr pointer) : base(true) => SetHandle(pointer);
            protected override bool ReleaseHandle() { Free(handle, out _); return true; }
        }

        internal static readonly string Version;
        internal static void Check(IntPtr error)
        {
            if (error != IntPtr.Zero) throw new InvalidOperationException(Marshal.PtrToStringUTF8(error));
        }

        [DllImport(Library, EntryPoint = "usearch_version", CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr VersionPointer();
        [DllImport(Library, EntryPoint = "usearch_init", CallingConvention = CallingConvention.Cdecl)]
        internal static extern IntPtr Init(ref Options options, out IntPtr error);
        [DllImport(Library, EntryPoint = "usearch_free", CallingConvention = CallingConvention.Cdecl)]
        private static extern void Free(IntPtr handle, out IntPtr error);
        [DllImport(Library, EntryPoint = "usearch_reserve", CallingConvention = CallingConvention.Cdecl)]
        internal static extern void Reserve(Handle handle, nuint count, out IntPtr error);
        [DllImport(Library, EntryPoint = "usearch_add", CallingConvention = CallingConvention.Cdecl)]
        internal static extern void Add(Handle handle, ulong key, float* vector, uint scalarKind, out IntPtr error);
        [DllImport(Library, EntryPoint = "usearch_search", CallingConvention = CallingConvention.Cdecl)]
        internal static extern nuint Search(Handle handle, float* vector, uint scalarKind, nuint count,
            ulong* keys, float* distances, out IntPtr error);
    }
}
