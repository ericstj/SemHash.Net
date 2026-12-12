using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Text.Json;

internal static class SourceProvenance
{
    internal static void Write(string directory, string output)
    {
        List<object> documents = [];
        foreach (string assembly in new[] { "SemHash.Comparison", "SemHash.Net", "SemHash.USearch", "SemHash.Hnsw", "Hnsw.Net" })
        {
            string pathToPdb = Path.Combine(directory, assembly + ".pdb");
            if (assembly == "Hnsw.Net" && !File.Exists(pathToPdb)) continue;
            using var stream = File.OpenRead(pathToPdb);
            using var provider = MetadataReaderProvider.FromPortablePdbStream(stream);
            var reader = provider.GetMetadataReader();
            using var image = File.OpenRead(Path.Combine(directory, assembly + ".dll"));
            using var pe = new PEReader(image);
            var pdbId = new BlobContentId(reader.DebugMetadataHeader!.Id);
            bool matches = pe.ReadDebugDirectory().Any(entry => entry.Type == DebugDirectoryEntryType.CodeView &&
                pe.ReadCodeViewDebugDirectoryData(entry).Guid == pdbId.Guid && entry.Stamp == pdbId.Stamp);
            if (!matches)
            {
                if (assembly == "Hnsw.Net") continue;
                throw new InvalidDataException($"Portable PDB does not match {assembly}.dll.");
            }
            foreach (var handle in reader.Documents)
            {
                var document = reader.GetDocument(handle);
                string path = reader.GetString(document.Name);
                if (path.Replace('\\', '/').Contains("/obj/", StringComparison.Ordinal)) continue;
                documents.Add(new
                {
                    assembly,
                    file = Path.GetFileName(path),
                    algorithm = reader.GetGuid(document.HashAlgorithm),
                    checksum = Convert.ToHexStringLower(reader.GetBlobBytes(document.Hash))
                });
            }
        }
        File.WriteAllText(output, JsonSerializer.Serialize(documents, new JsonSerializerOptions { WriteIndented = true }));
    }
}
