/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import io.github.jbellis.jvector.disk.BufferedRandomAccessWriter;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.disk.SimpleWriter;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OnDiskParallelGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OnDiskSequentialGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.quantization.BinaryQuantization;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.DataOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.IntFunction;

/**
 * Writes the legacy-format fixtures read by {@code TestLegacyFormatFixtures}, with the jvector release that
 * Cassandra ships (4.0.0-rc.8-hf1). It is not compiled by the build; see README.md in this directory for how to run it.
 * It uses only API that release shares with the current one, so it also runs against the current release, to write
 * the files {@code ReadLegacyFixtures} checks the old release can read.
 *
 * <p>Each fixture {@code <name>} is a set of files:
 * <ul>
 *   <li>{@code <name>.graph}: the index, after {@code PREFIX} bytes of filler when the fixture has a start offset, as
 *       Cassandra embeds an index in a larger component;</li>
 *   <li>{@code <name>.vectors}: the vectors by written ordinal: count and dimension, then per ordinal a presence byte
 *       and, when present, the floats (all big-endian);</li>
 *   <li>{@code <name>.adjacency}: the graph as this release reads it back: max level, entry node level and ordinal,
 *       id upper bound and dimension, then per level its size, its degree and each node with its neighbors in
 *       iteration order;</li>
 *   <li>{@code <name>.pq} or {@code <name>.bq}, when the fixture has a sidecar: the compressed vectors, after
 *       {@code SIDECAR_PREFIX} bytes of filler; {@code <name>.pqcodebook}: only the PQ codebook, as Cassandra writes
 *       beside an index with fused PQ.</li>
 * </ul>
 * {@code manifest.txt} lists each fixture: name, version, similarity, offset, sidecar and features.
 */
public class GenerateLegacyFixtures {
    static final int N = 400;
    static final int DIM = 32;
    static final int PREFIX = 16;
    static final int SIDECAR_PREFIX = 8;
    static final VectorizationProvider vp = VectorizationProvider.getInstance();

    enum Writer { RANDOM_ACCESS, PARALLEL, SEQUENTIAL }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : ".");
        Files.createDirectories(dir);
        Files.deleteIfExists(dir.resolve("manifest.txt"));
        // Cassandra's layout: inline vectors and a hierarchy, at an offset in its component, with a PQ sidecar.
        write(dir, "v4-inline-cosine", 4, VectorSimilarityFunction.COSINE, true, true, false, Writer.RANDOM_ACCESS,
                List.of(FeatureId.INLINE_VECTORS), "pq", 1);
        // Renumbered with gaps (sparse segments), as Cassandra's ordinal mappers can leave.
        write(dir, "v4-gaps-euclidean", 4, VectorSimilarityFunction.EUCLIDEAN, false, true, true, Writer.RANDOM_ACCESS,
                List.of(FeatureId.INLINE_VECTORS), null, 2);
        // Separated full-precision vectors with inline NVQ, and an anisotropic PQ sidecar. Not the sequential writer:
        // at version 4 it records offset 0 for separated features, and the index cannot be read back.
        write(dir, "v4-separated-nvq-dot", 4, VectorSimilarityFunction.DOT_PRODUCT, true, false, false, Writer.RANDOM_ACCESS,
                List.of(FeatureId.NVQ_VECTORS, FeatureId.SEPARATED_VECTORS), "pq", 3);
        // Inline vectors with separated NVQ, and a BQ sidecar.
        write(dir, "v4-inline-separatednvq-cosine", 4, VectorSimilarityFunction.COSINE, false, false, false, Writer.PARALLEL,
                List.of(FeatureId.INLINE_VECTORS, FeatureId.SEPARATED_NVQ), "bq", 4);
        // The first footer format.
        write(dir, "v5-inline-euclidean", 5, VectorSimilarityFunction.EUCLIDEAN, true, false, false, Writer.SEQUENTIAL,
                List.of(FeatureId.INLINE_VECTORS), "pq", 5);
        // Fused PQ, the first format with it.
        write(dir, "v6-fusedpq-dot", 6, VectorSimilarityFunction.DOT_PRODUCT, true, false, false, Writer.RANDOM_ACCESS,
                List.of(FeatureId.INLINE_VECTORS, FeatureId.FUSED_PQ), null, 6);
        // Cassandra's other layouts. SAI version ec with NVQ enabled: NVQ instead of inline vectors, PQ sidecar.
        write(dir, "v4-nvq-cosine", 4, VectorSimilarityFunction.COSINE, true, true, false, Writer.RANDOM_ACCESS,
                List.of(FeatureId.NVQ_VECTORS), "pq", 7);
        // SAI version fa compaction: inline vectors and fused PQ from the parallel writer at an offset, with only the
        // PQ codebook beside it.
        write(dir, "v6-inline-fusedpq-cosine", 6, VectorSimilarityFunction.COSINE, true, true, false, Writer.PARALLEL,
                List.of(FeatureId.INLINE_VECTORS, FeatureId.FUSED_PQ), "pqcodebook", 8);
        // The same with NVQ enabled: NVQ and fused PQ, no full-precision vectors.
        write(dir, "v6-nvq-fusedpq-euclidean", 6, VectorSimilarityFunction.EUCLIDEAN, true, true, false, Writer.PARALLEL,
                List.of(FeatureId.NVQ_VECTORS, FeatureId.FUSED_PQ), "pqcodebook", 9);
    }

    static void write(Path dir, String name, int version, VectorSimilarityFunction vsf, boolean hierarchy,
                      boolean offset, boolean gaps, Writer writerType, List<FeatureId> featureIds, String sidecar,
                      long seed) throws Exception {
        var rnd = new Random(seed);
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < N; i++) {
            var v = vp.getVectorTypeSupport().createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) {
                v.set(d, rnd.nextFloat() * 2 - 1);
            }
            if (vsf == VectorSimilarityFunction.DOT_PRODUCT) {
                VectorUtil.l2normalize(v);
            }
            vectors.add(v);
        }
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        var graph = new GraphIndexBuilder(ravv, vsf, 16, 100, 1.2f, 1.2f, hierarchy).build(ravv);

        // Every second written ordinal is a gap when the fixture has gaps.
        Map<Integer, Integer> oldToNew = new HashMap<>();
        for (int i = 0; i < N; i++) {
            oldToNew.put(i, gaps ? 2 * i : i);
        }
        var mapper = new OrdinalMapper.MapMapper(oldToNew);

        var pq = ProductQuantization.compute(ravv, 8, 256, true,
                vsf == VectorSimilarityFunction.DOT_PRODUCT ? 0.2f : io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer.UNWEIGHTED);
        var pqv = (PQVectors) pq.encodeAll(ravv, PhysicalCoreExecutor.pool());
        var nvq = NVQuantization.compute(ravv, 2);

        Map<FeatureId, Feature> features = new EnumMap<>(FeatureId.class);
        Map<FeatureId, IntFunction<Feature.State>> suppliers = new EnumMap<>(FeatureId.class);
        var view = graph.getView();
        for (var id : featureIds) {
            switch (id) {
                case INLINE_VECTORS:
                    features.put(id, new InlineVectors(DIM));
                    suppliers.put(id, o -> new InlineVectors.State(ravv.getVector(o)));
                    break;
                case SEPARATED_VECTORS:
                    features.put(id, new SeparatedVectors(DIM, 0L));
                    suppliers.put(id, o -> new InlineVectors.State(ravv.getVector(o)));
                    break;
                case NVQ_VECTORS:
                    features.put(id, new NVQ(nvq));
                    suppliers.put(id, o -> new NVQ.State(nvq.encode(ravv.getVector(o))));
                    break;
                case SEPARATED_NVQ:
                    features.put(id, new SeparatedNVQ(nvq, 0L));
                    suppliers.put(id, o -> new NVQ.State(nvq.encode(ravv.getVector(o))));
                    break;
                case FUSED_PQ:
                    features.put(id, new FusedPQ(graph.maxDegree(), pq));
                    suppliers.put(id, o -> new FusedPQ.State(view, pqv, o));
                    break;
                default:
                    throw new IllegalArgumentException(id.toString());
            }
        }

        Path graphPath = dir.resolve(name + ".graph");
        Files.deleteIfExists(graphPath);
        long start = offset ? PREFIX : 0;
        switch (writerType) {
            case RANDOM_ACCESS:
                try (var out = new BufferedRandomAccessWriter(graphPath)) {
                    fill(out, start);
                    var builder = new OnDiskGraphIndexWriter.Builder(graph, out).withStartOffset(start);
                    try (var writer = configure(builder, version, mapper, features).build()) {
                        writer.write(suppliers);
                    }
                }
                break;
            case PARALLEL:
                try (var out = new BufferedRandomAccessWriter(graphPath)) {
                    fill(out, start);
                }
                try (var writer = configure(new OnDiskParallelGraphIndexWriter.Builder(graph, graphPath)
                        .withStartOffset(start), version, mapper, features).build()) {
                    writer.write(suppliers);
                }
                break;
            case SEQUENTIAL:
                try (var out = new SimpleWriter(graphPath)) {
                    fill(out, start);
                    try (var writer = configure(new OnDiskSequentialGraphIndexWriter.Builder(graph, out), version,
                            mapper, features).build()) {
                        writer.write(suppliers);
                    }
                }
                break;
        }

        // The vectors by written ordinal.
        int upper = mapper.maxOrdinal() + 1;
        try (var out = new DataOutputStream(new FileOutputStream(dir.resolve(name + ".vectors").toFile()))) {
            out.writeInt(upper);
            out.writeInt(DIM);
            for (int n = 0; n < upper; n++) {
                int old = mapper.newToOld(n);
                out.writeBoolean(old != OrdinalMapper.OMITTED);
                if (old != OrdinalMapper.OMITTED) {
                    var v = ravv.getVector(old);
                    for (int d = 0; d < DIM; d++) out.writeFloat(v.get(d));
                }
            }
        }

        // The graph as this release reads it back.
        try (var rs = ReaderSupplierFactory.open(graphPath);
             var index = OnDiskGraphIndex.load(rs, start);
             var indexView = index.getView();
             var out = new DataOutputStream(new FileOutputStream(dir.resolve(name + ".adjacency").toFile()))) {
            if (index.getIdUpperBound() != upper) {
                throw new IllegalStateException(name + ": id upper bound " + index.getIdUpperBound() + " != " + upper);
            }
            out.writeInt(index.getMaxLevel());
            out.writeInt(indexView.entryNode().level);
            out.writeInt(indexView.entryNode().node);
            out.writeInt(index.getIdUpperBound());
            out.writeInt(index.getDimension());
            for (int level = 0; level <= index.getMaxLevel(); level++) {
                out.writeInt(index.size(level));
                out.writeInt(index.getDegree(level));
                for (var it = index.getNodes(level); it.hasNext(); ) {
                    int node = it.nextInt();
                    out.writeInt(node);
                    var neighbors = indexView.getNeighborsIterator(level, node);
                    out.writeInt(neighbors.size());
                    while (neighbors.hasNext()) out.writeInt(neighbors.nextInt());
                }
            }
            // This release must read back the vectors it wrote.
            if (index.getFeatureSet().contains(FeatureId.INLINE_VECTORS)
                    || index.getFeatureSet().contains(FeatureId.SEPARATED_VECTORS)) {
                for (int i = 0; i < N; i++) {
                    var stored = indexView.getVector(mapper.oldToNew(i));
                    if (!stored.equals(ravv.getVector(i))) throw new IllegalStateException(name + ": vector " + i);
                }
            }
        }

        if (sidecar != null) {
            if (gaps) throw new IllegalArgumentException("sidecars are indexed by graph ordinal");
            try (var out = new SimpleWriter(dir.resolve(name + "." + sidecar))) {
                fill(out, SIDECAR_PREFIX);
                if (sidecar.equals("pq")) {
                    pqv.write(out, version);
                } else if (sidecar.equals("pqcodebook")) {
                    pq.write(out, version);
                } else {
                    new BinaryQuantization(DIM).encodeAll(ravv, PhysicalCoreExecutor.pool()).write(out, version);
                }
            }
        }
        Files.writeString(dir.resolve("manifest.txt"), String.join(" ", name, String.valueOf(version), vsf.name(),
                String.valueOf(start), sidecar == null ? "-" : sidecar,
                featureIds.stream().map(Enum::name).collect(java.util.stream.Collectors.joining(","))) + "\n",
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        System.out.println("wrote " + name + " (version " + version + ", " + Files.size(graphPath) + " bytes)");
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    static <B extends io.github.jbellis.jvector.graph.disk.AbstractGraphIndexWriter.Builder> B configure(
            B builder, int version, OrdinalMapper mapper, Map<FeatureId, Feature> features) {
        builder.withVersion(version).withMapper(mapper);
        for (var f : features.values()) builder.with(f);
        return builder;
    }

    static void fill(io.github.jbellis.jvector.disk.IndexWriter out, long bytes) throws IOException {
        for (int i = 0; i < bytes; i++) out.writeByte(0x5A);
    }
}
