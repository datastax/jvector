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

package io.github.jbellis.jvector.graph.disk;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.ByteBufferIndexWriter;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.disk.SimpleWriter;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.FormatCompatibility.Writer;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.BinaryQuantization;
import io.github.jbellis.jvector.quantization.CompressedVectors;
import io.github.jbellis.jvector.quantization.NVQVectors;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.PREFIX;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertMappedGraph;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertNVQEncodes;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertRecall;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertVectors;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.byNewOrdinal;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.exact;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.fused;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.recall;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.reranker;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.testedVersions;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * Indexes written by this release at every on-disk format version from
 * {@link FormatCompatibility#OLDEST_TESTED_VERSION} to {@link OnDiskGraphIndex#CURRENT_VERSION}, for hosts that keep
 * writing an older format until all of their readers support a newer one, and that keep reading the older indexes
 * they already wrote until compaction rewrites them. A new version is covered as soon as {@code CURRENT_VERSION}
 * names it, with every feature layout its format supports.
 *
 * <p>Each index is written with each writer, renumbered (with gaps, as a sparse segment is, or in another order) and
 * at an offset in its file, then read back, compared node by node with the graph it was written from, and searched.
 * The tests also rewrite indexes at later versions, compact indexes of each version (alone, mixed with other versions
 * and with compressed sidecars), and round-trip each kind of compressed vectors at each version.</p>
 *
 * <p>{@link TestLegacyFormatFixtures} covers indexes written by the release Cassandra ships.</p>
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestOlderFormatVersions extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int N = 400;
    private static final int DIM = 64;
    private static final List<VectorSimilarityFunction> SIMILARITIES = List.of(VectorSimilarityFunction.COSINE,
            VectorSimilarityFunction.EUCLIDEAN, VectorSimilarityFunction.DOT_PRODUCT);
    /** Models and graphs per similarity, built once: they do not depend on the version under test. */
    private static final Map<VectorSimilarityFunction, Models> MODELS = new EnumMap<>(VectorSimilarityFunction.class);

    /** The features of an index, each written by every version whose format supports all of them. */
    private enum Layout {
        INLINE(FeatureId.INLINE_VECTORS),
        INLINE_NVQ(FeatureId.INLINE_VECTORS, FeatureId.NVQ_VECTORS),
        NVQ_SEPARATED_VECTORS(FeatureId.NVQ_VECTORS, FeatureId.SEPARATED_VECTORS),
        INLINE_SEPARATED_NVQ(FeatureId.INLINE_VECTORS, FeatureId.SEPARATED_NVQ),
        FUSED_PQ(FeatureId.INLINE_VECTORS, FeatureId.FUSED_PQ),
        NVQ_FUSED_PQ(FeatureId.NVQ_VECTORS, FeatureId.FUSED_PQ),
        FUSED_ASH(FeatureId.INLINE_VECTORS, FeatureId.FUSED_ASH),
        AINT8(FeatureId.INLINE_AINT8_VECTORS),
        AINT8_FUSED_ASH(FeatureId.INLINE_AINT8_VECTORS, FeatureId.FUSED_ASH);

        final Set<FeatureId> ids;

        Layout(FeatureId first, FeatureId... rest) {
            this.ids = EnumSet.of(first, rest);
        }

        boolean supportedBy(int version) {
            return GraphIndexFormatFactory.forVersion(version).getSupportedFeatures().containsAll(ids);
        }

        boolean fullPrecision() {
            return ids.contains(FeatureId.INLINE_VECTORS) || ids.contains(FeatureId.SEPARATED_VECTORS);
        }

        boolean fused() {
            return ids.contains(FeatureId.FUSED_PQ) || ids.contains(FeatureId.FUSED_ASH);
        }
    }

    private Path dir;

    @Before
    public void setup() throws IOException {
        dir = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(dir);
    }

    /**
     * Every layout a version supports is written by every writer, read back and searched; every layout it does not
     * support is refused when the writer is built, before anything is written.
     */
    @Test
    public void testWriteReadAndSearchEveryVersion() throws Exception {
        for (int version : testedVersions()) {
            int written = 0;
            for (var layout : Layout.values()) {
                for (var writer : Writer.values()) {
                    var vsf = SIMILARITIES.get((layout.ordinal() + writer.ordinal()) % SIMILARITIES.size());
                    var m = models(vsf);
                    var mapper = writer == Writer.PARALLEL || writer == Writer.INCREMENTAL
                            ? FormatCompatibility.reversed(N) : FormatCompatibility.gaps(N);
                    String what = "version " + version + " " + layout + " " + writer + " " + vsf;
                    Path path = dir.resolve(what.replace(' ', '_'));
                    if (!layout.supportedBy(version)) {
                        var e = assertThrows(what, IllegalArgumentException.class,
                                () -> write(writer, path, m, m.whole, layout, version, mapper));
                        assertTrue(what + ": " + e.getMessage(), e.getMessage().contains("not supported by version " + version));
                        assertFalse(what + ": nothing written", Files.exists(path) && Files.size(path) > PREFIX);
                        continue;
                    }
                    write(writer, path, m, m.whole, layout, version, mapper);
                    // The sequential writer's separated features are readable only through a footer: see
                    // testSequentialWriterKnownDefects, which asserts what fails.
                    boolean[] loads = !FormatCompatibility.sequentialSeparated(writer, layout.ids) ? new boolean[]{false, true}
                            : GraphIndexFormatFactory.forVersion(version).usesFooter() ? new boolean[]{true} : new boolean[0];
                    verify(what, path, version, layout, m, m.whole, mapper, loads);
                    written++;
                }
            }
            assertTrue("version " + version + " wrote no layout", written > 0);
        }
    }

    /** The writers lay out an index identically, at every version and for every layout the version supports. */
    @Test
    public void testWritersAgreeByteForByte() throws Exception {
        var m = models(VectorSimilarityFunction.COSINE);
        var mapper = FormatCompatibility.gaps(N);
        for (int version : testedVersions()) {
            for (var layout : Layout.values()) {
                if (!layout.supportedBy(version)) continue;
                byte[] reference = null;
                for (var writer : Writer.values()) {
                    if (FormatCompatibility.sequentialSeparated(writer, layout.ids)) continue;
                    String what = "version " + version + " " + layout + " " + writer;
                    Path path = dir.resolve(what.replace(' ', '_'));
                    write(writer, path, m, m.whole, layout, version, mapper);
                    byte[] bytes = Arrays.copyOfRange(Files.readAllBytes(path), PREFIX, (int) Files.size(path));
                    if (reference == null) {
                        reference = bytes;
                    } else if (writer == Writer.SEQUENTIAL && GraphIndexFormatFactory.forVersion(version).usesFooter()) {
                        // The sequential writer cannot go back to its first header, so fields learned while writing
                        // (the largest vector length from version 7) are only right in the footer's copy, which
                        // readers use: everything from the node records on is compared.
                        int records = recordsOffset(path) - PREFIX;
                        assertArrayEquals(what + " differs from " + Writer.values()[0],
                                Arrays.copyOfRange(reference, records, reference.length),
                                Arrays.copyOfRange(bytes, records, bytes.length));
                    } else {
                        assertArrayEquals(what + " differs from " + Writer.values()[0], reference, bytes);
                    }
                }
            }
        }
    }

    /** Where an index's base-layer node records start in its file. */
    private static int recordsOffset(Path path) throws IOException {
        try (var rs = ReaderSupplierFactory.open(path);
             var index = OnDiskGraphIndex.load(rs, PREFIX);
             var view = index.getView()) {
            // Node 0's record: its ordinal, then its inline features.
            long first = Long.MAX_VALUE;
            for (var feature : index.getFeatures().values()) {
                if (!(feature instanceof io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature)) {
                    first = Math.min(first, view.offsetFor(0, feature.id()));
                }
            }
            return Math.toIntExact(first - Integer.BYTES);
        }
    }

    /**
     * An index of each version is read back and rewritten, unchanged, at its own version and at every later one, as
     * a host upgrading its indexes does. A rewrite at its own version, rewritten again, reproduces its bytes. An
     * index read without its similarity cannot be rewritten at a version that records the similarity until the writer is
     * given it.
     */
    @Test
    public void testRewriteAtSameAndLaterVersions() throws Exception {
        for (var vsf : SIMILARITIES) {
            var m = models(vsf);
            var mapper = FormatCompatibility.gaps(N);
            for (int version : testedVersions()) {
                Path original = dir.resolve("original_v" + version + "_" + vsf);
                write(Writer.RANDOM_ACCESS, original, m, m.whole, Layout.INLINE_NVQ, version, mapper);
                for (int target = version; target <= OnDiskGraphIndex.CURRENT_VERSION; target++) {
                    String what = vsf + " version " + version + " rewritten at " + target;
                    Path rewritten = dir.resolve("rewrite_v" + version + "_v" + target + "_" + vsf);
                    boolean recordsSimilarity = GraphIndexFormatFactory.forVersion(target)
                            .supportsFeature(FeatureId.SIMILARITY);
                    try (var rs = ReaderSupplierFactory.open(original)) {
                        var legacy = OnDiskGraphIndex.load(rs, PREFIX);
                        if (recordsSimilarity && legacy.similarityFunction() == null) {
                            int t = target;
                            var e = assertThrows(what, IllegalArgumentException.class,
                                    () -> rewrite(legacy, rewritten, t, m, null));
                            assertTrue(what + ": " + e.getMessage(), e.getMessage().contains("withSimilarity"));
                        }
                        rewrite(legacy, rewritten, target, m, vsf);
                    }
                    verify(what, rewritten, target, Layout.INLINE_NVQ, m, m.whole, mapper);
                    if (target == version) {
                        // A rewrite matches the original node for node (verify, above), but not byte for byte: the
                        // upper levels are written in the graph's iteration order, which differs between the heap
                        // graph the original was written from and an index read back. Rewriting the rewrite, both
                        // read back, reproduces its bytes.
                        Path again = dir.resolve("rewrite_again_v" + version + "_" + vsf);
                        try (var rs = ReaderSupplierFactory.open(rewritten)) {
                            rewrite(OnDiskGraphIndex.load(rs, PREFIX, vsf), again, target, m, null);
                        }
                        assertArrayEquals(what + ": bytes", Files.readAllBytes(rewritten), Files.readAllBytes(again));
                    }
                }
            }
        }
    }

    /**
     * Indexes of each version are compacted into an index of the same version and of the current one; the merged
     * index holds every source's vectors under the compactor's ordinals and is searched. One source has gaps.
     */
    @Test
    public void testCompactEachVersion() throws Exception {
        for (var vsf : SIMILARITIES) {
            var m = models(vsf);
            for (int version : testedVersions()) {
                for (var layout : Layout.values()) {
                    if (!layout.supportedBy(version) || !compactable(layout)) continue;
                    var sources = new ArrayList<Path>();
                    var mappers = List.of(FormatCompatibility.gaps(m.halves[0].size()),
                            FormatCompatibility.reversed(m.halves[1].size()));
                    for (int s = 0; s < 2; s++) {
                        Path path = dir.resolve("compact_src_v" + version + "_" + layout + "_" + vsf + "_" + s);
                        write(Writer.RANDOM_ACCESS, path, m, m.halves[s], layout, version, mappers.get(s));
                        sources.add(path);
                    }
                    for (int target : FormatCompatibility.sameAndCurrent(version)) {
                        compactAndVerify(vsf + " " + layout + " version " + version + " compacted at " + target,
                                m, sources, List.of(mappers.get(0), mappers.get(1)), layout, target);
                    }
                }
            }
        }
    }

    /**
     * One index of each version is compacted with the others, into the current version and the oldest tested one,
     * as when a host compacts indexes written before and after an upgrade.
     */
    @Test
    public void testCompactMixedVersions() throws Exception {
        var m = models(VectorSimilarityFunction.COSINE);
        int[] versions = testedVersions();
        var parts = m.slices(versions.length);
        var sources = new ArrayList<Path>();
        var mappers = new ArrayList<OrdinalMapper>();
        for (int i = 0; i < versions.length; i++) {
            Path path = dir.resolve("mixed_src_v" + versions[i]);
            var mapper = i % 2 == 0 ? FormatCompatibility.gaps(parts[i].size()) : FormatCompatibility.reversed(parts[i].size());
            write(Writer.RANDOM_ACCESS, path, m, parts[i], Layout.INLINE, versions[i], mapper);
            sources.add(path);
            mappers.add(mapper);
        }
        for (int target : new int[]{FormatCompatibility.OLDEST_TESTED_VERSION, OnDiskGraphIndex.CURRENT_VERSION}) {
            compactAndVerify("versions " + Arrays.toString(versions) + " compacted at " + target, m, sources, mappers,
                    Layout.INLINE, target, parts);
        }
    }

    /**
     * Indexes of each version with PQ codes in a sidecar written at the same version, as Cassandra keeps them, are
     * compacted with the sidecars; the merged sidecar is written at the output's version and holds every code.
     */
    @Test
    public void testCompactWithPQSidecarsEachVersion() throws Exception {
        var m = models(VectorSimilarityFunction.EUCLIDEAN);
        for (int version : testedVersions()) {
            var sources = new ArrayList<Path>();
            var sidecars = new ArrayList<CompressedVectors>();
            var mappers = new ArrayList<OrdinalMapper>();
            var readers = new ArrayList<io.github.jbellis.jvector.disk.ReaderSupplier>();
            try {
                for (int s = 0; s < 2; s++) {
                    var part = m.halves[s];
                    var mapper = new OrdinalMapper.IdentityMapper(part.size() - 1);
                    Path path = dir.resolve("sidecar_src_v" + version + "_" + s);
                    write(Writer.RANDOM_ACCESS, path, m, part, Layout.INLINE, version, mapper);
                    Path pqPath = dir.resolve("sidecar_src_v" + version + "_" + s + ".pq");
                    try (var out = new SimpleWriter(pqPath)) {
                        FormatCompatibility.fill(out, PREFIX);
                        part.pqv.write(out, version);
                    }
                    var rs = ReaderSupplierFactory.open(pqPath);
                    readers.add(rs);
                    sidecars.add(PQVectors.load(rs.get(), PREFIX));
                    sources.add(path);
                    mappers.add(mapper);
                }
                for (int target : FormatCompatibility.sameAndCurrent(version)) {
                    String what = "PQ sidecars at version " + version + " compacted at " + target;
                    Path graphOut = dir.resolve("sidecar_out_v" + version + "_v" + target);
                    Path pqOut = dir.resolve("sidecar_out_v" + version + "_v" + target + ".pq");
                    var compactor = compactor(sources, sidecars, m.vsf).withVersion(target);
                    compactor.compact(graphOut, pqOut);
                    verifyCompacted(what, m, graphOut, 0, compactor.ordinalMappers(), List.of(m.halves), Layout.INLINE, target);
                    try (var rs = ReaderSupplierFactory.open(pqOut); var reader = rs.get()) {
                        var merged = PQVectors.load(reader);
                        assertEquals(what + ": count", N, merged.count());
                        var pq = merged.getCompressor();
                        var code = vts.createByteSequence(pq.getSubspaceCount());
                        for (int s = 0; s < 2; s++) {
                            var part = m.halves[s];
                            for (int i = 0; i < part.size(); i++) {
                                pq.encodeTo(part.vectors.get(i), code);
                                assertTrue(what + ": code of source " + s + " node " + i,
                                        code.equals(merged.get(compactor.ordinalMappers().get(s).oldToNew(i))));
                            }
                        }
                    }
                }
            } finally {
                for (var rs : readers) rs.close();
            }
        }
    }

    /**
     * Each kind of compressed vectors, written at each version on its own and renumbered with gaps, loads back with
     * the same codes, and writes the same bytes again. Kinds that need a later format refuse older versions.
     */
    @Test
    public void testCompressedVectorsEachVersion() throws Exception {
        var m = models(VectorSimilarityFunction.DOT_PRODUCT);
        var ravv = m.whole.ravv;
        var pool = ForkJoinPool.commonPool();
        var pqAnisotropic = ProductQuantization.compute(ravv, 16, 256, true, 0.2f);
        Map<String, CompressedVectors> kinds = new java.util.LinkedHashMap<>();
        kinds.put("PQ", m.whole.pqv);
        kinds.put("anisotropic PQ", pqAnisotropic.encodeAll(ravv, pool));
        kinds.put("BQ", new BinaryQuantization(DIM).encodeAll(ravv, pool));
        kinds.put("NVQ", m.nvq.encodeAll(ravv, pool));
        kinds.put("ASH", m.whole.ashv);
        kinds.put("AINT8", m.aint8.encodeAll(ravv, pool));
        int[] newToOld = new int[2 * N - 1];
        Arrays.fill(newToOld, OrdinalMapper.OMITTED);
        for (int i = 0; i < N; i++) newToOld[2 * i] = i;

        for (int version : testedVersions()) {
            for (var kind : kinds.entrySet()) {
                String what = kind.getKey() + " at version " + version;
                var vectors = kind.getValue();
                if (kind.getKey().equals("ASH") && version < AsymmetricHashing.MIN_FORMAT_VERSION) {
                    assertThrows(what, IllegalArgumentException.class, () -> serialize(vectors, version, null));
                    continue;
                }
                byte[] bytes = serialize(vectors, version, null);
                var loaded = load(kind.getKey(), bytes);
                assertEquals(what + ": count", vectors.count(), loaded.count());
                assertArrayEquals(what + ": rewritten", bytes, serialize(loaded, version, null));
                for (int i = 0; i < N; i += 7) {
                    assertCodeEquals(what + " node " + i, version, vectors, i, loaded, i);
                }

                byte[] renumbered = serialize(vectors, version, newToOld);
                var loadedRenumbered = load(kind.getKey(), renumbered);
                assertEquals(what + " renumbered: count", newToOld.length, loadedRenumbered.count());
                for (int i = 0; i < N; i += 7) {
                    assertCodeEquals(what + " renumbered node " + i, version, vectors, i, loadedRenumbered, 2 * i);
                }
            }
        }
    }

    /**
     * KNOWN DEFECTS of {@link OnDiskSequentialGraphIndexWriter}, asserted so that they stay visible: it writes the
     * header before the data, and cannot go back to it, so fields it learns while writing are wrong in the header at
     * the start of the index. A format with a footer (version 5 and later) writes the header again in the footer.
     * <ul>
     *   <li>Separated features (vectors or NVQ) record offset 0, so an index opened from its first header, as
     *       Cassandra opens indexes ({@code useFooter} false), and every version 4 index, reads the start of the file
     *       as its separated data. 4.0.0-rc.8-hf1 has the same defect.</li>
     *   <li>From version 7, inline vectors record their largest length as unknown (NaN) in the first header, so an
     *       index opened from it has no dot-product bound for adaptive stopping.</li>
     * </ul>
     * Cassandra does not use this writer. When the writer is fixed this test fails: update it, and
     * {@link FormatCompatibility#sequentialSeparated}, to assert the fixed behavior.
     */
    @Test
    public void testSequentialWriterKnownDefects() throws Exception {
        var m = models(VectorSimilarityFunction.EUCLIDEAN);
        var mapper = FormatCompatibility.gaps(N);
        var byOrdinal = byNewOrdinal(m.whole.vectors, mapper);
        for (int version : testedVersions()) {
            boolean footer = GraphIndexFormatFactory.forVersion(version).usesFooter();
            for (var layout : List.of(Layout.NVQ_SEPARATED_VECTORS, Layout.INLINE_SEPARATED_NVQ)) {
                if (!layout.supportedBy(version)) continue;
                String what = "version " + version + " " + layout + " written sequentially";
                Path path = dir.resolve(what.replace(' ', '_'));
                write(Writer.SEQUENTIAL, path, m, m.whole, layout, version, mapper);
                var separated = layout.ids.contains(FeatureId.SEPARATED_VECTORS) ? FeatureId.SEPARATED_VECTORS
                        : FeatureId.SEPARATED_NVQ;
                try (var rs = ReaderSupplierFactory.open(path)) {
                    var header = OnDiskGraphIndex.load(rs, PREFIX, false);
                    assertEquals(what + ": separated data recorded at offset 0 in the first header", 0L,
                            ((io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature) header.getFeatures().get(separated)).getOffset());
                    if (separated == FeatureId.SEPARATED_VECTORS) {
                        int wrong = 0;
                        try (var view = header.getView()) {
                            for (var e : byOrdinal.entrySet()) {
                                if (!e.getValue().equals(view.getVector(e.getKey()))) wrong++;
                            }
                        }
                        assertEquals(what + ": every vector read from the first header is wrong", byOrdinal.size(), wrong);
                    }
                    if (footer) {
                        var fromFooter = OnDiskGraphIndex.load(rs, PREFIX, true);
                        assertTrue(what + ": the footer's header records the real offset",
                                ((io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature) fromFooter.getFeatures().get(separated)).getOffset() > PREFIX);
                    }
                }
            }
            if (GraphIndexFormatFactory.forVersion(version).supportsFeature(FeatureId.SIMILARITY)) {
                // From version 7 (the version that records the similarity), inline vectors record their largest length.
                String what = "version " + version + " INLINE written sequentially";
                Path path = dir.resolve(what.replace(' ', '_'));
                write(Writer.SEQUENTIAL, path, m, m.whole, Layout.INLINE, version, mapper);
                try (var rs = ReaderSupplierFactory.open(path)) {
                    float first = ((InlineVectors) OnDiskGraphIndex.load(rs, PREFIX, false).getFeatures()
                            .get(FeatureId.INLINE_VECTORS)).maxVectorNorm();
                    float last = ((InlineVectors) OnDiskGraphIndex.load(rs, PREFIX, true).getFeatures()
                            .get(FeatureId.INLINE_VECTORS)).maxVectorNorm();
                    assertTrue(what + ": largest length unknown in the first header, was " + first, Float.isNaN(first));
                    assertTrue(what + ": largest length known in the footer's header, was " + last, last > 0);
                }
            }
        }
    }

    /**
     * What {@link OnDiskGraphIndexCompactor} cannot merge, at every version, asserted rather than skipped: indexes
     * without full-precision vectors (NVQ or AINT8 only), fused ASH, and BQ sidecars are refused; NVQ, inline or
     * separated, is dropped from the output (asserted by every compaction test, through {@link #compactedFeatures}).
     */
    @Test
    public void testCompactionLimits() throws Exception {
        var m = models(VectorSimilarityFunction.COSINE);
        for (int version : testedVersions()) {
            for (var layout : Layout.values()) {
                if (!layout.supportedBy(version) || compactable(layout)) continue;
                var sources = new ArrayList<Path>();
                for (int s = 0; s < 2; s++) {
                    Path path = dir.resolve("limit_v" + version + "_" + layout + "_" + s);
                    write(Writer.RANDOM_ACCESS, path, m, m.halves[s], layout, version,
                            new OrdinalMapper.IdentityMapper(m.halves[s].size() - 1));
                    sources.add(path);
                }
                String what = "version " + version + " " + layout;
                if (!layout.fullPrecision()) {
                    var e = assertThrows(what, IllegalArgumentException.class, () -> compactor(sources, null, m.vsf));
                    assertTrue(what + ": " + e.getMessage(),
                            e.getMessage().contains("must have the INLINE_VECTORS or SEPARATED_VECTORS feature"));
                } else {
                    var compactor = compactor(sources, null, m.vsf).withVersion(version);
                    var e = assertThrows(what, UnsupportedOperationException.class,
                            () -> compactor.compact(dir.resolve("limit_out_v" + version + "_" + layout)));
                    assertTrue(what + ": " + e.getMessage(), e.getMessage().contains("FusedASH compaction is not supported"));
                }
            }
            // BQ sidecars.
            var sources = new ArrayList<Path>();
            var sidecars = new ArrayList<CompressedVectors>();
            for (int s = 0; s < 2; s++) {
                Path path = dir.resolve("limit_bq_v" + version + "_" + s);
                write(Writer.RANDOM_ACCESS, path, m, m.halves[s], Layout.INLINE, version,
                        new OrdinalMapper.IdentityMapper(m.halves[s].size() - 1));
                sources.add(path);
                sidecars.add(new BinaryQuantization(DIM).encodeAll(m.halves[s].ravv, ForkJoinPool.commonPool()));
            }
            String what = "version " + version + " BQ sidecars";
            var e = assertThrows(what, UnsupportedOperationException.class, () -> compactor(sources, sidecars, m.vsf)
                    .withVersion(version).compact(dir.resolve("limit_bq_out_v" + version), dir.resolve("limit_bq_out_v" + version + ".bq")));
            assertTrue(what + ": " + e.getMessage(), e.getMessage().contains("does not support sidecar compaction"));
        }
    }

    /**
     * Features these tests do not write, each with the reason and the tests that do. Every feature a tested version
     * supports is in a {@link Layout} or here, so a new feature fails {@link #testEveryFeatureIsCovered} until it is
     * given a layout or a reason.
     */
    private static final Map<FeatureId, String> NOT_IN_A_LAYOUT = Map.of(
            FeatureId.SIMILARITY, "header-only: checked for every index by verify (recorded from version 7, refused if another)",
            FeatureId.PAGE_ALIGNMENT, "a writer option (version 7), not data: TestPageAlignment; Cassandra does not use it",
            FeatureId.INLINE_BYTE_VECTORS, "int8 vectors need an int8 similarity and graph (version 7): TestOnDiskGraphIndex; Cassandra does not use them",
            FeatureId.SEPARATED_BYTE_VECTORS, "int8 vectors need an int8 similarity and graph (version 7): TestOnDiskGraphIndex; Cassandra does not use them");

    /** Every feature any tested version supports is written by a layout, or excluded with a reason. */
    @Test
    public void testEveryFeatureIsCovered() {
        var inLayouts = EnumSet.noneOf(FeatureId.class);
        for (var layout : Layout.values()) inLayouts.addAll(layout.ids);
        for (int version : testedVersions()) {
            for (var id : GraphIndexFormatFactory.forVersion(version).getSupportedFeatures()) {
                assertTrue("version " + version + " supports " + id + ", which no layout writes and NOT_IN_A_LAYOUT"
                        + " does not explain", inLayouts.contains(id) || NOT_IN_A_LAYOUT.containsKey(id));
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Writing and verifying

    private static void write(Writer writer, Path path, Models m, Part part, Layout layout, int version,
                              OrdinalMapper mapper) throws IOException {
        try (var view = part.graph.getView()) {
            var features = new EnumMap<FeatureId, Feature>(FeatureId.class);
            var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            for (var id : layout.ids) {
                switch (id) {
                    case INLINE_VECTORS:
                        features.put(id, new InlineVectors(DIM));
                        suppliers.put(id, o -> new InlineVectors.State(part.ravv.getVector(o)));
                        break;
                    case SEPARATED_VECTORS:
                        features.put(id, new SeparatedVectors(DIM, 0L));
                        suppliers.put(id, o -> new InlineVectors.State(part.ravv.getVector(o)));
                        break;
                    case NVQ_VECTORS:
                        features.put(id, new NVQ(m.nvq));
                        suppliers.put(id, o -> new NVQ.State(m.nvq.encode(part.ravv.getVector(o))));
                        break;
                    case SEPARATED_NVQ:
                        features.put(id, new SeparatedNVQ(m.nvq, 0L));
                        suppliers.put(id, o -> new NVQ.State(m.nvq.encode(part.ravv.getVector(o))));
                        break;
                    case FUSED_PQ:
                        features.put(id, new FusedPQ(part.graph.maxDegree(), m.pq));
                        suppliers.put(id, o -> new FusedPQ.State(view, part.pqv, o));
                        break;
                    case FUSED_ASH:
                        features.put(id, new FusedASH(part.graph.maxDegree(), m.ash));
                        suppliers.put(id, o -> new FusedASH.State(view, part.ashv, o));
                        break;
                    case INLINE_AINT8_VECTORS:
                        features.put(id, new InlineAffineInt8Vectors(m.aint8));
                        suppliers.put(id, o -> new InlineAffineInt8Vectors.State(m.aint8.encode(part.ravv.getVector(o))));
                        break;
                    default:
                        throw new AssertionError(id);
                }
            }
            FormatCompatibility.write(writer, path, part.graph, version, mapper, features, suppliers, null);
        }
    }

    /** Rewrites {@code legacy}, an index with inline vectors and NVQ, keeping its ordinals and gaps. */
    private static void rewrite(OnDiskGraphIndex legacy, Path path, int version, Models m,
                                VectorSimilarityFunction similarity) throws IOException {
        try (var view = legacy.getView()) {
            var features = new EnumMap<FeatureId, Feature>(FeatureId.class);
            features.put(FeatureId.INLINE_VECTORS, new InlineVectors(DIM));
            features.put(FeatureId.NVQ_VECTORS, new NVQ(((NVQ) legacy.getFeatures().get(FeatureId.NVQ_VECTORS)).getNVQuantization()));
            var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            suppliers.put(FeatureId.INLINE_VECTORS, o -> new InlineVectors.State(view.getVector(o)));
            suppliers.put(FeatureId.NVQ_VECTORS, o -> new NVQ.State(m.nvq.encode(view.getVector(o))));
            FormatCompatibility.write(Writer.RANDOM_ACCESS, path, legacy, version,
                    FormatCompatibility.keepOrdinals(legacy), features, suppliers, similarity);
        }
    }

    /**
     * Reads back an index written from {@code part} renumbered by {@code mapper}, opened from its header (as
     * Cassandra opens its indexes) and from its footer, without a similarity: its format, features, similarity,
     * graph, vectors and codes, and its search with each scoring it supports. Then opened with its similarity: an
     * index that records one refuses another.
     */
    private static void verify(String what, Path path, int version, Layout layout, Models m, Part part,
                               OrdinalMapper mapper) throws IOException {
        verify(what, path, version, layout, m, part, mapper, new boolean[]{false, true});
    }

    private static void verify(String what, Path path, int version, Layout layout, Models m, Part part,
                               OrdinalMapper mapper, boolean[] useFooters) throws IOException {
        var vsf = m.vsf;
        boolean recordsSimilarity = GraphIndexFormatFactory.forVersion(version).supportsFeature(FeatureId.SIMILARITY);
        for (boolean useFooter : useFooters) {
            String loaded = what + (useFooter ? " (footer)" : " (header)");
            try (var rs = ReaderSupplierFactory.open(path)) {
                var index = OnDiskGraphIndex.load(rs, PREFIX, useFooter);
                assertEquals(loaded + ": version", version, index.version);
                assertEquals(loaded + ": dimension", DIM, index.getDimension());
                assertEquals(loaded + ": features", layout.ids, index.getFeatureSet());
                assertEquals(loaded + ": similarity", recordsSimilarity ? vsf : null, index.similarityFunction());
                assertTrue(loaded + ": memory", index.ramBytesUsed() > 0);
                assertMappedGraph(loaded, part.graph, mapper, index);

                var byOrdinal = byNewOrdinal(part.vectors, mapper);
                try (var view = index.getView()) {
                    if (layout.fullPrecision()) {
                        assertVectors(loaded, view, byOrdinal);
                    }
                    for (var id : List.of(FeatureId.NVQ_VECTORS, FeatureId.SEPARATED_NVQ)) {
                        if (!layout.ids.contains(id)) continue;
                        for (int i = 0; i < part.size(); i += 13) {
                            try (var reader = view.featureReaderForNode(mapper.oldToNew(i), id)) {
                                assertNVQEncodes(loaded + ": " + id + " of " + i, m.nvq, part.vectors.get(i),
                                        NVQuantization.QuantizedVector.load(reader));
                            }
                        }
                    }
                }
                if (layout.ids.contains(FeatureId.FUSED_PQ)) {
                    assertEquals(loaded + ": PQ", m.pq, ((FusedPQ) index.getFeatures().get(FeatureId.FUSED_PQ)).getPQ());
                }
                if (layout.ids.contains(FeatureId.FUSED_ASH)) {
                    // Compared serialized: equals also compares state that is not part of the model's format.
                    var ash = ((FusedASH) index.getFeatures().get(FeatureId.FUSED_ASH)).getASH();
                    assertArrayEquals(loaded + ": ASH", serialize(m.ash, version), serialize(ash, version));
                }
                if (layout.fullPrecision()) {
                    assertRecall(loaded + " exact", recall(loaded, index, byOrdinal, m.queries, vsf, exact(vsf)), 0.9);
                }
                // The reranker is the most precise copy the index holds: full precision, then NVQ, then AINT8.
                assertRecall(loaded + " reranker", recall(loaded, index, byOrdinal, m.queries, vsf, reranker(vsf)),
                        layout.fullPrecision() ? 0.9 : 0.8);
                if (layout.fused()) {
                    assertRecall(loaded + " fused", recall(loaded, index, byOrdinal, m.queries, vsf, fused(vsf)), 0.8);
                }
            }
        }
        try (var rs = ReaderSupplierFactory.open(path)) {
            // Opened with its similarity: an index that does not record one takes it; one that does refuses another.
            assertEquals(what + ": similarity given", vsf, OnDiskGraphIndex.load(rs, PREFIX, vsf).similarityFunction());
            var other = vsf == VectorSimilarityFunction.EUCLIDEAN ? VectorSimilarityFunction.COSINE
                    : VectorSimilarityFunction.EUCLIDEAN;
            if (recordsSimilarity) {
                assertThrows(what + ": another similarity", IllegalArgumentException.class,
                        () -> OnDiskGraphIndex.load(rs, PREFIX, other));
            } else {
                assertEquals(what + ": another similarity taken", other, OnDiskGraphIndex.load(rs, PREFIX, other).similarityFunction());
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Compaction

    /**
     * Layouts the compactor merges: those with full-precision vectors to score the merge with, except fused ASH,
     * which it refuses ("FusedASH compaction is not supported yet").
     */
    private static boolean compactable(Layout layout) {
        return layout.fullPrecision() && !layout.ids.contains(FeatureId.FUSED_ASH);
    }

    /**
     * The features of a compacted index of {@code layout}: the compactor carries the vectors and fused codes and
     * drops NVQ, inline or separated, whatever the version.
     */
    private static Set<FeatureId> compactedFeatures(Layout layout) {
        var ids = EnumSet.copyOf(layout.ids);
        ids.remove(FeatureId.NVQ_VECTORS);
        ids.remove(FeatureId.SEPARATED_NVQ);
        return ids;
    }

    private void compactAndVerify(String what, Models m, List<Path> sources, List<OrdinalMapper> sourceMappers,
                                  Layout layout, int target) throws IOException {
        compactAndVerify(what, m, sources, sourceMappers, layout, target, m.halves);
    }

    private void compactAndVerify(String what, Models m, List<Path> sources, List<OrdinalMapper> sourceMappers,
                                  Layout layout, int target, Part[] parts) throws IOException {
        Path out = dir.resolve(what.replace(' ', '_').replace(",", ""));
        var compactor = compactor(sources, null, m.vsf).withVersion(target);
        compactor.compact(out);
        // The compactor numbers the sources' ordinals as written; compose with the mappers they were written with.
        var composed = new ArrayList<OrdinalMapper>();
        for (int s = 0; s < sources.size(); s++) {
            var written = sourceMappers.get(s);
            var merged = compactor.ordinalMappers().get(s);
            var oldToNew = new HashMap<Integer, Integer>();
            for (int i = 0; i < parts[s].size(); i++) oldToNew.put(i, merged.oldToNew(written.oldToNew(i)));
            composed.add(new OrdinalMapper.MapMapper(oldToNew));
        }
        verifyCompacted(what, m, out, 0, composed, Arrays.asList(parts), layout, target);
    }

    private static OnDiskGraphIndexCompactor compactor(List<Path> sources, List<CompressedVectors> sidecars,
                                                       VectorSimilarityFunction vsf) {
        var graphs = new ArrayList<OnDiskGraphIndex>();
        var live = new ArrayList<FixedBitSet>();
        for (var path : sources) {
            // The sources stay open for the compactor's life; the test directory is deleted afterwards.
            io.github.jbellis.jvector.disk.ReaderSupplier rs;
            try {
                rs = ReaderSupplierFactory.open(path);
            } catch (IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
            var index = OnDiskGraphIndex.load(rs, PREFIX);
            graphs.add(index);
            var bits = new FixedBitSet(index.getIdUpperBound());
            bits.set(0, index.getIdUpperBound());
            live.add(bits);
        }
        return new OnDiskGraphIndexCompactor(graphs, sidecars, live, vsf, null);
    }

    /**
     * Reads back a compacted index, opened from its header and from its footer: its version, size and features, every
     * source vector at the ordinal {@code mappers} give it, and its search.
     */
    private static void verifyCompacted(String what, Models m, Path path, long offset, List<OrdinalMapper> mappers,
                                        List<Part> parts, Layout layout, int target) throws IOException {
        int total = parts.stream().mapToInt(Part::size).sum();
        var byOrdinal = new HashMap<Integer, VectorFloat<?>>();
        for (int s = 0; s < parts.size(); s++) {
            var part = parts.get(s);
            for (int i = 0; i < part.size(); i++) {
                byOrdinal.put(mappers.get(s).oldToNew(i), part.vectors.get(i));
            }
        }
        assertEquals(what + ": distinct ordinals", total, byOrdinal.size());
        for (boolean useFooter : new boolean[]{false, true}) {
            String loaded = what + (useFooter ? " (footer)" : " (header)");
            try (var rs = ReaderSupplierFactory.open(path)) {
                var index = OnDiskGraphIndex.load(rs, offset, useFooter);
                assertEquals(loaded + ": version", target, index.version);
                assertEquals(loaded + ": size", total, index.size(0));
                assertEquals(loaded + ": features (NVQ is dropped)", compactedFeatures(layout), index.getFeatureSet());
                try (var view = index.getView()) {
                    assertVectors(loaded, view, byOrdinal);
                }
                assertRecall(loaded + " exact", recall(loaded, index, byOrdinal, m.queries, m.vsf, exact(m.vsf)), 0.9);
                if (layout.fused()) {
                    assertRecall(loaded + " fused", recall(loaded, index, byOrdinal, m.queries, m.vsf, fused(m.vsf)), 0.8);
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Compressed vectors

    private static byte[] serialize(io.github.jbellis.jvector.quantization.VectorCompressor<?> compressor, int version)
            throws IOException {
        var out = new ByteBufferIndexWriter(ByteBuffer.allocate(1 << 22));
        compressor.write(out, version);
        var data = out.getWrittenData();
        byte[] bytes = new byte[data.remaining()];
        data.get(bytes);
        return bytes;
    }

    private static byte[] serialize(CompressedVectors vectors, int version, int[] newToOld) throws IOException {
        var out = new ByteBufferIndexWriter(ByteBuffer.allocate(1 << 22));
        if (newToOld == null) {
            vectors.write(out, version);
        } else {
            vectors.write(out, version, newToOld);
        }
        var data = out.getWrittenData();
        byte[] bytes = new byte[data.remaining()];
        data.get(bytes);
        return bytes;
    }

    private CompressedVectors load(String kind, byte[] bytes) throws IOException {
        // A file of its own each time: on Windows a file cannot be rewritten while a mapping of it is open.
        Path path = Files.createTempFile(dir, "compressed", null);
        Files.write(path, bytes);
        try (var rs = ReaderSupplierFactory.open(path); var reader = rs.get()) {
            switch (kind) {
                case "PQ":
                case "anisotropic PQ":
                    return PQVectors.load(reader, 0);
                case "BQ":
                    return BQVectors.load(reader, 0);
                case "NVQ":
                    return NVQVectors.load(reader, 0);
                case "ASH":
                    return ASHVectors.load(reader);
                case "AINT8":
                    return AffineInt8Vectors.load(reader);
                default:
                    throw new AssertionError(kind);
            }
        }
    }

    /**
     * The code of {@code expected}'s node {@code i} is {@code actual}'s node {@code j}, compared by serializing both at
     * {@code version}: a compressor loaded from an older version may lack fields a newer one writes (PQ's largest
     * encoded length, unknown before version 7).
     */
    private static void assertCodeEquals(String what, int version, CompressedVectors expected, int i, CompressedVectors actual, int j)
            throws IOException {
        int[] one = {i};
        int[] other = {j};
        // Each kind writes its header then its codes; a single-node renumbered write isolates one node's code.
        assertArrayEquals(what, serialize(expected, version, one), serialize(actual, version, other));
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Data

    private static synchronized Models models(VectorSimilarityFunction vsf) throws IOException {
        var m = MODELS.get(vsf);
        if (m == null) {
            m = new Models(vsf, 20261211L + vsf.ordinal());
            MODELS.put(vsf, m);
        }
        return m;
    }

    /** Vectors, queries and the compressors trained on them, for one similarity. */
    private static final class Models {
        final VectorSimilarityFunction vsf;
        final List<VectorFloat<?>> vectors;
        final List<VectorFloat<?>> queries;
        final ProductQuantization pq;
        final NVQuantization nvq;
        final AsymmetricHashing ash;
        final AffineInt8Quantization aint8;
        /** A graph of all the vectors, and of each half for the compaction tests. */
        final Part whole;
        final Part[] halves;

        Models(VectorSimilarityFunction vsf, long seed) throws IOException {
            this.vsf = vsf;
            var rnd = new Random(seed);
            this.vectors = randomVectors(rnd, N, vsf);
            this.queries = randomVectors(rnd, 20, vsf);
            var ravv = new ListRandomAccessVectorValues(vectors, DIM);
            this.pq = ProductQuantization.compute(ravv, 16, 256, true);
            this.nvq = NVQuantization.compute(ravv, 2);
            this.ash = AsymmetricHashing.initialize(ravv, vsf, AsymmetricHashing.RANDOM,
                    AsymmetricHashing.HEADER_BITS + 128, 1, 2);
            this.aint8 = new AffineInt8Quantization(DIM, vsf,
                    AffineInt8Quantization.meanOf(ravv, IntStream.range(0, N).toArray(), vsf));
            this.whole = new Part(this, vectors);
            this.halves = slices(2);
        }

        Part[] slices(int count) {
            var parts = new Part[count];
            int per = N / count;
            for (int s = 0; s < count; s++) {
                parts[s] = new Part(this, vectors.subList(s * per, (s + 1) * per));
            }
            return parts;
        }

        private static List<VectorFloat<?>> randomVectors(Random rnd, int count, VectorSimilarityFunction vsf) {
            var list = new ArrayList<VectorFloat<?>>();
            for (int i = 0; i < count; i++) {
                var v = TestUtil.randomVector(rnd, DIM);
                if (vsf == VectorSimilarityFunction.DOT_PRODUCT) VectorUtil.l2normalize(v);
                list.add(v);
            }
            return list;
        }
    }

    /** A graph over some of a {@link Models}' vectors, with their codes. */
    private static final class Part {
        final List<VectorFloat<?>> vectors;
        final RandomAccessVectorValues ravv;
        final ImmutableGraphIndex graph;
        final PQVectors pqv;
        final ASHVectors ashv;

        Part(Models m, List<VectorFloat<?>> vectors) {
            this.vectors = vectors;
            this.ravv = new ListRandomAccessVectorValues(vectors, DIM);
            this.graph = new GraphIndexBuilder(ravv, m.vsf, 16, 100, 1.2f, 1.2f, true).build(ravv);
            this.pqv = (PQVectors) m.pq.encodeAll(ravv, ForkJoinPool.commonPool());
            this.ashv = m.ash.encodeAll(ravv, ForkJoinPool.commonPool());
        }

        int size() {
            return vectors.size();
        }
    }
}
