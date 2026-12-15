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
import io.github.jbellis.jvector.disk.ReaderSupplier;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.disk.FormatCompatibility.Writer;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.CompressedVectors;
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

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.IntFunction;
import java.util.stream.Collectors;

import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertMappedGraph;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertNVQEncodes;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertRecall;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertVectors;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.exact;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.fused;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.recall;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.reranker;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.sidecar;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * Indexes and compressed vectors written by jvector 4.0.0-rc.8-hf1, the release Cassandra ships, read, searched,
 * rewritten and compacted by this one. {@link TestOlderFormatVersions} writes every older version with this
 * release; these files check that this release reads what the old one actually wrote.
 *
 * <p>The fixtures are in {@code resources/legacy-formats}, written by {@code GenerateLegacyFixtures.java} there and
 * listed in its {@code manifest.txt} (see the README). They cover Cassandra's layouts: inline vectors or NVQ, with a
 * PQ sidecar, at an offset in the file (SAI version ec, format 4); inline vectors or NVQ with fused PQ and a PQ
 * codebook beside it, from the parallel writer at an offset (SAI versions fa and later, format 6); and renumbering with
 * gaps. They also cover what Cassandra does not use: separated vectors and NVQ, a BQ sidecar, and the first footer
 * format (5). Each comes with its vectors and its graph as the old release read it back. Indexes are opened both as
 * Cassandra opens them, from the header ({@code useFooter} false), and from the footer.</p>
 *
 * <p>What this release cannot do with these files is asserted as such, not skipped: the compactor refuses indexes
 * without full-precision vectors and BQ sidecars, and drops NVQ from what it merges.</p>
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestLegacyFormatFixtures extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final Path FIXTURES = Path.of("resources", "legacy-formats");
    /** Filler before every sidecar (GenerateLegacyFixtures.SIDECAR_PREFIX). */
    private static final int SIDECAR_PREFIX = 8;
    /** The format versions 4.0.0-rc.8-hf1 writes from the oldest tested one; each must have a fixture. */
    private static final Set<Integer> OLD_RELEASE_VERSIONS = Set.of(4, 5, 6);

    /** One line of the manifest: a fixture written by the old release. */
    private static final class Fixture {
        final String name;
        final int version;
        final VectorSimilarityFunction vsf;
        final long offset;
        /** "pq", "bq" or "pqcodebook", or null. */
        final String sidecar;
        final Set<FeatureId> features;

        Fixture(String line) {
            String[] f = line.split(" ");
            this.name = f[0];
            this.version = Integer.parseInt(f[1]);
            this.vsf = VectorSimilarityFunction.valueOf(f[2]);
            this.offset = Long.parseLong(f[3]);
            this.sidecar = f[4].equals("-") ? null : f[4];
            this.features = Arrays.stream(f[5].split(",")).map(FeatureId::valueOf)
                    .collect(Collectors.toCollection(() -> EnumSet.noneOf(FeatureId.class)));
        }

        Path graph() {
            return FIXTURES.resolve(name + ".graph");
        }

        Path file(String extension) {
            return FIXTURES.resolve(name + "." + extension);
        }

        boolean fullPrecision() {
            return features.contains(FeatureId.INLINE_VECTORS) || features.contains(FeatureId.SEPARATED_VECTORS);
        }
    }

    private static List<Fixture> fixtures() throws IOException {
        var list = new ArrayList<Fixture>();
        for (var line : Files.readAllLines(FIXTURES.resolve("manifest.txt"))) {
            if (!line.isBlank()) list.add(new Fixture(line));
        }
        return list;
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
     * The fixtures cover every format the old release writes from the oldest tested one, and each of Cassandra's
     * layouts; a fixture that goes missing from the manifest fails here rather than silently narrowing the tests.
     */
    @Test
    public void testFixturesCoverCassandraLayouts() throws Exception {
        var fixtures = fixtures();
        assertEquals("versions with a fixture", OLD_RELEASE_VERSIONS,
                fixtures.stream().map(f -> f.version).collect(Collectors.toCollection(TreeSet::new)));
        var layouts = fixtures.stream().map(f -> f.version + " " + f.features + " " + f.sidecar + " offset=" + (f.offset > 0))
                .collect(Collectors.toSet());
        for (var expected : List.of(
                "4 [INLINE_VECTORS] pq offset=true",                  // SAI ec
                "4 [NVQ_VECTORS] pq offset=true",                     // SAI ec, NVQ enabled
                "6 [INLINE_VECTORS, FUSED_PQ] pqcodebook offset=true", // SAI fa and later
                "6 [FUSED_PQ, NVQ_VECTORS] pqcodebook offset=true")) { // SAI fa and later, NVQ enabled
            assertTrue("no fixture for Cassandra's layout " + expected + " in " + layouts, layouts.contains(expected));
        }
        assertTrue("no fixture with gaps", fixtures.stream().anyMatch(f -> f.name.contains("gaps")));
    }

    /**
     * Each fixture reads back as the old release read it, opened from its header and from its footer: version,
     * features and dimension, no recorded similarity, every level's nodes and neighbor lists in order, the entry node,
     * and its vectors and NVQ codes.
     */
    @Test
    public void testFixturesReadAsWritten() throws Exception {
        for (var f : fixtures()) {
            var expected = Adjacency.read(f.file("adjacency"));
            var vectors = readVectors(f.file("vectors"));
            for (boolean useFooter : new boolean[]{false, true}) {
                String what = f.name + (useFooter ? " (footer)" : " (header)");
                try (var rs = ReaderSupplierFactory.open(f.graph());
                     var index = OnDiskGraphIndex.load(rs, f.offset, useFooter);
                     var view = index.getView()) {
                    assertEquals(what + ": version", f.version, index.version);
                    assertEquals(what + ": features", f.features, index.getFeatureSet());
                    assertEquals(what + ": dimension", expected.dimension, index.getDimension());
                    assertNull(what + ": no recorded similarity", index.similarityFunction());
                    expected.assertMatches(what, index);
                    assertEquals(what + ": vectors", vectors.size(), index.size(0));
                    if (f.fullPrecision()) {
                        assertVectors(what, view, vectors);
                    }
                    for (var id : List.of(FeatureId.NVQ_VECTORS, FeatureId.SEPARATED_NVQ)) {
                        if (!f.features.contains(id)) continue;
                        var nvq = nvqOf(index, id);
                        for (var e : vectors.entrySet()) {
                            assertNVQEncodes(what + ": " + id + " of " + e.getKey(), nvq, e.getValue(),
                                    storedNVQ(view, e.getKey(), id));
                        }
                    }
                }
            }
            // An index that does not record its similarity takes the one it is opened with.
            try (var rs = ReaderSupplierFactory.open(f.graph());
                 var index = OnDiskGraphIndex.load(rs, f.offset, f.vsf)) {
                assertEquals(f.name + ": similarity given", f.vsf, index.similarityFunction());
            }
        }
    }

    /**
     * Each fixture, opened from its header and from its footer, is searched with every scoring it supports: exactly,
     * through its reranker (its full-precision vectors, or NVQ), through its fused PQ codes, and through its PQ or BQ
     * sidecar with reranking. A PQ codebook kept beside a fused index is the fused PQ.
     */
    @Test
    public void testFixturesSearch() throws Exception {
        for (var f : fixtures()) {
            var vectors = readVectors(f.file("vectors"));
            var queries = queries(f, vectors);
            var vsf = f.vsf;
            for (boolean useFooter : new boolean[]{false, true}) {
                String what = f.name + (useFooter ? " (footer)" : " (header)");
                try (var rs = ReaderSupplierFactory.open(f.graph())) {
                    var index = OnDiskGraphIndex.load(rs, f.offset, useFooter);
                    if (f.fullPrecision()) {
                        assertRecall(what + " exact", recall(what, index, vectors, queries, vsf, exact(vsf)), 0.9);
                    }
                    assertRecall(what + " reranker", recall(what, index, vectors, queries, vsf, reranker(vsf)), 0.9);
                    if (f.features.contains(FeatureId.FUSED_PQ)) {
                        assertRecall(what + " fused PQ", recall(what, index, vectors, queries, vsf, fused(vsf)), 0.8);
                    }
                    if ("pqcodebook".equals(f.sidecar)) {
                        try (var srs = ReaderSupplierFactory.open(f.file(f.sidecar)); var reader = srs.get()) {
                            reader.seek(SIDECAR_PREFIX);
                            assertEquals(what + ": codebook", ((FusedPQ) index.getFeatures().get(FeatureId.FUSED_PQ)).getPQ(),
                                    ProductQuantization.load(reader));
                        }
                    } else if (f.sidecar != null) {
                        try (var srs = ReaderSupplierFactory.open(f.file(f.sidecar))) {
                            var codes = loadSidecar(f, srs);
                            assertEquals(what + ": sidecar count", index.size(0), codes.count());
                            assertRecall(what + " " + f.sidecar, recall(what, index, vectors, queries, vsf,
                                    sidecar(codes, vsf)), f.sidecar.equals("bq") ? 0.6 : 0.8);
                        }
                    }
                }
            }
        }
    }

    /** Each sidecar loads and, written again at its version, reproduces the old release's bytes. */
    @Test
    public void testSidecarsRewriteIdentically() throws Exception {
        for (var f : fixtures()) {
            if (f.sidecar == null) continue;
            byte[] original = Files.readAllBytes(f.file(f.sidecar));
            var out = new ByteBufferIndexWriter(ByteBuffer.allocate(original.length * 2));
            try (var rs = ReaderSupplierFactory.open(f.file(f.sidecar))) {
                if (f.sidecar.equals("pqcodebook")) {
                    try (var reader = rs.get()) {
                        reader.seek(SIDECAR_PREFIX);
                        ProductQuantization.load(reader).write(out, f.version);
                    }
                } else {
                    loadSidecar(f, rs).write(out, f.version);
                }
            }
            var data = out.getWrittenData();
            byte[] rewritten = new byte[data.remaining()];
            data.get(rewritten);
            assertArrayEquals(f.name + "." + f.sidecar, Arrays.copyOfRange(original, SIDECAR_PREFIX, original.length),
                    rewritten);
        }
    }

    /**
     * Each fixture is rewritten by this release, keeping its ordinals and gaps, at its own version and at every
     * later one, then read back from its header and from its footer, compared node by node with the fixture, and
     * searched. At its own version the header and the base layer are the old release's bytes but for one field (see
     * {@link #assertSameHeaderAndBaseLayer}); the upper levels match node by node but may be written in another order.
     */
    @Test
    public void testFixturesRewriteAtSameAndLaterVersions() throws Exception {
        for (var f : fixtures()) {
            var vectors = readVectors(f.file("vectors"));
            var queries = queries(f, vectors);
            for (int target = f.version; target <= OnDiskGraphIndex.CURRENT_VERSION; target++) {
                Path rewritten = dir.resolve(f.name + "_v" + target);
                try (var rs = ReaderSupplierFactory.open(f.graph())) {
                    var fixture = OnDiskGraphIndex.load(rs, f.offset, f.vsf);
                    rewrite(fixture, vectors, rewritten, target, f.offset);
                    for (boolean useFooter : new boolean[]{false, true}) {
                        String what = f.name + " rewritten at " + target + (useFooter ? " (footer)" : " (header)");
                        try (var rsOut = ReaderSupplierFactory.open(rewritten)) {
                            var index = OnDiskGraphIndex.load(rsOut, f.offset, useFooter);
                            boolean recordsSimilarity = GraphIndexFormatFactory.forVersion(target)
                                    .supportsFeature(FeatureId.SIMILARITY);
                            assertEquals(what + ": version", target, index.version);
                            assertEquals(what + ": features", f.features, index.getFeatureSet());
                            assertEquals(what + ": similarity", recordsSimilarity ? f.vsf : null, index.similarityFunction());
                            assertMappedGraph(what, fixture, FormatCompatibility.keepOrdinals(fixture), index);
                            if (f.fullPrecision()) {
                                try (var view = index.getView()) {
                                    assertVectors(what, view, vectors);
                                }
                            }
                            assertRecall(what + " reranker", recall(what, index, vectors, queries, f.vsf, reranker(f.vsf)), 0.9);
                            if (f.features.contains(FeatureId.FUSED_PQ)) {
                                assertRecall(what + " fused PQ", recall(what, index, vectors, queries, f.vsf, fused(f.vsf)), 0.8);
                            }
                        }
                    }
                }
                if (target == f.version) {
                    assertSameHeaderAndBaseLayer(f.name + " rewritten at " + target, f, rewritten);
                }
            }
        }
    }

    /**
     * Each fixture with full-precision vectors is compacted with a second copy of itself and, separately, with itself
     * rewritten at the current version, into an index at its own version and at the current one: every vector of both
     * sources is in the output, which is searched. A fixture with a PQ sidecar is compacted with it, and the merged
     * sidecar holds every code.
     *
     * <p>What the compactor cannot do with these files is asserted: it refuses indexes without full-precision vectors
     * (Cassandra's NVQ layouts), refuses BQ sidecars, and drops NVQ from the indexes it merges.</p>
     */
    @Test
    public void testFixturesCompaction() throws Exception {
        for (var f : fixtures()) {
            if (!f.fullPrecision()) {
                var e = assertThrows(f.name, IllegalArgumentException.class,
                        () -> compact(f.name, f, List.of(f.graph(), f.graph()), null, Map.of(), List.of(), f.version));
                assertTrue(f.name + ": " + e.getMessage(),
                        e.getMessage().contains("must have the INLINE_VECTORS or SEPARATED_VECTORS feature"));
                continue;
            }
            var vectors = readVectors(f.file("vectors"));
            var queries = queries(f, vectors);
            if ("bq".equals(f.sidecar)) {
                var e = assertThrows(f.name + " with BQ sidecars", UnsupportedOperationException.class,
                        () -> compact(f.name, f, List.of(f.graph(), f.graph()), "bq", vectors, queries, f.version));
                assertTrue(f.name + ": " + e.getMessage(), e.getMessage().contains("does not support sidecar compaction"));
            }
            String sidecar = "pq".equals(f.sidecar) ? "pq" : null;
            Path current = dir.resolve(f.name + "_current");
            try (var rs = ReaderSupplierFactory.open(f.graph())) {
                rewrite(OnDiskGraphIndex.load(rs, f.offset, f.vsf), vectors, current, OnDiskGraphIndex.CURRENT_VERSION, f.offset);
            }
            for (var second : List.of(f.graph(), current)) {
                for (int target : FormatCompatibility.sameAndCurrent(f.version)) {
                    String what = f.name + " with " + (second == current ? "itself at the current version" : "itself")
                            + " compacted at " + target;
                    compact(what, f, List.of(f.graph(), second), sidecar, vectors, queries, target);
                }
            }
        }
    }

    /**
     * The old release reads what this one writes at the formats it knows (4 to 6), Cassandra's layouts among them: a
     * node rolled back to it, or still on it during a rolling upgrade, reads indexes a node on this release wrote. This
     * release writes the fixtures' layouts with {@code GenerateLegacyFixtures}, and the old release checks them with
     * {@code ReadLegacyFixtures} (the graph node by node, vectors, sidecars and search), each in its own JVM.
     *
     * <p>The build does not depend on the old release, so this runs only when {@code jvector.test.legacyJar} names its
     * jar ({@code -Djvector.test.legacyJar=<path to jvector-4.0.0-rc.8-hf1.jar>}); otherwise it is reported as skipped,
     * not passed. Run it before a release a Cassandra node may roll back from (see the fixtures' README).</p>
     */
    @Test
    public void testOldReleaseReadsThisReleasesFiles() throws Exception {
        String legacyJarProperty = System.getProperty("jvector.test.legacyJar");
        org.junit.Assume.assumeTrue("set -Djvector.test.legacyJar to the jar of jvector 4.0.0-rc.8-hf1 to check it reads"
                + " this release's files", legacyJarProperty != null);
        Path legacyJar = Path.of(legacyJarProperty);
        assertTrue("jvector.test.legacyJar names a missing file: " + legacyJar.toAbsolutePath(), Files.exists(legacyJar));
        // The libraries both releases use, from wherever this JVM loaded them.
        var deps = new ArrayList<String>();
        for (var type : List.of(org.agrona.collections.Int2ObjectHashMap.class, org.apache.commons.math3.util.FastMath.class,
                org.slf4j.Logger.class)) {
            deps.add(Path.of(type.getProtectionDomain().getCodeSource().getLocation().toURI()).toString());
        }
        String thisRelease = Path.of(OnDiskGraphIndex.class.getProtectionDomain().getCodeSource().getLocation().toURI())
                + java.io.File.pathSeparator + String.join(java.io.File.pathSeparator, deps);
        String oldRelease = legacyJar.toAbsolutePath() + java.io.File.pathSeparator
                + String.join(java.io.File.pathSeparator, deps);
        String java = Path.of(System.getProperty("java.home"), "bin", "java").toString();
        Path written = dir.resolve("written-by-this-release");

        run("this release writes", java, "-cp", thisRelease,
                FIXTURES.resolve("GenerateLegacyFixtures.java").toString(), written.toString());
        var output = run("the old release reads", java, "-cp", oldRelease,
                FIXTURES.resolve("ReadLegacyFixtures.java").toString(), written.toString());
        assertTrue("the old release did not check every fixture:\n" + output, output.contains("ALL PASSED"));
        long checked = output.lines().filter(l -> l.startsWith("checked ")).count();
        assertEquals("fixtures the old release checked:\n" + output, fixtures().size(), checked);
    }

    /** Runs a command in its own process, asserting it succeeds; returns its output. */
    private static String run(String what, String... command) throws Exception {
        var process = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output;
        try (var in = process.getInputStream()) {
            output = new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
        }
        assertTrue(what + ": timed out", process.waitFor(10, java.util.concurrent.TimeUnit.MINUTES));
        assertEquals(what + " failed:\n" + output, 0, process.exitValue());
        return output;
    }

    // ---------------------------------------------------------------------------------------------------------------

    private void compact(String what, Fixture f, List<Path> sources, String sidecar, Map<Integer, VectorFloat<?>> vectors,
                         List<VectorFloat<?>> queries, int target) throws IOException {
        var readers = new ArrayList<ReaderSupplier>();
        try {
            var graphs = new ArrayList<OnDiskGraphIndex>();
            var live = new ArrayList<FixedBitSet>();
            List<CompressedVectors> sidecars = sidecar != null ? new ArrayList<>() : null;
            for (var path : sources) {
                var rs = ReaderSupplierFactory.open(path);
                readers.add(rs);
                var index = OnDiskGraphIndex.load(rs, f.offset, false);
                graphs.add(index);
                var bits = new FixedBitSet(index.getIdUpperBound());
                bits.set(0, index.getIdUpperBound());
                live.add(bits);
                if (sidecars != null) {
                    var sidecarReaders = ReaderSupplierFactory.open(f.file(sidecar));
                    readers.add(sidecarReaders);
                    sidecars.add(loadSidecar(f, sidecarReaders));
                }
            }
            var compactor = new OnDiskGraphIndexCompactor(graphs, sidecars, live, f.vsf, null).withVersion(target);
            Path out = dir.resolve(what.replace(' ', '_'));
            Path pqOut = dir.resolve(what.replace(' ', '_') + ".pq");
            if (sidecars != null) {
                compactor.compact(out, pqOut);
            } else {
                compactor.compact(out);
            }

            var merged = new HashMap<Integer, VectorFloat<?>>();
            for (int s = 0; s < sources.size(); s++) {
                for (var e : vectors.entrySet()) {
                    merged.put(compactor.ordinalMappers().get(s).oldToNew(e.getKey()), e.getValue());
                }
            }
            assertEquals(what + ": distinct ordinals", sources.size() * vectors.size(), merged.size());
            // The compactor does not carry NVQ, inline or separated, into its output.
            var expectedFeatures = EnumSet.copyOf(f.features);
            expectedFeatures.remove(FeatureId.NVQ_VECTORS);
            expectedFeatures.remove(FeatureId.SEPARATED_NVQ);
            for (boolean useFooter : new boolean[]{false, true}) {
                try (var rs = ReaderSupplierFactory.open(out)) {
                    var index = OnDiskGraphIndex.load(rs, 0, useFooter);
                    String loaded = what + (useFooter ? " (footer)" : " (header)");
                    assertEquals(loaded + ": version", target, index.version);
                    assertEquals(loaded + ": size", merged.size(), index.size(0));
                    assertEquals(loaded + ": features (NVQ is dropped)", expectedFeatures, index.getFeatureSet());
                    try (var view = index.getView()) {
                        assertVectors(loaded, view, merged);
                    }
                    assertRecall(loaded + " exact", recall(loaded, index, merged, queries, f.vsf, exact(f.vsf)), 0.9);
                    if (f.features.contains(FeatureId.FUSED_PQ)) {
                        assertRecall(loaded + " fused PQ", recall(loaded, index, merged, queries, f.vsf, fused(f.vsf)), 0.8);
                    }
                }
            }
            if (sidecars != null) {
                try (var rs = ReaderSupplierFactory.open(pqOut); var reader = rs.get()) {
                    var pqv = PQVectors.load(reader);
                    assertEquals(what + ": merged PQ count", merged.size(), pqv.count());
                    var pq = pqv.getCompressor();
                    var code = vts.createByteSequence(pq.getSubspaceCount());
                    for (var e : merged.entrySet()) {
                        pq.encodeTo(e.getValue(), code);
                        assertTrue(what + ": merged PQ code of " + e.getKey(), code.equals(pqv.get(e.getKey())));
                    }
                }
            }
        } finally {
            for (var rs : readers) rs.close();
        }
    }

    /**
     * Rewrites {@code fixture} at {@code version} with its own features and codes, keeping its ordinals and gaps.
     * Fused PQ codes are encoded with the fixture's PQ from {@code vectors}, the vectors the old release encoded
     * (an index that keeps only NVQ has no full-precision copy); PQ encoding is deterministic, so they match.
     */
    private static void rewrite(OnDiskGraphIndex fixture, Map<Integer, VectorFloat<?>> vectors, Path path, int version,
                                long offset) throws IOException {
        try (var view = fixture.getView()) {
            var features = new EnumMap<FeatureId, Feature>(FeatureId.class);
            var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            for (var id : fixture.getFeatureSet()) {
                switch (id) {
                    case INLINE_VECTORS:
                        features.put(id, new InlineVectors(fixture.getDimension()));
                        suppliers.put(id, o -> new InlineVectors.State(view.getVector(o)));
                        break;
                    case SEPARATED_VECTORS:
                        features.put(id, new SeparatedVectors(fixture.getDimension(), 0L));
                        suppliers.put(id, o -> new InlineVectors.State(view.getVector(o)));
                        break;
                    case NVQ_VECTORS:
                    case SEPARATED_NVQ:
                        var nvq = nvqOf(fixture, id);
                        features.put(id, id == FeatureId.NVQ_VECTORS ? new NVQ(nvq) : new SeparatedNVQ(nvq, 0L));
                        suppliers.put(id, o -> new NVQ.State(storedNVQ(view, o, id)));
                        break;
                    case FUSED_PQ:
                        var pq = ((FusedPQ) fixture.getFeatures().get(id)).getPQ();
                        features.put(id, new FusedPQ(fixture.maxDegree(), pq));
                        suppliers.put(id, o -> new FusedPQ.State(view, n -> pq.encode(vectors.get(n)), o));
                        break;
                    default:
                        throw new AssertionError(id);
                }
            }
            var mapper = FormatCompatibility.keepOrdinals(fixture);
            if (offset == 0) {
                // The fixture's writers started at the beginning of the file; so does this one.
                var builder = new OnDiskGraphIndexWriter.Builder(fixture, path);
                builder.withVersion(version).withMapper(mapper).withSimilarity(fixture.similarityFunction());
                features.values().forEach(builder::with);
                try (var writer = builder.build()) {
                    writer.write(suppliers);
                }
            } else {
                FormatCompatibility.write(Writer.RANDOM_ACCESS, path, fixture, version, mapper, features, suppliers,
                        fixture.similarityFunction());
            }
        }
    }

    /**
     * Asserts that {@code rewritten} has the fixture's header and base layer, byte for byte, but for one field:
     * 4.0.0-rc.8-hf1 stamped a compressor embedded in a header (NVQ) with its own current version, 6, whatever the
     * index's version, where this release stamps the index's version (see TestFeatureHeaderVersion). Readers of both
     * releases ignore that stamp (ReadLegacyFixtures checks the old release reads this release's files).
     */
    private static void assertSameHeaderAndBaseLayer(String what, Fixture f, Path rewritten) throws IOException {
        int end = Math.toIntExact(baseLayerEnd(f));
        var original = ByteBuffer.wrap(Files.readAllBytes(f.graph()));
        var ours = ByteBuffer.wrap(Files.readAllBytes(rewritten));
        // The filler before an index at an offset is not part of it.
        for (int i = (int) f.offset; i < end; i++) {
            if (original.get(i) == ours.get(i)) continue;
            int word = i - i % Integer.BYTES;
            assertEquals(what + ": byte " + i + " differs outside a compressor's version stamp", 6, original.getInt(word));
            assertEquals(what + ": version stamp at " + word, f.version, ours.getInt(word));
        }
    }

    /**
     * The quantization of an index's NVQ codes. {@link SeparatedNVQ} does not expose its own, so it is read from its
     * field; TODO: use a getter once SeparatedNVQ has one, as {@link NVQ#getNVQuantization()}.
     */
    private static NVQuantization nvqOf(OnDiskGraphIndex index, FeatureId id) {
        var feature = index.getFeatures().get(id);
        if (id == FeatureId.NVQ_VECTORS) {
            return ((NVQ) feature).getNVQuantization();
        }
        try {
            var field = SeparatedNVQ.class.getDeclaredField("nvq");
            field.setAccessible(true);
            return (NVQuantization) field.get(feature);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    private static NVQuantization.QuantizedVector storedNVQ(OnDiskGraphIndex.View view, int node, FeatureId id) {
        try (var reader = view.featureReaderForNode(node, id)) {
            return NVQuantization.QuantizedVector.load(reader);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Where the fixture's base layer ends: its header and node records, before the upper levels. */
    private static long baseLayerEnd(Fixture f) throws IOException {
        try (var rs = ReaderSupplierFactory.open(f.graph());
             var index = OnDiskGraphIndex.load(rs, f.offset);
             var view = index.getView()) {
            var inline = index.getFeatures().values().stream()
                    .filter(feature -> !(feature instanceof io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature))
                    .findFirst().orElseThrow().id();
            // offsetFor gives a node's first inline feature, after the ordinal that starts its record.
            long record = view.offsetFor(1, inline) - view.offsetFor(0, inline);
            return view.offsetFor(0, inline) - Integer.BYTES + (long) index.getIdUpperBound() * record;
        }
    }

    private static CompressedVectors loadSidecar(Fixture f, ReaderSupplier rs) throws IOException {
        var reader = rs.get();
        return f.sidecar.equals("pq") ? PQVectors.load(reader, SIDECAR_PREFIX) : BQVectors.load(reader, SIDECAR_PREFIX);
    }

    private static List<VectorFloat<?>> queries(Fixture f, Map<Integer, VectorFloat<?>> vectors) {
        int dimension = vectors.values().iterator().next().length();
        var rnd = new Random(f.name.hashCode());
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 20; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, rnd.nextFloat() * 2 - 1);
            if (f.vsf == VectorSimilarityFunction.DOT_PRODUCT) VectorUtil.l2normalize(v);
            list.add(v);
        }
        return list;
    }

    /** The vectors of a fixture by ordinal, without its gaps. */
    private static Map<Integer, VectorFloat<?>> readVectors(Path path) throws IOException {
        try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            int count = in.readInt();
            int dimension = in.readInt();
            var vectors = new HashMap<Integer, VectorFloat<?>>();
            for (int n = 0; n < count; n++) {
                if (!in.readBoolean()) continue;
                var v = vts.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) v.set(d, in.readFloat());
                vectors.put(n, v);
            }
            return vectors;
        }
    }

    /** A fixture's graph as the old release read it back. */
    private static final class Adjacency {
        int maxLevel;
        int entryLevel;
        int entryNode;
        int idUpperBound;
        int dimension;
        final List<Integer> sizes = new ArrayList<>();
        final List<Integer> degrees = new ArrayList<>();
        final List<Map<Integer, List<Integer>>> neighbors = new ArrayList<>();

        static Adjacency read(Path path) throws IOException {
            var a = new Adjacency();
            try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
                a.maxLevel = in.readInt();
                a.entryLevel = in.readInt();
                a.entryNode = in.readInt();
                a.idUpperBound = in.readInt();
                a.dimension = in.readInt();
                for (int level = 0; level <= a.maxLevel; level++) {
                    int size = in.readInt();
                    a.sizes.add(size);
                    a.degrees.add(in.readInt());
                    var map = new HashMap<Integer, List<Integer>>();
                    for (int i = 0; i < size; i++) {
                        int node = in.readInt();
                        int count = in.readInt();
                        var list = new ArrayList<Integer>();
                        for (int j = 0; j < count; j++) list.add(in.readInt());
                        map.put(node, list);
                    }
                    a.neighbors.add(map);
                }
            }
            return a;
        }

        void assertMatches(String what, OnDiskGraphIndex index) throws IOException {
            assertEquals(what + ": max level", maxLevel, index.getMaxLevel());
            assertEquals(what + ": id upper bound", idUpperBound, index.getIdUpperBound());
            try (var view = index.getView()) {
                assertEquals(what + ": entry level", entryLevel, view.entryNode().level);
                assertEquals(what + ": entry node", entryNode, view.entryNode().node);
                for (int level = 0; level <= maxLevel; level++) {
                    assertEquals(what + ": size of level " + level, (int) sizes.get(level), index.size(level));
                    assertEquals(what + ": degree of level " + level, (int) degrees.get(level), index.getDegree(level));
                    var nodes = new HashSet<Integer>();
                    for (var it = index.getNodes(level); it.hasNext(); ) nodes.add(it.nextInt());
                    assertEquals(what + ": nodes of level " + level, neighbors.get(level).keySet(), nodes);
                    for (var e : neighbors.get(level).entrySet()) {
                        var actual = new ArrayList<Integer>();
                        for (var it = view.getNeighborsIterator(level, e.getKey()); it.hasNext(); ) {
                            actual.add(it.nextInt());
                        }
                        assertEquals(what + ": neighbors of " + e.getKey() + " at level " + level, e.getValue(), actual);
                    }
                }
            }
        }
    }
}
