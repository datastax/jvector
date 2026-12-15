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

import io.github.jbellis.jvector.disk.BufferedRandomAccessWriter;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.SimpleWriter;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.quantization.NVQScorer;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Shared by the tests of indexes in older on-disk formats ({@link TestOlderFormatVersions} and
 * {@link TestLegacyFormatFixtures}): the versions they cover, the ways an index is written, and the checks every
 * index read back must pass.
 */
final class FormatCompatibility {
    /**
     * The oldest format tested: version 4 is the format Cassandra writes in production, and its indexes are only
     * rewritten at a newer version when compaction or another process rewrites them.
     */
    static final int OLDEST_TESTED_VERSION = 4;

    /** Filler written before each index, as Cassandra embeds an index at an offset in a larger component. */
    static final int PREFIX = 16;

    static final int TOP_K = 10;
    static final int RERANK_K = 40;

    /**
     * How much larger than a fresh encoding's a stored NVQ code's reconstruction error may be. The native and Java
     * growth-rate searches try the same candidates; they pick different ones only where two candidates' losses are
     * within rounding of each other, so the errors are close. A code read from the wrong place is off by orders of
     * magnitude.
     */
    static final double NVQ_ERROR_RATIO = 1.25;

    private FormatCompatibility() {
    }

    /** Every version from {@link #OLDEST_TESTED_VERSION} to {@link OnDiskGraphIndex#CURRENT_VERSION}. */
    static int[] testedVersions() {
        return IntStream.rangeClosed(OLDEST_TESTED_VERSION, OnDiskGraphIndex.CURRENT_VERSION).toArray();
    }

    /**
     * The versions an index at {@code version} is compacted to: its own and {@link OnDiskGraphIndex#CURRENT_VERSION},
     * once each, so that no output path is written twice.
     */
    static int[] sameAndCurrent(int version) {
        return IntStream.of(version, OnDiskGraphIndex.CURRENT_VERSION).distinct().toArray();
    }

    /** The ways an index is written, each of them public API. */
    enum Writer {
        /** {@link OnDiskGraphIndexWriter} over a caller's {@link BufferedRandomAccessWriter}. */
        RANDOM_ACCESS,
        /** {@link OnDiskParallelGraphIndexWriter} over a path. */
        PARALLEL,
        /** {@link OnDiskSequentialGraphIndexWriter} over a caller's {@link SimpleWriter}. */
        SEQUENTIAL,
        /**
         * {@link OnDiskGraphIndexWriter} given the inline features of each node first, with
         * {@link RandomAccessOnDiskGraphIndexWriter#writeFeaturesInline}, as a host that encodes nodes as they arrive
         * does (Cassandra's compaction), then the graph and any other features with {@code write}.
         */
        INCREMENTAL
    }

    /**
     * Whether {@code writer} writes separated features whose offsets are wrong in the index's first header (known
     * defect; {@link TestOlderFormatVersions#testSequentialWriterKnownDefects} asserts it). Such an index reads back
     * only through its footer, and only from version 5, and is laid out differently from the other writers' in its
     * first header. TODO: remove once {@code OnDiskSequentialGraphIndexWriter} computes the offsets up front.
     */
    static boolean sequentialSeparated(Writer writer, Set<FeatureId> features) {
        return writer == Writer.SEQUENTIAL
                && (features.contains(FeatureId.SEPARATED_VECTORS) || features.contains(FeatureId.SEPARATED_NVQ));
    }

    /**
     * Writes {@code graph} at {@code version} after {@link #PREFIX} bytes of filler, returning nothing; the index
     * starts at {@link #PREFIX}. Suppliers are keyed by the graph's own ordinals, as the writers take them.
     */
    static void write(Writer writer, Path path, ImmutableGraphIndex graph, int version, OrdinalMapper mapper,
                      Map<FeatureId, Feature> features, Map<FeatureId, IntFunction<Feature.State>> suppliers,
                      VectorSimilarityFunction similarity) throws IOException {
        switch (writer) {
            case RANDOM_ACCESS:
            case INCREMENTAL:
                try (var out = new BufferedRandomAccessWriter(path)) {
                    fill(out, PREFIX);
                    var builder = new OnDiskGraphIndexWriter.Builder(graph, out).withStartOffset(PREFIX);
                    configure(builder, version, mapper, features, similarity);
                    try (var w = builder.build()) {
                        if (writer == Writer.RANDOM_ACCESS) {
                            w.write(suppliers);
                        } else {
                            writeIncrementally(w, graph, mapper, features, suppliers);
                        }
                    }
                }
                break;
            case PARALLEL:
                var builder = new OnDiskParallelGraphIndexWriter.Builder(graph, path).withStartOffset(PREFIX);
                configure(builder, version, mapper, features, similarity);
                try (var w = builder.build()) {
                    w.write(suppliers);
                }
                break;
            case SEQUENTIAL:
                try (var out = new SimpleWriter(path)) {
                    fill(out, PREFIX);
                    var sequential = new OnDiskSequentialGraphIndexWriter.Builder(graph, out);
                    configure(sequential, version, mapper, features, similarity);
                    try (var w = sequential.build()) {
                        w.write(suppliers);
                    }
                }
                break;
        }
    }

    /** Writes the inline, non-fused features of every node first, then everything else. */
    private static void writeIncrementally(OnDiskGraphIndexWriter w, ImmutableGraphIndex graph, OrdinalMapper mapper,
                                           Map<FeatureId, Feature> features,
                                           Map<FeatureId, IntFunction<Feature.State>> suppliers) throws IOException {
        var inline = new ArrayList<FeatureId>();
        for (var feature : features.values()) {
            if (!(feature instanceof io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature)
                    && !feature.isFused() && !feature.id().isHeaderOnly()) {
                inline.add(feature.id());
            }
        }
        for (var it = graph.getNodes(0); it.hasNext(); ) {
            int node = it.nextInt();
            var states = new HashMap<FeatureId, Feature.State>();
            for (var id : inline) {
                states.put(id, suppliers.get(id).apply(node));
            }
            w.writeFeaturesInline(mapper.oldToNew(node), states);
        }
        var rest = new HashMap<>(suppliers);
        inline.forEach(rest::remove);
        w.write(rest);
    }

    private static void configure(AbstractGraphIndexWriter.Builder<?, ?> builder, int version, OrdinalMapper mapper,
                                  Map<FeatureId, Feature> features, VectorSimilarityFunction similarity) {
        builder.withVersion(version).withMapper(mapper);
        features.values().forEach(builder::with);
        if (similarity != null) {
            builder.withSimilarity(similarity);
        }
    }

    static void fill(IndexWriter out, int bytes) throws IOException {
        for (int i = 0; i < bytes; i++) {
            out.writeByte(0x5A);
        }
    }

    /** New ordinal {@code 2 * old}: every second ordinal is a gap, as in a renumbered sparse segment. */
    static OrdinalMapper gaps(int size) {
        var oldToNew = new HashMap<Integer, Integer>();
        for (int i = 0; i < size; i++) {
            oldToNew.put(i, 2 * i);
        }
        return new OrdinalMapper.MapMapper(oldToNew);
    }

    /** New ordinal {@code size - 1 - old}: renumbered without gaps. */
    static OrdinalMapper reversed(int size) {
        var oldToNew = new HashMap<Integer, Integer>();
        for (int i = 0; i < size; i++) {
            oldToNew.put(i, size - 1 - i);
        }
        return new OrdinalMapper.MapMapper(oldToNew);
    }

    /** Each node of {@code graph} keeps its ordinal; ordinals it does not use stay gaps. */
    static OrdinalMapper keepOrdinals(ImmutableGraphIndex graph) {
        var oldToNew = new HashMap<Integer, Integer>();
        for (var it = graph.getNodes(0); it.hasNext(); ) {
            int node = it.nextInt();
            oldToNew.put(node, node);
        }
        return new OrdinalMapper.MapMapper(oldToNew);
    }

    /**
     * Asserts that {@code index} holds {@code source}'s graph renumbered by {@code mapper}: the same levels, entry
     * node, nodes and neighbors, and an ordinal range that keeps the mapper's gaps.
     */
    static void assertMappedGraph(String what, ImmutableGraphIndex source, OrdinalMapper mapper,
                                  OnDiskGraphIndex index) throws IOException {
        assertEquals(what + ": max level", source.getMaxLevel(), index.getMaxLevel());
        assertEquals(what + ": id upper bound", mapper.maxOrdinal() + 1, index.getIdUpperBound());
        try (var sourceView = source.getView(); var view = index.getView()) {
            assertEquals(what + ": entry level", sourceView.entryNode().level, view.entryNode().level);
            assertEquals(what + ": entry node", mapper.oldToNew(sourceView.entryNode().node), view.entryNode().node);
            for (int level = 0; level <= source.getMaxLevel(); level++) {
                assertEquals(what + ": size of level " + level, source.size(level), index.size(level));
                var expectedNodes = new HashSet<Integer>();
                for (var it = source.getNodes(level); it.hasNext(); ) {
                    int node = it.nextInt();
                    int mapped = mapper.oldToNew(node);
                    expectedNodes.add(mapped);
                    var expected = new HashSet<Integer>();
                    for (var n = sourceView.getNeighborsIterator(level, node); n.hasNext(); ) {
                        expected.add(mapper.oldToNew(n.nextInt()));
                    }
                    assertEquals(what + ": neighbors of " + mapped + " at level " + level, expected,
                            neighbors(view, level, mapped));
                }
                var nodes = new HashSet<Integer>();
                for (var it = index.getNodes(level); it.hasNext(); ) {
                    nodes.add(it.nextInt());
                }
                assertEquals(what + ": nodes of level " + level, expectedNodes, nodes);
            }
        }
    }

    static Set<Integer> neighbors(ImmutableGraphIndex.View view, int level, int node) {
        var set = new HashSet<Integer>();
        for (var it = view.getNeighborsIterator(level, node); it.hasNext(); ) {
            set.add(it.nextInt());
        }
        return set;
    }

    /** How a search scores, built for each query from the searcher's own view, as Cassandra builds it. */
    @FunctionalInterface
    interface Scoring {
        SearchScoreProvider scoreProvider(OnDiskGraphIndex.View view, VectorFloat<?> query);
    }

    /**
     * The mean recall at {@link #TOP_K} of searching {@code index} for each query, scored by {@code scoring}, against
     * the exact neighbors among {@code vectors} (keyed by ordinal in the index): a result is a hit when its exact
     * score is at least the {@link #TOP_K}th best, so duplicate vectors count alike. Each search is also resumed once,
     * as Cassandra resumes a search that needs more rows. Asserts that no result is a gap and that a resumed search
     * returns no node already returned.
     */
    static double recall(String what, OnDiskGraphIndex index, Map<Integer, VectorFloat<?>> vectors,
                         List<VectorFloat<?>> queries, VectorSimilarityFunction vsf, Scoring scoring) throws IOException {
        double total = 0;
        try (var searcher = new GraphSearcher(index)) {
            for (var query : queries) {
                float kth = kthBestScore(vectors, query, vsf);
                var ssp = scoring.scoreProvider((OnDiskGraphIndex.View) searcher.getView(), query);
                var result = searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                        Float.NEGATIVE_INFINITY, Bits.ALL);
                assertEquals(what + ": results", TOP_K, result.getNodes().length);
                int hits = 0;
                var returned = new HashSet<Integer>();
                for (var ns : result.getNodes()) {
                    var vector = vectors.get(ns.node);
                    assertTrue(what + ": result " + ns.node + " is not a node", vector != null);
                    returned.add(ns.node);
                    if (vsf.compare(query, vector) >= kth) hits++;
                }
                total += (double) hits / TOP_K;
                for (var ns : searcher.resume(TOP_K, RERANK_K).getNodes()) {
                    assertTrue(what + ": resumed result " + ns.node + " is not a node", vectors.containsKey(ns.node));
                    assertTrue(what + ": resumed result " + ns.node + " returned twice", returned.add(ns.node));
                }
            }
        }
        return total / queries.size();
    }

    static void assertRecall(String what, double recall, double floor) {
        assertTrue(what + ": recall " + recall + " below " + floor, recall >= floor);
    }

    /** Exact search through the index's own full-precision vectors. */
    static Scoring exact(VectorSimilarityFunction vsf) {
        return (view, q) -> DefaultSearchScoreProvider.exact(q, vsf, view);
    }

    /** Search through the index's reranker alone: its most precise copy of the vectors. */
    static Scoring reranker(VectorSimilarityFunction vsf) {
        return (view, q) -> new DefaultSearchScoreProvider(view.rerankerFor(q, vsf));
    }

    /** Search through the index's fused codes, reranked. */
    static Scoring fused(VectorSimilarityFunction vsf) {
        return (view, q) -> new DefaultSearchScoreProvider(view.approximateScoreFunctionFor(q, vsf),
                view.rerankerFor(q, vsf));
    }

    /** Search through compressed vectors kept beside the index, reranked by the index. */
    static Scoring sidecar(io.github.jbellis.jvector.quantization.CompressedVectors codes, VectorSimilarityFunction vsf) {
        return (view, q) -> new DefaultSearchScoreProvider(codes.precomputedScoreFunctionFor(q, vsf),
                view.rerankerFor(q, vsf));
    }

    private static float kthBestScore(Map<Integer, VectorFloat<?>> vectors, VectorFloat<?> query,
                                      VectorSimilarityFunction vsf) {
        float[] scores = new float[vectors.size()];
        int i = 0;
        for (var v : vectors.values()) scores[i++] = vsf.compare(query, v);
        Arrays.sort(scores);
        return scores[scores.length - TOP_K];
    }

    /** {@code vectors} keyed by the ordinal {@code mapper} gives each. */
    static Map<Integer, VectorFloat<?>> byNewOrdinal(List<VectorFloat<?>> vectors, OrdinalMapper mapper) {
        var map = new HashMap<Integer, VectorFloat<?>>();
        for (int i = 0; i < vectors.size(); i++) {
            map.put(mapper.oldToNew(i), vectors.get(i));
        }
        return map;
    }

    /** Asserts that the index returns each of {@code vectors}, by ordinal, exactly. */
    static void assertVectors(String what, OnDiskGraphIndex.View view, Map<Integer, VectorFloat<?>> vectors) {
        for (var e : vectors.entrySet()) {
            assertEquals(what + ": vector " + e.getKey(), e.getValue(), view.getVector(e.getKey()));
        }
    }

    /**
     * Asserts that {@code stored} is {@code nvq}'s code for {@code vector}. A code is not compared with a fresh
     * encoding bit for bit: the growth rate is found by a floating-point search that runs natively or in Java,
     * with results that differ by platform, and the codes follow it. The parameters that come from exact operations
     * (each subvector's size, bits, minimum, maximum and midpoint) must match; the code must then reconstruct the
     * vector about as well as a fresh encoding does.
     */
    static void assertNVQEncodes(String what, NVQuantization nvq, VectorFloat<?> vector,
                                 NVQuantization.QuantizedVector stored) {
        var fresh = nvq.encode(vector);
        assertEquals(what + ": subvectors", fresh.subVectors.length, stored.subVectors.length);
        for (int i = 0; i < fresh.subVectors.length; i++) {
            var f = fresh.subVectors[i];
            var s = stored.subVectors[i];
            String sv = what + ": subvector " + i;
            assertEquals(sv + " bits", f.bitsPerDimension, s.bitsPerDimension);
            assertEquals(sv + " dimensions", f.originalDimensions, s.originalDimensions);
            assertEquals(sv + " length", f.bytes.length(), s.bytes.length());
            assertEquals(sv + " minimum", f.minValue, s.minValue, 0f);
            assertEquals(sv + " maximum", f.maxValue, s.maxValue, 0f);
            assertEquals(sv + " midpoint", f.midpoint, s.midpoint, 0f);
        }
        // The Euclidean score of a vector against a code is 1 / (1 + squared reconstruction error).
        var score = new NVQScorer(nvq).scoreFunctionFor(vector, VectorSimilarityFunction.EUCLIDEAN);
        double freshError = 1 / score.similarityTo(fresh) - 1;
        double storedError = 1 / score.similarityTo(stored) - 1;
        double scale = VectorUtil.dotProduct(vector, vector);
        assertTrue(what + ": reconstruction error " + storedError + " against " + freshError + " for a fresh encoding",
                storedError <= NVQ_ERROR_RATIO * freshError + 1e-6 * scale);
    }
}
