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

package io.github.jbellis.jvector.graph;

import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Score functions over an {@link InPlaceVectorValues} source in off-heap memory give the scores and search results of
 * the same vectors on the heap, whether the source is value-shared or not and with some vectors read through the copy
 * path (no address); sources that are not in place keep today's score function classes.
 */
class InPlaceGraphScoringTest {
    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int SIZE = 600, DIM = 37;
    private static final ByteOrder[] ORDERS = {ByteOrder.LITTLE_ENDIAN, ByteOrder.BIG_ENDIAN};

    private static Arena arena;
    private static List<VectorFloat<?>> vectors;

    @BeforeAll
    static void setUp() {
        arena = Arena.ofShared();
        Random random = new Random(1201);
        vectors = new ArrayList<>();
        for (int i = 0; i < SIZE; i++) {
            var v = VTS.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian());
            VectorUtil.l2normalize(v);
            vectors.add(v);
        }
    }

    @AfterAll
    static void tearDown() {
        arena.close();
    }

    /**
     * The vectors in native memory, one byte past an aligned address so no vector is float-aligned. With
     * {@code someUnstored}, every fifth vector reports no address and is read through {@link #getVector}.
     */
    private static class OffHeapVectors implements InPlaceVectorValues {
        private final MemorySegment segment;
        private final ByteOrder order;
        private final ValueLayout.OfFloat layout;
        private final boolean shared, someUnstored;
        private final VectorFloat<?> reused = VTS.createFloatVector(DIM);

        OffHeapVectors(ByteOrder order, boolean shared, boolean someUnstored) {
            this(arena.allocate(4L * DIM * SIZE + 1, 8), order, shared, someUnstored);
            for (int i = 0; i < SIZE; i++) {
                for (int d = 0; d < DIM; d++) segment.set(layout, 1 + 4L * (i * DIM + d), vectors.get(i).get(d));
            }
        }

        private OffHeapVectors(MemorySegment segment, ByteOrder order, boolean shared, boolean someUnstored) {
            this.segment = segment;
            this.order = order;
            this.layout = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(order);
            this.shared = shared;
            this.someUnstored = someUnstored;
        }

        @Override public ByteOrder storedByteOrder() { return order; }
        @Override public long storedAddress(int node) {
            return someUnstored && node % 5 == 3 ? 0 : segment.address() + 1 + 4L * node * DIM;
        }
        @Override public int size() { return SIZE; }
        @Override public int dimension() { return DIM; }
        @Override public boolean isValueShared() { return shared; }
        @Override public OffHeapVectors copy() {
            return shared ? new OffHeapVectors(segment, order, true, someUnstored) : this;
        }
        @Override public VectorFloat<?> getVector(int node) {
            var v = shared ? reused : VTS.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, segment.get(layout, 1 + 4L * (node * DIM + d)));
            return v;
        }
    }

    private static List<OffHeapVectors> sources() {
        List<OffHeapVectors> sources = new ArrayList<>();
        for (ByteOrder order : ORDERS) {
            for (boolean shared : new boolean[]{false, true}) {
                for (boolean someUnstored : new boolean[]{false, true}) {
                    sources.add(new OffHeapVectors(order, shared, someUnstored));
                }
            }
        }
        return sources;
    }

    private static String describe(OffHeapVectors s, VectorSimilarityFunction vsf) {
        return vsf + " " + s.order + (s.shared ? " shared" : "") + (s.someUnstored ? " some unstored" : "");
    }

    private static void assertSameScores(ScoreFunction expected, ScoreFunction actual, String where) {
        int[] nodes = new int[SIZE];
        for (int i = 0; i < SIZE; i++) nodes[i] = (i * 7) % SIZE;
        float[] batch = new float[SIZE], expectedBatch = new float[SIZE];
        actual.similarityTo(nodes, SIZE, batch);
        expected.similarityTo(nodes, SIZE, expectedBatch);
        for (int i = 0; i < SIZE; i++) {
            float want = expected.similarityTo(nodes[i]);
            assertEquals(want, actual.similarityTo(nodes[i]), 1e-5f, where + " node " + nodes[i]);
            assertEquals(expectedBatch[i], batch[i], 1e-5f, where + " batch node " + nodes[i]);
        }
    }

    @Test
    void scoreFunctionsMatchHeapScores() {
        var heap = new ListRandomAccessVectorValues(vectors, DIM);
        var query = vectors.get(17).copy();
        query.set(0, query.get(0) + 0.25f);
        for (var source : sources()) {
            for (var vsf : VectorSimilarityFunction.values()) {
                String where = describe(source, vsf);
                var heapBsp = BuildScoreProvider.randomAccessScoreProvider(heap, vsf);
                var bsp = BuildScoreProvider.randomAccessScoreProvider(source, vsf);
                for (int node1 : new int[]{0, 3, 250}) {
                    assertSameScores(heapBsp.diversityScoreFunctionFor(node1), bsp.diversityScoreFunctionFor(node1),
                                     where + " diversity " + node1);
                    assertSameScores(heapBsp.searchProviderFor(node1).scoreFunction(),
                                     bsp.searchProviderFor(node1).scoreFunction(), where + " search " + node1);
                }
                assertSameScores(heapBsp.searchProviderFor(query).scoreFunction(),
                                 bsp.searchProviderFor(query).scoreFunction(), where + " query");
                assertSameScores(heap.rerankerFor(query, vsf), source.rerankerFor(query, vsf), where + " reranker");
                assertSameScores(DefaultSearchScoreProvider.exact(query, vsf, heap).scoreFunction(),
                                 DefaultSearchScoreProvider.exact(query, vsf, source).scoreFunction(), where + " exact");
            }
        }
    }

    /** In-place sources get the in-place functions; other sources keep exactly today's classes. */
    @Test
    void onlyInPlaceSourcesGetInPlaceFunctions() {
        var heap = new ListRandomAccessVectorValues(vectors, DIM);
        var vsf = VectorSimilarityFunction.COSINE;
        var heapBsp = BuildScoreProvider.randomAccessScoreProvider(heap, vsf);
        assertEquals("VectorValuesScoreFunction", heapBsp.diversityScoreFunctionFor(1).getClass().getSimpleName());
        assertEquals("VectorValuesScoreFunction", heapBsp.searchProviderFor(vectors.get(1)).scoreFunction().getClass().getSimpleName());
        assertEquals(RandomAccessVectorValues.class, heap.rerankerFor(vectors.get(1), vsf).getClass().getEnclosingClass());

        var source = new OffHeapVectors(ByteOrder.BIG_ENDIAN, false, false);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(source, vsf);
        if (VectorUtil.supportsInPlaceScoring()) {
            assertEquals("InPlacePairScoreFunction", bsp.diversityScoreFunctionFor(1).getClass().getSimpleName());
            assertEquals("InPlaceValuesScoreFunction", bsp.searchProviderFor(vectors.get(1)).scoreFunction().getClass().getSimpleName());
            assertEquals(InPlaceVectorValues.class, source.rerankerFor(vectors.get(1), vsf).getClass().getEnclosingClass());
        } else {
            assertEquals("VectorValuesScoreFunction", bsp.diversityScoreFunctionFor(1).getClass().getSimpleName());
            assertEquals(RandomAccessVectorValues.class, source.rerankerFor(vectors.get(1), vsf).getClass().getEnclosingClass());
        }
    }

    /**
     * A graph built and searched in place is the graph built and searched on the heap. Both builds run on one thread,
     * so insertion order and every comparison are fixed. When every vector is stored, in-place scores are bit-identical
     * to heap scores (the in-place kernels change only where the stored operand is loaded, and batches group the nodes
     * as heap batches do), so the graphs have the same edges and searches return the same nodes and scores.
     * <p>
     * When some vectors have no address, a batch that mixes them scores its stored nodes one at a time rather than four
     * at once, which can round the last bit differently; a different last bit can flip a near-tie in pruning, so the
     * graphs may differ in a few edges. Their recall must still match: within {@link #NEAR_TIE_HITS} of the 200 true
     * neighbors, a margin no systematic loss could hide in.
     */
    @Test
    void graphMatchesHeap() throws Exception {
        var heap = new ListRandomAccessVectorValues(vectors, DIM);
        Random random = new Random(1202);
        List<VectorFloat<?>> queries = new ArrayList<>();
        for (int q = 0; q < 20; q++) {
            var v = VTS.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian());
            VectorUtil.l2normalize(v);
            queries.add(v);
        }
        var pool = new ForkJoinPool(1);
        try {
            for (var source : sources()) {
                for (var vsf : VectorSimilarityFunction.values()) {
                    String where = describe(source, vsf);
                    var heapGraph = build(BuildScoreProvider.randomAccessScoreProvider(heap, vsf), heap, pool);
                    var inPlaceGraph = build(BuildScoreProvider.randomAccessScoreProvider(source, vsf), source, pool);
                    boolean exact = !source.someUnstored || !VectorUtil.supportsInPlaceScoring();
                    if (exact) assertSameEdges(heapGraph, inPlaceGraph, where);
                    int heapHits = 0, inPlaceHits = 0;
                    for (var query : queries) {
                        Set<Integer> truth = bruteForce(heap, query, vsf, 10);
                        var onHeap = GraphSearcher.search(query, 10, heap, vsf, heapGraph, Bits.ALL).getNodes();
                        var inPlace = GraphSearcher.search(query, 10, source, vsf, inPlaceGraph, Bits.ALL).getNodes();
                        if (exact) {
                            assertEquals(onHeap.length, inPlace.length, where);
                            for (int i = 0; i < onHeap.length; i++) {
                                assertEquals(onHeap[i].node, inPlace[i].node, where + " rank " + i);
                                assertEquals(onHeap[i].score, inPlace[i].score, where + " rank " + i);
                            }
                        }
                        for (var ns : onHeap) if (truth.contains(ns.node)) heapHits++;
                        for (var ns : inPlace) if (truth.contains(ns.node)) inPlaceHits++;
                    }
                    assertTrue(Math.abs(inPlaceHits - heapHits) <= (exact ? 0 : NEAR_TIE_HITS), where
                            + ": in-place graph found " + inPlaceHits + " of 200 true neighbors, heap graph " + heapHits);
                }
            }
        } finally {
            pool.shutdown();
        }
    }

    /** Recall difference allowed when last-bit rounding may flip near-ties; see {@link #graphMatchesHeap}. */
    private static final int NEAR_TIE_HITS = 4;

    /** A graph built on one thread, so insertion order and every comparison are the same in every run. */
    private static ImmutableGraphIndex build(BuildScoreProvider bsp, RandomAccessVectorValues ravv, ForkJoinPool pool)
            throws Exception {
        try (var builder = GraphIndexBuilder.builder(bsp, DIM, 16).withBeamWidth(64).withNeighborOverflow(1.2f)
                .withAlpha(1.2f).withSimdExecutor(pool).withParallelExecutor(pool).build()) {
            return builder.build(ravv);
        }
    }

    private static void assertSameEdges(ImmutableGraphIndex expected, ImmutableGraphIndex actual, String where)
            throws Exception {
        assertEquals(expected.getMaxLevel(), actual.getMaxLevel(), where + " levels");
        try (var e = expected.getView(); var a = actual.getView()) {
            for (int level = 0; level <= expected.getMaxLevel(); level++) {
                for (var nodes = expected.getNodes(level); nodes.hasNext(); ) {
                    int node = nodes.nextInt();
                    assertArrayEquals(neighbors(e, level, node), neighbors(a, level, node),
                                      where + " level " + level + " node " + node);
                }
                assertEquals(expected.getNodes(level).size(), actual.getNodes(level).size(), where + " level " + level);
            }
        }
    }

    private static int[] neighbors(ImmutableGraphIndex.View view, int level, int node) {
        var it = view.getNeighborsIterator(level, node);
        int[] out = new int[it.size()];
        for (int i = 0; i < out.length; i++) out[i] = it.nextInt();
        return out;
    }

    private static Set<Integer> bruteForce(RandomAccessVectorValues ravv, VectorFloat<?> query,
                                           VectorSimilarityFunction vsf, int k) {
        Integer[] order = new Integer[ravv.size()];
        float[] scores = new float[ravv.size()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
            scores[i] = vsf.compare(query, ravv.getVector(i));
        }
        java.util.Arrays.sort(order, (a, b) -> Float.compare(scores[b], scores[a]));
        Set<Integer> top = new HashSet<>();
        for (int i = 0; i < k; i++) top.add(order[i]);
        return top;
    }

    /**
     * A diversity check with a stored anchor copies no vector: the anchor is read in place too, and a node without an
     * address is read once and scored against the anchor in place. A search from a node copies its anchor once, whatever
     * the number of comparisons, and so does a diversity check whose anchor has no address.
     */
    @Test
    void diversityChecksCopyNoVector() {
        if (!VectorUtil.supportsInPlaceScoring()) return;
        for (boolean someUnstored : new boolean[]{false, true}) {
            int[] reads = {0};
            var counting = new OffHeapVectors(ByteOrder.BIG_ENDIAN, false, someUnstored) {
                @Override public void getVectorInto(int node, VectorFloat<?> destination, int offset) {
                    reads[0]++;
                    super.getVectorInto(node, destination, offset);
                }
                @Override public VectorFloat<?> getVector(int node) {
                    reads[0]++;
                    return super.getVector(node);
                }
            };
            var bsp = BuildScoreProvider.randomAccessScoreProvider(counting, VectorSimilarityFunction.EUCLIDEAN);
            String where = someUnstored ? "some unstored" : "all stored";
            var diversity = bsp.diversityScoreFunctionFor(0);
            int unstored = 0;
            for (int node = 1; node < SIZE; node++) {
                diversity.similarityTo(node);
                if (someUnstored && node % 5 == 3) unstored++;
            }
            assertEquals(unstored, reads[0],
                         where + ": a diversity check with a stored anchor reads only the nodes without an address");
            assertNotEquals(0f, diversity.similarityTo(1));

            reads[0] = 0;
            var search = bsp.searchProviderFor(0).scoreFunction();
            for (int node = 1; node < SIZE; node++) {
                if (!someUnstored || node % 5 != 3) search.similarityTo(node);
            }
            assertEquals(1, reads[0], where + ": a search from a node copies only its anchor");

            if (someUnstored) {
                reads[0] = 0;
                var unstoredAnchor = bsp.diversityScoreFunctionFor(3);
                for (int node = 0; node < SIZE; node++) {
                    if (node % 5 != 3) unstoredAnchor.similarityTo(node);
                }
                assertEquals(1, reads[0], "a diversity check with an unstored anchor copies only its anchor");
            }
        }
    }
}
