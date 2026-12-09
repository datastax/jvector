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
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.locks.LockSupport;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Streaming indexes over vectors stored off-heap and scored in place, in both byte orders, through their whole
 * lifecycle: FP with exact scores; ASH and PQ cold, switching to codes at the training count, finishing at flush,
 * and closing. Every search score equals the exact score of the vector on the heap.
 */
class StreamingInPlaceTest {
    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int SIZE = 3000, DIM = 37;
    private static final ByteOrder[] ORDERS = {ByteOrder.LITTLE_ENDIAN, ByteOrder.BIG_ENDIAN};
    private static final VectorSimilarityFunction[] SIMILARITIES = VectorSimilarityFunction.values();

    private static Arena arena;
    private static List<VectorFloat<?>> vectors;
    private static List<VectorFloat<?>> queries;

    @BeforeAll
    static void setUp() {
        arena = Arena.ofShared();
        vectors = generate(SIZE, 1301);
        // Enough queries that the recall margins (0.05) span many results, not a handful.
        queries = generate(100, 1302);
    }

    @AfterAll
    static void tearDown() {
        arena.close();
    }

    private static List<VectorFloat<?>> generate(int n, long seed) {
        Random random = new Random(seed);
        List<VectorFloat<?>> out = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            var v = VTS.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian() + (d < 3 ? 1.5f : 0f));
            VectorUtil.l2normalize(v);
            VectorUtil.scale(v, 0.5f + random.nextFloat());
            out.add(v);
        }
        return out;
    }

    /** The vectors in native memory, one byte past an aligned address so no vector is float-aligned. */
    private static final class OffHeapVectors implements InPlaceVectorValues {
        private final MemorySegment segment;
        private final ByteOrder order;
        private final ValueLayout.OfFloat layout;
        private final VectorFloat<?> reused = VTS.createFloatVector(DIM);

        OffHeapVectors(ByteOrder order) {
            this(arena.allocate(4L * DIM * SIZE + 1, 8), order);
            for (int i = 0; i < SIZE; i++) {
                for (int d = 0; d < DIM; d++) segment.set(layout, 1 + 4L * (i * DIM + d), vectors.get(i).get(d));
            }
        }

        private OffHeapVectors(MemorySegment segment, ByteOrder order) {
            this.segment = segment;
            this.order = order;
            this.layout = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(order);
        }

        @Override public ByteOrder storedByteOrder() { return order; }
        @Override public long storedAddress(int node) { return segment.address() + 1 + 4L * node * DIM; }
        @Override public int size() { return SIZE; }
        @Override public int dimension() { return DIM; }
        @Override public boolean isValueShared() { return true; }
        @Override public OffHeapVectors copy() { return new OffHeapVectors(segment, order); }
        @Override public VectorFloat<?> getVector(int node) {
            for (int d = 0; d < DIM; d++) reused.set(d, segment.get(layout, 1 + 4L * (node * DIM + d)));
            return reused;
        }
    }

    @SuppressWarnings("deprecation")
    private static Function<BuildScoreProvider, GraphIndexBuilder> builders(boolean hierarchy) {
        return scores -> new GraphIndexBuilder(scores, DIM, 16, 64, 1.2f, 1.2f, hierarchy, false);
    }

    /** Full results, best first, none deleted, each with the heap vector's exact score; returns the recall. */
    private static double check(StreamingIndex<VectorFloat<?>> index, VectorSimilarityFunction vsf, Set<Integer> gone,
                                String where) {
        int hits = 0;
        for (var q : queries) {
            var nodes = index.search(q, 10, 60, Bits.ALL).getNodes();
            assertEquals(10, nodes.length, where);
            var expected = exactTop(q, vsf, gone);
            float previous = Float.POSITIVE_INFINITY;
            for (var ns : nodes) {
                assertFalse(gone.contains(ns.node), where);
                assertEquals(vsf.compare(q, vectors.get(ns.node)), ns.score, 1e-5f, where + " node " + ns.node);
                assertTrue(ns.score <= previous, where);
                previous = ns.score;
                if (expected.contains(ns.node)) hits++;
            }
        }
        return hits / (10.0 * queries.size());
    }

    /** The 10 nearest vectors to {@code q}, none deleted. */
    private static Set<Integer> exactTop(VectorFloat<?> q, VectorSimilarityFunction vsf, Set<Integer> gone) {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < SIZE; i++) if (!gone.contains(i)) order.add(i);
        order.sort((a, b) -> Float.compare(vsf.compare(q, vectors.get(b)), vsf.compare(q, vectors.get(a))));
        return new HashSet<>(order.subList(0, 10));
    }

    /**
     * Recall of a plain builder over the trained index's own model: every vector encoded on the heap, added in one
     * pass in the same order with the same deletions and graph settings, and searched the same way (codes, reranked
     * exactly). The reference a streamed index is held to, so the check does not depend on the training's randomness.
     */
    private static double referenceRecall(AbstractTrainedStreamingIndex<?> index, VectorSimilarityFunction vsf,
                                          Set<Integer> gone, boolean hierarchy) {
        var heap = new ListRandomAccessVectorValues(vectors, DIM);
        BuildScoreProvider scores;
        Function<VectorFloat<?>, ScoreFunction.ApproximateScoreFunction> query;
        if (index instanceof StreamingPQIndex) {
            var codes = (PQVectors) ((StreamingPQIndex) index).model().codebooks().encodeAll(heap);
            scores = BuildScoreProvider.pqBuildScoreProvider(vsf, codes);
            query = q -> codes.precomputedScoreFunctionFor(q, vsf);
        } else {
            var codes = (ASHVectors) ((StreamingASHIndex) index).model().encodeAll(heap);
            scores = BuildScoreProvider.ashBuildScoreProvider(codes);
            query = q -> codes.precomputedScoreFunctionFor(q, vsf);
        }
        var builder = builders(hierarchy).apply(scores);
        for (int i = 0; i < SIZE; i++) builder.addGraphNode(i, scores.searchProviderFor(i));
        for (int node : gone) builder.markNodeDeleted(node);
        int hits = 0;
        try (var searcher = new GraphSearcher(builder.getGraph())) {
            for (var q : queries) {
                var expected = exactTop(q, vsf, gone);
                var provider = new DefaultSearchScoreProvider(query.apply(q), heap.rerankerFor(q, vsf));
                for (var ns : searcher.search(provider, 10, 60, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY,
                        Bits.ALL).getNodes())
                    if (expected.contains(ns.node)) hits++;
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return hits / (10.0 * queries.size());
    }

    private static Set<Integer> addAndDelete(StreamingIndex<VectorFloat<?>> index, int from, int to) {
        for (int i = from; i < to; i++) index.add(i);
        Set<Integer> gone = new HashSet<>();
        for (int i = 0; i < to; i += 11) {
            index.markDeleted(i);
            gone.add(i);
        }
        return gone;
    }

    private static void awaitTraining(AbstractTrainedStreamingIndex<?> index) {
        while (index.isTraining()) LockSupport.parkNanos(1_000_000);
    }

    @Test
    void fullPrecisionIndexScoresInPlace() {
        for (ByteOrder order : ORDERS) {
            for (var vsf : SIMILARITIES) {
                for (boolean hierarchy : new boolean[]{false, true}) {
                    String where = "FP " + vsf + " " + order + (hierarchy ? " hierarchy" : "");
                    var index = StreamingExactIndex.forFloats(new OffHeapVectors(order), vsf, builders(hierarchy));
                    var gone = addAndDelete(index, 0, SIZE);
                    assertTrue(check(index, vsf, gone, where) > 0.9, where);
                    index.prepareForFlush();
                    index.builder().cleanup();
                    check(index, vsf, gone, where + " after cleanup");
                    index.close();
                }
            }
        }
    }

    @Test
    void trainedIndexesScoreInPlaceThroughTheirLifecycle() {
        for (ByteOrder order : ORDERS) {
            for (var vsf : SIMILARITIES) {
                var ash = new StreamingASHIndex.Options();
                ash.trainingCount = 1500;
                var pq = new StreamingPQIndex.Options();
                pq.trainingCount = 1500;
                List<AbstractTrainedStreamingIndex<?>> indexes = List.of(
                        StreamingASHIndex.coldStart(new OffHeapVectors(order), vsf,
                                AsymmetricHashing.HEADER_BITS + 32 * 4, 4, builders(false), ash),
                        StreamingPQIndex.coldStart(new OffHeapVectors(order), vsf, 8, 32, builders(true), pq));
                for (var index : indexes) {
                    String where = index.getClass().getSimpleName() + " " + vsf + " " + order;
                    // Cold: a graph over the stored vectors with exact in-place scores.
                    var gone = addAndDelete(index, 0, 1000);
                    assertFalse(index.hasModel(), where);
                    assertNull(index.liveCodes(), where);
                    for (var q : queries) {
                        for (var ns : index.search(q, 10, 60, Bits.ALL).getNodes()) {
                            assertFalse(gone.contains(ns.node), where);
                            assertEquals(vsf.compare(q, vectors.get(ns.node)), ns.score, 1e-5f, where);
                        }
                    }
                    // Past the training count: codes, reranked in place. Waiting for the model as soon as the count is
                    // reached makes every run link the same nodes with exact scores and the rest with codes. Training
                    // runs in the background and can finish before the check.
                    gone.addAll(addAndDelete(index, 1000, 1500));
                    assertTrue(index.isTraining() || index.hasModel(), where);
                    awaitTraining(index);
                    assertTrue(index.hasModel(), where);
                    gone.addAll(addAndDelete(index, 1500, SIZE));
                    double streamed = check(index, vsf, gone, where);
                    double reference = referenceRecall(index, vsf, gone, index instanceof StreamingPQIndex);
                    assertTrue(streamed > reference - 0.05,
                               where + ": recall " + streamed + " vs " + reference + " for one pass over the same codes");
                    index.prepareForFlush();
                    index.builder().cleanup();
                    check(index, vsf, gone, where + " after cleanup");
                    index.close();
                }

                // An index that finishes its model at flush, and one closed while it trains.
                ash = new StreamingASHIndex.Options();
                ash.trainingCount = 5000;
                ash.finishModelAtFlush = true;
                var flushed = StreamingASHIndex.coldStart(new OffHeapVectors(order), vsf,
                        AsymmetricHashing.HEADER_BITS + 32 * 4, 4, builders(false), ash);
                var gone = addAndDelete(flushed, 0, SIZE);
                flushed.prepareForFlush();
                assertTrue(flushed.hasModel());
                check(flushed, vsf, gone, "ASH finished at flush " + vsf + " " + order);
                flushed.close();

                pq = new StreamingPQIndex.Options();
                pq.trainingCount = SIZE;
                var closed = StreamingPQIndex.coldStart(new OffHeapVectors(order), vsf, 8, 32, builders(false), pq);
                addAndDelete(closed, 0, SIZE);
                closed.close();
                assertFalse(closed.isTraining());
            }
        }
    }
}
