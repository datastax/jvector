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

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.MutableASHVectors;
import io.github.jbellis.jvector.quantization.MutablePQVectors;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.LockSupport;
import java.util.function.Function;
import java.util.stream.IntStream;

import static org.junit.Assert.*;

/**
 * The lifecycle every streaming index with a trained model shares, for ASH, PQ and AINT8: a graph with exact scores while
 * cold, one training at the training count while inserts and searches continue, codes for every node once they are
 * published, a warm start from the trained model, an index that never trains, the flush option, close, hierarchy on
 * and off, and each similarity.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestStreamingTrainedIndexes extends RandomizedTest {
    private static final int DIM = 32;
    private static final VectorSimilarityFunction[] SIMILARITIES = {
            VectorSimilarityFunction.DOT_PRODUCT, VectorSimilarityFunction.COSINE, VectorSimilarityFunction.EUCLIDEAN};

    /** How a kind of trained index is created, and how its codes are checked and built in one pass. */
    private interface Kind {
        AbstractTrainedStreamingIndex<?> cold(RandomAccessVectorValues vectors, VectorSimilarityFunction vsf,
                                              int trainingCount, boolean finishModelAtFlush, boolean hierarchy);

        AbstractTrainedStreamingIndex<?> warm(RandomAccessVectorValues vectors, AbstractTrainedStreamingIndex<?> trained,
                                              boolean hierarchy);

        /** True when the index's code for {@code ordinal} is its model's encoding of {@code v}. */
        boolean hasCode(AbstractTrainedStreamingIndex<?> index, int ordinal, VectorFloat<?> v);

        /** Recall of the index's model, its codes built into a graph in one pass and searched the same way. */
        double batchRecall(AbstractTrainedStreamingIndex<?> index, List<VectorFloat<?>> data,
                           List<VectorFloat<?>> queries, VectorSimilarityFunction vsf);
    }

    @SuppressWarnings("deprecation")
    static Function<BuildScoreProvider, GraphIndexBuilder> builders(boolean hierarchy) {
        return scores -> new GraphIndexBuilder(scores, DIM, 16, 64, 1.2f, 1.2f, hierarchy, false);
    }

    private static final Kind ASH = new Kind() {
        final int projected = 24, bits = 4;

        @Override
        public AbstractTrainedStreamingIndex<?> cold(RandomAccessVectorValues vectors, VectorSimilarityFunction vsf,
                                                     int trainingCount, boolean finishModelAtFlush, boolean hierarchy) {
            var options = new StreamingASHIndex.Options();
            options.trainingCount = trainingCount;
            options.finishModelAtFlush = finishModelAtFlush;
            return StreamingASHIndex.coldStart(vectors, vsf, AsymmetricHashing.HEADER_BITS + projected * bits, bits,
                    builders(hierarchy), options);
        }

        @Override
        public AbstractTrainedStreamingIndex<?> warm(RandomAccessVectorValues vectors,
                                                     AbstractTrainedStreamingIndex<?> trained, boolean hierarchy) {
            return StreamingASHIndex.withModel(vectors, ((StreamingASHIndex) trained).model(), builders(hierarchy),
                    new StreamingASHIndex.Options());
        }

        @Override
        public boolean hasCode(AbstractTrainedStreamingIndex<?> index, int ordinal, VectorFloat<?> v) {
            var codes = (MutableASHVectors) index.liveCodes();
            return ordinal < codes.count() && codes.get(ordinal).equals(codes.getCompressor().encode(v));
        }

        @Override
        public double batchRecall(AbstractTrainedStreamingIndex<?> index, List<VectorFloat<?>> data,
                                  List<VectorFloat<?>> queries, VectorSimilarityFunction vsf) {
            var model = ((StreamingASHIndex) index).model();
            var codes = (ASHVectors) model.encodeAll(new ListRandomAccessVectorValues(data, DIM));
            return batch(BuildScoreProvider.ashBuildScoreProvider(codes), q -> codes.precomputedScoreFunctionFor(q, vsf),
                    data, queries, vsf);
        }

        @Override
        public String toString() {
            return "ASH";
        }
    };

    private static final Kind PQ = new Kind() {
        final int subspaces = 8, clusters = 32;

        @Override
        public AbstractTrainedStreamingIndex<?> cold(RandomAccessVectorValues vectors, VectorSimilarityFunction vsf,
                                                     int trainingCount, boolean finishModelAtFlush, boolean hierarchy) {
            var options = new StreamingPQIndex.Options();
            options.trainingCount = trainingCount;
            options.finishModelAtFlush = finishModelAtFlush;
            return StreamingPQIndex.coldStart(vectors, vsf, subspaces, clusters, builders(hierarchy), options);
        }

        @Override
        public AbstractTrainedStreamingIndex<?> warm(RandomAccessVectorValues vectors,
                                                     AbstractTrainedStreamingIndex<?> trained, boolean hierarchy) {
            return StreamingPQIndex.withModel(vectors, ((StreamingPQIndex) trained).model(), trained.similarityFunction(),
                    builders(hierarchy), new StreamingPQIndex.Options());
        }

        @Override
        public boolean hasCode(AbstractTrainedStreamingIndex<?> index, int ordinal, VectorFloat<?> v) {
            var codes = (MutablePQVectors) index.liveCodes();
            return ordinal < codes.count() && codes.get(ordinal).equalTo(codes.getCompressor().encode(v));
        }

        @Override
        public double batchRecall(AbstractTrainedStreamingIndex<?> index, List<VectorFloat<?>> data,
                                  List<VectorFloat<?>> queries, VectorSimilarityFunction vsf) {
            ProductQuantization pq = ((StreamingPQIndex) index).model();
            PQVectors codes = (PQVectors) pq.encodeAll(new ListRandomAccessVectorValues(data, DIM));
            return batch(BuildScoreProvider.pqBuildScoreProvider(vsf, codes), q -> codes.precomputedScoreFunctionFor(q, vsf),
                    data, queries, vsf);
        }

        @Override
        public String toString() {
            return "PQ";
        }
    };

    private static final Kind AINT8 = new Kind() {
        @Override
        public AbstractTrainedStreamingIndex<?> cold(RandomAccessVectorValues vectors, VectorSimilarityFunction vsf,
                                                     int trainingCount, boolean finishModelAtFlush, boolean hierarchy) {
            var options = new StreamingAffineInt8Index.Options();
            options.trainingCount = trainingCount;
            options.finishModelAtFlush = finishModelAtFlush;
            return StreamingAffineInt8Index.coldStart(vectors, vsf, builders(hierarchy), options);
        }

        @Override
        public AbstractTrainedStreamingIndex<?> warm(RandomAccessVectorValues vectors,
                                                     AbstractTrainedStreamingIndex<?> trained, boolean hierarchy) {
            return StreamingAffineInt8Index.withModel(vectors, ((StreamingAffineInt8Index) trained).model(),
                    trained.similarityFunction(), builders(hierarchy), new StreamingAffineInt8Index.Options());
        }

        @Override
        public boolean hasCode(AbstractTrainedStreamingIndex<?> index, int ordinal, VectorFloat<?> v) {
            var codes = (AffineInt8Vectors) index.liveCodes();
            if (ordinal >= codes.count()) return false;
            byte[] row = new byte[codes.getCompressedSize()];
            codes.getRow(ordinal, row, 0);
            return Arrays.equals(row, codes.getCompressor().encode(v).row);
        }

        @Override
        public double batchRecall(AbstractTrainedStreamingIndex<?> index, List<VectorFloat<?>> data,
                                  List<VectorFloat<?>> queries, VectorSimilarityFunction vsf) {
            var quantization = ((StreamingAffineInt8Index) index).codes().getCompressor();
            var codes = quantization.encodeAll(new ListRandomAccessVectorValues(data, DIM), ForkJoinPool.commonPool());
            return batch(codes.buildScoreProvider(), q -> codes.precomputedScoreFunctionFor(q, vsf), data, queries, vsf);
        }

        @Override
        public String toString() {
            return "AINT8";
        }
    };

    private static final Kind[] KINDS = {ASH, PQ, AINT8};

    /** Gaussian vectors around a shared offset, of varying length, so the mean is far from zero. */
    static List<VectorFloat<?>> vectors(int n, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(seed);
        var out = new ArrayList<VectorFloat<?>>(n);
        for (int i = 0; i < n; i++) {
            var v = vts.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian() + (d < 4 ? 2f : 0f));
            VectorUtil.l2normalize(v);
            VectorUtil.scale(v, 0.5f + random.nextFloat());
            out.add(v);
        }
        return out;
    }

    /** The exact top {@code k} of {@code data} for {@code q}, among the ordinals {@code accept} allows. */
    static Set<Integer> exactTop(List<VectorFloat<?>> data, VectorFloat<?> q, int k, VectorSimilarityFunction vsf,
                                 Bits accept) {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < data.size(); i++) if (accept.get(i)) order.add(i);
        order.sort((a, b) -> Float.compare(vsf.compare(q, data.get(b)), vsf.compare(q, data.get(a))));
        return new HashSet<>(order.subList(0, Math.min(k, order.size())));
    }

    private static double recall(StreamingIndex<VectorFloat<?>> index, List<VectorFloat<?>> data,
                                 List<VectorFloat<?>> queries, VectorSimilarityFunction vsf) {
        int hits = 0;
        for (var q : queries) {
            var expected = exactTop(data, q, 10, vsf, Bits.ALL);
            for (var ns : index.search(q, 10, 60, Bits.ALL).getNodes()) if (expected.contains(ns.node)) hits++;
        }
        return hits / (10.0 * queries.size());
    }

    private static double batch(BuildScoreProvider scores, Function<VectorFloat<?>, ScoreFunction.ApproximateScoreFunction> query,
                                List<VectorFloat<?>> data, List<VectorFloat<?>> queries, VectorSimilarityFunction vsf) {
        var ravv = new ListRandomAccessVectorValues(data, DIM);
        var builder = builders(false).apply(scores);
        for (int i = 0; i < data.size(); i++) builder.addGraphNode(i, scores.searchProviderFor(i));
        int hits = 0;
        try (var searcher = new GraphSearcher(builder.getGraph())) {
            for (var q : queries) {
                var expected = exactTop(data, q, 10, vsf, Bits.ALL);
                var provider = new DefaultSearchScoreProvider(query.apply(q), ravv.rerankerFor(q, vsf));
                for (var ns : searcher.search(provider, 10, 60, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY,
                        Bits.ALL).getNodes())
                    if (expected.contains(ns.node)) hits++;
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return hits / (10.0 * queries.size());
    }

    /** Full results, best first, none rejected, each with its exact score. */
    private static void assertExactResults(StreamingIndex<VectorFloat<?>> index, List<VectorFloat<?>> data,
                                           VectorFloat<?> q, VectorSimilarityFunction vsf, Set<Integer> gone,
                                           int expectedCount) {
        var nodes = index.search(q, 10, 40, Bits.ALL).getNodes();
        if (expectedCount >= 0) assertEquals(expectedCount, nodes.length);
        float previous = Float.POSITIVE_INFINITY;
        for (var ns : nodes) {
            assertFalse("result " + ns.node + " was deleted before the search", gone.contains(ns.node));
            assertEquals(vsf.compare(q, data.get(ns.node)), ns.score, 1e-5f);
            assertTrue("results best first", ns.score <= previous);
            previous = ns.score;
        }
    }

    private static void awaitTraining(AbstractTrainedStreamingIndex<?> index) {
        while (index.isTraining()) LockSupport.parkNanos(1_000_000);
    }

    @Test
    public void aColdIndexIsAGraphSearchedExactlyWithDeletes() {
        var data = vectors(600, 1);
        var queries = vectors(20, 2);
        for (Kind kind : KINDS) {
            for (var vsf : SIMILARITIES) {
                var index = kind.cold(new ListRandomAccessVectorValues(data, DIM), vsf, 5000, false, false);
                for (int i = 0; i < data.size(); i++) index.add(i);
                Set<Integer> deleted = new HashSet<>();
                for (int i = 0; i < data.size(); i += 7) {
                    index.markDeleted(i);
                    deleted.add(i);
                }
                assertFalse(index.hasModel());
                assertNull(index.liveCodes());
                assertEquals(data.size(), index.graph().size(0));
                int hits = 0;
                for (var q : queries) {
                    assertExactResults(index, data, q, vsf, deleted, 10);
                    var expected = exactTop(data, q, 10, vsf, n -> !deleted.contains(n));
                    for (var ns : index.search(q, 10, 60, Bits.ALL).getNodes()) if (expected.contains(ns.node)) hits++;
                    // A caller's own searcher on the graph gets the same exact scores.
                    try (var searcher = new GraphSearcher(index.graph())) {
                        var found = searcher.search(index.searchScoreProviderFor(q), 10, 40, Float.NEGATIVE_INFINITY,
                                Float.NEGATIVE_INFINITY, Bits.ALL).getNodes();
                        for (var ns : found) {
                            assertFalse(deleted.contains(ns.node));
                            assertEquals(vsf.compare(q, data.get(ns.node)), ns.score, 1e-5f);
                        }
                    } catch (IOException e) {
                        throw new UncheckedIOException(e);
                    }
                }
                double recall = hits / (10.0 * queries.size());
                assertTrue(kind + " " + vsf + " exact graph recall " + recall, recall > 0.9);
                index.close();
            }
        }
    }

    @Test
    public void theIndexSwitchesToCodesAtTheTrainingCountUnderConcurrentInsertsAndSearches() throws Exception {
        var data = vectors(4000, 3);
        var queries = vectors(30, 4);
        for (Kind kind : KINDS) {
            for (var vsf : SIMILARITIES) {
                for (boolean hierarchy : new boolean[]{false, true}) {
                    switchUnderLoad(kind, vsf, hierarchy, data, queries);
                }
            }
        }
    }

    private static void switchUnderLoad(Kind kind, VectorSimilarityFunction vsf, boolean hierarchy,
                                        List<VectorFloat<?>> data, List<VectorFloat<?>> queries) throws Exception {
        String what = kind + " " + vsf + (hierarchy ? " hierarchy" : "");
        var index = kind.cold(new ListRandomAccessVectorValues(data, DIM), vsf, 1500, false, hierarchy);
        var next = new AtomicInteger();
        Set<Integer> added = ConcurrentHashMap.newKeySet(); // adds that have returned
        Set<Integer> deleted = ConcurrentHashMap.newKeySet();
        var failure = new AtomicReference<Throwable>();
        var searches = new AtomicInteger();
        var sawSwitch = new AtomicBoolean();
        var threads = new ArrayList<Thread>();
        for (int t = 0; t < 4; t++) {
            threads.add(new Thread(() -> {
                try {
                    for (int i; (i = next.getAndIncrement()) < data.size(); ) {
                        LockSupport.parkNanos(20_000); // paced, so searches and the training overlap the inserts
                        // The last quarter waits for the switch, so it happens while vectors are still arriving.
                        long deadline = System.nanoTime() + 60_000_000_000L;
                        while (i >= data.size() * 3 / 4 && !index.hasModel() && System.nanoTime() < deadline)
                            LockSupport.parkNanos(100_000);
                        index.add(i);
                        added.add(i);
                    }
                } catch (Throwable e) { failure.compareAndSet(null, e); }
            }));
        }
        threads.add(new Thread(() -> {
            try {
                var random = new Random(7);
                while (next.get() < data.size()) {
                    var done = new ArrayList<>(added);
                    if (done.size() < 300 || deleted.size() >= done.size() / 10) {
                        Thread.onSpinWait();
                        continue;
                    }
                    int victim = done.get(random.nextInt(done.size()));
                    if (deleted.contains(victim)) continue;
                    index.markDeleted(victim);
                    deleted.add(victim); // recorded once done, so a search that sees it began after it
                }
            } catch (Throwable e) { failure.compareAndSet(null, e); }
        }));
        for (int t = 0; t < 2; t++) {
            threads.add(new Thread(() -> {
                try {
                    var random = new Random();
                    while (next.get() < data.size()) {
                        var gone = new HashSet<>(deleted);
                        assertExactResults(index, data, queries.get(random.nextInt(queries.size())), vsf, gone, -1);
                        searches.incrementAndGet();
                    }
                } catch (Throwable e) { failure.compareAndSet(null, e); }
            }));
        }
        // Once the codes are published, every add that has returned has its code: none waits for a later pass.
        threads.add(new Thread(() -> {
            try {
                while (next.get() < data.size() && !index.hasModel()) LockSupport.parkNanos(100_000);
                if (!index.hasModel()) return;
                sawSwitch.set(true);
                for (int round = 0; round < 3; round++) {
                    for (int o : new ArrayList<>(added))
                        assertTrue(what + ": ordinal " + o + " has no code after the switch",
                                kind.hasCode(index, o, data.get(o)));
                    LockSupport.parkNanos(5_000_000);
                }
            } catch (Throwable e) { failure.compareAndSet(null, e); }
        }));
        for (var t : threads) t.start();
        for (var t : threads) t.join();
        if (failure.get() != null) throw new AssertionError(what, failure.get());
        awaitTraining(index);
        assertTrue(what, index.hasModel());
        assertTrue(what + ": the switch happened while vectors were still arriving", sawSwitch.get());
        assertTrue(what, searches.get() > 0);
        assertEquals(what, data.size(), index.graph().size(0));
        for (int o = 0; o < data.size(); o++) assertTrue(what + " ordinal " + o, kind.hasCode(index, o, data.get(o)));
        for (var q : queries) assertExactResults(index, data, q, vsf, deleted, 10);
        // Cleanup removes the deleted nodes, with the codes' scores; searches stay correct.
        index.prepareForFlush();
        index.builder().cleanup();
        assertEquals(what, data.size() - deleted.size(), index.graph().size(0));
        for (var q : queries) assertExactResults(index, data, q, vsf, deleted, 10);
        index.close();
    }

    @Test
    public void aWarmIndexStartsWithTheModelAndNeverTrains() {
        var data = vectors(3000, 5);
        var queries = vectors(40, 6);
        for (Kind kind : KINDS) {
            for (var vsf : SIMILARITIES) {
                var cold = kind.cold(new ListRandomAccessVectorValues(data, DIM), vsf, 1500, false, false);
                for (int i = 0; i < data.size(); i++) cold.add(i);
                awaitTraining(cold);
                assertTrue(cold.hasModel());
                for (boolean hierarchy : new boolean[]{false, true}) {
                    String what = kind + " " + vsf + (hierarchy ? " hierarchy" : "");
                    var warm = kind.warm(new ListRandomAccessVectorValues(data, DIM), cold, hierarchy);
                    assertTrue(what, warm.hasModel());
                    for (int i = 0; i < data.size(); i++) warm.add(i);
                    assertFalse(what, warm.isTraining());
                    assertEquals(0, warm.publishPauseNanos());
                    for (int o = 0; o < data.size(); o += 13) assertTrue(what, kind.hasCode(warm, o, data.get(o)));
                    for (var q : queries) assertExactResults(warm, data, q, vsf, Set.of(), 10);
                    double streamed = recall(warm, data, queries, vsf);
                    double batch = kind.batchRecall(warm, data, queries, vsf);
                    assertTrue(what + " warm recall " + streamed + " vs one pass " + batch, streamed > batch - 0.05);
                    warm.close();
                }
                double streamed = recall(cold, data, queries, vsf);
                double batch = kind.batchRecall(cold, data, queries, vsf);
                assertTrue(kind + " " + vsf + " switched recall " + streamed + " vs one pass " + batch,
                        streamed > batch - 0.05);
                cold.close();
            }
        }
    }

    @Test
    public void aSmallIndexNeverTrainsUnlessItFinishesItsModelAtFlush() {
        var data = vectors(500, 7);
        var queries = vectors(10, 8);
        for (Kind kind : KINDS) {
            for (boolean finish : new boolean[]{false, true}) {
                var vsf = VectorSimilarityFunction.DOT_PRODUCT;
                var index = kind.cold(new ListRandomAccessVectorValues(data, DIM), vsf, 5000, finish, false);
                for (int i = 0; i < data.size(); i++) index.add(i);
                assertFalse(index.isTraining());
                index.prepareForFlush();
                assertEquals(kind + " finish " + finish, finish, index.hasModel());
                if (finish) {
                    for (int o = 0; o < data.size(); o++) assertTrue(kind.hasCode(index, o, data.get(o)));
                } else {
                    assertNull(index.liveCodes());
                }
                for (var q : queries) assertExactResults(index, data, q, vsf, Set.of(), 10);
                index.close();
            }
        }
    }

    /** With default options each type trains at its documented count: no sooner, and on the insert that reaches it. */
    @Test
    public void eachTypeTrainsAtItsDefaultTrainingCount() {
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        int pqClusters = 32;
        int pqCount = StreamingPQIndex.DEFAULT_POINTS_PER_CLUSTER * pqClusters;
        int ashCount = 10 * DIM;
        int aint8Count = StreamingAffineInt8Index.DEFAULT_TRAINING_COUNT;
        var data = vectors(Math.max(pqCount, Math.max(ashCount, aint8Count)), 15);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        List<AbstractTrainedStreamingIndex<?>> indexes = List.of(
                StreamingPQIndex.coldStart(vectors, vsf, 8, pqClusters, builders(false), new StreamingPQIndex.Options()),
                StreamingASHIndex.coldStart(vectors, vsf, AsymmetricHashing.HEADER_BITS + 24 * 4, 4, builders(false),
                        new StreamingASHIndex.Options()),
                StreamingAffineInt8Index.coldStart(vectors, vsf, builders(false),
                        new StreamingAffineInt8Index.Options()));
        int[] counts = {pqCount, ashCount, aint8Count};
        for (int k = 0; k < indexes.size(); k++) {
            var index = indexes.get(k);
            String what = index.getClass().getSimpleName() + " at " + counts[k];
            IntStream.range(0, counts[k] - 1).parallel().forEach(index::add);
            assertFalse(what, index.isTraining() || index.hasModel());
            index.add(counts[k] - 1);
            awaitTraining(index);
            assertTrue(what, index.hasModel());
            index.close();
        }
    }

    @Test
    public void closeStopsBackgroundWorkThatReadsTheVectors() {
        var data = vectors(20_000, 9);
        for (Kind kind : KINDS) {
            var freed = new AtomicBoolean();
            var readsAfterFree = new AtomicInteger();
            var source = new ListRandomAccessVectorValues(data, DIM) {
                @Override
                public VectorFloat<?> getVector(int node) {
                    if (freed.get()) readsAfterFree.incrementAndGet();
                    return super.getVector(node);
                }
            };
            var index = kind.cold(source, VectorSimilarityFunction.DOT_PRODUCT, data.size(), false, false);
            // Every vector is in the graph when the training count is reached, so the encoding has work to stop.
            for (int i = 1; i < data.size(); i++) index.add(i);
            assertFalse(index.isTraining());
            index.add(0);
            index.close();
            freed.set(true);
            assertFalse(kind.toString(), index.isTraining());
            LockSupport.parkNanos(200_000_000);
            assertEquals(kind + ": reads after close", 0, readsAfterFree.get());
        }
    }
}
