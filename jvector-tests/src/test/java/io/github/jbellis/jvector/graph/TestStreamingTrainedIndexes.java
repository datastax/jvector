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
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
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
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.concurrent.TimeUnit;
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
            return StreamingPQIndex.withModel(vectors, ((StreamingPQIndex) trained).model(), builders(hierarchy),
                    new StreamingPQIndex.Options());
        }

        @Override
        public boolean hasCode(AbstractTrainedStreamingIndex<?> index, int ordinal, VectorFloat<?> v) {
            var codes = (MutablePQVectors) index.liveCodes();
            return ordinal < codes.count() && codes.get(ordinal).equalTo(codes.getCompressor().encode(v));
        }

        @Override
        public double batchRecall(AbstractTrainedStreamingIndex<?> index, List<VectorFloat<?>> data,
                                  List<VectorFloat<?>> queries, VectorSimilarityFunction vsf) {
            ProductQuantization pq = ((StreamingPQIndex) index).model().codebooks();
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
                    builders(hierarchy), new StreamingAffineInt8Index.Options());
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
        long deadline = System.nanoTime() + TimeUnit.MINUTES.toNanos(2);
        while (index.isTraining()) {
            assertTrue("training did not finish within 2 minutes", System.nanoTime() < deadline);
            LockSupport.parkNanos(1_000_000);
        }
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
    public void addsReportTheHeapTheIndexHolds() throws Exception {
        var data = vectors(3001, 9);
        for (Kind kind : KINDS) {
            for (var vsf : SIMILARITIES) {
                var cold = kind.cold(new ListRandomAccessVectorValues(data, DIM), vsf, 1000, false, false);
                assertReportsHeldHeap(kind + " " + vsf + " cold", cold, data.size());
                var warm = kind.warm(new ListRandomAccessVectorValues(data, DIM), cold, false);
                assertReportsHeldHeap(kind + " " + vsf + " warm", warm, data.size());
                warm.close();
                cold.close();
            }
        }
    }

    /** Adds all but the last vector from four threads (each keeps its own running sums), then the last once trained. */
    private static void assertReportsHeldHeap(String what, AbstractTrainedStreamingIndex<?> index, int n)
            throws Exception {
        var reported = new java.util.concurrent.atomic.AtomicLong();
        var next = new java.util.concurrent.atomic.AtomicInteger();
        var threads = new Thread[4];
        for (int t = 0; t < threads.length; t++) {
            threads[t] = new Thread(() -> {
                for (int i; (i = next.getAndIncrement()) < n - 1; ) reported.addAndGet(index.add(i));
            });
            threads[t].start();
        }
        for (var thread : threads) thread.join();
        awaitTraining(index);
        // The first insert after the switch reports the model and the codes of the vectors added while cold.
        reported.addAndGet(index.add(n - 1));
        assertTrue(what, index.hasModel());
        // Inserts report conservatively: never less than the index holds, and per-thread scratch with headroom.
        long held = index.heapBytesUsed();
        assertTrue(what + ": reported heap " + reported.get() + " vs held " + held,
                reported.get() >= held && reported.get() <= held + index.chargedScratchBytes());
    }

    /**
     * A recount while the codes are filled in the background, then inserts after the switch: every code is reported
     * once. The fill is held at a vector added after training took its sample, while the inserting thread adds vectors
     * past the recount at 1024, and the inserts after the switch fill the codes' storage, so the index holds no spare
     * room for codes when it is compared.
     */
    @Test
    public void aRecountWhileTheCodesAreFilledReportsEachCodeOnce() throws Exception {
        var data = vectors(2048, 11);
        for (Kind kind : KINDS) {
            for (var vsf : SIMILARITIES) {
                String what = kind + " " + vsf;
                var source = new HeldReads(data, 1000);
                var index = kind.cold(source, vsf, 1000, false, false);
                long reported = 0;
                int next = 0;
                try {
                    for (; next < 1000; next++) reported += index.add(next);
                    // Training has taken its sample and waits to read it.
                    await(source.backgroundRead, what + ": training's first read");
                    assertTrue(what, index.isTraining());
                    // Not in the sample, so only the fill reads this vector in the background; it waits there.
                    reported += index.add(next++);
                    source.trainingMayRead.countDown();
                    await(source.heldRead, what + ": the fill's read of vector " + source.heldOrdinal);
                    for (; next <= 1024; next++) reported += index.add(next);
                    assertFalse(what, index.hasModel());
                } finally {
                    source.release();
                }
                awaitTraining(index);
                assertTrue(what, index.hasModel());
                for (; next < data.size(); next++) reported += index.add(next);
                long held = index.heapBytesUsed();
                assertTrue(what + ": reported heap " + reported + " vs held " + held,
                        reported >= held && reported <= held + index.chargedScratchBytes());
                index.close();
            }
        }
    }

    private static void await(CountDownLatch latch, String what) throws InterruptedException {
        assertTrue("timed out waiting for " + what, latch.await(1, TimeUnit.MINUTES));
    }

    /**
     * Vectors whose reads by other threads than the creating one wait for the test: every read until training may
     * read, then any read of the held ordinal until released.
     */
    private static final class HeldReads extends ListRandomAccessVectorValues {
        private final Thread owner = Thread.currentThread();
        final int heldOrdinal;
        final CountDownLatch backgroundRead = new CountDownLatch(1);
        final CountDownLatch trainingMayRead = new CountDownLatch(1);
        final CountDownLatch heldRead = new CountDownLatch(1);
        private final CountDownLatch released = new CountDownLatch(1);

        HeldReads(List<VectorFloat<?>> vectors, int heldOrdinal) {
            super(vectors, DIM);
            this.heldOrdinal = heldOrdinal;
        }

        @Override
        public VectorFloat<?> getVector(int ordinal) {
            if (Thread.currentThread() != owner) {
                backgroundRead.countDown();
                waitFor(trainingMayRead);
                if (ordinal == heldOrdinal) {
                    heldRead.countDown();
                    waitFor(released);
                }
            }
            return super.getVector(ordinal);
        }

        private static void waitFor(CountDownLatch latch) {
            try {
                if (!latch.await(1, TimeUnit.MINUTES)) throw new IllegalStateException("the test never released the read");
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }

        @Override
        public HeldReads copy() {
            return this;
        }

        void release() {
            trainingMayRead.countDown();
            released.countDown();
        }
    }

    @Test
    public void aWarmIndexStartsWithTheModelAndNeverTrains() {
        var data = vectors(3000, 5);
        var queries = vectors(200, 6);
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
                    for (var q : queries.subList(0, 40)) assertExactResults(warm, data, q, vsf, Set.of(), 10);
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
    public void aFailedTrainingIsReportedAndRetriedAfterADoublingWait() {
        var data = vectors(5000, 10);
        var queries = vectors(10, 11);
        for (Kind kind : KINDS) {
            // Fails the reads the background training and encoding make on the pool while set; inserts read on this
            // thread.
            var failing = new AtomicBoolean(true);
            var source = new ListRandomAccessVectorValues(data, DIM) {
                @Override
                public VectorFloat<?> getVector(int node) {
                    if (failing.get() && Thread.currentThread() instanceof ForkJoinWorkerThread)
                        throw new IllegalStateException("injected training failure");
                    return super.getVector(node);
                }
            };
            var vsf = VectorSimilarityFunction.DOT_PRODUCT;
            var index = kind.cold(source, vsf, 1000, false, false);
            for (int i = 0; i < 1000; i++) index.add(i);
            awaitTraining(index);
            assertFalse(kind.toString(), index.hasModel());
            Throwable failure = index.trainingFailure();
            assertNotNull(kind.toString(), failure);
            for (var q : queries) assertExactResults(index, data, q, vsf, Set.of(), 10);

            // No retry until another training count has been added: a failed retry would replace the failure.
            for (int i = 1000; i < 1999; i++) index.add(i);
            assertFalse(kind.toString(), index.isTraining());
            assertSame(kind.toString(), failure, index.trainingFailure());
            index.add(1999);
            awaitTraining(index);
            assertFalse(kind.toString(), index.hasModel());
            assertNotSame(kind.toString(), failure, index.trainingFailure());
            failure = index.trainingFailure();

            // After a second failure the wait doubles to two training counts.
            for (int i = 2000; i < 3999; i++) index.add(i);
            assertFalse(kind.toString(), index.isTraining());
            assertSame(kind.toString(), failure, index.trainingFailure());
            failing.set(false);
            index.add(3999);
            awaitTraining(index);
            assertTrue(kind.toString(), index.hasModel());
            assertNull(kind.toString(), index.trainingFailure());
            for (int i = 4000; i < data.size(); i++) index.add(i);
            for (int o = 0; o < data.size(); o++)
                assertTrue(kind + " ordinal " + o, kind.hasCode(index, o, data.get(o)));
            for (var q : queries) assertExactResults(index, data, q, vsf, Set.of(), 10);
            index.close();
        }
    }

    /**
     * Trainings run one at a time, and those waiting their turn hold no worker of the physical-core pool, so other
     * work on the pool keeps running; a flush or close of a waiting index drops its training instead of waiting.
     */
    @Test
    public void trainingsWaitingTheirTurnHoldNoPoolWorker() throws Exception {
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var testThread = Thread.currentThread();
        // The first index's training blocks reading its sample, on any thread but this one, until released.
        var held = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        var heldData = vectors(300, 12);
        var heldSource = new ListRandomAccessVectorValues(heldData, DIM) {
            @Override
            public VectorFloat<?> getVector(int node) {
                if (Thread.currentThread() != testThread) {
                    held.countDown();
                    try {
                        release.await();
                    } catch (InterruptedException e) {
                        throw new IllegalStateException(e);
                    }
                }
                return super.getVector(node);
            }
        };
        var holder = PQ.cold(heldSource, vsf, heldData.size(), false, false);
        var waiting = new ArrayList<AbstractTrainedStreamingIndex<?>>();
        try {
            for (int i = 0; i < heldData.size(); i++) holder.add(i);
            assertTrue("the first training started", held.await(30, TimeUnit.SECONDS));

            // More indexes reach their training count than the pool has workers.
            var data = vectors(300, 13);
            for (int n = 0; n <= PhysicalCoreExecutor.pool().getParallelism(); n++) {
                var index = PQ.cold(new ListRandomAccessVectorValues(data, DIM), vsf, data.size(), false, false);
                waiting.add(index);
                for (int i = 0; i < data.size(); i++) index.add(i);
                assertTrue(index.isTraining());
            }
            var probe = PhysicalCoreExecutor.pool().submit(() -> 42);
            assertEquals("other work on the pool runs", 42, (int) probe.get(30, TimeUnit.SECONDS));

            // A waiting index's flush or close drops its training instead of waiting behind the held one.
            var flushed = waiting.remove(waiting.size() - 1);
            flushed.prepareForFlush();
            assertFalse(flushed.isTraining());
            assertFalse(flushed.hasModel());
            var closed = waiting.remove(waiting.size() - 1);
            closed.close();
            assertFalse(closed.isTraining());
            flushed.close();
        } finally {
            release.countDown();
        }
        awaitTraining(holder);
        assertTrue(holder.hasModel());
        for (var index : waiting) {
            awaitTraining(index);
            assertTrue(index.hasModel());
            index.close();
        }
        holder.close();
    }

    /**
     * An insert that saw no encoding but links its node after the background encoding walked the graph gets its code
     * from the pass that publishing makes while it holds inserts off.
     */
    @Test
    public void publishEncodesANodeTheBackgroundEncodingMissed() throws Exception {
        int trainingCount = 500, late = trainingCount - 1;
        var data = vectors(trainingCount + 1, 14);
        var lateThread = new AtomicReference<Thread>();
        var lateReads = new AtomicInteger();
        var paused = new CountDownLatch(1);
        var resume = new CountDownLatch(1);
        Set<Integer> readOnPool = ConcurrentHashMap.newKeySet();
        var source = new ListRandomAccessVectorValues(data, DIM) {
            @Override
            public VectorFloat<?> getVector(int node) {
                var t = Thread.currentThread();
                if (t instanceof ForkJoinWorkerThread
                        && ((ForkJoinWorkerThread) t).getPool() == PhysicalCoreExecutor.pool())
                    readOnPool.add(node);
                // The late insert's second read builds its exact scores: it has seen no encoding, and its node is not
                // in the graph yet.
                if (node == late && t == lateThread.get() && lateReads.incrementAndGet() == 2) {
                    paused.countDown();
                    try {
                        resume.await();
                    } catch (InterruptedException e) {
                        throw new IllegalStateException(e);
                    }
                }
                return super.getVector(node);
            }
        };
        var index = PQ.cold(source, VectorSimilarityFunction.DOT_PRODUCT, trainingCount, false, false);
        for (int i = 0; i < late; i++) index.add(i);
        var failure = new AtomicReference<Throwable>();
        var inserter = new Thread(() -> {
            try {
                index.add(late);
            } catch (Throwable e) {
                failure.set(e);
            }
        });
        lateThread.set(inserter);
        inserter.start();
        try {
            assertTrue("the late insert paused", paused.await(30, TimeUnit.SECONDS));
            // This insert reaches the training count; the background encoding then reads every node in the graph,
            // which the late node is not in yet.
            index.add(trainingCount);
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
            while (readOnPool.size() < trainingCount && System.nanoTime() < deadline) LockSupport.parkNanos(1_000_000);
            assertEquals(trainingCount, readOnPool.size());
            assertFalse(readOnPool.contains(late));
        } finally {
            resume.countDown();
        }
        inserter.join(30_000);
        assertNull(failure.get());
        awaitTraining(index);
        assertTrue(index.hasModel());
        assertTrue("the late node's code", PQ.hasCode(index, late, data.get(late)));
        index.close();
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
