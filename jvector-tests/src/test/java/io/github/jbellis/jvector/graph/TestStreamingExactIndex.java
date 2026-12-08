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
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiFunction;
import java.util.function.IntFunction;

import static org.junit.Assert.*;

/**
 * FP and INT8 streaming indexes: a graph over the caller's vectors with exact scores, built while inserts, deletes
 * and searches run concurrently; no model, nothing to train or finish at flush; hierarchy on and off; each similarity.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestStreamingExactIndex extends RandomizedTest {
    private static final int DIM = 32;

    private static List<ByteSequence<?>> byteVectors(int n, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(seed);
        var out = new ArrayList<ByteSequence<?>>(n);
        for (int i = 0; i < n; i++) {
            var v = vts.createByteSequence(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (byte) (random.nextInt(255) - 127));
            out.add(v);
        }
        return out;
    }

    @Test
    public void floatIndexesBuildAndSearchExactlyUnderConcurrentLoad() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(3000, 1);
        var queries = TestStreamingTrainedIndexes.vectors(20, 2);
        for (var vsf : new VectorSimilarityFunction[]{VectorSimilarityFunction.DOT_PRODUCT,
                VectorSimilarityFunction.COSINE, VectorSimilarityFunction.EUCLIDEAN}) {
            for (boolean hierarchy : new boolean[]{false, true}) {
                var index = StreamingExactIndex.forFloats(new ListRandomAccessVectorValues(data, DIM), vsf,
                        TestStreamingTrainedIndexes.builders(hierarchy));
                String what = vsf + (hierarchy ? " hierarchy" : "");
                var gone = run(what, index, data.size(), queries.size(), queries::get,
                        (q, n) -> vsf.compare(q, data.get(n)));
                // Quality is the graph's, not the streaming index's: compare with a plain builder over the same
                // vectors on the heap, with the same settings, deletions and cleanup, built on one thread. Concurrent
                // insertion changes only the order nodes are linked in; 0.05 is the margin the streaming tests allow.
                var heap = new ListRandomAccessVectorValues(data, DIM);
                var plain = TestStreamingTrainedIndexes.builders(hierarchy)
                        .apply(BuildScoreProvider.randomAccessScoreProvider(heap, vsf));
                for (int i = 0; i < data.size(); i++) plain.addGraphNode(i, heap.getVector(i));
                for (int o : gone) plain.markNodeDeleted(o);
                plain.cleanup();
                var plainScores = BuildScoreProvider.randomAccessScoreProvider(heap, vsf);
                double streamed = 0, baseline = 0;
                try (var searcher = new GraphSearcher(plain.getGraph())) {
                    for (var q : queries) {
                        // Expected results exclude the deleted vectors, which cleanup removed from both graphs.
                        var expected = TestStreamingTrainedIndexes.exactTop(data, q, 10, vsf, n -> !gone.contains(n));
                        for (var ns : index.search(q, 10, 60, Bits.ALL).getNodes())
                            if (expected.contains(ns.node)) streamed++;
                        for (var ns : searcher.search(plainScores.searchProviderFor(q), 10, 60, Float.NEGATIVE_INFINITY,
                                Float.NEGATIVE_INFINITY, Bits.ALL).getNodes())
                            if (expected.contains(ns.node)) baseline++;
                    }
                }
                streamed /= 10.0 * queries.size();
                baseline /= 10.0 * queries.size();
                assertTrue(what + " streamed recall " + streamed + " vs plain builder " + baseline,
                        streamed >= baseline - 0.05);
            }
        }
    }

    @Test
    public void perThreadScratchIsCounted() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(3000, 7);
        var queries = TestStreamingTrainedIndexes.vectors(20, 8);
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var index = StreamingExactIndex.forFloats(new ListRandomAccessVectorValues(data, DIM), vsf,
                TestStreamingTrainedIndexes.builders(false));
        long reported = 0;
        for (int i = 0; i < data.size() - 1; i++) reported += index.add(i);
        long beforeSearches = index.ramBytesUsed();
        var graphBytes = index.graph().ramBytesUsed();
        assertTrue("the builder's scratch is counted", beforeSearches > graphBytes);
        // Each new searching thread keeps a searcher for the life of the index.
        var threads = new Thread[4];
        for (int t = 0; t < threads.length; t++) {
            threads[t] = new Thread(() -> {
                for (var q : queries) index.search(q, 10, 60, Bits.ALL);
            });
            threads[t].start();
        }
        for (var thread : threads) thread.join();
        long afterSearches = index.ramBytesUsed();
        assertTrue("searchers are counted: " + beforeSearches + " then " + afterSearches,
                afterSearches > beforeSearches + threads.length * 1024L);
        // Inserts report conservatively what the index held before the searches: graph nodes, scratch with headroom.
        long held = beforeSearches - RamUsageEstimator.shallowSizeOfInstance(StreamingExactIndex.class);
        assertTrue("reported " + reported + " vs held " + held,
                reported >= held && reported <= held + index.chargedScratchBytes());
    }

    @Test
    public void byteIndexesBuildAndSearchExactlyUnderConcurrentLoad() throws Exception {
        var data = byteVectors(3000, 3);
        var queries = byteVectors(20, 4);
        for (var bvsf : ByteVectorSimilarityFunction.values()) {
            for (boolean hierarchy : new boolean[]{false, true}) {
                var index = StreamingExactIndex.forBytes(new ListRandomAccessByteVectorValues(data, DIM), bvsf,
                        TestStreamingTrainedIndexes.builders(hierarchy));
                run(bvsf + (hierarchy ? " hierarchy" : ""), index, data.size(), queries.size(), queries::get,
                        (q, n) -> bvsf.compare(bvsf.similarityInput(q), data.get(n)));
            }
        }
    }

    /**
     * Adds {@code size} vectors from four threads while one deletes and two search; every result has its exact score,
     * best first, none deleted before the search. Then the index is readied for a flush and cleaned up.
     *
     * @return the ordinals deleted, which cleanup has removed from the graph
     */
    private static <V> Set<Integer> run(String what, StreamingExactIndex<V> index, int size, int queryCount,
                                IntFunction<V> queries, BiFunction<V, Integer, Float> exact) throws Exception {
        assertTrue(index.hasModel());
        var next = new AtomicInteger();
        Set<Integer> added = ConcurrentHashMap.newKeySet();
        Set<Integer> deleted = ConcurrentHashMap.newKeySet();
        var failure = new AtomicReference<Throwable>();
        var threads = new ArrayList<Thread>();
        for (int t = 0; t < 4; t++) {
            threads.add(new Thread(() -> {
                try {
                    for (int i; (i = next.getAndIncrement()) < size; ) {
                        assertTrue(index.add(i) > 0);
                        added.add(i);
                    }
                } catch (Throwable e) { failure.compareAndSet(null, e); }
            }));
        }
        threads.add(new Thread(() -> {
            try {
                var random = new Random(5);
                while (next.get() < size) {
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
                    while (next.get() < size) check(index, queries.apply(random.nextInt(queryCount)), exact,
                            Set.copyOf(deleted), -1);
                } catch (Throwable e) { failure.compareAndSet(null, e); }
            }));
        }
        for (var t : threads) t.start();
        for (var t : threads) t.join();
        if (failure.get() != null) throw new AssertionError(what, failure.get());
        assertEquals(what, size, index.graph().size(0));
        var gone = new HashSet<>(deleted);
        for (int q = 0; q < queryCount; q++) check(index, queries.apply(q), exact, gone, 10);
        index.prepareForFlush();
        index.builder().cleanup();
        assertEquals(what, size - gone.size(), index.graph().size(0));
        for (int q = 0; q < queryCount; q++) check(index, queries.apply(q), exact, gone, 10);
        index.close();
        return gone;
    }

    private static <V> void check(StreamingExactIndex<V> index, V q, BiFunction<V, Integer, Float> exact,
                                  Set<Integer> gone, int expectedCount) {
        var nodes = index.search(q, 10, 40, Bits.ALL).getNodes();
        if (expectedCount >= 0) assertEquals(expectedCount, nodes.length);
        float previous = Float.POSITIVE_INFINITY;
        for (var ns : nodes) {
            assertFalse(gone.contains(ns.node));
            assertEquals(exact.apply(q, ns.node), ns.score, 1e-5f);
            assertTrue(ns.score <= previous);
            previous = ns.score;
        }
    }
}
