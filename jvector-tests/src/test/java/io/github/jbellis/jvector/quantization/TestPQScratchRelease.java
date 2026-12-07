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

package io.github.jbellis.jvector.quantization;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.SearchResult;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.ScratchBuffers;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicReference;

import static io.github.jbellis.jvector.TestUtil.createRandomVectors;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;

/**
 * A PQ score function borrows its query table for one search and gives it back when the search ends, so tables follow
 * the open searches rather than the indexes a thread has searched.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestPQScratchRelease extends RandomizedTest {
    private static final int DIMENSION = 32;
    private static final int SIZE = 300;

    private static final class Index {
        final List<VectorFloat<?>> vectors;
        final PQVectors pqv;

        Index() {
            vectors = createRandomVectors(SIZE, DIMENSION);
            var ravv = new ListRandomAccessVectorValues(vectors, DIMENSION);
            var pq = ProductQuantization.compute(ravv, 8, ProductQuantization.DEFAULT_CLUSTERS, false);
            pqv = (PQVectors) pq.encodeAll(ravv);
        }

        DefaultSearchScoreProvider provider(VectorFloat<?> query, VectorSimilarityFunction vsf) {
            var exact = DefaultSearchScoreProvider.exact(query, vsf, new ListRandomAccessVectorValues(vectors, DIMENSION));
            return new DefaultSearchScoreProvider(pqv.precomputedScoreFunctionFor(query, vsf),
                                                  (ScoreFunction.ExactScoreFunction) exact.scoreFunction());
        }

        GraphSearcher searcher() {
            return new GraphSearcher(new TestUtil.FullyConnectedGraphIndex(0, SIZE));
        }
    }

    @Test
    public void testNextSearchEndsThePrevious() throws Exception {
        var index = new Index();
        for (var vsf : VectorSimilarityFunction.values()) {
            try (var searcher = index.searcher()) {
                var first = index.provider(TestUtil.randomVector(getRandom(), DIMENSION), vsf);
                searcher.search(first, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                var firstFunction = first.scoreFunction();
                firstFunction.similarityTo(0); // still usable: its search may resume

                var second = index.provider(TestUtil.randomVector(getRandom(), DIMENSION), vsf);
                searcher.search(second, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                assertThrows(NullPointerException.class, () -> firstFunction.similarityTo(0));
                firstFunction.release(); // again: does nothing
            }
        }
    }

    @Test
    public void testEndSearch() throws Exception {
        var index = new Index();
        try (var searcher = index.searcher()) {
            var provider = index.provider(TestUtil.randomVector(getRandom(), DIMENSION), VectorSimilarityFunction.EUCLIDEAN);
            searcher.search(provider, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
            searcher.resume(5, 10);
            searcher.endSearch();
            assertThrows(NullPointerException.class, () -> provider.scoreFunction().similarityTo(0));
            assertThrows(IllegalStateException.class, () -> searcher.resume(5, 10));
            searcher.endSearch(); // again: does nothing
        }
    }

    /** A search or resume started with a score function whose search ended fails with the cause, not mid-search. */
    @Test
    public void testUseAfterEndFails() throws Exception {
        var index = new Index();
        var query = TestUtil.randomVector(getRandom(), DIMENSION);
        // the same function under a new provider: the searcher ends the old provider's search first
        try (var searcher = index.searcher()) {
            var first = index.provider(query, VectorSimilarityFunction.EUCLIDEAN);
            searcher.search(first, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
            var retry = new DefaultSearchScoreProvider(first.scoreFunction(), first.reranker());
            assertThrows(IllegalStateException.class,
                         () -> searcher.search(retry, 10, 20, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL));
        }
        // a provider whose searcher closed, in a new searcher
        var closed = index.provider(query, VectorSimilarityFunction.EUCLIDEAN);
        try (var searcher = index.searcher()) {
            searcher.search(closed, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
        }
        try (var searcher = index.searcher()) {
            assertThrows(IllegalStateException.class,
                         () -> searcher.search(closed, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL));
        }
        // two searchers sharing a provider: one moves on, the other resumes
        try (var a = index.searcher(); var b = index.searcher()) {
            var shared = index.provider(query, VectorSimilarityFunction.EUCLIDEAN);
            a.search(shared, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
            b.search(shared, 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
            a.search(index.provider(query, VectorSimilarityFunction.EUCLIDEAN), 5, 10,
                     Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
            assertThrows(IllegalStateException.class, () -> b.resume(5, 10));
        }
    }

    /**
     * A search ended on another thread (as closing every worker's searcher from one thread does) does not put its
     * table among that thread's free buffers, where nothing would borrow it again.
     */
    @Test
    public void testEndOnAnotherThreadDoesNotKeepTheTable() throws Exception {
        var index = new Index();
        var query = TestUtil.randomVector(getRandom(), DIMENSION);
        var searcher = index.searcher();
        var provider = new AtomicReference<DefaultSearchScoreProvider>();
        var worker = new Thread(() -> {
            // borrowed from the worker's free buffers when created here
            provider.set(index.provider(query, VectorSimilarityFunction.EUCLIDEAN));
            searcher.search(provider.get(), 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
        });
        worker.start();
        worker.join();
        var table = ((PQDecoder.CachingDecoder) provider.get().scoreFunction()).partialSums;
        searcher.close();
        assertNotSame(table, ScratchBuffers.borrowFloats(table.length()));
    }

    /** One thread interleaving searches and resumes on several indexes, as a merge over segments does. */
    @Test
    public void testInterleavedSearchesKeepTheirTables() throws Exception {
        var indexes = List.of(new Index(), new Index(), new Index());
        var query = TestUtil.randomVector(getRandom(), DIMENSION);
        for (var vsf : VectorSimilarityFunction.values()) {
            // each index alone: search, then resume
            List<int[]> expected = new ArrayList<>();
            for (var index : indexes) {
                try (var searcher = index.searcher()) {
                    var a = searcher.search(index.provider(query, vsf), 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                    var b = searcher.resume(5, 10);
                    expected.add(concat(a, b));
                }
            }
            // all open at once, resumed in turn
            var searchers = new ArrayList<GraphSearcher>();
            var first = new ArrayList<SearchResult>();
            for (var index : indexes) {
                var searcher = index.searcher();
                searchers.add(searcher);
                first.add(searcher.search(index.provider(query, vsf), 5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL));
            }
            for (int i = 0; i < indexes.size(); i++) {
                assertArrayEquals(expected.get(i), concat(first.get(i), searchers.get(i).resume(5, 10)));
                searchers.get(i).close();
            }
        }
    }

    /** A thread reuses the tables its finished searches gave back, whichever index it searches next. */
    @Test
    public void testTablesAreReused() throws Exception {
        var indexes = List.of(new Index(), new Index());
        var query = TestUtil.randomVector(getRandom(), DIMENSION);
        VectorFloat<?> table = null;
        for (int round = 0; round < 4; round++) {
            for (var index : indexes) {
                var function = (PQDecoder.CachingDecoder) index.pqv.precomputedScoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
                if (table != null) assertSame(table, function.partialSums);
                table = function.partialSums;
                function.release();
            }
        }
    }

    @Test
    public void testScratchBuffers() throws Exception {
        var a = ScratchBuffers.borrowFloats(64);
        var b = ScratchBuffers.borrowFloats(64);
        assertNotSame(a, b);
        ScratchBuffers.giveBack(a);
        assertSame(a, ScratchBuffers.borrowFloats(64));
        assertEquals(32, ScratchBuffers.borrowFloats(32).length());
        var bytes = ScratchBuffers.borrowBytes(64);
        ScratchBuffers.giveBack(bytes);
        assertSame(bytes, ScratchBuffers.borrowBytes(64));
        var ints = ScratchBuffers.borrowInts(16);
        ScratchBuffers.giveBack(ints);
        assertSame(ints, ScratchBuffers.borrowInts(16));
        ScratchBuffers.giveBack(b);
    }

    /** Open searches never share gather scratch, so a search resumed on another thread cannot race a new one here. */
    @Test
    public void testOpenSearchesHaveTheirOwnGatherScratch() throws Exception {
        var index = new Index();
        var query = TestUtil.randomVector(getRandom(), DIMENSION);
        var a = (PQDecoder.CachingDecoder) index.pqv.precomputedScoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        var b = (PQDecoder.CachingDecoder) index.pqv.precomputedScoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        assertNotSame(a.gatherScratch, b.gatherScratch);
        a.release();
        b.release();
    }

    /** Several threads searching several indexes get the same results as one thread. */
    @Test
    public void testConcurrentSearches() throws Exception {
        var indexes = List.of(new Index(), new Index(), new Index());
        var queries = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 20; i++) queries.add(TestUtil.randomVector(getRandom(), DIMENSION));
        var expected = runAll(indexes, queries);
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            var results = new ArrayList<Future<List<int[]>>>();
            for (int t = 0; t < 4; t++) results.add(pool.submit(() -> runAll(indexes, queries)));
            for (var result : results) {
                var actual = result.get();
                for (int i = 0; i < expected.size(); i++) assertArrayEquals(expected.get(i), actual.get(i));
            }
        } finally {
            pool.shutdownNow();
        }
    }

    private static List<int[]> runAll(List<Index> indexes, List<VectorFloat<?>> queries) throws Exception {
        var out = new ArrayList<int[]>();
        var searchers = new ArrayList<GraphSearcher>();
        for (var index : indexes) searchers.add(index.searcher());
        try {
            for (var query : queries) {
                var first = new ArrayList<SearchResult>();
                for (int i = 0; i < indexes.size(); i++) {
                    first.add(searchers.get(i).search(indexes.get(i).provider(query, VectorSimilarityFunction.COSINE),
                                                      5, 10, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL));
                }
                for (int i = 0; i < indexes.size(); i++) {
                    out.add(concat(first.get(i), searchers.get(i).resume(5, 10)));
                    searchers.get(i).endSearch();
                }
            }
        } finally {
            for (var s : searchers) s.close();
        }
        return out;
    }

    private static int[] concat(SearchResult a, SearchResult b) {
        return Arrays.stream(new SearchResult[] {a, b})
                     .flatMap(r -> Arrays.stream(r.getNodes()))
                     .mapToInt(ns -> ns.node)
                     .toArray();
    }
}
