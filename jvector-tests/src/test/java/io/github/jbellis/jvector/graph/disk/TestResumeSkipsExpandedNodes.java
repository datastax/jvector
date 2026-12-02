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

import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.SearchResult;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Random;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * On a graph whose neighbor lists cannot change, resume() does not expand again a node that an earlier call of the
 * same search expanded and evicted. Searches must return exactly what they return without the skip: the same
 * graph searched in memory, where the view does not report fixed neighbor lists, is the reference.
 */
public class TestResumeSkipsExpandedNodes {
    private static final int DIMENSION = 16;
    private static final int COUNT = 2000;

    private Path testDirectory;

    @Before
    public void setUp() throws IOException {
        testDirectory = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    @Test
    public void onlyOnDiskViewsReportFixedNeighbors() throws IOException {
        var vectors = randomVectors(new Random(1), 200);
        var graph = build(vectors, VectorSimilarityFunction.EUCLIDEAN, false);
        try (var heapView = graph.getView()) {
            assertFalse(heapView.neighborsAreFixed());
        }
        try (var disk = writeAndLoad(graph, vectors); var diskView = disk.index.getView()) {
            assertTrue(diskView.neighborsAreFixed());
        }
    }

    /** Same nodes, scores and visited counts as the reference, call for call, with no more expansions. */
    @Test
    public void resumeReturnsTheSameResults() throws IOException {
        checkResumes(Scoring.EXACT);
    }

    /** As above, scoring with PQ and reranking exactly, as Cassandra does, with and without a rerank floor. */
    @Test
    public void resumeWithRerankingReturnsTheSameResults() throws IOException {
        checkResumes(Scoring.PQ_RERANKED);
    }

    /** As above, with adaptive stopping, which leaves candidates unexpanded when it stops. */
    @Test
    public void resumeWithAdaptiveTerminationReturnsTheSameResults() throws IOException {
        checkResumes(Scoring.ADAPTIVE);
    }

    private enum Scoring { EXACT, PQ_RERANKED, ADAPTIVE }

    private void checkResumes(Scoring scoring) throws IOException {
        var random = new Random(42);
        var vectors = randomVectors(random, COUNT);
        PQVectors pq = scoring == Scoring.PQ_RERANKED
                ? (PQVectors) ProductQuantization.compute(vectors, 4, 256, false).encodeAll(vectors) : null;
        for (var similarity : VectorSimilarityFunction.values()) {
            for (boolean hierarchy : new boolean[] {false, true}) {
                var graph = build(vectors, similarity, hierarchy);
                try (var disk = writeAndLoad(graph, vectors);
                     var skipping = new GraphSearcher(disk.index);
                     var reference = new GraphSearcher(graph)) {
                    skipping.useAdaptiveTermination(scoring == Scoring.ADAPTIVE);
                    reference.useAdaptiveTermination(scoring == Scoring.ADAPTIVE);
                    long skippedTotal = 0, referenceTotal = 0;
                    for (int q = 0; q < 30; q++) {
                        var query = TestUtil.randomVector(random, DIMENSION);
                        Bits accept = q % 3 == 0 ? Bits.ALL : randomFilter(random, q % 3 == 1 ? 0.7 : 0.1);
                        int topK = new int[] {1, 5, 10}[q % 3];
                        int rerankK = topK * new int[] {1, 2, 5}[(q / 3) % 3];
                        // Cassandra's pattern halves topK on resume and keeps rerankK; the other keeps topK
                        int resumeK = q % 2 == 0 ? Math.max(1, topK / 2) : topK;
                        String where = scoring + " " + similarity + " hierarchy " + hierarchy + " query " + q;
                        var provider = provider(scoring, query, similarity, vectors, pq);
                        float rerankFloor = Float.NEGATIVE_INFINITY;
                        if (scoring == Scoring.PQ_RERANKED && q % 4 == 3) {
                            // a floor that some approximate scores miss
                            rerankFloor = provider.scoreFunction().similarityTo(q % COUNT);
                        }
                        var expected = reference.search(provider, topK, rerankK, Float.NEGATIVE_INFINITY, rerankFloor, accept);
                        var actual = skipping.search(provider, topK, rerankK, Float.NEGATIVE_INFINITY, rerankFloor, accept);
                        assertSameResults(where, expected, actual);
                        assertEquals(where + " expanded", expected.getExpandedCountBaseLayer(), actual.getExpandedCountBaseLayer());
                        for (int r = 0; r < 8; r++) {
                            expected = reference.resume(resumeK, rerankK);
                            actual = skipping.resume(resumeK, rerankK);
                            assertSameResults(where + " resume " + r, expected, actual);
                            assertTrue(where + " resume " + r + " expanded more than the reference",
                                       actual.getExpandedCountBaseLayer() <= expected.getExpandedCountBaseLayer());
                            skippedTotal += actual.getExpandedCountBaseLayer();
                            referenceTotal += expected.getExpandedCountBaseLayer();
                        }
                    }
                    assertTrue(scoring + " " + similarity + " hierarchy " + hierarchy + ": no expansion was skipped",
                               skippedTotal < referenceTotal);
                }
            }
        }
    }

    private static SearchScoreProvider provider(Scoring scoring, VectorFloat<?> query, VectorSimilarityFunction similarity,
                                                ListRandomAccessVectorValues vectors, PQVectors pq) {
        switch (scoring) {
            case PQ_RERANKED:
                return new DefaultSearchScoreProvider(pq.scoreFunctionFor(query, similarity),
                                                      cached(vectors.rerankerFor(query, similarity)));
            case ADAPTIVE:
                return new DefaultSearchScoreProvider(exactScores(query, similarity, vectors), null, similarity);
            default:
                return new DefaultSearchScoreProvider(exactScores(query, similarity, vectors));
        }
    }

    private static ScoreFunction.ExactScoreFunction exactScores(VectorFloat<?> query, VectorSimilarityFunction similarity,
                                                                ListRandomAccessVectorValues vectors) {
        return cached(DefaultSearchScoreProvider.exact(query, similarity, vectors).scoreFunction());
    }

    /**
     * One cache of scores for both searchers of a comparison: a score computed before and after JIT compilation can
     * differ in the last bit, since vector reductions may add lanes in a different order.
     */
    private static ScoreFunction.ExactScoreFunction cached(ScoreFunction scoreFunction) {
        var scores = new HashMap<Integer, Float>();
        return new ScoreFunction.ExactScoreFunction() {
            @Override
            public float similarityTo(int node) {
                return scores.computeIfAbsent(node, scoreFunction::similarityTo);
            }

            @Override
            public float dotProductBound() {
                return scoreFunction.dotProductBound();
            }
        };
    }

    /** setView() forgets the nodes expanded on the previous view: on a view that is not fixed, nothing is skipped. */
    @Test
    public void setViewForgetsExpandedNodes() throws IOException {
        var random = new Random(3);
        var vectors = randomVectors(random, COUNT);
        var similarity = VectorSimilarityFunction.EUCLIDEAN;
        var graph = build(vectors, similarity, false);
        try (var disk = writeAndLoad(graph, vectors);
             var skipping = new GraphSearcher(disk.index);
             var reference = new GraphSearcher(graph);
             var heapView = graph.getView()) {
            var diskView = skipping.getView();
            for (int q = 0; q < 10; q++) {
                var provider = new DefaultSearchScoreProvider(exactScores(TestUtil.randomVector(random, DIMENSION), similarity, vectors));
                skipping.setView(diskView);
                reference.search(provider, 5, 25, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                skipping.search(provider, 5, 25, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                for (int r = 0; r < 3; r++) {
                    reference.resume(2, 25);
                    skipping.resume(2, 25);
                }
                // the same graph in memory: its neighbor lists are not fixed, so every evicted node is expanded again
                skipping.setView(heapView);
                for (int r = 0; r < 3; r++) {
                    var expected = reference.resume(2, 25);
                    var actual = skipping.resume(2, 25);
                    assertSameResults("query " + q + " resume " + r, expected, actual);
                    assertEquals("query " + q + " resume " + r + " expanded",
                                 expected.getExpandedCountBaseLayer(), actual.getExpandedCountBaseLayer());
                }
            }
            // the searcher closes its current view: hand back the on-disk one it was built with
            skipping.setView(diskView);
        }
    }

    /** Resuming until no node is left expands each node at most once at layer 0. */
    @Test
    public void noNodeIsExpandedTwice() throws IOException {
        var random = new Random(7);
        int count = 500;
        var vectors = randomVectors(random, count);
        var graph = build(vectors, VectorSimilarityFunction.DOT_PRODUCT, false);
        try (var disk = writeAndLoad(graph, vectors); var searcher = new GraphSearcher(disk.index)) {
            for (int q = 0; q < 5; q++) {
                var provider = DefaultSearchScoreProvider.exact(TestUtil.randomVector(random, DIMENSION),
                                                                VectorSimilarityFunction.DOT_PRODUCT, vectors);
                var result = searcher.search(provider, 10, 40, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                long expanded = result.getExpandedCountBaseLayer();
                int returned = result.getNodes().length;
                for (int r = 0; r < count; r++) {
                    result = searcher.resume(5, 40);
                    if (result.getNodes().length == 0) break;
                    expanded += result.getExpandedCountBaseLayer();
                    returned += result.getNodes().length;
                }
                assertTrue("query " + q + " returned " + returned, returned > count / 2);
                assertTrue("query " + q + " expanded " + expanded + " times", expanded <= count);
            }
        }
    }

    /** A threshold search may skip expansions, so its evicted nodes are expanded again as before. */
    @Test
    public void thresholdSearchesAreUnchanged() throws IOException {
        var random = new Random(11);
        var vectors = randomVectors(random, COUNT);
        var similarity = VectorSimilarityFunction.COSINE;
        var graph = build(vectors, similarity, false);
        try (var disk = writeAndLoad(graph, vectors);
             var skipping = new GraphSearcher(disk.index);
             var reference = new GraphSearcher(graph)) {
            for (int q = 0; q < 20; q++) {
                var provider = new DefaultSearchScoreProvider(exactScores(TestUtil.randomVector(random, DIMENSION), similarity, vectors));
                var expected = reference.search(provider, 5, 20, 0.6f, 0f, Bits.ALL);
                var actual = skipping.search(provider, 5, 20, 0.6f, 0f, Bits.ALL);
                for (int r = 0; r <= 5; r++) {
                    assertSameResults("query " + q + " call " + r, expected, actual);
                    assertEquals("query " + q + " call " + r + " expanded",
                                 expected.getExpandedCountBaseLayer(), actual.getExpandedCountBaseLayer());
                    expected = reference.resume(5, 20);
                    actual = skipping.resume(5, 20);
                }
            }
        }
    }

    private static ListRandomAccessVectorValues randomVectors(Random random, int count) {
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < count; i++) list.add(TestUtil.randomVector(random, DIMENSION));
        return new ListRandomAccessVectorValues(list, DIMENSION);
    }

    private static ImmutableGraphIndex build(ListRandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                             boolean hierarchy) throws IOException {
        var builder = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(vectors, similarity),
                                            DIMENSION, 16, 60, 1.2f, 1.2f, hierarchy);
        return builder.build(vectors);
    }

    private Loaded writeAndLoad(ImmutableGraphIndex graph, ListRandomAccessVectorValues vectors) throws IOException {
        var path = Files.createTempFile(testDirectory, "graph", ".idx");
        TestUtil.writeGraph(graph, vectors, path);
        var readers = new SimpleMappedReader.Supplier(path.toAbsolutePath());
        return new Loaded(readers, OnDiskGraphIndex.load(readers));
    }

    private static final class Loaded implements AutoCloseable {
        final SimpleMappedReader.Supplier readers;
        final OnDiskGraphIndex index;

        Loaded(SimpleMappedReader.Supplier readers, OnDiskGraphIndex index) {
            this.readers = readers;
            this.index = index;
        }

        @Override
        public void close() throws IOException {
            index.close();
            readers.close();
        }
    }

    private static Bits randomFilter(Random random, double density) {
        var bits = new FixedBitSet(COUNT);
        for (int i = 0; i < COUNT; i++) if (random.nextDouble() < density) bits.set(i);
        return bits;
    }

    private static void assertSameResults(String where, SearchResult expected, SearchResult actual) {
        assertEquals(where + " visited", expected.getVisitedCount(), actual.getVisitedCount());
        assertArrayEquals(where + " nodes", nodes(expected), nodes(actual));
        for (int i = 0; i < expected.getNodes().length; i++) {
            assertEquals(where + " score " + i, expected.getNodes()[i].score, actual.getNodes()[i].score, 0f);
        }
    }

    private static int[] nodes(SearchResult result) {
        int[] nodes = new int[result.getNodes().length];
        for (int i = 0; i < nodes.length; i++) nodes[i] = result.getNodes()[i].node;
        return nodes;
    }
}
