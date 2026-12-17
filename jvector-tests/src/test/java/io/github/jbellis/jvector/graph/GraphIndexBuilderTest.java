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

import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.LuceneTestCase;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Supplier;

import static io.github.jbellis.jvector.TestUtil.assertGraphEquals;
import static io.github.jbellis.jvector.graph.TestVectorGraph.createRandomFloatVectors;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class GraphIndexBuilderTest extends LuceneTestCase {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    private Path testDirectory;

    @Before
    public void setup() throws IOException {
        testDirectory = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    @Test
    public void testEstimatedBytes() throws IOException {
        // Create test vectors where each vector is [node_id, 0]
        var vectors = new ArrayList<VectorFloat<?>>();
        vectors.add(vts.createFloatVector(new float[] {0, 0}));
        vectors.add(vts.createFloatVector(new float[] {0, 1}));
        vectors.add(vts.createFloatVector(new float[] {2, 0}));
        var ravv = new ListRandomAccessVectorValues(vectors, 2);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        try (var builder = new GraphIndexBuilder(bsp, 2, 2, 10, 1.0f, 1.0f, false)) {
            var bytesUsed = builder.addGraphNode(0, ravv.getVector(0));
            // The actual value is not critical, but this confirms we do not get unexpected changes (for this config)
            assertEquals(92, bytesUsed);
        }
    }

    @Test
    public void testRescore() {
        testRescore(false);
        testRescore(true);
    }

    public void testRescore(boolean addHierarchy) {
        // Create test vectors where each vector is [node_id, 0]
        var vectors = new ArrayList<VectorFloat<?>>();
        vectors.add(vts.createFloatVector(new float[] {0, 0}));
        vectors.add(vts.createFloatVector(new float[] {0, 1}));
        vectors.add(vts.createFloatVector(new float[] {2, 0}));
        var ravv = new ListRandomAccessVectorValues(vectors, 2);
        
        // Initial score provider uses dot product, so scores will equal node IDs
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        var builder = new GraphIndexBuilder(bsp, 2, 2, 10, 1.0f, 1.0f, addHierarchy);

        // Add 3 nodes
        builder.addGraphNode(0, ravv.getVector(0));
        builder.addGraphNode(1, ravv.getVector(1));
        builder.addGraphNode(2, ravv.getVector(2));

        var ohgi = (OnHeapGraphIndex) builder.graph;
        var neighbors = ohgi.getNeighbors(0, 0);
        assertEquals(1, neighbors.getNode(0));
        assertEquals(2, neighbors.getNode(1));
        assertEquals(0.5f, neighbors.getScore(0), 1E-6);
        assertEquals(0.2f, neighbors.getScore(1), 1E-6);

        // Create new vectors where each is [-node_id, 0] so dot products will be negative node IDs
        vectors.clear();
        vectors.add(vts.createFloatVector(new float[] {0, 0}));
        vectors.add(vts.createFloatVector(new float[] {0, 4}));
        vectors.add(vts.createFloatVector(new float[] {2, 0}));

        // Rescore the graph
        // (The score provider didn't change, but the vectors did, which provides the same effect)
        var rescored = GraphIndexBuilder.rescore(builder, bsp);

        // Verify edges still exist
        var newGraph = (OnHeapGraphIndex) rescored.getGraph();
        assertTrue(newGraph.containsNode(0));
        assertTrue(newGraph.containsNode(1));
        assertTrue(newGraph.containsNode(2));

        // Check node 0's neighbors, score and order should be different
        var newNeighbors = newGraph.getNeighbors(0, 0);
        assertEquals(2, newNeighbors.getNode(0));
        assertEquals(1, newNeighbors.getNode(1));
        assertEquals(0.2f, newNeighbors.getScore(0), 1E-6);
        assertEquals(0.05882353f, newNeighbors.getScore(1), 1E-6);

    }

    @Test
    public void testRescoreMarksCopiedNodesComplete() {
        testRescoreMarksCopiedNodesComplete(false);
        testRescoreMarksCopiedNodesComplete(true);
    }

    /**
     * Regression test: {@link GraphIndexBuilder#rescore} is used to refine the PQ
     * codebook mid-build, without pausing insertion of the remaining rows. rescore() copies each
     * node's edges into the new builder via connectNode(), which does not mark the node complete
     * in the new builder's CompletionTracker. A node stuck at the tracker's default completion
     * time (Integer.MAX_VALUE) is filtered out of every ConcurrentGraphIndexView taken on the new
     * graph from then on, including the entry node's own neighbor list, which is exactly the
     * view addGraphNode() and cleanup() use while the graph is still mutable (allMutationsCompleted
     * == false). So a fresh concurrent view taken right after rescore() must already see every
     * copied edge, not an empty/filtered list.
     */
    public void testRescoreMarksCopiedNodesComplete(boolean addHierarchy) {
        int dimension = 8;
        int count = 50;

        var vectors = createRandomFloatVectors(count, dimension, getRandom());
        var ravv = MockVectorValues.fromValues(vectors);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.COSINE);

        var builder = new GraphIndexBuilder(bsp, dimension, 8, 30, 1.2f, 1.2f, addHierarchy);
        for (int i = 0; i < count; i++) {
            builder.addGraphNode(i, ravv.getVector(i));
        }

        // Simulates calling application refining its PQ codebook mid-build
        var rescored = GraphIndexBuilder.rescore(builder, bsp);
        var rescoredGraph = (OnHeapGraphIndex) rescored.getGraph();

        // The graph is still mutable at this point (cleanup() hasn't run), so getView() returns a
        // ConcurrentGraphIndexView that filters on completion time.
        assertTrue(!rescoredGraph.allMutationsCompleted());
        var view = rescoredGraph.getView();

        int entry = view.entryNode().node;
        int rawEntryDegree = rescoredGraph.getNeighbors(0, entry).size();
        assertTrue("test setup: entry node should have neighbors after rescore", rawEntryDegree > 0);

        int visibleEntryDegree = view.getNeighborsIterator(0, entry).size();
        assertEquals("entry node's neighbors are hidden from a fresh concurrent view after rescore -- " +
                     "rescore() must mark copied nodes complete",
                     rawEntryDegree, visibleEntryDegree);
    }

    /**
     * The neighbor arrays are sized for (int) (M * overflow) computed in double, while inserts capped the list at the
     * same product computed in float. For overflow factors such as 1.3 and 1.4 the float product rounds up to the next
     * integer (1.4f * 5 == 7.0f, but 1.4f * 5.0 == 6.99999988), so an insert could exceed the array capacity and,
     * with assertions on, failed "overflow 1.4 could exceed max overflow degree 6".
     */
    @Test
    public void testOverflowFactorsThatRoundUpInFloat() throws IOException {
        var vectors = createRandomFloatVectors(200, 8, getRandom());
        var ravv = MockVectorValues.fromValues(vectors);
        for (float overflow : new float[] {1.3f, 1.4f, 1.8f, 1.9f}) {
            for (int m : new int[] {5, 10, 20}) {
                try (var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.EUCLIDEAN, m, 20, overflow, 1.2f, false)) {
                    var graph = builder.build(ravv);
                    try (var view = graph.getView()) {
                        for (int node = 0; node < ravv.size(); node++) {
                            assertTrue(view.getNeighborsIterator(0, node).size() <= m);
                        }
                    }
                }
            }
        }
    }

    /**
     * A builder over an existing graph may use a larger overflow than the graph's neighbor arrays were sized for;
     * inserts must still stay within the arrays.
     */
    @Test
    public void testExistingGraphWithLargerOverflow() throws IOException {
        int m = 16;
        var vectors = createRandomFloatVectors(400, 8, getRandom());
        var ravv = MockVectorValues.fromValues(vectors);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        try (var first = GraphIndexBuilder.builder(bsp, ravv.dimension(), m)
                .withBeamWidth(20).withNeighborOverflow(1.2f).withAlpha(1.2f).build()) {
            for (int node = 0; node < 200; node++) {
                first.addGraphNode(node, ravv.getVector(node));
            }
            var graph = (OnHeapGraphIndex) first.getGraph();
            try (var second = GraphIndexBuilder.builder(bsp, ravv.dimension(), graph)
                    .withBeamWidth(20).withNeighborOverflow(2.0f).withAlpha(1.2f).build()) {
                for (int node = 200; node < ravv.size(); node++) {
                    second.addGraphNode(node, ravv.getVector(node));
                }
                second.cleanup();
                try (var view = graph.getView()) {
                    for (int node = 0; node < ravv.size(); node++) {
                        assertTrue(view.getNeighborsIterator(0, node).size() <= m);
                    }
                }
            }
        }
    }

    @Test
    public void testSaveAndLoad() throws IOException {
        int dimension = randomIntBetween(2, 32);
        int size = randomIntBetween(10, 100);
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(size, dimension, getRandom()));

        Supplier<GraphIndexBuilder> newBuilder = () ->
            new GraphIndexBuilder(ravv, VectorSimilarityFunction.COSINE, 2, 10, 1.0f, 1.0f, true);

        var indexDataPath = testDirectory.resolve("index_builder.data");
        var builder = newBuilder.get();

        var graph = TestUtil.buildSequentially(builder, ravv);

        try (var out = TestUtil.openDataOutputStream(indexDataPath)) {
            ((OnHeapGraphIndex) graph).save(out);
        }

        builder = newBuilder.get();
        try(var readerSupplier = new SimpleMappedReader.Supplier(indexDataPath)) {
            builder.load(readerSupplier.get());
        }

        assertEquals(ravv.size(), builder.graph.size(0));
        for (int i = 0; i < ravv.size(); i++) {
            assertTrue(builder.graph.containsNode(i));
        }
        assertGraphEquals(graph, builder.graph);
    }

    @Test
    public void testSaveAndLoadEmptyGraph() throws IOException {
        int dimension = randomIntBetween(2, 32);
        var ravv = MockVectorValues.empty(dimension);

        Supplier<GraphIndexBuilder> newBuilder = () ->
            new GraphIndexBuilder(ravv, VectorSimilarityFunction.COSINE, 2, 10, 1.0f, 1.0f, true);

        var indexDataPath = testDirectory.resolve("index_builder_empty.data");
        var builder = newBuilder.get();

        var graph = TestUtil.buildSequentially(builder, ravv);

        try (var out = TestUtil.openDataOutputStream(indexDataPath)) {
            ((OnHeapGraphIndex) graph).setAllMutationsCompleted();
            ((OnHeapGraphIndex) graph).save(out);
        }

        builder = newBuilder.get();
        try(var readerSupplier = new SimpleMappedReader.Supplier(indexDataPath)) {
            builder.load(readerSupplier.get());
        }

        assertEquals(ravv.size(), builder.graph.size(0));
        assertNull(builder.graph.entryNode());
        assertGraphEquals(graph, builder.graph);
    }

    /**
     * A graph with no nodes reports level 0 and returns no results, both in memory and after a round trip
     * through disk, rather than failing on its absent entry node.
     */
    @Test
    public void testSearchEmptyGraph() throws IOException {
        int dimension = randomIntBetween(2, 32);
        var ravv = MockVectorValues.empty(dimension);
        var query = TestUtil.randomVector(getRandom(), dimension);

        try (var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.COSINE, 2, 10, 1.0f, 1.0f, true)) {
            var graph = builder.build(ravv);
            assertEquals(0, graph.getMaxLevel());
            assertEquals(0, GraphSearcher.search(query, 10, ravv, VectorSimilarityFunction.COSINE, graph, Bits.ALL).getNodes().length);

            var indexPath = testDirectory.resolve("empty_graph_search");
            graph.writeTo(indexPath, ravv);
            try (var readerSupplier = new SimpleMappedReader.Supplier(indexPath);
                 var onDiskGraph = OnDiskGraphIndex.load(readerSupplier);
                 var searcher = onDiskGraph.searcher()) {
                assertEquals(0, onDiskGraph.getMaxLevel());
                assertEquals(0, searcher.search(query, 10, 10, VectorSimilarityFunction.COSINE, Bits.ALL).getNodes().length);
            }
        }
    }

    /**
     * Regression test: rescore() copies every node into a new graph, and used to drop the set of nodes
     * marked deleted, so a node deleted before a rescore became live again and survived cleanup().
     */
    @Test
    public void testRescoreKeepsPendingDeletes() throws IOException {
        int n = 200;
        int dimension = 8;
        var ravv = new ListRandomAccessVectorValues(List.of(createRandomFloatVectors(n, dimension, random())), dimension);
        var vsf = VectorSimilarityFunction.EUCLIDEAN;
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
        try (var builder = new GraphIndexBuilder(bsp, dimension, 16, 50, 1.2f, 1.2f, true)) {
            for (int i = 0; i < n; i++) {
                builder.addGraphNode(i, ravv.getVector(i));
            }
            builder.markNodeDeleted(7);
            builder.markNodeDeleted(13);

            try (var rescored = GraphIndexBuilder.rescore(builder, BuildScoreProvider.randomAccessScoreProvider(ravv, vsf))) {
                var graph = (OnHeapGraphIndex) rescored.getGraph();
                assertTrue(graph.getDeletedNodes().get(7));
                assertTrue(graph.getDeletedNodes().get(13));
                assertEquals(2, graph.getDeletedNodes().cardinality());

                // still hidden from searches...
                var result = GraphSearcher.search(ravv.getVector(7), 5, ravv, vsf, graph, Bits.ALL);
                for (var ns : result.getNodes()) {
                    assertTrue("deleted node " + ns.node + " returned after rescore", ns.node != 7 && ns.node != 13);
                }

                // ...and still removed by cleanup()
                rescored.cleanup();
                assertFalse(graph.containsNode(7));
                assertFalse(graph.containsNode(13));
                assertEquals(n - 2, graph.size(0));
            }
        }
    }

    // Because RandomAccessVectorValues is exposed in such a way that it allows for subsequent additions to the
    // vector source, we need to ensure that GraphIndexBuilder can handle this.
    @Test
    public void testAddNodesToVectorValuesIteratively() throws IOException {
        int dimension = randomIntBetween(2, 32);
        var mutableVectors = new ArrayList<VectorFloat<?>>();
        RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(mutableVectors, dimension);
        try (var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.COSINE, 2, 10, 1.0f, 1.0f, true)) {
            for (int i = 0; i < 10; i++) {
                mutableVectors.add(TestUtil.randomVector(random(), dimension));
                builder.addGraphNode(i, ravv.getVector(i));
            }
        }
    }

    @Test
    public void testFullPrecisionNeighborUniquenessAcrossLayers() throws IOException {
        var random = new Random(522L);
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int node = 0; node < 192; node++) {
            float[] values = new float[16];
            double norm = 0;
            for (int d = 0; d < values.length; d++) {
                values[d] = random.nextFloat() - 0.5f;
                norm += values[d] * values[d];
            }
            for (int d = 0; d < values.length; d++) {
                values[d] /= (float) Math.sqrt(norm);
            }
            vectors.add(vts.createFloatVector(values));
        }
        var ravv = new ListRandomAccessVectorValues(vectors, 16);
        for (boolean hierarchy : new boolean[] {false, true}) {
            for (int degree : new int[] {2, 3, 16, 32, 64}) {
                try (var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.DOT_PRODUCT,
                        degree, 100, 1.2f, 1.2f, hierarchy)) {
                    for (int node = 0; node < ravv.size(); node++) {
                        builder.addGraphNode(node, ravv.getVector(node));
                    }
                    assertUniqueNeighbors(builder.getGraph());
                    builder.cleanup();
                    assertUniqueNeighbors(builder.getGraph());
                }
            }
        }
    }

    /**
     * PQ build scores are asymmetric: a node's own search and a backlink from its neighbor can score
     * the same edge differently, which defeated the old score-local duplicate check.
     */
    @Test
    public void testPQNeighborUniquenessAcrossLayers() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(2000, 32, getRandom()));
        var pq = ProductQuantization.compute(ravv, 8, 256, true);
        var bsp = BuildScoreProvider.pqBuildScoreProvider(VectorSimilarityFunction.EUCLIDEAN, (PQVectors) pq.encodeAll(ravv));
        for (int degree : new int[] {8, 16, 32}) {
            try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), degree, 100, 1.2f, 1.2f, true)) {
                for (int node = 0; node < ravv.size(); node++) {
                    builder.addGraphNode(node, ravv.getVector(node));
                }
                assertUniqueNeighbors(builder.getGraph());
                builder.cleanup();
                assertUniqueNeighbors(builder.getGraph());
            }
        }
    }

    private static void assertUniqueNeighbors(GraphIndex graph) throws IOException {
        try (var view = graph.getView()) {
            for (int level = 0; level <= graph.getMaxLevel(); level++) {
                var nodes = graph.getNodes(level);
                while (nodes.hasNext()) {
                    int source = nodes.nextInt();
                    var seen = new HashSet<Integer>();
                    var neighbors = view.getNeighborsIterator(level, source);
                    while (neighbors.hasNext()) {
                        int target = neighbors.nextInt();
                        assertTrue("Repeated edge at level " + level + ": " + source + " -> " + target,
                                seen.add(target));
                    }
                }
            }
        }
    }

    /**
     * DOT_PRODUCT scores are (1 + dot) / 2, which is negative for non-normalized vectors. A vector that is dissimilar
     * to all the others must still get neighbors when it is inserted; searching with a threshold of 0 discards every
     * candidate it finds and leaves it with none.
     */
    @Test
    public void testNodeWithOnlyNegativeSimilaritiesGetsNeighbors() throws IOException {
        for (int position : new int[] {0, 25, 50, 100}) {
            var random = new Random(1);
            var vectors = new ArrayList<VectorFloat<?>>();
            for (int i = 0; i < 200; i++) {
                vectors.add(vts.createFloatVector(new float[] {10f + (float) random.nextGaussian(), (float) random.nextGaussian()}));
            }
            vectors.add(position, vts.createFloatVector(new float[] {-10f, 0f}));
            var ravv = new ListRandomAccessVectorValues(vectors, 2);
            var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.DOT_PRODUCT);
            try (var builder = new GraphIndexBuilder(bsp, 2, 8, 40, 1.2f, 1.2f, false)) {
                for (int node = 0; node < ravv.size(); node++) {
                    builder.addGraphNode(node, ravv.getVector(node));
                }
                try (var view = builder.getGraph().getView()) {
                    assertTrue("node " + position + " has no neighbors", view.getNeighborsIterator(0, position).size() > 0);
                }
            }
        }
    }

    /**
     * The layer-0 search in addGraphNode used a rerank floor of 0. With a score provider that has a reranker, the
     * candidates whose approximate score is negative (DOT_PRODUCT with non-normalized vectors) were then not reranked,
     * so a node dissimilar to everything got at most the single best candidate instead of its neighbors.
     */
    @Test
    public void testNegativeScoresAreRerankedWhenInsertingWithAReranker() throws IOException {
        var random = new Random(1);
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 200; i++) {
            vectors.add(vts.createFloatVector(new float[] {10f + (float) random.nextGaussian(), (float) random.nextGaussian()}));
        }
        int position = 50;
        vectors.add(position, vts.createFloatVector(new float[] {-10f, 0f}));
        var ravv = new ListRandomAccessVectorValues(vectors, 2);
        var exact = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.DOT_PRODUCT);
        var withReranker = new BuildScoreProvider() {
            @Override
            public boolean isExact() {
                return exact.isExact();
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                return exact.approximateCentroid();
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                return withReranker(exact.searchProviderFor(vector));
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                return withReranker(exact.searchProviderFor(node1));
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                return exact.diversityProviderFor(node1);
            }

            private SearchScoreProvider withReranker(SearchScoreProvider provider) {
                var scoreFunction = (ScoreFunction.ExactScoreFunction) provider.scoreFunction();
                return new DefaultSearchScoreProvider(scoreFunction, scoreFunction);
            }
        };
        try (var builder = new GraphIndexBuilder(withReranker, 2, 8, 40, 1.2f, 1.2f, false)) {
            for (int node = 0; node < ravv.size(); node++) {
                builder.addGraphNode(node, ravv.getVector(node));
            }
            try (var view = builder.getGraph().getView()) {
                int degree = view.getNeighborsIterator(0, position).size();
                assertTrue("node " + position + " has " + degree + " neighbors", degree > 1);
            }
        }
    }

    /**
     * improveConnections runs from cleanup() on the nodes of the upper layers of a hierarchical graph. It must refine a
     * node whose similarity to everything is negative (DOT_PRODUCT with non-normalized vectors) like any other: with a
     * search threshold of 0 it found no candidates for such a node and left its neighbor lists as insertion made them.
     * The vector goes in at positions where it lands in layer 1 or above (layers depend only on the builder's seeded
     * random generator and the insertion order), and refinement is judged by the smallest neighbor count the node
     * ends up with in any of its layers, in most of the builds so that the check does not hinge on a single graph.
     */
    @Test
    public void testImproveConnectionsRefinesUpperLayerNodeWithOnlyNegativeSimilarities() throws IOException {
        int[] positions = {71, 72, 85, 87, 138};
        int refined = 0;
        for (int position : positions) {
            var random = new Random(1);
            var vectors = new ArrayList<VectorFloat<?>>();
            for (int i = 0; i < 200; i++) {
                vectors.add(vts.createFloatVector(new float[] {10f + (float) random.nextGaussian(), (float) random.nextGaussian()}));
            }
            vectors.add(position, vts.createFloatVector(new float[] {-10f, 0f}));
            var ravv = new ListRandomAccessVectorValues(vectors, 2);
            var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.DOT_PRODUCT);
            var pool = new ForkJoinPool(1);
            try (var builder = new GraphIndexBuilder(bsp, 2, List.of(8), 40, 1.2f, 1.2f, true, true, pool, pool)) {
                for (int node = 0; node < ravv.size(); node++) {
                    builder.addGraphNode(node, ravv.getVector(node));
                }
                var graph = (OnHeapGraphIndex) builder.getGraph();
                int topLevel = graph.getMaxLevelForNode(position);
                assertTrue("the vector at " + position + " is expected to be in layer 1 or above", topLevel >= 1);

                builder.cleanup();

                int smallest = Integer.MAX_VALUE;
                try (var view = graph.getView()) {
                    for (int level = 0; level <= topLevel; level++) {
                        smallest = Math.min(smallest, view.getNeighborsIterator(level, position).size());
                    }
                }
                if (smallest >= 4) {
                    refined++;
                }
            } finally {
                pool.shutdown();
            }
        }
        assertTrue("only " + refined + " of " + positions.length + " builds refined the node", refined >= 4);
    }

    /**
     * Pruning alone leaves nodes unreachable at a small degree. The same graph is built twice, sequentially so both
     * builds match: with reconnection off to show the orphans exist, then on, when none may remain in any layer.
     * Parallel builds are checked too.
     */
    @Test
    public void testPruningOrphansAreReconnected() throws IOException {
        var config = io.github.jbellis.jvector.management.GraphIndexBuilderConfig.getInstance();
        boolean previous = config.isReconnectOrphans();
        try {
            for (boolean addHierarchy : new boolean[] {false, true}) {
                int orphansWithoutRepair = 0;
                for (int seed = 0; seed < 3; seed++) {
                    var ravv = MockVectorValues.fromValues(createRandomFloatVectors(2000, 8, new Random(100 + seed)));
                    String what = "hierarchy=" + addHierarchy + ", seed=" + seed;
                    config.setReconnectOrphans(false);
                    try (var builder = sequentialBuild(ravv, VectorSimilarityFunction.EUCLIDEAN, 4, addHierarchy)) {
                        orphansWithoutRepair += unreachableInAnyLayer(builder.getGraph());
                    }
                    config.setReconnectOrphans(true);
                    try (var builder = sequentialBuild(ravv, VectorSimilarityFunction.EUCLIDEAN, 4, addHierarchy)) {
                        assertReachableWithinDegree(builder.getGraph(), what);
                    }
                    try (var builder = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN),
                                                             ravv.dimension(), 4, 20, 1.2f, 1.2f, addHierarchy)) {
                        builder.build(ravv);
                        assertReachableWithinDegree(builder.getGraph(), what + ", parallel build");
                    }
                }
                assertTrue("pruning left orphans to repair (hierarchy=" + addHierarchy + ")", orphansWithoutRepair > 0);
            }
        } finally {
            config.setReconnectOrphans(previous);
        }
    }

    /**
     * Tight, far-apart clusters in 16 dimensions: pruning keeps few edges between them. After cleanup() every node
     * must be reachable, and a search for each cluster's center must land in that cluster.
     */
    @Test
    public void testSeparatedClustersAreReconnectedAndFound() throws IOException {
        int clusters = 10, perCluster = 150, dim = 16;
        var random = new Random(12);
        float[][] centers = new float[clusters][dim];
        for (var center : centers) {
            for (int d = 0; d < dim; d++) {
                center[d] = (float) (random.nextGaussian() * 20);
            }
        }
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < clusters * perCluster; i++) {
            float[] v = centers[i % clusters].clone();
            for (int d = 0; d < dim; d++) {
                v[d] += (float) (random.nextGaussian() * 0.5);
            }
            vectors.add(vts.createFloatVector(v));
        }
        var ravv = new ListRandomAccessVectorValues(vectors, dim);
        var vsf = VectorSimilarityFunction.EUCLIDEAN;
        for (boolean addHierarchy : new boolean[] {false, true}) {
            try (var builder = sequentialBuild(ravv, vsf, 6, addHierarchy)) {
                var graph = builder.getGraph();
                assertReachableWithinDegree(graph, "clusters, hierarchy=" + addHierarchy);
                for (int c = 0; c < clusters; c++) {
                    var top = GraphSearcher.search(vts.createFloatVector(centers[c]), 1, 20, ravv, vsf, graph, io.github.jbellis.jvector.util.Bits.ALL);
                    assertEquals("cluster of the node found for center " + c + " (hierarchy=" + addHierarchy + ")",
                                 c, top.getNodes()[0].node % clusters);
                }
            }
        }
    }

    /**
     * DOT_PRODUCT on unnormalized vectors can score below zero, and makes the largest vectors everyone's nearest
     * neighbors: most of this graph, and every outlier pointing away from the rest, is unreachable without the repair.
     * With it, every node must be reachable, flat and hierarchical, even though the hubs' lists fill with tree edges.
     */
    @Test
    public void testNegativeScoreOutliersAreReconnected() throws IOException {
        var random = new Random(13);
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 400; i++) {
            vectors.add(vts.createFloatVector(new float[] {10f + (float) random.nextGaussian(),
                    (float) random.nextGaussian(), (float) random.nextGaussian()}));
        }
        float[][] outliers = {{-10f, 0f, 0f}, {0f, -10f, 0f}, {0f, 0f, -10f}, {-7f, -7f, 0f}};
        int[] at = {37, 150, 281, 399}; // inserted in ascending position order, so each keeps its index
        for (int k = 0; k < outliers.length; k++) {
            vectors.add(at[k], vts.createFloatVector(outliers[k]));
        }
        var ravv = new ListRandomAccessVectorValues(vectors, 3);
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var config = io.github.jbellis.jvector.management.GraphIndexBuilderConfig.getInstance();
        boolean previous = config.isReconnectOrphans();
        try {
            for (boolean addHierarchy : new boolean[] {false, true}) {
                String what = "negative outliers, hierarchy=" + addHierarchy;
                config.setReconnectOrphans(false);
                try (var builder = sequentialBuild(ravv, vsf, 6, addHierarchy)) {
                    var graph = builder.getGraph();
                    assertTrue("unreachable without repair (" + what + ")", unreachable(graph) > 0);
                    assertTrue("an outlier unreachable without repair (" + what + ")", unreachableAmong(graph, at));
                }
                config.setReconnectOrphans(true);
                try (var builder = sequentialBuild(ravv, vsf, 6, addHierarchy)) {
                    assertReachableWithinDegree(builder.getGraph(), what);
                }
            }
        } finally {
            config.setReconnectOrphans(previous);
        }
    }

    /** Whether any of {@code nodes} is unreachable from the entry node in layer 0. */
    private static boolean unreachableAmong(GraphIndex graph, int[] nodes) throws IOException {
        var seen = reached(graph, 0);
        for (int node : nodes) {
            if (!seen.get(node)) {
                return true;
            }
        }
        return false;
    }

    private static GraphIndexBuilder sequentialBuild(RandomAccessVectorValues ravv, VectorSimilarityFunction vsf, int m, boolean addHierarchy) {
        var builder = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, vsf), ravv.dimension(), m, 20, 1.2f, 1.2f, addHierarchy);
        for (int node = 0; node < ravv.size(); node++) {
            builder.addGraphNode(node, ravv.getVector(node));
        }
        builder.cleanup();
        return builder;
    }

    private static int unreachableInAnyLayer(GraphIndex graph) throws IOException {
        int total = 0;
        for (int level = 0; level <= graph.getMaxLevel(); level++) {
            total += unreachable(graph, level);
        }
        return total;
    }

    /**
     * Cuts every in-edge from outside to a small set of nodes (node 0 among them, which is not the entry node), so
     * the set is certainly unreachable before cleanup(), then checks cleanup() reconnects all of it.
     */
    @Test
    public void testCleanupReconnectsNodesWithNoInEdges() throws IOException {
        assertEquals("reconnected", 0, cutAndCleanup());
    }

    /** With reconnection turned off, cleanup() leaves the cut nodes unreachable, as before reconnection existed. */
    @Test
    public void testCleanupWithReconnectionOff() throws IOException {
        var config = io.github.jbellis.jvector.management.GraphIndexBuilderConfig.getInstance();
        boolean previous = config.isReconnectOrphans();
        config.setReconnectOrphans(false);
        try {
            assertTrue("left unreachable", cutAndCleanup() >= 5);
        } finally {
            config.setReconnectOrphans(previous);
        }
    }

    /** The same reconnection must work whatever scores the graph is built on: full precision, PQ or ASH. */
    @Test
    public void testCleanupReconnectsWithQuantizedBuildScores() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(1000, 32, new Random(7)));
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var pq = io.github.jbellis.jvector.quantization.ProductQuantization.compute(ravv, 8, 256, false);
        var ash = io.github.jbellis.jvector.quantization.AsymmetricHashing.initialize(
                ravv, vsf, io.github.jbellis.jvector.quantization.AsymmetricHashing.ITQ, 104, 1, 2);
        var providers = new java.util.LinkedHashMap<String, BuildScoreProvider>();
        providers.put("full precision", BuildScoreProvider.randomAccessScoreProvider(ravv, vsf));
        providers.put("PQ", BuildScoreProvider.pqBuildScoreProvider(vsf, pq.encodeAll(ravv, java.util.concurrent.ForkJoinPool.commonPool())));
        providers.put("ASH", BuildScoreProvider.ashBuildScoreProvider(ash.encodeAll(ravv, java.util.concurrent.ForkJoinPool.commonPool())));
        var bq = io.github.jbellis.jvector.quantization.BinaryQuantization.compute(ravv);
        providers.put("BQ", BuildScoreProvider.bqBuildScoreProvider(vsf,
                (io.github.jbellis.jvector.quantization.BQVectors) bq.encodeAll(ravv, java.util.concurrent.ForkJoinPool.commonPool())));
        int[] reversed = java.util.stream.IntStream.range(0, ravv.size()).map(i -> ravv.size() - 1 - i).toArray();
        providers.put("full precision, ordinal map", BuildScoreProvider.randomAccessScoreProvider(ravv, reversed, vsf));
        for (boolean addHierarchy : new boolean[] {false, true}) {
            for (var e : providers.entrySet()) {
                assertEquals("reconnected (" + e.getKey() + ", hierarchy=" + addHierarchy + ")", 0,
                             cutAndCleanup(ravv, e.getValue(), addHierarchy));
            }
        }
    }

    /**
     * An upper-layer node and its layer-0 neighbors cut off on both sides in layer 0: nothing outside links in and
     * nothing inside links out. A search for one of them descends to that upper-layer node, so its layer-0 search
     * never leaves the cluster; reconnection must still link the cluster in.
     */
    @Test
    public void testCleanupReconnectsClosedClusterUnderUpperLayerNode() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(2000, 16, new Random(8)));
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 8, 30, 1.2f, 1.2f, true)) {
            for (int node = 0; node < ravv.size(); node++) {
                builder.addGraphNode(node, ravv.getVector(node));
            }
            var graph = (OnHeapGraphIndex) builder.getGraph();
            int entry = graph.entryNode().node;
            int top = -1;
            for (int node = 0; node < ravv.size() && top < 0; node++) {
                if (node != entry && graph.contains(1, node)) {
                    top = node;
                }
            }
            assertTrue("found an upper-layer node", top >= 0);
            var cluster = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
            cluster.set(top);
            for (var it = graph.getNeighborsIterator(0, top); it.hasNext(); ) {
                int neighbor = it.nextInt();
                if (neighbor != entry) {
                    cluster.set(neighbor);
                }
            }
            var outside = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
            for (int node = 0; node < ravv.size(); node++) {
                if (!cluster.get(node)) {
                    outside.set(node);
                }
            }
            for (int node = 0; node < ravv.size(); node++) {
                graph.layers[0].replaceDeletedNeighbors(node, cluster.get(node) ? outside : cluster, new NodeArray(0));
            }
            assertTrue("cluster unreachable before cleanup", unreachable(graph) >= cluster.cardinality());
            builder.cleanup();
            assertReachableWithinDegree(graph, "closed cluster under an upper-layer node");
        }
    }

    /**
     * A group cut off on both sides in a flat graph (nothing outside links in, nothing inside links out): reconnection
     * must link it in, and every group node an outside node now links to (where a search can enter the group) must
     * have a way back out, or a search that enters the group can never leave it.
     */
    @Test
    public void testReconnectedGroupHasWayOut() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(2000, 16, new Random(15)));
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 8, 30, 1.2f, 1.2f, false)) {
            for (int node = 0; node < ravv.size(); node++) {
                builder.addGraphNode(node, ravv.getVector(node));
            }
            var graph = (OnHeapGraphIndex) builder.getGraph();
            int entry = graph.entryNode().node;
            int center = entry == 0 ? 1 : 0;
            var group = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
            group.set(center);
            for (var it = graph.getNeighborsIterator(0, center); it.hasNext(); ) {
                int neighbor = it.nextInt();
                if (neighbor != entry) {
                    group.set(neighbor);
                }
            }
            var outside = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
            for (int node = 0; node < ravv.size(); node++) {
                if (!group.get(node)) {
                    outside.set(node);
                }
            }
            for (int node = 0; node < ravv.size(); node++) {
                graph.layers[0].replaceDeletedNeighbors(node, group.get(node) ? outside : group, new NodeArray(0));
            }
            assertTrue("group unreachable before cleanup", unreachable(graph) >= group.cardinality());
            builder.cleanup();
            assertReachableWithinDegree(graph, "group cut off on both sides");
            var entered = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
            for (int node = 0; node < ravv.size(); node++) {
                if (outside.get(node)) {
                    for (var it = graph.getNeighborsIterator(0, node); it.hasNext(); ) {
                        int next = it.nextInt();
                        if (group.get(next)) {
                            entered.set(next);
                        }
                    }
                }
            }
            assertTrue("outside nodes link into the group", entered.cardinality() > 0);
            for (int node = 0; node < ravv.size(); node++) {
                if (entered.get(node)) {
                    assertTrue("group node " + node + ", linked from outside, has a way out", reachesAny(graph, node, outside));
                }
            }
        }
    }

    /**
     * A build score provider may hand a thread one diversity score function and repoint it on the thread's next call
     * (PQ build scores do). Reconnection must never hold two at once: the same graph, cut the same way, must come out
     * of cleanup() identical whether its diversity functions are reused or not.
     */
    @Test
    public void testReconnectionWithReusedDiversityFunctions() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(2000, 16, new Random(16)));
        var exact = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        for (boolean addHierarchy : new boolean[] {false, true}) {
            OnHeapGraphIndex expected = cutClusterAndCleanup(ravv, exact, addHierarchy);
            OnHeapGraphIndex actual = cutClusterAndCleanup(ravv, new ReusingDiversityFunctions(exact), addHierarchy);
            assertTrue("repair ran (hierarchy=" + addHierarchy + ")", unreachableInAnyLayer(expected) == 0);
            assertGraphEquals(expected, actual);
        }
    }

    /**
     * Sequential build, then a group around a non-entry node cut off on both sides in layer 0, then cleanup(). One
     * thread does all of it, so the same inputs always give the same graph (cleanup's refinement is otherwise parallel).
     */
    private static OnHeapGraphIndex cutClusterAndCleanup(RandomAccessVectorValues ravv, BuildScoreProvider bsp, boolean addHierarchy)
            throws IOException {
        var oneThread = new ForkJoinPool(1);
        var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 8, 30, 1.2f, 1.2f, addHierarchy, true, oneThread, oneThread);
        for (int node = 0; node < ravv.size(); node++) {
            builder.addGraphNode(node, ravv.getVector(node));
        }
        var graph = (OnHeapGraphIndex) builder.getGraph();
        int entry = graph.entryNode().node;
        int center = entry == 0 ? 1 : 0;
        var group = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
        group.set(center);
        for (var it = graph.getNeighborsIterator(0, center); it.hasNext(); ) {
            int neighbor = it.nextInt();
            if (neighbor != entry) {
                group.set(neighbor);
            }
        }
        var outside = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
        for (int node = 0; node < ravv.size(); node++) {
            if (!group.get(node)) {
                outside.set(node);
            }
        }
        for (int node = 0; node < ravv.size(); node++) {
            graph.layers[0].replaceDeletedNeighbors(node, group.get(node) ? outside : group, new NodeArray(0));
        }
        builder.cleanup();
        oneThread.shutdown();
        return graph;
    }

    /** Delegates to another provider, but gives each thread one diversity score function that each call repoints. */
    private static final class ReusingDiversityFunctions implements BuildScoreProvider {
        private final BuildScoreProvider delegate;
        private final ThreadLocal<Repointed> function = ThreadLocal.withInitial(Repointed::new);

        ReusingDiversityFunctions(BuildScoreProvider delegate) {
            this.delegate = delegate;
        }

        private final class Repointed implements ScoreFunction.ExactScoreFunction {
            int node;

            @Override
            public float similarityTo(int other) {
                return delegate.diversityScoreFunctionFor(node).similarityTo(other);
            }
        }

        @Override
        public ScoreFunction diversityScoreFunctionFor(int node1) {
            var f = function.get();
            f.node = node1;
            return f;
        }

        @Override
        public boolean isExact() {
            return delegate.isExact();
        }

        @Override
        public VectorFloat<?> approximateCentroid() {
            return delegate.approximateCentroid();
        }

        @Override
        public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
            return delegate.searchProviderFor(vector);
        }

        @Override
        public SearchScoreProvider searchProviderFor(int node1) {
            return delegate.searchProviderFor(node1);
        }

        @Override
        public SearchScoreProvider diversityProviderFor(int node1) {
            return delegate.diversityProviderFor(node1);
        }

        @Override
        public void beginDiversityPrune() {
            delegate.beginDiversityPrune();
        }
    }

    /** Whether a walk in layer 0 from {@code start} reaches any node of {@code targets}. */
    private static boolean reachesAny(OnHeapGraphIndex graph, int start, io.github.jbellis.jvector.util.FixedBitSet targets) {
        var seen = new java.util.BitSet();
        var stack = new java.util.ArrayDeque<Integer>();
        seen.set(start);
        stack.push(start);
        while (!stack.isEmpty()) {
            for (var it = graph.getNeighborsIterator(0, stack.pop()); it.hasNext(); ) {
                int next = it.nextInt();
                if (targets.get(next)) {
                    return true;
                }
                if (!seen.get(next)) {
                    seen.set(next);
                    stack.push(next);
                }
            }
        }
        return false;
    }

    /** Cutting every in-edge to some upper-layer nodes in layer 1 leaves them unreachable there; cleanup() must reconnect them. */
    @Test
    public void testCleanupReconnectsUpperLayer() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(3000, 16, new Random(9)));
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 8, 30, 1.2f, 1.2f, true)) {
            for (int node = 0; node < ravv.size(); node++) {
                builder.addGraphNode(node, ravv.getVector(node));
            }
            var graph = (OnHeapGraphIndex) builder.getGraph();
            assertTrue("has a layer 1", graph.getMaxLevel() >= 1 && graph.size(1) > 10);
            int entry = graph.entryNode().node;
            var cut = new io.github.jbellis.jvector.util.FixedBitSet(ravv.size());
            for (var it = graph.getNodes(1); it.hasNext() && cut.cardinality() < 3; ) {
                int node = it.nextInt();
                if (node != entry) {
                    cut.set(node);
                }
            }
            for (var it = graph.getNodes(1); it.hasNext(); ) {
                int node = it.nextInt();
                if (!cut.get(node)) {
                    graph.layers[1].replaceDeletedNeighbors(node, cut, new NodeArray(0));
                }
            }
            assertTrue("cut nodes unreachable in layer 1 before cleanup", unreachable(graph, 1) >= 3);
            builder.cleanup();
            assertReachableWithinDegree(graph, "layer-1 cut");
        }
    }

    /** Graphs built on int8 byte vectors, flat and hierarchical, are reconnected the same way. */
    @Test
    public void testCleanupReconnectsByteVectorGraphs() throws IOException {
        var random = new Random(14);
        var bytes = new ArrayList<io.github.jbellis.jvector.vector.types.ByteSequence<?>>();
        for (int i = 0; i < 1000; i++) {
            byte[] b = new byte[32];
            random.nextBytes(b);
            bytes.add(vts.createByteSequence(b));
        }
        var rabvv = new ListRandomAccessByteVectorValues(bytes, 32);
        var bsp = BuildScoreProvider.byteVectorScoreProvider(rabvv, io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction.EUCLIDEAN);
        for (boolean addHierarchy : new boolean[] {false, true}) {
            try (var builder = new GraphIndexBuilder(bsp, 32, 8, 30, 1.2f, 1.2f, addHierarchy)) {
                for (int node = rabvv.size() - 1; node >= 0; node--) {
                    builder.addGraphNode(node, rabvv.getVector(node));
                }
                assertEquals("reconnected (int8, hierarchy=" + addHierarchy + ")", 0, cutAndCleanup(builder, rabvv.size()));
            }
        }
    }

    /** A build that starts on full precision and switches to PQ part way (rescore) is reconnected on the PQ scores. */
    @Test
    public void testCleanupReconnectsAfterRescore() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(1000, 32, new Random(15)));
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var pq = io.github.jbellis.jvector.quantization.ProductQuantization.compute(ravv, 8, 256, false);
        var pqBsp = BuildScoreProvider.pqBuildScoreProvider(vsf, pq.encodeAll(ravv, java.util.concurrent.ForkJoinPool.commonPool()));
        for (boolean addHierarchy : new boolean[] {false, true}) {
            try (var first = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, vsf), 32, 8, 30, 1.2f, 1.2f, addHierarchy)) {
                for (int node = ravv.size() - 1; node >= ravv.size() / 2; node--) {
                    first.addGraphNode(node, ravv.getVector(node));
                }
                try (var builder = GraphIndexBuilder.rescore(first, pqBsp)) {
                    for (int node = ravv.size() / 2 - 1; node >= 0; node--) {
                        builder.addGraphNode(node, ravv.getVector(node));
                    }
                    assertEquals("reconnected (rescored to PQ, hierarchy=" + addHierarchy + ")", 0, cutAndCleanup(builder, ravv.size()));
                }
            }
        }
    }

    /**
     * Each node of a region holding over half of a flat graph is cut off, so the repair links many orphans near one
     * another: the searches repeated for later orphans find enough newly reached nodes that their link choices are
     * made across the pool. Every node must end up reachable within the degree.
     */
    @Test
    public void testOrphansSearchingAgainChooseLinksInParallel() throws IOException {
        try (var builder = cutRegionGraph(io.github.jbellis.jvector.util.PhysicalCoreExecutor.pool(),
                                           ForkJoinPool.commonPool())) {
            builder.cleanup();
            assertReachableWithinDegree(builder.getGraph(), "cut region");
        }
    }

    /**
     * The repair makes link choices alongside its parallel searches and uses each one only while it is still the
     * choice it would make as the edge is added. Repaired on one thread both ways, the cut region graph must come out
     * the same. Its vectors have small integer components, so every score is exact on any vectorization provider and
     * JIT tier.
     */
    @Test
    public void testLinkChoicesMadeAheadMatchChoicesMadeWhenLinking() throws IOException {
        var pool = new ForkJoinPool(1);
        try (var ahead = cutRegionGraph(pool, pool); var atLink = cutRegionGraph(pool, pool)) {
            assertGraphEquals(ahead.getGraph(), atLink.getGraph());
            atLink.reuseLinkChoices = false;
            ahead.cleanup();
            atLink.cleanup();
            assertReachableWithinDegree(ahead.getGraph(), "link choices made ahead");
            assertGraphEquals(ahead.getGraph(), atLink.getGraph());
        } finally {
            pool.shutdown();
        }
    }

    /**
     * A flat graph of degree 32 on 2,000 vectors with integer components from -4 to 4, built one node at a time, with
     * every in-edge cut to each node (but the entry node) whose first component is 0 or less: about 55% of the nodes,
     * each now unreachable on its own.
     */
    private static GraphIndexBuilder cutRegionGraph(ForkJoinPool simdExecutor, ForkJoinPool parallelExecutor) {
        int size = 2000, dimension = 16;
        var random = new Random(1);
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < size; i++) {
            float[] v = new float[dimension];
            for (int d = 0; d < dimension; d++) {
                v[d] = random.nextInt(9) - 4;
            }
            vectors.add(vts.createFloatVector(v));
        }
        var ravv = new ListRandomAccessVectorValues(vectors, dimension);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        var builder = new GraphIndexBuilder(bsp, dimension, 32, 100, 1.2f, 1.2f, false, true, simdExecutor,
                                            parallelExecutor);
        for (int node = 0; node < size; node++) {
            builder.addGraphNode(node, ravv.getVector(node));
        }
        var graph = (OnHeapGraphIndex) builder.getGraph();
        int entry = graph.entryNode().node;
        var cut = new io.github.jbellis.jvector.util.FixedBitSet(size);
        for (int node = 0; node < size; node++) {
            if (node != entry && ravv.getVector(node).get(0) <= 0) {
                cut.set(node);
            }
        }
        for (int node = 0; node < size; node++) {
            graph.layers[0].replaceDeletedNeighbors(node, cut, new NodeArray(0));
        }
        return builder;
    }

    private static int cutAndCleanup() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(500, 16, new Random(3)));
        return cutAndCleanup(ravv, BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN), false);
    }

    /** Builds a graph, cuts every in-edge to 5 nodes (node 0 among them), runs cleanup(), returns unreachable nodes. */
    private static int cutAndCleanup(RandomAccessVectorValues ravv, BuildScoreProvider bsp, boolean addHierarchy) throws IOException {
        try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 8, 30, 1.2f, 1.2f, addHierarchy)) {
            for (int node = ravv.size() - 1; node >= 0; node--) { // last id first, so the entry node is not 0
                builder.addGraphNode(node, bsp.searchProviderFor(node));
            }
            return cutAndCleanup(builder, ravv.size());
        }
    }

    /** Cuts every in-edge to 5 nodes (node 0 among them) of a built graph, runs cleanup(), returns unreachable nodes. */
    private static int cutAndCleanup(GraphIndexBuilder builder, int size) throws IOException {
        var graph = (OnHeapGraphIndex) builder.getGraph();
        int entry = graph.entryNode().node;
        var cut = new io.github.jbellis.jvector.util.FixedBitSet(size);
        for (int node = 0; cut.cardinality() < 5; node++) {
            if (node != entry) {
                cut.set(node);
            }
        }
        assertTrue("node 0 is cut", cut.get(0) && entry != 0);
        for (int node = 0; node < size; node++) {
            if (!cut.get(node)) {
                graph.layers[0].replaceDeletedNeighbors(node, cut, new NodeArray(0));
            }
        }
        assertTrue("cut nodes unreachable before cleanup", unreachable(graph) >= 5); // can strand more
        builder.cleanup();
        int left = unreachable(graph);
        if (left == 0) {
            assertReachableWithinDegree(graph, "cut nodes");
        }
        return left;
    }

    /** Deleting nodes and running cleanup() again, round after round, must keep every live node reachable. */
    @Test
    public void testCleanupKeepsNodesReachableThroughDeletes() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(800, 16, new Random(4)));
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        var random = new Random(5);
        try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 6, 20, 1.2f, 1.2f, false)) {
            builder.build(ravv);
            for (int round = 0; round < 3; round++) {
                for (int node = 0; node < ravv.size(); node++) {
                    if (builder.getGraph().containsNode(node) && random.nextInt(5) == 0) {
                        builder.markNodeDeleted(node);
                    }
                }
                builder.cleanup();
                assertReachableWithinDegree(builder.getGraph(), "after delete round " + round);
            }
        }
    }

    /** A one-node graph has nothing to reconnect. */
    @Test
    public void testCleanupSingleNode() throws IOException {
        var ravv = MockVectorValues.fromValues(createRandomFloatVectors(1, 8, new Random(6)));
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        try (var builder = new GraphIndexBuilder(bsp, ravv.dimension(), 8, 16, 1.2f, 1.2f, false)) {
            builder.addGraphNode(0, ravv.getVector(0));
            builder.cleanup();
            assertReachableWithinDegree(builder.getGraph(), "one node");
        }
    }

    private static int unreachable(GraphIndex graph) throws IOException {
        return unreachable(graph, 0);
    }

    private static int unreachable(GraphIndex graph, int level) throws IOException {
        return graph.size(level) - reached(graph, level).cardinality();
    }

    /** The nodes reachable from the entry node in {@code level}, by a plain depth-first walk. */
    private static java.util.BitSet reached(GraphIndex graph, int level) throws IOException {
        try (var view = graph.getView()) {
            var seen = new java.util.BitSet(view.getIdUpperBound());
            var stack = new java.util.ArrayDeque<Integer>();
            seen.set(view.entryNode().node);
            stack.push(view.entryNode().node);
            while (!stack.isEmpty()) {
                for (var it = view.getNeighborsIterator(level, stack.pop()); it.hasNext(); ) {
                    int neighbor = it.nextInt();
                    if (!seen.get(neighbor)) {
                        seen.set(neighbor);
                        stack.push(neighbor);
                    }
                }
            }
            return seen;
        }
    }

    /** Every layer: no node unreachable from the entry node, and no list above that layer's degree. */
    private static void assertReachableWithinDegree(GraphIndex graph, String what) throws IOException {
        for (int level = 0; level <= graph.getMaxLevel(); level++) {
            assertEquals("unreachable nodes in layer " + level + " (" + what + ")", 0, unreachable(graph, level));
            try (var view = graph.getView()) {
                for (var it = graph.getNodes(level); it.hasNext(); ) {
                    int node = it.nextInt();
                    assertTrue("degree of " + node + " in layer " + level + " (" + what + ")",
                               view.getNeighborsIterator(level, node).size() <= graph.getDegree(level));
                }
            }
        }
    }
}
