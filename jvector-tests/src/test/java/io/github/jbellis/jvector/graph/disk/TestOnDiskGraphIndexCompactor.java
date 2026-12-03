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
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.disk.ReaderSupplier;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.example.util.AccuracyMetrics;
import io.github.jbellis.jvector.graph.*;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.BoundedLongHeap;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.IntFunction;

import static io.github.jbellis.jvector.TestUtil.createRandomVectors;
import static io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer.UNWEIGHTED;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.assertFalse;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestOnDiskGraphIndexCompactor extends RandomizedTest {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private ImmutableGraphIndex golden;
    private Path testDirectory;
    List<VectorFloat<?>> allVecs = new ArrayList<>();
    int dimension = 32;
    int numVectorsPerGraph = 256;
    int numSources = 3;
    int numQueries = 20;
    VectorSimilarityFunction similarityFunction = VectorSimilarityFunction.COSINE;
    RandomAccessVectorValues allravv;
    private final ForkJoinPool simdExecutor = ForkJoinPool.commonPool();
    private final ForkJoinPool parallelExecutor = ForkJoinPool.commonPool();

    @Before
    public void setup() throws IOException {
        testDirectory = Files.createTempDirectory("jvector_test");
        buildFusedPQ();
        buildGoldenPQ();
    }

    /**
     * Builds source graphs with FusedPQ feature enabled.
     * Uses random vectors with COSINE similarity.
     */
    void buildFusedPQ() throws IOException {
        for(int i = 0; i < numSources; ++i) {
            List<VectorFloat<?>> vecs = createRandomVectors(numVectorsPerGraph, dimension);

            RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(vecs, dimension);
            ProductQuantization pq = ProductQuantization.compute(ravv, 8, 256, true, UNWEIGHTED, simdExecutor, parallelExecutor);
            PQVectors pqv = (PQVectors) pq.encodeAll(ravv, simdExecutor);
            var bsp = BuildScoreProvider.pqBuildScoreProvider(similarityFunction, pqv);
            var builder = new GraphIndexBuilder(bsp, dimension, 16, 100, 1.2f, 1.2f, false, true, simdExecutor, parallelExecutor);
            var graph = builder.getGraph();

            var outputPath = testDirectory.resolve("test_graph_" + i);
            Map<FeatureId, IntFunction<Feature.State>> writeSuppliers = new EnumMap<>(FeatureId.class);
            writeSuppliers.put(FeatureId.INLINE_VECTORS, ordinal -> new InlineVectors.State(ravv.getVector(ordinal)));

            var identityMapper = new OrdinalMapper.IdentityMapper(ravv.size() - 1);
            var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, outputPath);
            writerBuilder.withMapper(identityMapper);
            writerBuilder.with(new InlineVectors(dimension));
            writerBuilder.with(new FusedPQ(graph.maxDegree(), pq));
            var writer = writerBuilder.build();

            for (var node = 0; node < ravv.size(); node++) {
                var stateMap = new EnumMap<FeatureId, Feature.State>(FeatureId.class);
                stateMap.put(FeatureId.INLINE_VECTORS, writeSuppliers.get(FeatureId.INLINE_VECTORS).apply(node));
                writer.writeInline(node, stateMap);
                builder.addGraphNode(node, ravv.getVector(node));
            }
            builder.cleanup();

            writeSuppliers.put(FeatureId.FUSED_PQ, ordinal -> new FusedPQ.State(graph.getView(), pqv, ordinal));
            writer.write(writeSuppliers);
            allVecs.addAll(vecs);
        }
    }

    /**
     * Builds the golden graph from all vectors combined.
     * This represents the ideal case of building from scratch.
     */
    void buildGoldenPQ() throws IOException {
        allravv = new ListRandomAccessVectorValues(allVecs, dimension);

        ProductQuantization pq = ProductQuantization.compute(allravv, 8, 256, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv = (PQVectors) pq.encodeAll(allravv, simdExecutor);
        var bsp = BuildScoreProvider.pqBuildScoreProvider(similarityFunction, pqv);
        var builder = new GraphIndexBuilder(bsp, dimension, 16, 100, 1.2f, 1.2f, false, true, simdExecutor, parallelExecutor);
        for (var i = 0; i < allravv.size(); i++) {
            builder.addGraphNode(i, allravv.getVector(i));
        }
        builder.cleanup();
        golden = builder.getGraph();
    }
    List<SearchResult> searchFromAll(List<VectorFloat<?>> queries, int topK) {
        List<SearchResult> srs = new ArrayList<>();
        try (GraphSearcher searcher = new GraphSearcher(golden)) {
            for(VectorFloat<?> q: queries) {
                var row = new ArrayList<Integer>();
                SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(q, similarityFunction, allravv);
                SearchResult sr = searcher.search(ssp, topK, Bits.ALL);
                srs.add(sr);
            }
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
        return srs;
    }
    List<List<Integer>> buildGT(List<VectorFloat<?>> queries, int topK) {
        List<List<Integer>> rows = new ArrayList<>();

        for(int i = 0; i < queries.size(); ++i) {
            NodeQueue expected = new NodeQueue(new BoundedLongHeap(topK), NodeQueue.Order.MIN_HEAP);
            for (int j = 0; j < allVecs.size(); j++) {
                expected.push(j, similarityFunction.compare(queries.get(i), allVecs.get(j)));
            }

            var row = new ArrayList<Integer>();
            for(int k = 0; k < topK; ++k) {
                row.add(expected.pop());
            }
            rows.add(row);
        }
        return rows;
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    /**
     * Builds a small source graph with InlineVectors only (no FusedPQ), using exact scoring.
     * Returns the path to the written graph file.
     */
    private Path buildSimpleSourceGraph(List<VectorFloat<?>> vecs, int dim, VectorSimilarityFunction vsf, String name) throws IOException {
        return buildSimpleSourceGraph(vecs, dim, vsf, name, false);
    }

    private Path buildSimpleSourceGraph(List<VectorFloat<?>> vecs, int dim, VectorSimilarityFunction vsf, String name,
                                        boolean addHierarchy) throws IOException {
        RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(vecs, dim);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
        var builder = new GraphIndexBuilder(bsp, dim, 4, 20, 1.2f, 1.2f, addHierarchy, true,
                                            simdExecutor, parallelExecutor);
        for (int i = 0; i < vecs.size(); i++) {
            builder.addGraphNode(i, vecs.get(i));
        }
        builder.cleanup();
        var graph = builder.getGraph();

        var outputPath = testDirectory.resolve(name);
        var identityMapper = new OrdinalMapper.IdentityMapper(vecs.size() - 1);
        var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, outputPath);
        writerBuilder.withMapper(identityMapper);
        writerBuilder.with(new InlineVectors(dim));
        var writer = writerBuilder.build();

        Map<FeatureId, IntFunction<Feature.State>> writeSuppliers = new EnumMap<>(FeatureId.class);
        writeSuppliers.put(FeatureId.INLINE_VECTORS, ordinal -> new InlineVectors.State(ravv.getVector(ordinal)));

        for (int node = 0; node < vecs.size(); node++) {
            var stateMap = new EnumMap<FeatureId, Feature.State>(FeatureId.class);
            stateMap.put(FeatureId.INLINE_VECTORS, writeSuppliers.get(FeatureId.INLINE_VECTORS).apply(node));
            writer.writeInline(node, stateMap);
        }
        writer.write(writeSuppliers);
        return outputPath;
    }

    /** Creates a vector of the given dimension with value at index {@code hot} set to {@code val}, rest 0. */
    private VectorFloat<?> makeVec(int dim, int hot, float val) {
        VectorFloat<?> v = vectorTypeSupport.createFloatVector(dim);
        for (int d = 0; d < dim; d++) {
            v.set(d, d == hot ? val : 0.0f);
        }
        return v;
    }

    private void assertVecEquals(VectorFloat<?> expected, VectorFloat<?> actual, int ordinal) {
        int dim = expected.length();
        assertEquals("dimension mismatch at ordinal " + ordinal, dim, actual.length());
        for (int d = 0; d < dim; d++) {
            assertEquals(String.format("vector[%d] dim %d mismatch", ordinal, d), expected.get(d), actual.get(d), 0.0f);
        }
    }

    /**
     * Tests that vectors are stored exactly at the expected global ordinals after compaction.
     * Uses two small sources with simple, known float values and identity mapping.
     */
    @Test
    public void testExactVectorValuesAfterCompaction() throws Exception {
        int dim = 4;
        int n = 6; // nodes per source
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        // Source 0: vectors with first dim varying by index
        List<VectorFloat<?>> vecs0 = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs0.add(makeVec(dim, 0, (float)(i + 1)));
        }
        // Source 1: vectors with second dim varying by index
        List<VectorFloat<?>> vecs1 = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs1.add(makeVec(dim, 1, (float)(i + 10)));
        }

        Path path0 = buildSimpleSourceGraph(vecs0, dim, vsf, "simple_src_0");
        Path path1 = buildSimpleSourceGraph(vecs1, dim, vsf, "simple_src_1");

        ReaderSupplier rs0 = ReaderSupplierFactory.open(path0);
        ReaderSupplier rs1 = ReaderSupplierFactory.open(path1);
        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(rs0);
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(rs1);

        FixedBitSet live0 = new FixedBitSet(n);
        live0.set(0, n);
        FixedBitSet live1 = new FixedBitSet(n);
        live1.set(0, n);

        var compactor = new OnDiskGraphIndexCompactor(
                List.of(g0, g1),
                List.of(live0, live1),
                vsf, null);

        Path outPath = testDirectory.resolve("simple_compact_out");
        compactor.compact(outPath);

        ReaderSupplier rsOut = ReaderSupplierFactory.open(outPath);
        OnDiskGraphIndex compacted = OnDiskGraphIndex.load(rsOut);
        assertEquals(2 * n, compacted.size(0));

        // The compacted header stores the largest length of the vectors it holds, for adaptive dot-product stopping.
        float maxLength = 0;
        for (var v : vecs0) maxLength = Math.max(maxLength, (float) Math.sqrt(io.github.jbellis.jvector.vector.VectorUtil.dotProduct(v, v)));
        for (var v : vecs1) maxLength = Math.max(maxLength, (float) Math.sqrt(io.github.jbellis.jvector.vector.VectorUtil.dotProduct(v, v)));
        var inline = (io.github.jbellis.jvector.graph.disk.feature.InlineVectors)
                compacted.getFeatures().get(io.github.jbellis.jvector.graph.disk.feature.FeatureId.INLINE_VECTORS);
        assertEquals(maxLength, inline.maxVectorNorm(), maxLength * 1e-6f);

        var view = compacted.getView();
        VectorFloat<?> buf = vectorTypeSupport.createFloatVector(dim);

        // Source 0 vectors must be at ordinals 0..n-1
        for (int i = 0; i < n; i++) {
            view.getVectorInto(i, buf, 0);
            assertVecEquals(vecs0.get(i), buf, i);
        }
        // Source 1 vectors must be at ordinals n..2n-1
        for (int i = 0; i < n; i++) {
            view.getVectorInto(n + i, buf, 0);
            assertVecEquals(vecs1.get(i), buf, n + i);
        }
    }

    /**
     * Tests that only live vectors appear after compaction, placed at the correct remapped ordinals.
     * Deletes every other node from each source and verifies the compacted output exactly.
     */
    @Test
    public void testExactVectorValuesWithDeletions() throws Exception {
        int dim = 4;
        int n = 8; // nodes per source
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        // Source 0: vectors [1,0,0,0] through [8,0,0,0]
        List<VectorFloat<?>> vecs0 = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs0.add(makeVec(dim, 0, (float)(i + 1)));
        }
        // Source 1: vectors [0,10,0,0] through [0,170,0,0]
        List<VectorFloat<?>> vecs1 = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs1.add(makeVec(dim, 1, (float)((i + 1) * 10)));
        }

        Path path0 = buildSimpleSourceGraph(vecs0, dim, vsf, "del_src_0");
        Path path1 = buildSimpleSourceGraph(vecs1, dim, vsf, "del_src_1");

        ReaderSupplier rs0 = ReaderSupplierFactory.open(path0);
        ReaderSupplier rs1 = ReaderSupplierFactory.open(path1);
        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(rs0);
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(rs1);

        // Keep only even-indexed nodes (0, 2, 4, 6) in both sources
        FixedBitSet live0 = new FixedBitSet(n);
        FixedBitSet live1 = new FixedBitSet(n);
        for (int i = 0; i < n; i += 2) {
            live0.set(i);
            live1.set(i);
        }
        int expectedTotal = live0.cardinality() + live1.cardinality();

        var compactor = new OnDiskGraphIndexCompactor(
                List.of(g0, g1),
                List.of(live0, live1),
                vsf, null);

        Path outPath = testDirectory.resolve("del_compact_out");
        compactor.compact(outPath);

        ReaderSupplier rsOut = ReaderSupplierFactory.open(outPath);
        OnDiskGraphIndex compacted = OnDiskGraphIndex.load(rsOut);
        assertEquals(expectedTotal, compacted.size(0));

        var view = compacted.getView();
        VectorFloat<?> buf = vectorTypeSupport.createFloatVector(dim);

        // Verify source 0 live nodes at their mapped ordinals
        for (int i = 0; i < n; i++) {
            if (i % 2 == 0) {
                int ord = compactor.ordinalMappers().get(0).oldToNew(i);
                view.getVectorInto(ord, buf, 0);
                assertVecEquals(vecs0.get(i), buf, ord);
            }
        }
        // Verify source 1 live nodes at their mapped ordinals
        for (int i = 0; i < n; i++) {
            if (i % 2 == 0) {
                int ord = compactor.ordinalMappers().get(1).oldToNew(i);
                view.getVectorInto(ord, buf, 0);
                assertVecEquals(vecs1.get(i), buf, ord);
            }
        }
    }

    /**
     * Tests that every vector ends up at the ordinal the compactor assigned it, read back through
     * {@link OnDiskGraphIndexCompactor#ordinalMappers()}. Verifies exact vector values at every position.
     */
    @Test
    public void testExactVectorValuesAtAssignedOrdinals() throws Exception {
        int dim = 4;
        int n = 6;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        List<VectorFloat<?>> vecs0 = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs0.add(makeVec(dim, 2, (float)(i + 1)));
        }
        List<VectorFloat<?>> vecs1 = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs1.add(makeVec(dim, 3, (float)(i + 100)));
        }

        Path path0 = buildSimpleSourceGraph(vecs0, dim, vsf, "remap_src_0");
        Path path1 = buildSimpleSourceGraph(vecs1, dim, vsf, "remap_src_1");

        ReaderSupplier rs0 = ReaderSupplierFactory.open(path0);
        ReaderSupplier rs1 = ReaderSupplierFactory.open(path1);
        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(rs0);
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(rs1);

        FixedBitSet live0 = new FixedBitSet(n);
        live0.set(0, n);
        FixedBitSet live1 = new FixedBitSet(n);
        live1.set(0, n);

        var compactor = new OnDiskGraphIndexCompactor(
                List.of(g0, g1),
                List.of(live0, live1),
                vsf, null);

        Path outPath = testDirectory.resolve("remap_compact_out");
        compactor.compact(outPath);

        ReaderSupplier rsOut = ReaderSupplierFactory.open(outPath);
        OnDiskGraphIndex compacted = OnDiskGraphIndex.load(rsOut);
        assertEquals(2 * n, compacted.size(0));

        var view = compacted.getView();
        VectorFloat<?> buf = vectorTypeSupport.createFloatVector(dim);

        for (int i = 0; i < n; i++) {
            int ord = compactor.ordinalMappers().get(0).oldToNew(i);
            view.getVectorInto(ord, buf, 0);
            assertVecEquals(vecs0.get(i), buf, ord);
        }
        for (int i = 0; i < n; i++) {
            int ord = compactor.ordinalMappers().get(1).oldToNew(i);
            view.getVectorInto(ord, buf, 0);
            assertVecEquals(vecs1.get(i), buf, ord);
        }
    }

    /**
     * Tests basic compaction: merging multiple graphs without deletions.
     * Verifies that compacted graph recall is comparable to golden graph.
     */
    @Test
    public void testCompact() throws Exception {
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> liveNodes = new ArrayList<>();

        // Load all source graphs
        for(int i = 0; i < numSources; ++i) {
            var outputPath = testDirectory.resolve("test_graph_" + i);
            rss.add(ReaderSupplierFactory.open(outputPath.toAbsolutePath()));
            var onDiskGraph = OnDiskGraphIndex.load(rss.get(i));
            graphs.add(onDiskGraph);
        }

        // all nodes live
        for (int n = 0; n < numSources; n++) {
            var lives = new FixedBitSet(numVectorsPerGraph);
            lives.set(0, numVectorsPerGraph);
            liveNodes.add(lives);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, liveNodes, similarityFunction, null);
        int topK = 10;

        // Select query vectors from the dataset
        var outputPath = testDirectory.resolve("test_compact_graph_");
        List<VectorFloat<?>> queries = new ArrayList<>();
        for(int i = 0; i < numQueries; ++i) {
            queries.add(allVecs.get(randomIntBetween(0, allVecs.size() - 1)));
        }

        // Get golden results and ground truth
        List<SearchResult> goldenResults = searchFromAll(queries, topK);
        List<List<Integer>> groundTruth = buildGT(queries, topK);

        // Compact and test
        compactor.compact(outputPath);

        ReaderSupplier rs = ReaderSupplierFactory.open(outputPath);
        var compactGraph = OnDiskGraphIndex.load(rs);

        // Verify basic properties
        assertEquals("Compacted graph should have all nodes", numSources * numVectorsPerGraph, compactGraph.size(0));

        // Output ordinals are the compactor's: score the search against the output's own vector
        // order and translate hits back to dataset ids before comparing with ground truth.
        var effective = compactor.ordinalMappers();
        int[] newToDataset = new int[compactGraph.size(0)];
        for (int sIdx = 0; sIdx < numSources; sIdx++) {
            for (int i = 0; i < numVectorsPerGraph; i++) {
                newToDataset[effective.get(sIdx).oldToNew(i)] = sIdx * numVectorsPerGraph + i;
            }
        }
        List<VectorFloat<?>> reordered = new ArrayList<>(newToDataset.length);
        for (int ord = 0; ord < newToDataset.length; ord++) reordered.add(allVecs.get(newToDataset[ord]));
        var reorderedRavv = new ListRandomAccessVectorValues(reordered, dimension);
        GraphSearcher searcher = new GraphSearcher(compactGraph);
        int compactHits = 0;
        for (int qi = 0; qi < queries.size(); qi++) {
            SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(queries.get(qi), similarityFunction, reorderedRavv);
            for (var ns : searcher.search(ssp, topK, Bits.ALL).getNodes()) {
                if (groundTruth.get(qi).contains(newToDataset[ns.node])) compactHits++;
            }
        }
        double goldenRecall = AccuracyMetrics.recallFromSearchResults(groundTruth, goldenResults, topK, topK);
        double compactRecall = (double) compactHits / (queries.size() * topK);

        System.out.printf("Golden (built from scratch) Recall: %.4f%n", goldenRecall);
        System.out.printf("Compacted Recall: %.4f%n", compactRecall);
        System.out.printf("Recall difference: %.4f%n", Math.abs(goldenRecall - compactRecall));

        // For random vectors with COSINE, both golden and compact should have similar recall
        // The key is that they're comparable to each other, showing compaction preserves graph quality
        double recallDifference = Math.abs(goldenRecall - compactRecall);
        assertTrue(String.format("Compacted recall (%.4f) should be comparable to golden recall (%.4f), difference: %.4f",
                                compactRecall, goldenRecall, recallDifference),
                  recallDifference < 0.2); // Allow up to 20% difference for random vectors

        // Verify both are reasonable (not completely broken)
        assertTrue(String.format("Golden recall should be at least 0.2, got %.4f", goldenRecall),
                  goldenRecall >= 0.2);
        assertTrue(String.format("Compacted recall should be at least 0.2, got %.4f", compactRecall),
                  compactRecall >= 0.2);

        searcher.close();
    }

    /**
     * Compaction with compactor-assigned ordinals: verifies the effective mapping is
     * a bijection with a working newToOld round-trip, and that search recall over the reordered
     * graph (results translated back through ordinalMappers) matches the golden build.
     */
    @Test
    public void testCompactWithReassignedOrdinals() throws Exception {
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> liveNodes = new ArrayList<>();

        for (int i = 0; i < numSources; ++i) {
            var sourcePath = testDirectory.resolve("test_graph_" + i);
            rss.add(ReaderSupplierFactory.open(sourcePath.toAbsolutePath()));
            graphs.add(OnDiskGraphIndex.load(rss.get(i)));
        }
        for (int n = 0; n < numSources; n++) {
            var lives = new FixedBitSet(numVectorsPerGraph);
            lives.set(0, numVectorsPerGraph);
            liveNodes.add(lives);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, liveNodes, similarityFunction, null);
        int topK = 10;

        var outputPath = testDirectory.resolve("test_compact_simord_graph");
        List<VectorFloat<?>> queries = new ArrayList<>();
        for (int i = 0; i < numQueries; ++i) {
            queries.add(allVecs.get(randomIntBetween(0, allVecs.size() - 1)));
        }
        List<SearchResult> goldenResults = searchFromAll(queries, topK);
        List<List<Integer>> groundTruth = buildGT(queries, topK);

        compactor.compact(outputPath);

        // The mapping in effect must be a total bijection with a working reverse.
        var effective = compactor.ordinalMappers();
        int total = numSources * numVectorsPerGraph;
        int[] newToDataset = new int[total];
        boolean[] seen = new boolean[total];
        for (int src = 0; src < numSources; src++) {
            for (int old = 0; old < numVectorsPerGraph; old++) {
                int n = effective.get(src).oldToNew(old);
                assertTrue("new ordinal in range: " + n, n >= 0 && n < total);
                assertFalse("no ordinal collisions", seen[n]);
                seen[n] = true;
                assertEquals("newToOld round-trip", old, effective.get(src).newToOld(n));
                newToDataset[n] = src * numVectorsPerGraph + old;
            }
        }

        ReaderSupplier rs = ReaderSupplierFactory.open(outputPath);
        var compactGraph = OnDiskGraphIndex.load(rs);
        assertEquals(total, compactGraph.size(0));

        // Score by graph ordinal: reorder the exact vectors into new-ordinal order.
        List<VectorFloat<?>> reordered = new ArrayList<>(total);
        for (int n = 0; n < total; n++) {
            reordered.add(allVecs.get(newToDataset[n]));
        }
        var reorderedRavv = new ListRandomAccessVectorValues(reordered, allVecs.get(0).length());

        GraphSearcher searcher = new GraphSearcher(compactGraph);
        int hits = 0;
        int possible = 0;
        for (int qi = 0; qi < queries.size(); qi++) {
            SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(queries.get(qi), similarityFunction, reorderedRavv);
            SearchResult sr = searcher.search(ssp, topK, Bits.ALL);
            var gt = groundTruth.get(qi);
            for (var ns : sr.getNodes()) {
                if (gt.contains(newToDataset[ns.node])) {
                    hits++;
                }
            }
            possible += topK;
        }
        double compactRecall = (double) hits / possible;
        double goldenRecall = AccuracyMetrics.recallFromSearchResults(groundTruth, goldenResults, topK, topK);
        System.out.printf("ReassignedOrdinals compact recall: %.4f (golden %.4f)%n", compactRecall, goldenRecall);
        assertTrue(String.format("similarity-ordinal recall (%.4f) should be comparable to golden (%.4f)",
                        compactRecall, goldenRecall),
                Math.abs(goldenRecall - compactRecall) < 0.2);
        assertTrue("similarity-ordinal recall should be at least 0.2, got " + compactRecall,
                compactRecall >= 0.2);
        searcher.close();
    }

    /**
     * Tests the retained-only fast path with a heavily skewed merge: the small source's few
     * searches can only offer reverse candidates to a bounded set of large-source nodes, so
     * most large-source nodes must take the fast path (their merged edges are exactly their
     * retained edges, remapped). Verifies the path fired, that fast-path records preserve the
     * source adjacency, and that the merged graph searches sanely.
     */
    @Test
    public void testCompactRetainedOnlyFastPath() throws Exception {
        int dim = 16;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;
        List<VectorFloat<?>> smallVecs = createRandomVectors(8, dim);
        List<VectorFloat<?>> bigVecs = createRandomVectors(300, dim);

        Path smallPath = buildSimpleSourceGraph(smallVecs, dim, vsf, "fastpath_small");
        Path bigPath = buildSimpleSourceGraph(bigVecs, dim, vsf, "fastpath_big");

        try (ReaderSupplier smallRs = ReaderSupplierFactory.open(smallPath);
             ReaderSupplier bigRs = ReaderSupplierFactory.open(bigPath)) {
            var smallGraph = OnDiskGraphIndex.load(smallRs);
            var bigGraph = OnDiskGraphIndex.load(bigRs);

            List<OnDiskGraphIndex> graphs = new ArrayList<>(List.of(smallGraph, bigGraph));
            List<FixedBitSet> live = new ArrayList<>();
            var liveSmall = new FixedBitSet(smallVecs.size());
            liveSmall.set(0, smallVecs.size());
            var liveBig = new FixedBitSet(bigVecs.size());
            liveBig.set(0, bigVecs.size());
            live.add(liveSmall);
            live.add(liveBig);

            // the reconnect pass runs after the write and may replace a retained edge to reinsert an orphan;
            // this test checks the records as the fast path wrote them, so the repair is off
            var compactor = new OnDiskGraphIndexCompactor(graphs, live, vsf, null).withReconnect(false);
            var outputPath = testDirectory.resolve("fastpath_compacted");
            compactor.compact(outputPath);

            assertTrue("fast path should fire for offer-free big-source nodes, got "
                            + compactor.retainedOnlyNodes.get(),
                    compactor.retainedOnlyNodes.get() > 0);

            try (ReaderSupplier rs = ReaderSupplierFactory.open(outputPath)) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals(smallVecs.size() + bigVecs.size(), merged.size(0));
                try (var mergedView = merged.getView(); var bigView = bigGraph.getView()) {
                    VectorFloat<?> tmp = vectorTypeSupport.createFloatVector(dim);
                    int offset = smallVecs.size();
                    int verifiedRetained = 0;
                    for (int n = 0; n < bigVecs.size(); n++) {
                        // Vector placement always holds.
                        mergedView.getVectorInto(offset + n, tmp, 0);
                        assertVecEquals(bigVecs.get(n), tmp, offset + n);
                        // Collect merged neighbors; for nodes whose merged edges are entirely
                        // big-source, they must equal the retained adjacency (fast path keeps
                        // order and membership).
                        List<Integer> mergedNbrs = new ArrayList<>();
                        var mit = mergedView.getNeighborsIterator(0, offset + n);
                        boolean anyCross = false;
                        while (mit.hasNext()) {
                            int nb = mit.nextInt();
                            if (nb < offset) anyCross = true;
                            mergedNbrs.add(nb);
                        }
                        if (anyCross) continue;
                        // Fast-path nodes keep source order; slow-path nodes whose offers all
                        // lost to diversity keep the same membership re-ordered by score — so
                        // membership equality is the invariant common to both.
                        List<Integer> retained = new ArrayList<>();
                        var bit = bigView.getNeighborsIterator(0, n);
                        while (bit.hasNext()) {
                            retained.add(offset + bit.nextInt());
                        }
                        assertEquals("all-retained node " + n + " must keep source adjacency membership",
                                new HashSet<>(retained), new HashSet<>(mergedNbrs));
                        verifiedRetained++;
                    }
                    assertTrue("expected some purely-retained records", verifiedRetained > 0);
                }

                // Search sanity on the merged graph.
                var allFast = new ArrayList<VectorFloat<?>>();
                allFast.addAll(smallVecs);
                allFast.addAll(bigVecs);
                var fastRavv = new ListRandomAccessVectorValues(allFast, dim);
                try (GraphSearcher searcher = new GraphSearcher(merged)) {
                    int found = 0;
                    for (int q = 0; q < 10; q++) {
                        VectorFloat<?> query = allFast.get(randomIntBetween(0, allFast.size() - 1));
                        SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(query, vsf, fastRavv);
                        SearchResult sr = searcher.search(ssp, 5, Bits.ALL);
                        if (sr.getNodes().length > 0) found++;
                    }
                    assertEquals(10, found);
                }
                merged.close();
            }
        }
    }

    /**
     * Tests compaction with deleted nodes.
     * Verifies that deleted nodes are properly excluded from the compacted graph.
     */
    @Test
    public void testCompactWithDeletions() throws Exception {
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> liveNodes = new ArrayList<>();

        for(int i = 0; i < numSources; ++i) {
            var outputPath = testDirectory.resolve("test_graph_" + i);
            rss.add(ReaderSupplierFactory.open(outputPath.toAbsolutePath()));
            var onDiskGraph = OnDiskGraphIndex.load(rss.get(i));
            graphs.add(onDiskGraph);
        }

        // Mark some nodes as deleted (not live)
        int totalLiveNodes = 0;
        Set<Integer> deletedGlobalOrdinals = new HashSet<>();

        for (int n = 0; n < numSources; n++) {
            var lives = new FixedBitSet(numVectorsPerGraph);

            // Delete every 5th node
            for (int i = 0; i < numVectorsPerGraph; i++) {
                int originalGlobalOrdinal = n * numVectorsPerGraph + i;
                if (i % 5 != 0) {
                    lives.set(i);
                    totalLiveNodes++;
                } else {
                    deletedGlobalOrdinals.add(originalGlobalOrdinal);
                }
            }
            liveNodes.add(lives);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, liveNodes, similarityFunction, null);
        var outputPath = testDirectory.resolve("test_compact_with_deletions");

        compactor.compact(outputPath);

        ReaderSupplier rs = ReaderSupplierFactory.open(outputPath);
        var compactGraph = OnDiskGraphIndex.load(rs);

        // Verify the compacted graph has the correct size (excluding deleted nodes)
        assertEquals("Compacted graph size should equal live nodes", totalLiveNodes, compactGraph.size(0));

        // Verify search functionality still works
        GraphSearcher searcher = new GraphSearcher(compactGraph);
        var query = allVecs.get(randomIntBetween(0, allVecs.size() - 1));
        SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(query, similarityFunction, allravv);
        SearchResult result = searcher.search(ssp, 10, Bits.ALL);

        // Verify we get results and they're all valid
        assertTrue("Should return some results", result.getNodes().length > 0);

        searcher.close();
    }

    /**
     * Tests that vectors are placed at the ordinals the compactor assigned, all nodes live.
     */
    @Test
    public void testOrdinalMapping() throws Exception {
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> liveNodes = new ArrayList<>();

        for(int i = 0; i < numSources; ++i) {
            var outputPath = testDirectory.resolve("test_graph_" + i);
            rss.add(ReaderSupplierFactory.open(outputPath.toAbsolutePath()));
            var onDiskGraph = OnDiskGraphIndex.load(rss.get(i));
            graphs.add(onDiskGraph);
        }

        for (int n = 0; n < numSources; n++) {
            var lives = new FixedBitSet(numVectorsPerGraph);
            lives.set(0, numVectorsPerGraph);
            liveNodes.add(lives);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, liveNodes, similarityFunction, null);
        var outputPath = testDirectory.resolve("test_compact_with_ordinal_mapping");

        compactor.compact(outputPath);

        ReaderSupplier rs = ReaderSupplierFactory.open(outputPath);
        var compactGraph = OnDiskGraphIndex.load(rs);

        // Verify the graph was created with correct ordinal mapping
        assertEquals("Compacted graph should have all nodes", numSources * numVectorsPerGraph, compactGraph.size(0));

        // Verify that the vectors are correctly mapped in the compacted graph
        var compactView = compactGraph.getView();

        // Check a few vectors to ensure they're at the correct ordinals
        for (int sourceIdx = 0; sourceIdx < numSources; sourceIdx++) {
            // Check first, middle, and last nodes
            int[] testIndices = {0, numVectorsPerGraph / 2, numVectorsPerGraph - 1};

            for (int localIdx : testIndices) {
                int expectedGlobalOrdinal = compactor.ordinalMappers().get(sourceIdx).oldToNew(localIdx);
                int originalVectorIdx = sourceIdx * numVectorsPerGraph + localIdx;

                VectorFloat<?> originalVec = allVecs.get(originalVectorIdx);
                VectorFloat<?> compactVec = vectorTypeSupport.createFloatVector(dimension);
                compactView.getVectorInto(expectedGlobalOrdinal, compactVec, 0);

                // Verify the vectors match (use similarity for normalized vectors)
                float similarity = similarityFunction.compare(originalVec, compactVec);
                assertTrue(String.format("Vector at ordinal %d should match (similarity=%.4f)",
                                       expectedGlobalOrdinal, similarity),
                         similarity > 0.9999f);
            }
        }
    }

    /**
     * Tests that deleted nodes get no ordinal and the live ones land where the assigned mapping says.
     */
    @Test
    public void testDeletionsAndOrdinalMapping() throws Exception {
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> liveNodes = new ArrayList<>();

        for(int i = 0; i < numSources; ++i) {
            var outputPath = testDirectory.resolve("test_graph_" + i);
            rss.add(ReaderSupplierFactory.open(outputPath.toAbsolutePath()));
            var onDiskGraph = OnDiskGraphIndex.load(rss.get(i));
            graphs.add(onDiskGraph);
        }

        int totalLiveNodes = 0;
        for (int n = 0; n < numSources; n++) {
            var lives = new FixedBitSet(numVectorsPerGraph);

            // Delete every 4th node
            for (int i = 0; i < numVectorsPerGraph; i++) {
                if (i % 4 != 0) {
                    lives.set(i);
                    totalLiveNodes++;
                }
            }
            liveNodes.add(lives);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, liveNodes, similarityFunction, null);
        var outputPath = testDirectory.resolve("test_compact_deletions_and_mapping");

        compactor.compact(outputPath);

        ReaderSupplier rs = ReaderSupplierFactory.open(outputPath);
        var compactGraph = OnDiskGraphIndex.load(rs);

        // Verify correct size
        assertEquals("Compacted graph should only contain live nodes", totalLiveNodes, compactGraph.size(0));

        // Verify a sample of vectors are at correct ordinals
        var compactView = compactGraph.getView();
        int samplesVerified = 0;
        for (int sourceIdx = 0; sourceIdx < numSources; sourceIdx++) {
            // Check a few live nodes per source
            for (int localIdx = 1; localIdx < numVectorsPerGraph && samplesVerified < 20; localIdx++) {
                if (localIdx % 4 == 0) continue; // Skip deleted nodes

                int expectedGlobalOrdinal = compactor.ordinalMappers().get(sourceIdx).oldToNew(localIdx);
                int originalVectorIdx = sourceIdx * numVectorsPerGraph + localIdx;

                VectorFloat<?> originalVec = allVecs.get(originalVectorIdx);
                VectorFloat<?> compactVec = vectorTypeSupport.createFloatVector(dimension);
                compactView.getVectorInto(expectedGlobalOrdinal, compactVec, 0);

                // Verify the vectors match using similarity
                float similarity = similarityFunction.compare(originalVec, compactVec);
                assertTrue(String.format("Vector at ordinal %d should match (similarity=%.4f)",
                                       expectedGlobalOrdinal, similarity),
                         similarity > 0.9999f);
                samplesVerified++;
            }
        }

        // Verify search functionality
        GraphSearcher searcher = new GraphSearcher(compactGraph);
        var query = allVecs.get(randomIntBetween(0, allVecs.size() - 1));
        SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(query, similarityFunction, allravv);
        SearchResult result = searcher.search(ssp, 10, Bits.ALL);

        assertTrue("Search should return results", result.getNodes().length > 0);

        searcher.close();
    }

    // -----------------------------------------------------------------------------------------
    // Tests for non-fused compressed-sidecar compaction (compact(graphPath, compressedPath))
    // -----------------------------------------------------------------------------------------

    /**
     * Happy path: merge two sources whose PQ codes are shipped as a non-fused {@link PQVectors}
     * sidecar, and verify both outputs — graph and compressed sidecar — are produced correctly.
     * Asserts:
     * <ul>
     *     <li>merged graph has the expected node count and per-ordinal vector values,</li>
     *     <li>merged sidecar loads as PQVectors with the same {@code count}, subspace count, and
     *         cluster count as the inputs,</li>
     *     <li>each merged code decodes to a vector close to the original raw vector (within PQ
     *         reconstruction error).</li>
     * </ul>
     */
    @Test
    public void testCompactWithCompressedSidecar() throws Exception {
        int dim = 16;
        int n = 32;     // nodes per source
        int M = 8;      // PQ subspaces
        int clusters = 16;  // small for fast test
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);

        Path graph0 = buildSimpleSourceGraph(vecs0, dim, vsf, "sidecar_src_0");
        Path graph1 = buildSimpleSourceGraph(vecs1, dim, vsf, "sidecar_src_1");

        ReaderSupplier rs0 = ReaderSupplierFactory.open(graph0);
        ReaderSupplier rs1 = ReaderSupplierFactory.open(graph1);
        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(rs0);
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(rs1);

        // Per-source PQVectors — the non-fused sidecar input.
        RandomAccessVectorValues ravv0 = new ListRandomAccessVectorValues(vecs0, dim);
        RandomAccessVectorValues ravv1 = new ListRandomAccessVectorValues(vecs1, dim);
        ProductQuantization pq0 = ProductQuantization.compute(ravv0, M, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        ProductQuantization pq1 = ProductQuantization.compute(ravv1, M, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq0.encodeAll(ravv0, simdExecutor);
        PQVectors pqv1 = (PQVectors) pq1.encodeAll(ravv1, simdExecutor);

        FixedBitSet live0 = new FixedBitSet(n); live0.set(0, n);
        FixedBitSet live1 = new FixedBitSet(n); live1.set(0, n);

        var compactor = new OnDiskGraphIndexCompactor(
                List.of(g0, g1),
                List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0, pqv1),
                List.of(live0, live1),
                vsf, null);

        Path graphOut = testDirectory.resolve("sidecar_graph_out");
        Path compressedOut = testDirectory.resolve("sidecar_pq_out");
        compactor.compact(graphOut, compressedOut);

        // ---- Verify merged graph ----
        ReaderSupplier rsOut = ReaderSupplierFactory.open(graphOut);
        OnDiskGraphIndex compacted = OnDiskGraphIndex.load(rsOut);
        assertEquals("compacted graph node count", 2 * n, compacted.size(0));

        var view = compacted.getView();
        VectorFloat<?> buf = vectorTypeSupport.createFloatVector(dim);
        for (int i = 0; i < n; i++) {
            int ord0 = compactor.ordinalMappers().get(0).oldToNew(i);
            view.getVectorInto(ord0, buf, 0);
            assertVecEquals(vecs0.get(i), buf, ord0);
            int ord1 = compactor.ordinalMappers().get(1).oldToNew(i);
            view.getVectorInto(ord1, buf, 0);
            assertVecEquals(vecs1.get(i), buf, ord1);
        }

        // ---- Verify merged compressed sidecar ----
        try (var rsCompressed = ReaderSupplierFactory.open(compressedOut); var reader = rsCompressed.get()) {
            PQVectors mergedPqv = PQVectors.load(reader);
            assertEquals("merged PQVectors count", 2 * n, mergedPqv.count());
            ProductQuantization mergedPQ = mergedPqv.getCompressor();
            assertEquals("merged PQ subspaceCount", M, mergedPQ.getSubspaceCount());
            assertEquals("merged PQ clusterCount", clusters, mergedPQ.getClusterCount());
            assertEquals("merged PQ compressedVectorSize", M, mergedPQ.compressedVectorSize());

            // Each merged code should decode to a vector close to the original (PQ is lossy
            // but with these params reconstruction error stays bounded). We check that the
            // re-encoded code matches the stored code — i.e. encoding is consistent under the
            // retrained codebook.
            VectorFloat<?> reEncoded = vectorTypeSupport.createFloatVector(dim);
            io.github.jbellis.jvector.vector.types.ByteSequence<?> tmpCode = vectorTypeSupport.createByteSequence(M);
            for (int i = 0; i < n; i++) {
                mergedPQ.encodeTo(vecs0.get(i), tmpCode);
                io.github.jbellis.jvector.vector.types.ByteSequence<?> stored = mergedPqv.get(compactor.ordinalMappers().get(0).oldToNew(i));
                for (int b = 0; b < M; b++) {
                    assertEquals("ord " + i + " code byte " + b, tmpCode.get(b), stored.get(b));
                }
                mergedPQ.encodeTo(vecs1.get(i), tmpCode);
                stored = mergedPqv.get(compactor.ordinalMappers().get(1).oldToNew(i));
                for (int b = 0; b < M; b++) {
                    assertEquals("ord " + (n + i) + " code byte " + b, tmpCode.get(b), stored.get(b));
                }
            }
        }
    }

    /**
     * Compaction retrains the sources' PQ with their anisotropic threshold, so an anisotropic sidecar stays
     * anisotropic, and its codes match the retrained model.
     */
    @Test
    public void testCompactKeepsAnisotropicThreshold() throws Exception {
        int dim = 16;
        int n = 64;
        int M = 8;
        int clusters = 16;
        float threshold = 0.2f;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.DOT_PRODUCT;

        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);
        normalizeAll(vecs0);
        normalizeAll(vecs1);
        var ravv0 = new ListRandomAccessVectorValues(vecs0, dim);
        var ravv1 = new ListRandomAccessVectorValues(vecs1, dim);
        ProductQuantization pq = ProductQuantization.compute(ravv0, M, clusters, false, threshold, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq.encodeAll(ravv0, simdExecutor);
        PQVectors pqv1 = (PQVectors) pq.encodeAll(ravv1, simdExecutor);
        FixedBitSet live0 = new FixedBitSet(n); live0.set(0, n);
        FixedBitSet live1 = new FixedBitSet(n); live1.set(0, n);
        Path compressedOut = testDirectory.resolve("aniso_pq_out");

        try (var rs0 = ReaderSupplierFactory.open(buildSimpleSourceGraph(vecs0, dim, vsf, "aniso_src_0"));
             var rs1 = ReaderSupplierFactory.open(buildSimpleSourceGraph(vecs1, dim, vsf, "aniso_src_1"))) {
            var compactor = new OnDiskGraphIndexCompactor(
                    List.of(OnDiskGraphIndex.load(rs0), OnDiskGraphIndex.load(rs1)),
                    List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0, pqv1),
                    List.of(live0, live1),
                    vsf, null);
            compactor.compact(testDirectory.resolve("aniso_graph_out"), compressedOut);

            try (var rsCompressed = ReaderSupplierFactory.open(compressedOut); var reader = rsCompressed.get()) {
                PQVectors merged = PQVectors.load(reader);
                ProductQuantization mergedPQ = merged.getCompressor();
                assertEquals("merged PQ anisotropic threshold", threshold, mergedPQ.getAnisotropicThreshold(), 0f);
                var code = vectorTypeSupport.createByteSequence(M);
                for (int i = 0; i < n; i++) {
                    mergedPQ.encodeTo(vecs0.get(i), code);
                    var stored = merged.get(compactor.ordinalMappers().get(0).oldToNew(i));
                    for (int b = 0; b < M; b++) {
                        assertEquals("ord " + i + " code byte " + b, code.get(b), stored.get(b));
                    }
                }
            }
        }
    }

    /** Below version 3 an anisotropic sidecar cannot be written, so compaction rejects it before writing anything. */
    @Test
    public void testCompactRejectsAnisotropicSidecarBelowVersion3() throws Exception {
        int dim = 16;
        int n = 64;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.DOT_PRODUCT;
        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);
        normalizeAll(vecs0);
        normalizeAll(vecs1);
        var ravv0 = new ListRandomAccessVectorValues(vecs0, dim);
        ProductQuantization pq = ProductQuantization.compute(ravv0, 8, 16, false, 0.2f, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq.encodeAll(ravv0, simdExecutor);
        PQVectors pqv1 = (PQVectors) pq.encodeAll(new ListRandomAccessVectorValues(vecs1, dim), simdExecutor);
        FixedBitSet live0 = new FixedBitSet(n); live0.set(0, n);
        FixedBitSet live1 = new FixedBitSet(n); live1.set(0, n);
        Path graphOut = testDirectory.resolve("aniso_v2_graph_out");
        Path compressedOut = testDirectory.resolve("aniso_v2_pq_out");

        try (var rs0 = ReaderSupplierFactory.open(buildSimpleSourceGraph(vecs0, dim, vsf, "aniso_v2_src_0"));
             var rs1 = ReaderSupplierFactory.open(buildSimpleSourceGraph(vecs1, dim, vsf, "aniso_v2_src_1"))) {
            var compactor = new OnDiskGraphIndexCompactor(
                    List.of(OnDiskGraphIndex.load(rs0), OnDiskGraphIndex.load(rs1)),
                    List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0, pqv1),
                    List.of(live0, live1),
                    vsf, null).withVersion(2);
            var e = assertThrows(IllegalArgumentException.class, () -> compactor.compact(graphOut, compressedOut));
            assertTrue(e.getMessage(), e.getMessage().contains("version 3 or above"));
        }
        assertFalse("no graph written", Files.exists(graphOut));
        assertFalse("no sidecar written", Files.exists(compressedOut));
    }

    /** {@code ProductQuantization.MAGIC}: the first int of a PQ serialized at version 3 or above. */
    private static final int PQ_MAGIC = 0x75EC4012;

    /**
     * {@code withVersion} governs the compressed sidecar too: the merged PQ in its header is serialized
     * at the output's format version (3 and above carry the PQ magic and that version; 2 writes the
     * layout without them), the graph is written at the same version, and the sidecar loads back as
     * {@code PQVectors} with every merged code in place.
     */
    @Test
    public void testCompactCompressedSidecarVersion() throws Exception {
        int dim = 16, n = 32, M = 8, clusters = 16;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;
        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);
        Path graph0 = buildSimpleSourceGraph(vecs0, dim, vsf, "sidecarver_src_0");
        Path graph1 = buildSimpleSourceGraph(vecs1, dim, vsf, "sidecarver_src_1");
        RandomAccessVectorValues ravv0 = new ListRandomAccessVectorValues(vecs0, dim);
        RandomAccessVectorValues ravv1 = new ListRandomAccessVectorValues(vecs1, dim);
        ProductQuantization pq0 = ProductQuantization.compute(ravv0, M, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        ProductQuantization pq1 = ProductQuantization.compute(ravv1, M, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq0.encodeAll(ravv0, simdExecutor);
        PQVectors pqv1 = (PQVectors) pq1.encodeAll(ravv1, simdExecutor);

        for (int version : new int[]{2, 3, 4, 6, OnDiskGraphIndex.CURRENT_VERSION}) {
            try (ReaderSupplier rs0 = ReaderSupplierFactory.open(graph0); ReaderSupplier rs1 = ReaderSupplierFactory.open(graph1)) {
                OnDiskGraphIndex g0 = OnDiskGraphIndex.load(rs0);
                OnDiskGraphIndex g1 = OnDiskGraphIndex.load(rs1);
                FixedBitSet live0 = new FixedBitSet(n); live0.set(0, n);
                FixedBitSet live1 = new FixedBitSet(n); live1.set(0, n);
                var compactor = new OnDiskGraphIndexCompactor(
                        List.of(g0, g1),
                        List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0, pqv1),
                        List.of(live0, live1),
                        vsf, null).withVersion(version);
                Path graphOut = testDirectory.resolve("sidecarver_graph_v" + version);
                Path compressedOut = testDirectory.resolve("sidecarver_pq_v" + version);
                compactor.compact(graphOut, compressedOut);

                try (ReaderSupplier rsOut = ReaderSupplierFactory.open(graphOut)) {
                    assertEquals("graph version", version, OnDiskGraphIndex.load(rsOut).version);
                }
                try (var rsCompressed = ReaderSupplierFactory.open(compressedOut); var reader = rsCompressed.get()) {
                    int first = reader.readInt();
                    if (version >= 3) {
                        assertEquals("PQ magic at version " + version, PQ_MAGIC, first);
                        assertEquals("PQ version in the sidecar", version, reader.readInt());
                    } else {
                        assertNotEquals("no PQ magic at version " + version, PQ_MAGIC, first);
                    }
                    reader.seek(0);
                    PQVectors merged = PQVectors.load(reader);
                    assertEquals("merged count at version " + version, 2 * n, merged.count());
                    assertEquals("merged subspaces at version " + version, M, merged.getCompressor().getSubspaceCount());
                    var code = vectorTypeSupport.createByteSequence(M);
                    for (int i = 0; i < n; i++) {
                        merged.getCompressor().encodeTo(vecs1.get(i), code);
                        var stored = merged.get(compactor.ordinalMappers().get(1).oldToNew(i));
                        for (int b = 0; b < M; b++) {
                            assertEquals("version " + version + " ord " + (n + i) + " code byte " + b, code.get(b), stored.get(b));
                        }
                    }
                }
            }
        }
    }

    /**
     * Validation: combining {@code sourceCompressed} with sources that already carry FUSED_PQ
     * inline must throw, since the two are mutually exclusive ways to ship PQ codes.
     */
    @Test
    public void testCompactCompressedSidecarRejectsFusedPQ() throws Exception {
        // Reuse the FusedPQ sources built by setup().
        ReaderSupplier rs0 = ReaderSupplierFactory.open(testDirectory.resolve("test_graph_0"));
        ReaderSupplier rs1 = ReaderSupplierFactory.open(testDirectory.resolve("test_graph_1"));
        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(rs0);
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(rs1);

        // Throwaway PQVectors just to exercise the validation; values don't matter.
        var ravv = new ListRandomAccessVectorValues(allVecs.subList(0, numVectorsPerGraph), dimension);
        ProductQuantization pq = ProductQuantization.compute(ravv, 8, 16, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq.encodeAll(ravv, simdExecutor);
        PQVectors pqv1 = (PQVectors) pq.encodeAll(ravv, simdExecutor);

        FixedBitSet live0 = new FixedBitSet(numVectorsPerGraph); live0.set(0, numVectorsPerGraph);
        FixedBitSet live1 = new FixedBitSet(numVectorsPerGraph); live1.set(0, numVectorsPerGraph);

        try {
            new OnDiskGraphIndexCompactor(
                    List.of(g0, g1),
                    List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0, pqv1),
                    List.of(live0, live1),
                    similarityFunction, null);
            org.junit.Assert.fail("expected IllegalArgumentException for FUSED_PQ + sourceCompressed");
        } catch (IllegalArgumentException expected) {
            assertTrue("error message mentions FUSED_PQ",
                    expected.getMessage().toLowerCase().contains("fused_pq")
                    || expected.getMessage().toLowerCase().contains("fused pq"));
        }
    }

    /**
     * Validation: {@code sourceCompressed.size()} must equal {@code sources.size()}.
     */
    @Test
    public void testCompactCompressedSidecarRejectsSizeMismatch() throws Exception {
        int dim = 8;
        int n = 32;     // need >= clusters for k-means training
        int clusters = 16;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);

        Path graph0 = buildSimpleSourceGraph(vecs0, dim, vsf, "size_src_0");
        Path graph1 = buildSimpleSourceGraph(vecs1, dim, vsf, "size_src_1");

        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graph0));
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graph1));

        RandomAccessVectorValues ravv0 = new ListRandomAccessVectorValues(vecs0, dim);
        ProductQuantization pq = ProductQuantization.compute(ravv0, 4, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq.encodeAll(ravv0, simdExecutor);

        FixedBitSet live = new FixedBitSet(n); live.set(0, n);

        try {
            new OnDiskGraphIndexCompactor(
                    List.of(g0, g1),
                    List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0),  // size 1 vs sources size 2
                    List.of(live, live),
                    vsf, null);
            org.junit.Assert.fail("expected IllegalArgumentException for size mismatch");
        } catch (IllegalArgumentException expected) {
            assertTrue("error message mentions size",
                    expected.getMessage().toLowerCase().contains("size"));
        }
    }

    /**
     * Calling the two-arg compact() without supplying {@code sourceCompressed} must fail —
     * there is no source for the merged sidecar.
     */
    @Test
    public void testCompactTwoArgRequiresSourceCompressed() throws Exception {
        int dim = 8;
        int n = 8;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);
        Path graph0 = buildSimpleSourceGraph(vecs0, dim, vsf, "noarg_src_0");
        Path graph1 = buildSimpleSourceGraph(vecs1, dim, vsf, "noarg_src_1");

        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graph0));
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graph1));

        FixedBitSet live = new FixedBitSet(n); live.set(0, n);

        // Use the legacy 5-arg constructor — sourceCompressed defaults to null.
        var compactor = new OnDiskGraphIndexCompactor(
                List.of(g0, g1),
                List.of(live, live),
                vsf, null);

        Path graphOut = testDirectory.resolve("noarg_graph_out");
        Path compressedOut = testDirectory.resolve("noarg_pq_out");
        try {
            compactor.compact(graphOut, compressedOut);
            org.junit.Assert.fail("expected IllegalStateException without sourceCompressed");
        } catch (IllegalStateException expected) {
            assertTrue("error message mentions sourceCompressed",
                    expected.getMessage().toLowerCase().contains("sourcecompressed"));
        }
    }

    /**
     * Compaction with deletions: only live nodes appear in the merged sidecar at their remapped
     * ordinals, and the count matches the number of live nodes (dense merged ordinal range).
     */
    @Test
    public void testCompactCompressedSidecarWithDeletions() throws Exception {
        int dim = 16;
        int n = 16;
        int M = 8;
        int clusters = 16;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        List<VectorFloat<?>> vecs0 = createRandomVectors(n, dim);
        List<VectorFloat<?>> vecs1 = createRandomVectors(n, dim);
        Path graph0 = buildSimpleSourceGraph(vecs0, dim, vsf, "delsidecar_src_0");
        Path graph1 = buildSimpleSourceGraph(vecs1, dim, vsf, "delsidecar_src_1");

        OnDiskGraphIndex g0 = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graph0));
        OnDiskGraphIndex g1 = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graph1));

        RandomAccessVectorValues ravv0 = new ListRandomAccessVectorValues(vecs0, dim);
        RandomAccessVectorValues ravv1 = new ListRandomAccessVectorValues(vecs1, dim);
        ProductQuantization pq0 = ProductQuantization.compute(ravv0, M, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        ProductQuantization pq1 = ProductQuantization.compute(ravv1, M, clusters, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv0 = (PQVectors) pq0.encodeAll(ravv0, simdExecutor);
        PQVectors pqv1 = (PQVectors) pq1.encodeAll(ravv1, simdExecutor);

        // Keep even nodes live.
        FixedBitSet live0 = new FixedBitSet(n);
        FixedBitSet live1 = new FixedBitSet(n);
        for (int i = 0; i < n; i += 2) {
            live0.set(i);
            live1.set(i);
        }
        int firstSourceCount = live0.cardinality();
        int totalLive = firstSourceCount + live1.cardinality();

        var compactor = new OnDiskGraphIndexCompactor(
                List.of(g0, g1),
                List.<io.github.jbellis.jvector.quantization.CompressedVectors>of(pqv0, pqv1),
                List.of(live0, live1),
                vsf, null);

        Path graphOut = testDirectory.resolve("delsidecar_graph_out");
        Path compressedOut = testDirectory.resolve("delsidecar_pq_out");
        compactor.compact(graphOut, compressedOut);

        // Verify graph
        OnDiskGraphIndex compacted = OnDiskGraphIndex.load(ReaderSupplierFactory.open(graphOut));
        assertEquals("compacted graph live count", totalLive, compacted.size(0));

        // Verify sidecar: count matches dense live total; each live ordinal's code matches a
        // fresh re-encoding of the corresponding raw vector under the retrained codebook.
        try (var rsCompressed = ReaderSupplierFactory.open(compressedOut); var reader = rsCompressed.get()) {
            PQVectors mergedPqv = PQVectors.load(reader);
            assertEquals("merged sidecar count", totalLive, mergedPqv.count());

            ProductQuantization mergedPQ = mergedPqv.getCompressor();
            io.github.jbellis.jvector.vector.types.ByteSequence<?> tmp = vectorTypeSupport.createByteSequence(M);
            for (int i = 0; i < n; i++) {
                if (i % 2 != 0) continue;
                mergedPQ.encodeTo(vecs0.get(i), tmp);
                io.github.jbellis.jvector.vector.types.ByteSequence<?> stored = mergedPqv.get(compactor.ordinalMappers().get(0).oldToNew(i));
                for (int b = 0; b < M; b++) {
                    assertEquals("source 0 ord " + i + " byte " + b, tmp.get(b), stored.get(b));
                }
                mergedPQ.encodeTo(vecs1.get(i), tmp);
                stored = mergedPqv.get(compactor.ordinalMappers().get(1).oldToNew(i));
                for (int b = 0; b < M; b++) {
                    assertEquals("source 1 ord " + i + " byte " + b, tmp.get(b), stored.get(b));
                }
            }
            // sanity check on dense layout
            assertEquals("first-source live count", firstSourceCount, n / 2);
        }
    }
    /** Builds a FusedPQ source graph from the given vectors (mirrors {@link #buildFusedPQ}). */
    /**
     * Cell join: sources large enough to carry a hierarchy so the reassigned ordinals define cells,
     * merged with compactor-assigned ordinals. Checks that the level-0 candidates came from cell
     * scans (not the graph-search fallback) and that recall against brute force stays high.
     */
    @Test
    public void testCellJoinMergeRecallEuclidean() throws Exception {
        cellJoinMergeRecall(VectorSimilarityFunction.EUCLIDEAN, true);
    }

    /**
     * Full-precision sources (no PQ anywhere): the compactor trains a merge-time codebook for the
     * ordinals and the cell join, and the output carries no quantized feature.
     */
    @Test
    public void testCellJoinMergeRecallFullPrecisionSources() throws Exception {
        cellJoinMergeRecall(VectorSimilarityFunction.DOT_PRODUCT, false);
    }

    /** Cosine on unnormalized vectors: the scan's second pass over decoded norms must rank like cosine. */
    @Test
    public void testCellJoinMergeRecallCosine() throws Exception {
        cellJoinMergeRecall(VectorSimilarityFunction.COSINE, true);
    }

    /**
     * The walk's direct reads, the record announce-ahead and fixed budgets: the options change how
     * the store and the sources are read, never what is scored, so the merge must come out the same.
     */
    @Test
    public void testCellJoinMergeDirectReadsAndFixedBudgets() throws Exception {
        cellJoinMergeRecall(VectorSimilarityFunction.DOT_PRODUCT, false,
                            c -> c.withWalkDirectReads(true).withRecordAnnounceAhead(8).withCellWalkBudgets(64L << 20, 64L << 20));
    }

    /**
     * {@code withVersion}: the output is written at the requested on-disk format version, whatever
     * the sources' version, and reads back through the versioned loader with its vectors, its
     * hierarchy and a working search. Versions that cannot hold the output are rejected up front:
     * upper layers need 4 or above, fused PQ needs 6.
     */
    @Test
    public void testCompactWithVersion() throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.COSINE;
        int perSource = 2000, nSrc = 2;
        java.util.Random rnd = new java.util.Random(20261111);
        for (boolean hierarchy : new boolean[]{true, false}) {
            List<VectorFloat<?>> all = new ArrayList<>();
            List<Path> paths = new ArrayList<>();
            for (int sIdx = 0; sIdx < nSrc; sIdx++) {
                List<VectorFloat<?>> vecs = seededVectors(rnd, perSource, dimension);
                paths.add(buildPlainSourceGraph(vecs, vsf, hierarchy, "version_" + (hierarchy ? "h" : "flat") + "_src_" + sIdx));
                all.addAll(vecs);
            }
            int[] versions = hierarchy ? new int[]{4, 5, 6, OnDiskGraphIndex.CURRENT_VERSION}
                                         : new int[]{2, 3, 4, 5, 6, OnDiskGraphIndex.CURRENT_VERSION};
            for (int version : versions) {
                compactAtVersion(paths, all, vsf, version, hierarchy, "version_" + (hierarchy ? "h" : "flat") + "_v" + version);
            }
            if (hierarchy) {
                assertRejectedVersion(paths, vsf, 3, "upper layers need version 4 or above");
            }
        }
        // fused PQ sources: the output carries fused PQ, which only version 6 holds
        List<Path> fused = new ArrayList<>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            fused.add(buildFusedSourceGraph(seededVectors(rnd, perSource, dimension), vsf, true, "version_fused_src_" + sIdx));
        }
        assertRejectedVersion(fused, vsf, 5, "fused PQ needs version 6");
        // fused PQ compacted at version 6 (the rollback format) reads back with its fused codes and searches
        for (int version : new int[]{6, OnDiskGraphIndex.CURRENT_VERSION}) {
            Path out = testDirectory.resolve("version_fused_v" + version);
            openCompactor(fused, vsf).withVersion(version).compact(out);
            try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals("version of fused output", version, merged.version);
                assertEquals("nodes of fused output", nSrc * perSource, merged.size(0));
                assertTrue("fused PQ kept at version " + version, merged.getFeatures().containsKey(FeatureId.FUSED_PQ));
                try (GraphSearcher searcher = new GraphSearcher(merged); var view = merged.getView()) {
                    var q = vectorTypeSupport.createFloatVector(dimension);
                    view.getVectorInto(0, q, 0);
                    var ssp = DefaultSearchScoreProvider.exact(q, vsf, view);
                    assertEquals("search over fused output", 10, searcher.search(ssp, 10, Bits.ALL).getNodes().length);
                }
            }
        }
        try {
            openCompactor(fused, vsf).withVersion(OnDiskGraphIndex.CURRENT_VERSION + 1);
            org.junit.Assert.fail("an unknown version must be rejected");
        } catch (IllegalArgumentException expected) {
            // expected
        }
    }

    /**
     * Sources whose vectors are separated merge into an output that stores them separated too, at every version
     * that supports them: the vectors land at the assigned ordinals and the merged graph searches. Header-based
     * versions (3 and 4) fix the block's offset before any record is written.
     */
    @Test
    public void testCompactSeparatedVectorSources() throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.COSINE;
        int perSource = 2000, nSrc = 2;
        java.util.Random rnd = new java.util.Random(20261203);
        for (boolean hierarchy : new boolean[]{true, false}) {
            List<VectorFloat<?>> all = new ArrayList<>();
            List<Path> paths = new ArrayList<>();
            for (int sIdx = 0; sIdx < nSrc; sIdx++) {
                List<VectorFloat<?>> vecs = seededVectors(rnd, perSource, dimension);
                paths.add(buildSeparatedSourceGraph(vecs, vsf, hierarchy, "separated_" + (hierarchy ? "h" : "flat") + "_src_" + sIdx));
                all.addAll(vecs);
            }
            int[] versions = hierarchy ? new int[]{4, 5, 6, OnDiskGraphIndex.CURRENT_VERSION}
                                         : new int[]{3, 4, 5, 6, OnDiskGraphIndex.CURRENT_VERSION};
            for (int version : versions) {
                String name = "separated_" + (hierarchy ? "h" : "flat") + "_v" + version;
                compactAtVersion(paths, all, vsf, version, hierarchy, name);
                try (ReaderSupplier rs = ReaderSupplierFactory.open(testDirectory.resolve(name))) {
                    var merged = OnDiskGraphIndex.load(rs);
                    assertEquals("features of " + name, EnumSet.of(FeatureId.SEPARATED_VECTORS), merged.getFeatureSet());
                    if (version >= 7) {
                        float maxLength = 0;
                        for (var v : all) maxLength = Math.max(maxLength, (float) Math.sqrt(io.github.jbellis.jvector.vector.VectorUtil.dotProduct(v, v)));
                        float stored = ((SeparatedVectors) merged.getFeatures().get(FeatureId.SEPARATED_VECTORS)).maxVectorNorm();
                        assertEquals("largest length in " + name, maxLength, stored, maxLength * 1e-6f);
                    }
                }
            }
            if (!hierarchy) {
                assertRejectedVersion(paths, vsf, 2, "separated vectors need version 3 or above");
            }
        }
    }

    /**
     * Separated-vector sources with deletions: only live vectors are written, each at its assigned ordinal.
     */
    @Test
    public void testCompactSeparatedVectorSourcesWithDeletions() throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;
        int perSource = 500, nSrc = 2;
        java.util.Random rnd = new java.util.Random(20261204);
        List<List<VectorFloat<?>>> vecs = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            vecs.add(seededVectors(rnd, perSource, dimension));
            Path path = buildSeparatedSourceGraph(vecs.get(sIdx), vsf, true, "separated_del_src_" + sIdx);
            graphs.add(OnDiskGraphIndex.load(ReaderSupplierFactory.open(path)));
            var lv = new FixedBitSet(perSource);
            for (int i = 0; i < perSource; i++) if (i % 3 != 0) lv.set(i);
            live.add(lv);
        }
        var compactor = new OnDiskGraphIndexCompactor(graphs, live, vsf, null);
        Path out = testDirectory.resolve("separated_del_out");
        compactor.compact(out);
        try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
            var merged = OnDiskGraphIndex.load(rs);
            assertEquals(EnumSet.of(FeatureId.SEPARATED_VECTORS), merged.getFeatureSet());
            assertEquals(live.get(0).cardinality() + live.get(1).cardinality(), merged.size(0));
            try (var view = merged.getView()) {
                var v = vectorTypeSupport.createFloatVector(dimension);
                for (int sIdx = 0; sIdx < nSrc; sIdx++) {
                    for (int i = 0; i < perSource; i++) {
                        if (!live.get(sIdx).get(i)) continue;
                        int ord = compactor.ordinalMappers().get(sIdx).oldToNew(i);
                        view.getVectorInto(ord, v, 0);
                        assertVecEquals(vecs.get(sIdx).get(i), v, ord);
                    }
                }
            }
        }
    }

    /**
     * The merge scores and trains on float vectors, so int8 sources, inline or separated, are rejected up front
     * rather than merged by float rules their similarity does not use.
     */
    @Test
    public void testCompactRejectsInt8Sources() throws Exception {
        int n = 64;
        for (FeatureId id : List.of(FeatureId.INLINE_BYTE_VECTORS, FeatureId.SEPARATED_BYTE_VECTORS)) {
            List<OnDiskGraphIndex> graphs = new ArrayList<>();
            List<FixedBitSet> live = new ArrayList<>();
            for (int sIdx = 0; sIdx < 2; sIdx++) {
                Path path = buildInt8SourceGraph(n, id, "int8_" + id + "_src_" + sIdx);
                graphs.add(OnDiskGraphIndex.load(ReaderSupplierFactory.open(path)));
                var lv = new FixedBitSet(n);
                lv.set(0, n);
                live.add(lv);
            }
            var e = assertThrows(IllegalArgumentException.class, () -> new OnDiskGraphIndexCompactor(
                    graphs, live, VectorSimilarityFunction.EUCLIDEAN, null).compact(testDirectory.resolve("int8_" + id + "_out")));
            assertTrue(e.getMessage(), e.getMessage().contains("int8 vectors is not supported"));
        }
    }

    private Path buildSeparatedSourceGraph(List<VectorFloat<?>> vecs, VectorSimilarityFunction vsf, boolean hierarchy, String name) throws IOException {
        var ravv = new ListRandomAccessVectorValues(vecs, dimension);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
        var builder = new GraphIndexBuilder(bsp, dimension, 16, 100, 1.2f, 1.2f, hierarchy, true, simdExecutor, parallelExecutor);
        var graph = builder.build(ravv);
        Path path = testDirectory.resolve(name);
        var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, path);
        writerBuilder.with(new SeparatedVectors(dimension, 0L));
        try (var writer = writerBuilder.build()) {
            writer.write(Feature.singleStateFactory(FeatureId.SEPARATED_VECTORS,
                    ordinal -> new InlineVectors.State(ravv.getVector(ordinal))));
        }
        return path;
    }

    private Path buildInt8SourceGraph(int n, FeatureId id, String name) throws IOException {
        List<ByteSequence<?>> vecs = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            byte[] raw = new byte[dimension];
            getRandom().nextBytes(raw);
            vecs.add(vectorTypeSupport.createByteSequence(raw));
        }
        var rabvv = new ListRandomAccessByteVectorValues(vecs, dimension);
        var graph = GraphIndexBuilder.builder(rabvv, ByteVectorSimilarityFunction.EUCLIDEAN, 8)
                .withBeamWidth(20)
                .withNeighborOverflow(1.2f)
                .withAlpha(1.2f)
                .build()
                .build(rabvv);
        Path path = testDirectory.resolve(name);
        var feature = id == FeatureId.INLINE_BYTE_VECTORS ? new InlineByteVectors(dimension) : new SeparatedByteVectors(dimension, 0L);
        try (var writer = new OnDiskGraphIndexWriter.Builder(graph, path).with(feature).build()) {
            writer.write(Feature.singleStateFactory(id, ordinal -> new InlineByteVectors.State(rabvv.getVector(ordinal))));
        }
        return path;
    }

    private OnDiskGraphIndexCompactor openCompactor(List<Path> paths, VectorSimilarityFunction vsf) throws IOException {
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        for (Path path : paths) {
            var g = OnDiskGraphIndex.load(ReaderSupplierFactory.open(path));
            graphs.add(g);
            var lv = new FixedBitSet(g.getIdUpperBound());
            lv.set(0, g.getIdUpperBound());
            live.add(lv);
        }
        return new OnDiskGraphIndexCompactor(graphs, live, vsf, null);
    }

    private void compactAtVersion(List<Path> paths, List<VectorFloat<?>> all, VectorSimilarityFunction vsf,
                                  int version, boolean hierarchy, String name) throws Exception {
        var compactor = openCompactor(paths, vsf).withVersion(version);
        Path out = testDirectory.resolve(name);
        compactor.compact(out);
        var mappers = compactor.ordinalMappers();
        int total = all.size(), perSource = total / paths.size();
        try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
            var merged = OnDiskGraphIndex.load(rs);
            assertEquals("version of " + name, version, merged.version);
            assertEquals("nodes of " + name, total, merged.size(0));
            assertEquals("hierarchy of " + name, hierarchy, merged.getMaxLevel() >= 1);
            assertFalse("fused PQ in " + name, merged.getFeatures().containsKey(FeatureId.FUSED_PQ));
            List<VectorFloat<?>> expected = new ArrayList<>(java.util.Collections.nCopies(total, (VectorFloat<?>) null));
            for (int sIdx = 0; sIdx < paths.size(); sIdx++) {
                for (int i = 0; i < perSource; i++) {
                    expected.set(mappers.get(sIdx).oldToNew(i), all.get(sIdx * perSource + i));
                }
            }
            try (var view = merged.getView()) {
                var v = vectorTypeSupport.createFloatVector(dimension);
                for (int n = 0; n < total; n++) {
                    view.getVectorInto(n, v, 0);
                    assertVecEquals(expected.get(n), v, n);
                }
            }
            var ravv = new ListRandomAccessVectorValues(expected, dimension);
            try (GraphSearcher searcher = new GraphSearcher(merged)) {
                int selfHits = 0, nq = 100;
                java.util.Random rnd = new java.util.Random(version);
                for (int qi = 0; qi < nq; qi++) {
                    int target = rnd.nextInt(total);
                    SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(expected.get(target), vsf, ravv);
                    SearchResult sr = searcher.search(ssp, 10, Bits.ALL);
                    for (var ns : sr.getNodes()) if (ns.node == target) selfHits++;
                }
                assertTrue("self-hits " + selfHits + "/" + nq + " in " + name, selfHits >= nq * 9 / 10);
            }
        }
    }

    private void assertRejectedVersion(List<Path> paths, VectorSimilarityFunction vsf, int version, String why) throws Exception {
        var compactor = openCompactor(paths, vsf).withVersion(version);
        try {
            compactor.compact(testDirectory.resolve("version_rejected_" + version));
            org.junit.Assert.fail(why);
        } catch (IllegalArgumentException expected) {
            // expected
        } catch (RuntimeException e) {
            assertTrue(why + ": " + e, e.getCause() instanceof IllegalArgumentException);
        }
    }

    /**
     * A sharded merge keeps a slice of every source's nodes, and the slice can miss every node of
     * the sources' top levels. The output's hierarchy then ends at the highest level that still has
     * a live node, with the entry node on it; dropping the top level only, and dropping every upper
     * level (a single-layer output), are both merged and searched.
     */
    @Test
    public void testMergeWithoutLiveNodesAtTopLevels() throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.COSINE;
        int perSource = 3000, nSrc = 2;
        java.util.Random rnd = new java.util.Random(20261107);
        List<VectorFloat<?>> all = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            List<VectorFloat<?>> vecs = seededVectors(rnd, perSource, dimension);
            Path path = buildPlainSourceGraph(vecs, vsf, true, "notop_src_" + sIdx);
            rss.add(ReaderSupplierFactory.open(path));
            graphs.add(OnDiskGraphIndex.load(rss.get(sIdx)));
            all.addAll(vecs);
        }
        int sourceTop = graphs.stream().mapToInt(OnDiskGraphIndex::getMaxLevel).max().orElse(0);
        assertTrue("sources must have a hierarchy", sourceTop >= 1);
        // keep = the highest level that keeps its live nodes: every node of the levels above is dead
        for (int keep : new int[]{sourceTop - 1, 0}) {
            List<FixedBitSet> live = new ArrayList<>();
            int liveTotal = 0;
            for (var g : graphs) {
                var lv = new FixedBitSet(g.getIdUpperBound());
                lv.set(0, g.getIdUpperBound());
                for (int level = keep + 1; level <= g.getMaxLevel(); level++) {
                    var it = g.getNodes(level);
                    while (it.hasNext()) lv.clear(it.next());
                }
                live.add(lv);
                liveTotal += lv.cardinality();
            }
            assertTrue("the test must delete something", liveTotal < nSrc * perSource);
            var compactor = new OnDiskGraphIndexCompactor(graphs, live, vsf, null);
            Path out = testDirectory.resolve("notop_merged_" + keep);
            compactor.compact(out);
            var mappers = compactor.ordinalMappers();
            List<VectorFloat<?>> reordered = new ArrayList<>(Collections.nCopies(liveTotal, (VectorFloat<?>) null));
            for (int sIdx = 0; sIdx < nSrc; sIdx++) {
                for (int i = live.get(sIdx).nextSetBit(0); i >= 0 && i < perSource; i = i + 1 < perSource ? live.get(sIdx).nextSetBit(i + 1) : -1) {
                    reordered.set(mappers.get(sIdx).oldToNew(i), all.get(sIdx * perSource + i));
                }
            }
            try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals("live nodes (keep=" + keep + ")", liveTotal, merged.size(0));
                assertEquals("output top level (keep=" + keep + ")", keep, merged.getMaxLevel());
                assertTrue("the top level has nodes", merged.size(keep) > 0);
                try (var view = merged.getView()) {
                    assertEquals("entry node level", keep, view.entryNode().level);
                    assertTrue("entry node is a live node", view.entryNode().node >= 0 && view.entryNode().node < liveTotal);
                    var v = vectorTypeSupport.createFloatVector(dimension);
                    for (int n = 0; n < liveTotal; n++) {
                        view.getVectorInto(n, v, 0);
                        assertVecEquals(reordered.get(n), v, n);
                    }
                }
                var ravv = new ListRandomAccessVectorValues(reordered, dimension);
                try (GraphSearcher searcher = new GraphSearcher(merged)) {
                    int selfHits = 0, nq = 100;
                    for (int qi = 0; qi < nq; qi++) {
                        int target = rnd.nextInt(liveTotal);
                        SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(reordered.get(target), vsf, ravv);
                        SearchResult sr = searcher.search(ssp, 10, Bits.ALL);
                        for (var ns : sr.getNodes()) if (ns.node == target) selfHits++;
                    }
                    assertTrue("self-hits " + selfHits + "/" + nq + " (keep=" + keep + ")", selfHits >= nq * 9 / 10);
                }
            }
        }
        for (var r : rss) r.close();
    }

    /** One session, several outputs, full-precision sources. */
    @Test
    public void testCompactShardedFullPrecisionSources() throws Exception {
        compactSharded(false);
    }

    /** One session, several outputs, fused-PQ sources: every shard adopts the codebook trained once. */
    @Test
    public void testCompactShardedFusedSources() throws Exception {
        compactSharded(true);
    }

    /**
     * {@code sharded().compactShard} per output: every node of a shard lands in that shard, at the
     * ordinal the shard's mappers report, with its vector; a node in no shard and a deleted node
     * land nowhere. A shard keeps a quarter of each source, so a node keeps about a quarter of its
     * same-source edges: the same-source join must restore them, which the edge mix of the
     * outputs shows.
     */
    private void compactSharded(boolean fusedSources) throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.COSINE;
        int perSource = 3000, nSrc = 2, shards = 4;
        java.util.Random rnd = new java.util.Random(20261109);
        List<VectorFloat<?>> all = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            List<VectorFloat<?>> vecs = seededVectors(rnd, perSource, dimension);
            String name = "sharded_" + (fusedSources ? "fused" : "plain") + "_src_" + sIdx;
            Path path = fusedSources ? buildFusedSourceGraph(vecs, vsf, true, name) : buildPlainSourceGraph(vecs, vsf, true, name);
            rss.add(ReaderSupplierFactory.open(path));
            graphs.add(OnDiskGraphIndex.load(rss.get(sIdx)));
            var lv = new FixedBitSet(perSource);
            for (int i = 0; i < perSource; i++) if (i % 10 != 3) lv.set(i);          // every tenth node is deleted
            live.add(lv);
            all.addAll(vecs);
        }
        // the live nodes are spread over the shards; a few are in no shard
        List<List<FixedBitSet>> shardNodes = new ArrayList<>();              // [shard][source]
        for (int m = 0; m < shards; m++) {
            List<FixedBitSet> perShard = new ArrayList<>();
            for (int sIdx = 0; sIdx < nSrc; sIdx++) {
                var bits = new FixedBitSet(perSource);
                for (int i = 0; i < perSource; i++) {
                    if (live.get(sIdx).get(i) && i % 97 != 0 && (i * 31 + sIdx) % shards == m) bits.set(i);
                }
                perShard.add(bits);
            }
            shardNodes.add(perShard);
        }
        List<Path> outs = new ArrayList<>();
        String outName = "sharded_" + (fusedSources ? "fused" : "plain") + "_out_";
        for (int m = 0; m < shards; m++) outs.add(testDirectory.resolve(outName + m));

        var compactor = new OnDiskGraphIndexCompactor(graphs, live, vsf, null);
        var session = compactor.sharded();
        List<List<OrdinalMapper>> mappers = new ArrayList<>();
        for (int m = 0; m < shards; m++) mappers.add(session.compactShard(shardNodes.get(m), outs.get(m)));

        long sameSourceEdges = 0, edges = 0;
        for (int m = 0; m < shards; m++) {
            List<VectorFloat<?>> expected = new ArrayList<>();
            int count = 0;
            for (int sIdx = 0; sIdx < nSrc; sIdx++) count += shardNodes.get(m).get(sIdx).cardinality();
            for (int i = 0; i < count; i++) expected.add(null);
            int[] sourceOf = new int[count];
            for (int sIdx = 0; sIdx < nSrc; sIdx++) {
                for (int i = 0; i < perSource; i++) {
                    int ord = mappers.get(m).get(sIdx).oldToNew(i);
                    if (shardNodes.get(m).get(sIdx).get(i)) {
                        assertTrue("ordinal " + ord + " of a shard of " + count, ord >= 0 && ord < count);
                        assertTrue("two nodes at ordinal " + ord, expected.get(ord) == null);
                        expected.set(ord, all.get(sIdx * perSource + i));
                        sourceOf[ord] = sIdx;
                    } else {
                        assertEquals("a node outside the shard has no ordinal", OrdinalMapper.OMITTED, ord);
                    }
                }
            }
            try (ReaderSupplier rs = ReaderSupplierFactory.open(outs.get(m))) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals("nodes of shard " + m, count, merged.size(0));
                assertEquals("quantized feature in shard " + m, fusedSources, merged.getFeatures().containsKey(FeatureId.FUSED_PQ));
                try (var view = merged.getView()) {
                    var v = vectorTypeSupport.createFloatVector(dimension);
                    for (int n = 0; n < count; n++) {
                        view.getVectorInto(n, v, 0);
                        assertVecEquals(expected.get(n), v, n);
                        var it = view.getNeighborsIterator(0, n);
                        while (it.hasNext()) {
                            int nb = it.nextInt();
                            assertTrue("neighbour " + nb + " of " + n, nb >= 0 && nb < count && nb != n);
                            if (sourceOf[nb] == sourceOf[n]) sameSourceEdges++;
                            edges++;
                        }
                    }
                }
                var ravv = new ListRandomAccessVectorValues(expected, dimension);
                try (GraphSearcher searcher = new GraphSearcher(merged)) {
                    int selfHits = 0, nq = 100;
                    for (int qi = 0; qi < nq; qi++) {
                        int target = rnd.nextInt(count);
                        SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(expected.get(target), vsf, ravv);
                        SearchResult sr = searcher.search(ssp, 10, Bits.ALL);
                        for (var ns : sr.getNodes()) if (ns.node == target) selfHits++;
                    }
                    assertTrue("self-hits " + selfHits + "/" + nq + " in shard " + m, selfHits >= nq * 9 / 10);
                }
            }
        }
        double sameShare = sameSourceEdges / (double) edges;
        System.out.printf("Sharded compaction (%s sources): %.1f%% of the level-0 edges stay within a source%n",
                          fusedSources ? "fused" : "full-precision", 100 * sameShare);
        // The two sources are draws of one distribution, so about half of a node's nearest
        // neighbours are of its own source; retained edges alone would leave about a quarter.
        assertTrue("same-source share of the edges " + sameShare, sameShare >= 0.40);

        // a shard that is not a subset of the compaction's live nodes is rejected
        var notLive = new ArrayList<FixedBitSet>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) notLive.add(new FixedBitSet(perSource));
        notLive.get(0).set(3);   // node 3 of source 0 is deleted
        try {
            compactor.sharded().compactShard(notLive, testDirectory.resolve(outName + "rejected"));
            org.junit.Assert.fail("a shard holding a deleted node must be rejected");
        } catch (IllegalArgumentException expectedException) {
            // expected
        }
        for (var r : rss) r.close();
    }

    private void cellJoinMergeRecall(VectorSimilarityFunction vsf, boolean fusedSources) throws Exception {
        cellJoinMergeRecall(vsf, fusedSources, c -> c);
    }

    private void cellJoinMergeRecall(VectorSimilarityFunction vsf, boolean fusedSources,
                                     java.util.function.UnaryOperator<OnDiskGraphIndexCompactor> configure) throws Exception {
        int perSource = 3000;
        int nSrc = 3;
        final java.util.Random rnd = new java.util.Random(20260916);              // fixed: the two merges are compared
        List<VectorFloat<?>> all = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        int total = nSrc * perSource;
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            List<VectorFloat<?>> vecs = seededVectors(rnd, perSource, dimension);
            if (vsf == VectorSimilarityFunction.DOT_PRODUCT) normalizeAll(vecs);
            Path path = fusedSources
                    ? buildFusedSourceGraph(vecs, vsf, true, "celljoin_" + vsf + "_src_" + sIdx)
                    : buildPlainSourceGraph(vecs, vsf, true, "celljoin_plain_" + vsf + "_src_" + sIdx);
            rss.add(ReaderSupplierFactory.open(path));
            graphs.add(OnDiskGraphIndex.load(rss.get(sIdx)));
            var lv = new FixedBitSet(perSource);
            lv.set(0, perSource);
            live.add(lv);
            all.addAll(vecs);
        }
        assertTrue("sources must have a hierarchy for cells", graphs.get(0).getMaxLevel() >= 1);

        // The vectors and queries are fixed, but GraphIndexBuilder and the merges are parallel and
        // nondeterministic; at 9,000 vectors the two merges' recall differs by -7 to +14 points
        // between runs, so the assertion below is a sanity bound (a broken join scores near zero),
        // not a quality comparison: that is measured at 3x8M and above.
        int topK = 10;
        List<VectorFloat<?>> queries = seededVectors(rnd, 1000, dimension);
        if (vsf == VectorSimilarityFunction.DOT_PRODUCT) normalizeAll(queries);
        List<List<Integer>> gt = new ArrayList<>();
        float[] scores = new float[total];
        for (var q : queries) {
            for (int i = 0; i < total; i++) scores[i] = vsf.compare(q, all.get(i));
            List<Integer> idx = new ArrayList<>(total);
            for (int i = 0; i < total; i++) idx.add(i);
            idx.sort((x, y) -> Float.compare(scores[y], scores[x]));
            gt.add(new ArrayList<>(idx.subList(0, topK)));
        }

        String joinName = "celljoin_" + (fusedSources ? "" : "plain_") + vsf + "_join";
        double joinRecall = mergeAndRecall(graphs, live, perSource, vsf, all, queries, gt, topK, joinName, configure);
        System.out.printf("Cell-join merge recall (%s, %s sources): %.4f%n",
                          vsf, fusedSources ? "fused" : "full-precision", joinRecall);
        try (ReaderSupplier rs = ReaderSupplierFactory.open(testDirectory.resolve(joinName))) {
            var merged = OnDiskGraphIndex.load(rs);
            assertEquals("quantized feature in the output", fusedSources, merged.getFeatures().containsKey(FeatureId.FUSED_PQ));
        }
        // Against exhaustive ground truth at this size a working merge scores well above this and a
        // broken one scores near zero. The earlier reference was a second, graph-search merge of the
        // same sources; that is no longer a mode of the compactor.
        assertTrue("cell-join recall " + joinRecall + " against ground truth", joinRecall >= 0.30);
        for (var r : rss) r.close();
    }

    /**
     * jvector's DOT_PRODUCT similarity, (1 + dot) / 2, assumes unit vectors. On raw Gaussian
     * vectors the score is routinely negative, and the searcher's hierarchy descent runs each upper
     * layer at threshold 0, so a sub-zero entry node yields an empty layer result and trips its
     * size == 1 assertion. Every DOT_PRODUCT input here must be normalised.
     */
    private static void normalizeAll(List<VectorFloat<?>> vs) {
        for (var v : vs) {
            float n2 = 0;
            for (int d = 0; d < v.length(); d++) n2 += v.get(d) * v.get(d);
            float inv = n2 == 0 ? 0 : (float) (1.0 / Math.sqrt(n2));
            for (int d = 0; d < v.length(); d++) v.set(d, v.get(d) * inv);
        }
    }

    private List<VectorFloat<?>> seededVectors(java.util.Random rnd, int n, int dim) {
        List<VectorFloat<?>> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            VectorFloat<?> v = vectorTypeSupport.createFloatVector(dim);
            for (int d = 0; d < dim; d++) v.set(d, (float) rnd.nextGaussian());
            out.add(v);
        }
        return out;
    }

    private double mergeAndRecall(List<OnDiskGraphIndex> graphs, List<FixedBitSet> live, int perSource,
                                  VectorSimilarityFunction vsf, List<VectorFloat<?>> all,
                                  List<VectorFloat<?>> queries, List<List<Integer>> gt, int topK,
                                  String name) throws Exception {
        return mergeAndRecall(graphs, live, perSource, vsf, all, queries, gt, topK, name, c -> c);
    }

    private double mergeAndRecall(List<OnDiskGraphIndex> graphs, List<FixedBitSet> live, int perSource,
                                  VectorSimilarityFunction vsf, List<VectorFloat<?>> all,
                                  List<VectorFloat<?>> queries, List<List<Integer>> gt, int topK,
                                  String name, java.util.function.UnaryOperator<OnDiskGraphIndexCompactor> configure) throws Exception {
        int nSrc = graphs.size();
        int total = nSrc * perSource;
        var compactor = configure.apply(new OnDiskGraphIndexCompactor(graphs, live, vsf, null));
        var outputPath = testDirectory.resolve(name);
        compactor.compact(outputPath);
        assertTrue("level-0 candidates should come from cell scans", compactor.cellScanCount() > 0);
        var effective = compactor.ordinalMappers();
        int[] newToDataset = new int[total];
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            for (int i = 0; i < perSource; i++) {
                newToDataset[effective.get(sIdx).oldToNew(i)] = sIdx * perSource + i;
            }
        }
        try (ReaderSupplier rs = ReaderSupplierFactory.open(outputPath)) {
            var compactGraph = OnDiskGraphIndex.load(rs);
            List<VectorFloat<?>> reordered = new ArrayList<>(total);
            for (int n = 0; n < total; n++) reordered.add(all.get(newToDataset[n]));
            var reorderedRavv = new ListRandomAccessVectorValues(reordered, dimension);
            // the two-phase write must leave every output vector intact
            try (var view = compactGraph.getView()) {
                var v = vectorTypeSupport.createFloatVector(dimension);
                for (int n = 0; n < total; n++) {
                    view.getVectorInto(n, v, 0);
                    for (int d = 0; d < dimension; d++) {
                        assertEquals("output vector " + n, reordered.get(n).get(d), v.get(d), 0f);
                    }
                }
            }
            try (GraphSearcher searcher = new GraphSearcher(compactGraph)) {
                int hits = 0;
                for (int qi = 0; qi < queries.size(); qi++) {
                    SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(queries.get(qi), vsf, reorderedRavv);
                    SearchResult sr = searcher.search(ssp, topK, Bits.ALL);
                    for (var ns : sr.getNodes()) {
                        if (gt.get(qi).contains(newToDataset[ns.node])) hits++;
                    }
                }
                return (double) hits / (queries.size() * topK);
            }
        }
    }

    /**
     * Every node of the merged base layer is reachable from the entry node: the merge selects each node's edges on
     * its own, which leaves about one node in a hundred with no in-edge, and reconnects them afterwards as the
     * builder's cleanup() does. With the repair off those nodes stay unreachable; with it on, none is, with and
     * without deletions.
     */
    @Test
    public void testMergedGraphReconnectsUnreachableNodes() throws Exception {
        var rnd = new java.util.Random(863);
        int nSrc = 4, perSource = 4000;
        for (var vsf : new VectorSimilarityFunction[] {VectorSimilarityFunction.DOT_PRODUCT, VectorSimilarityFunction.COSINE}) {
            List<Path> paths = new ArrayList<>();
            for (int s = 0; s < nSrc; s++) {
                paths.add(buildPlainSourceGraph(seededVectors(rnd, perSource, dimension), vsf, true, "reconnect_src_" + vsf + "_" + s));
            }
            // the premise, on the sources the repair is then checked on; a COSINE merge of these sources happens to leave none
            int unrepaired = mergeAndCountUnreachable(paths, vsf, 0.0, "reconnect_off_" + vsf, false);
            if (vsf == VectorSimilarityFunction.DOT_PRODUCT) assertTrue("the merge leaves nodes unreachable until the repair runs", unrepaired > 0);
            for (double dead : new double[] {0.0, 0.3}) {
                assertEquals(vsf + ": base-layer nodes unreachable from the entry node, " + dead + " deleted",
                             0, mergeAndCountUnreachable(paths, vsf, dead, "reconnect_merged_" + vsf + "_" + dead, true));
            }
        }
    }

    /**
     * A fused output's repaired records keep their codes in step with their edges: after the repair, every slot's
     * code is the code of the neighbour in that slot, and the graph still searches.
     */
    @Test
    public void testMergedFusedGraphReconnectsWithCodesInStep() throws Exception {
        var rnd = new java.util.Random(864);
        VectorSimilarityFunction vsf = VectorSimilarityFunction.DOT_PRODUCT;
        int nSrc = 3, perSource = 3000;
        List<Path> paths = new ArrayList<>();
        for (int s = 0; s < nSrc; s++) {
            paths.add(buildFusedSourceGraph(seededVectors(rnd, perSource, dimension), vsf, true, "reconnect_fused_src_" + s));
        }
        List<ReaderSupplier> suppliers = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        try {
            for (Path path : paths) {
                var rs = ReaderSupplierFactory.open(path);
                suppliers.add(rs);
                var g = OnDiskGraphIndex.load(rs);
                var lv = new FixedBitSet(g.getIdUpperBound());
                lv.set(0, g.getIdUpperBound());
                graphs.add(g);
                live.add(lv);
            }
            // the premise: this merge strands nodes until the repair runs, so the repair below does replace edges
            assertTrue("the fused merge leaves nodes unreachable until the repair runs",
                       mergeAndCountUnreachable(paths, vsf, 0.0, "reconnect_fused_off", false) > 0);
            Path out = testDirectory.resolve("reconnect_fused_merged");
            // with the search-based repair run afterwards as a check: it walks the result and finds nothing to reinsert
            System.setProperty("jvector.compaction.verifyReconnect", "true");
            try {
                new OnDiskGraphIndexCompactor(graphs, live, vsf, null).compact(out);
            } finally {
                System.clearProperty("jvector.compaction.verifyReconnect");
            }
            try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals("unreachable nodes after the repair", 0, unreachableFromEntry(merged));
                var fused = (FusedPQ) merged.getFeatures().get(FeatureId.FUSED_PQ);
                var pq = fused.getCompressor();
                int codeSize = fused.codeSize();
                try (var view = merged.getView()) {
                    var vec = vectorTypeSupport.createFloatVector(dimension);
                    var code = vectorTypeSupport.createByteSequence(codeSize);
                    byte[] stored = new byte[codeSize * merged.getDegree(0)];
                    int edges = 0;
                    for (var nodes = merged.getNodes(0); nodes.hasNext(); ) {
                        int node = nodes.nextInt();
                        var it = view.getNeighborsIterator(0, node);
                        int[] nbrs = new int[it.size()];
                        for (int k = 0; k < nbrs.length; k++) nbrs[k] = it.nextInt();
                        view.featureReaderForNode(node, FeatureId.FUSED_PQ).readFully(stored);
                        for (int k = 0; k < nbrs.length; k++) {
                            view.getVectorInto(nbrs[k], vec, 0);
                            code.zero();
                            pq.encodeTo(vec, code);
                            for (int b = 0; b < codeSize; b++) {
                                assertEquals("code of node " + node + " slot " + k, code.get(b), stored[k * codeSize + b]);
                            }
                            edges++;
                        }
                    }
                    assertTrue(edges > 0);
                    try (var searcher = new GraphSearcher(merged)) {
                        assertSearchesFind(searcher, merged, view, vsf);
                    }
                }
                merged.close();
            }
        } finally {
            for (var g : graphs) g.close();
            for (var rs : suppliers) rs.close();
        }
    }

    /** Merges the graphs at {@code paths} with a share {@code dead} of their nodes deleted; how many base-layer nodes are unreachable. */
    private int mergeAndCountUnreachable(List<Path> paths, VectorSimilarityFunction vsf, double dead, String name, boolean reconnect) throws Exception {
        List<ReaderSupplier> suppliers = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        try {
            var deaths = new java.util.Random(7);
            for (Path path : paths) {
                var rs = ReaderSupplierFactory.open(path);
                suppliers.add(rs);
                var g = OnDiskGraphIndex.load(rs);
                var lv = new FixedBitSet(g.getIdUpperBound());
                for (int i = 0; i < g.getIdUpperBound(); i++) {
                    if (deaths.nextDouble() >= dead) lv.set(i);
                }
                graphs.add(g);
                live.add(lv);
            }
            Path out = testDirectory.resolve(name);
            new OnDiskGraphIndexCompactor(graphs, live, vsf, null).withReconnect(reconnect).compact(out);
            try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
                var merged = OnDiskGraphIndex.load(rs);
                int unreached = unreachableFromEntry(merged);
                // the compactor's own verify walk agrees with this test's, on a graph left stranded and on one repaired
                int entry;
                try (var view = merged.getView()) {
                    entry = view.entryNode().node;
                }
                assertEquals("countUnreachable vs the test's walk, reconnect=" + reconnect, unreached,
                             OnDiskGraphReconnect.countUnreachable(out, entry));
                // searches over the repaired records find the exact nearest neighbour of stored vectors: a sample of
                // nodes, since a repair edge is placed for reachability, not for the greedy descent, so one node (the
                // chain's root in particular, linked from the entry node by ordinal) can be reachable yet missed
                if (reconnect) {
                    try (var searcher = new GraphSearcher(merged); var view = merged.getView()) {
                        assertSearchesFind(searcher, merged, view, vsf);
                    }
                }
                merged.close();
                return unreached;
            }
        } finally {
            for (var g : graphs) g.close();
            for (var rs : suppliers) rs.close();
        }
    }

    private VectorFloat<?> storedVector(OnDiskGraphIndex.View view, int node) {
        var v = vectorTypeSupport.createFloatVector(dimension);
        view.getVectorInto(node, v, 0);
        return v;
    }

    /**
     * Top-100 searches for the vectors of 32 nodes spread over the graph return each node's exact nearest neighbour
     * (brute force) for all but a few: a repair edge is placed for reachability, not for the greedy descent, so a
     * repaired node can be reachable yet off the search's path (node 0, the chain's root linked from the entry node
     * by ordinal, is left out of the sample for that reason).
     */
    private void assertSearchesFind(GraphSearcher searcher, OnDiskGraphIndex graph, OnDiskGraphIndex.View view,
                                    VectorSimilarityFunction vsf) {
        int n = graph.getIdUpperBound(), queries = 32, found = 0;
        for (int q = 0; q < queries; q++) {
            int query = (int) ((long) n * (2 * q + 1) / (2 * queries));
            int nearest = exactNearest(graph, view, query, vsf);
            var result = searcher.search(DefaultSearchScoreProvider.exact(storedVector(view, query), vsf, view), 100, Bits.ALL).getNodes();
            for (var ns : result) {
                if (ns.node == nearest) {
                    found++;
                    break;
                }
            }
        }
        assertTrue("searches finding the exact nearest neighbour: " + found + " of " + queries, found >= queries - 4);
    }

    /**
     * The chain pass splits the nodes without a chain edge into tasks only above a thousand or so of them, so on these
     * sources it runs in one task and its locking and spare-bit arbitration never run against another thread. This
     * forces eight tasks over the same merge: the repair must still leave nothing unreachable.
     */
    @Test
    public void testChainPassRepairsInParallel() throws Exception {
        var rnd = new java.util.Random(863);
        int nSrc = 4, perSource = 4000;
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        List<Path> paths = new ArrayList<>();
        for (int s = 0; s < nSrc; s++) {
            paths.add(buildPlainSourceGraph(seededVectors(rnd, perSource, dimension), vsf, true, "reconnect_parallel_src_" + s));
        }
        assertTrue("the merge leaves nodes unreachable until the repair runs",
                   mergeAndCountUnreachable(paths, vsf, 0.0, "reconnect_parallel_off", false) > 0);
        OnDiskGraphReconnect.minTasks = 8;
        try {
            assertEquals("nodes unreachable after the repair ran in eight tasks", 0,
                         mergeAndCountUnreachable(paths, vsf, 0.0, "reconnect_parallel_on", true));
        } finally {
            OnDiskGraphReconnect.minTasks = 1;
        }
    }

    /**
     * The entry node's every edge can be some node's only chain edge once the repairs have spent the spares around it
     * (a small graph, a low degree), and then it cannot take the edge to node 0 itself. The chain pass links node 0
     * from the nearest node the entry reaches instead, and leaves the entry node's own edges alone. Forced here by
     * running the pass with every spare bit clear and a node whose full list holds only larger ordinals as the entry.
     */
    @Test
    public void testNodeZeroLinkedThroughTheEntryNodesNeighbours() throws Exception {
        var rnd = new java.util.Random(431);
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        List<Path> paths = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            paths.add(buildPlainSourceGraph(seededVectors(rnd, 300, dimension), vsf, true, "entry_hops_src_" + s));
        }
        assertEquals(0, mergeAndCountUnreachable(paths, vsf, 0.0, "entry_hops", true));
        Path out = testDirectory.resolve("entry_hops");
        int upper, degree, entry = -1;
        int[] entryEdges = null;
        try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
            var merged = OnDiskGraphIndex.load(rs);
            upper = merged.getIdUpperBound();
            degree = merged.getDegree(0);
            try (var view = merged.getView()) {
                for (int node = 1; node < upper && entry < 0; node++) {
                    int[] edges = new int[degree];
                    int m = 0;
                    boolean onlyChainEdges = true;
                    for (var it = view.getNeighborsIterator(0, node); it.hasNext(); ) {
                        int nb = it.nextInt();
                        edges[m++] = nb;
                        onlyChainEdges &= nb > node;
                    }
                    if (m == degree && onlyChainEdges) {
                        entry = node;
                        entryEdges = edges;
                    }
                }
            }
            merged.close();
        }
        assertTrue("a node with a full list of larger ordinals, as the forced entry", entry > 0);
        var once = new AtomicFixedBitSet(upper);
        for (int i = 0; i < upper; i++) once.set(i);          // nothing to repair: only the entry link runs
        var twice = new AtomicFixedBitSet(upper);               // and no spare anywhere, so the entry cannot give up an edge
        long[] linked = OnDiskGraphReconnect.linkChain(out, once, twice, entry, ForkJoinPool.commonPool());
        assertEquals("node 0 is linked from a node the entry reaches", 1, linked[4]);
        assertEquals("nothing is unreachable from the forced entry", 0, OnDiskGraphReconnect.countUnreachable(out, entry));
        try (ReaderSupplier rs = ReaderSupplierFactory.open(out)) {
            var merged = OnDiskGraphIndex.load(rs);
            try (var view = merged.getView()) {
                int[] after = new int[degree];
                int m = 0;
                for (var it = view.getNeighborsIterator(0, entry); it.hasNext(); ) after[m++] = it.nextInt();
                assertArrayEquals("the entry node's chain edges are kept", entryEdges, after);
            }
            merged.close();
        }
    }

    /**
     * A low node whose every predecessor is full of edges that are other nodes' only chain edges, with no spare in
     * reach, cannot be linked by any of them under the usual rule (a small graph after the repairs have spent the spares).
     * The chain pass then takes over a predecessor's edge to a node past it and links that node from the new one.
     * Forced here on node 1, whose only predecessor is node 0: node 0's record is edited so it has no edge to node 1 and
     * node 1's so it shares a target with node 0, then the pass runs with node 1 as the one missing a chain edge and
     * every spare bit clear.
     */
    @Test
    public void testNodeLinkedByTakingOverAPredecessorsEdge() throws Exception {
        var rnd = new java.util.Random(977);
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        List<Path> paths = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            paths.add(buildPlainSourceGraph(seededVectors(rnd, 300, dimension), vsf, true, "swap_src_" + s));
        }
        assertEquals(0, mergeAndCountUnreachable(paths, vsf, 0.0, "swap_merge", true));
        Path out = testDirectory.resolve("swap_merge");
        int upper, degree, entry, target;
        try (ReaderSupplier rs = ReaderSupplierFactory.open(out);
             var channel = java.nio.channels.FileChannel.open(out, java.nio.file.StandardOpenOption.READ, java.nio.file.StandardOpenOption.WRITE)) {
            var merged = OnDiskGraphIndex.load(rs);
            upper = merged.getIdUpperBound();
            degree = merged.getDegree(0);
            try (var view = merged.getView()) {
                entry = view.entryNode().node;
                int[] l0 = readList(view, channel, 0, degree), l1 = readList(view, channel, 1, degree);
                // node 0: full, every edge to a larger ordinal (true of node 0), none to node 1
                l0 = java.util.Arrays.copyOf(l0, degree);
                for (int j = 0; j < degree; j++) {
                    if (l0[j] == 1 || l0[j] <= 0) {
                        int fresh = 2;
                        while (contains(l0, fresh)) fresh++;
                        l0[j] = fresh;
                    }
                }
                // node 1: shares a target past node 1 with node 0, so it can carry that target's chain edge
                target = -1;
                for (int nb : l0) if (nb > 1 && contains(l1, nb)) target = nb;
                if (target < 0) {
                    target = l0[0];
                    l1 = java.util.Arrays.copyOf(l1, Math.max(1, l1.length));
                    l1[l1.length - 1] = target;
                }
                writeList(view, channel, 0, l0);
                writeList(view, channel, 1, l1);
            }
            merged.close();
        }
        var once = new AtomicFixedBitSet(upper);
        for (int i = 0; i < upper; i++) if (i != 1) once.set(i);
        var twice = new AtomicFixedBitSet(upper);               // no spares: node 0 refuses under the usual rule
        twice.set(target);   // except the target both nodes link, which has two chain edges; the swap leaves it one
        long[] linked = OnDiskGraphReconnect.linkChain(out, once, twice, entry, ForkJoinPool.commonPool());
        assertEquals("nodes left without a chain edge", 0, linked[3]);
        assertEquals("linked from a predecessor (by takeover)", 1, linked[2]);
        assertFalse("the target's spare went with the edge the swap repointed", twice.get(target));
        try (ReaderSupplier rs = ReaderSupplierFactory.open(out);
             var channel = java.nio.channels.FileChannel.open(out, java.nio.file.StandardOpenOption.READ)) {
            var merged = OnDiskGraphIndex.load(rs);
            try (var view = merged.getView()) {
                int[] l0 = readList(view, channel, 0, degree), l1 = readList(view, channel, 1, degree);
                assertTrue("node 0 now links node 1", contains(l0, 1));
                assertTrue("node 1 still carries the target it took over", contains(l1, target));
                assertEquals("node 0 gave up exactly one edge", degree, l0.length);
            }
            merged.close();
        }
    }

    private static boolean contains(int[] a, int x) {
        for (int v : a) if (v == x) return true;
        return false;
    }

    /** The level-0 neighbour list of {@code node} as stored: a count followed by the slots. */
    private static int[] readList(OnDiskGraphIndex.View view, java.nio.channels.FileChannel channel, int node, int degree) throws IOException {
        var buf = java.nio.ByteBuffer.allocate(Integer.BYTES * (1 + degree)).order(java.nio.ByteOrder.BIG_ENDIAN);
        long at = view.neighborsOffsetFor(0, node);
        while (buf.hasRemaining()) {
            int r = channel.read(buf, at + buf.position());
            if (r < 0) throw new java.io.EOFException();
        }
        int count = buf.getInt(0);
        int[] list = new int[count];
        for (int i = 0; i < count; i++) list[i] = buf.getInt(Integer.BYTES * (1 + i));
        return list;
    }

    private static void writeList(OnDiskGraphIndex.View view, java.nio.channels.FileChannel channel, int node, int[] list) throws IOException {
        var buf = java.nio.ByteBuffer.allocate(Integer.BYTES * (1 + list.length)).order(java.nio.ByteOrder.BIG_ENDIAN);
        buf.putInt(0, list.length);
        for (int i = 0; i < list.length; i++) buf.putInt(Integer.BYTES * (1 + i), list[i]);
        long at = view.neighborsOffsetFor(0, node);
        while (buf.hasRemaining()) at += channel.write(buf, at);
    }

    /** The stored node whose vector scores best against node {@code query}'s vector, by brute force. */
    private int exactNearest(OnDiskGraphIndex graph, OnDiskGraphIndex.View view, int query, VectorSimilarityFunction vsf) {
        var q = storedVector(view, query);
        var v = vectorTypeSupport.createFloatVector(dimension);
        int best = -1;
        float bestScore = Float.NEGATIVE_INFINITY;
        for (var nodes = graph.getNodes(0); nodes.hasNext(); ) {
            int node = nodes.nextInt();
            view.getVectorInto(node, v, 0);
            float score = vsf.compare(q, v);
            if (score > bestScore) {
                bestScore = score;
                best = node;
            }
        }
        return best;
    }

    /** How many base-layer nodes a walk from the entry node does not reach. */
    static int unreachableFromEntry(OnDiskGraphIndex graph) throws IOException {
        try (var view = graph.getView()) {
            int upper = graph.getIdUpperBound();
            var seen = new FixedBitSet(upper);
            var queue = new java.util.ArrayDeque<Integer>();
            int entry = view.entryNode().node;
            seen.set(entry);
            queue.add(entry);
            while (!queue.isEmpty()) {
                int node = queue.poll();
                for (var it = view.getNeighborsIterator(0, node); it.hasNext(); ) {
                    int nb = it.nextInt();
                    if (nb >= 0 && !seen.get(nb)) {
                        seen.set(nb);
                        queue.add(nb);
                    }
                }
            }
            int unreached = 0;
            for (var nodes = graph.getNodes(0); nodes.hasNext(); ) {
                if (!seen.get(nodes.nextInt())) unreached++;
            }
            return unreached;
        }
    }

    /** Fused-PQ source graph over {@code vecs}; {@code hierarchy} adds upper layers (needed for cell assignment). */
    private Path buildFusedSourceGraph(List<VectorFloat<?>> vecs, VectorSimilarityFunction vsf, boolean hierarchy, String name) throws IOException {
        RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(vecs, dimension);
        ProductQuantization pq = ProductQuantization.compute(ravv, 8, 256, true, UNWEIGHTED, simdExecutor, parallelExecutor);
        PQVectors pqv = (PQVectors) pq.encodeAll(ravv, simdExecutor);
        var bsp = BuildScoreProvider.pqBuildScoreProvider(vsf, pqv);
        var builder = new GraphIndexBuilder(bsp, dimension, 16, 100, 1.2f, 1.2f, hierarchy, true, simdExecutor, parallelExecutor);
        var graph = builder.getGraph();
        var outputPath = testDirectory.resolve(name);
        Map<FeatureId, IntFunction<Feature.State>> writeSuppliers = new EnumMap<>(FeatureId.class);
        writeSuppliers.put(FeatureId.INLINE_VECTORS, ordinal -> new InlineVectors.State(ravv.getVector(ordinal)));
        var identityMapper = new OrdinalMapper.IdentityMapper(ravv.size() - 1);
        var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, outputPath);
        writerBuilder.withMapper(identityMapper);
        writerBuilder.with(new InlineVectors(dimension));
        writerBuilder.with(new FusedPQ(graph.maxDegree(), pq));
        var writer = writerBuilder.build();
        for (var node = 0; node < ravv.size(); node++) {
            var stateMap = new EnumMap<FeatureId, Feature.State>(FeatureId.class);
            stateMap.put(FeatureId.INLINE_VECTORS, writeSuppliers.get(FeatureId.INLINE_VECTORS).apply(node));
            writer.writeInline(node, stateMap);
            builder.addGraphNode(node, ravv.getVector(node));
        }
        builder.cleanup();
        writeSuppliers.put(FeatureId.FUSED_PQ, ordinal -> new FusedPQ.State(graph.getView(), pqv, ordinal));
        writer.write(writeSuppliers);
        return outputPath;
    }

    /**
     * Merge of jittered copies of a small vector pool (near-duplicate sources): exercises the
     * reverse-offer fold on heavily overlapping neighbourhoods and validates recall of the merged
     * output against brute-force ground truth.
     */
    @Test
    public void testNearDuplicateMergeRecall() throws Exception {
        int poolSize = 64;
        int perSource = 320;
        int nSrc = 3;
        List<VectorFloat<?>> pool = createRandomVectors(poolSize, dimension);
        var rnd = new java.util.Random(12345);

        List<VectorFloat<?>> all = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            List<VectorFloat<?>> vecs = new ArrayList<>(perSource);
            for (int i = 0; i < perSource; i++) {
                VectorFloat<?> b = pool.get(i % poolSize);
                VectorFloat<?> v = vectorTypeSupport.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) {
                    v.set(d, b.get(d) + (float) (rnd.nextGaussian() * 1e-3));
                }
                vecs.add(v);
            }
            Path path = buildFusedSourceGraph(vecs, similarityFunction, false, "neardup_src_" + sIdx);
            rss.add(ReaderSupplierFactory.open(path));
            graphs.add(OnDiskGraphIndex.load(rss.get(sIdx)));
            var lv = new FixedBitSet(perSource);
            lv.set(0, perSource);
            live.add(lv);
            all.addAll(vecs);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, live, similarityFunction, null);
        var outputPath = testDirectory.resolve("neardup_compacted");
        compactor.compact(outputPath);

        // recall of the merged output vs brute force over the union
        int total = nSrc * perSource;
        var effective = compactor.ordinalMappers();
        int[] newToDataset = new int[total];
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            for (int i = 0; i < perSource; i++) {
                int newOrd = effective.get(sIdx).oldToNew(i);
                newToDataset[newOrd] = sIdx * perSource + i;
            }
        }
        int topK = 10;
        List<VectorFloat<?>> queries = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            queries.add(all.get(rnd.nextInt(all.size())));
        }
        List<List<Integer>> gt = new ArrayList<>();
        for (var q : queries) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < total; i++) idx.add(i);
            idx.sort((a, b) -> Float.compare(
                    similarityFunction.compare(q, all.get(b)),
                    similarityFunction.compare(q, all.get(a))));
            gt.add(new ArrayList<>(idx.subList(0, topK)));
        }
        try (ReaderSupplier rs = ReaderSupplierFactory.open(outputPath)) {
            var compactGraph = OnDiskGraphIndex.load(rs);
            List<VectorFloat<?>> reordered = new ArrayList<>(total);
            for (int n = 0; n < total; n++) {
                reordered.add(all.get(newToDataset[n]));
            }
            var reorderedRavv = new ListRandomAccessVectorValues(reordered, dimension);
            try (GraphSearcher searcher = new GraphSearcher(compactGraph)) {
                int hits = 0;
                for (int qi = 0; qi < queries.size(); qi++) {
                    SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(queries.get(qi), similarityFunction, reorderedRavv);
                    SearchResult sr = searcher.search(ssp, topK, Bits.ALL);
                    for (var ns : sr.getNodes()) {
                        if (gt.get(qi).contains(newToDataset[ns.node])) hits++;
                    }
                }
                double recall = (double) hits / (queries.size() * topK);
                System.out.printf("Near-duplicate merge recall: %.4f%n", recall);
                // near-duplicate pools make GT ties common; the bar is deliberately moderate
                assertTrue("near-duplicate merge recall should be >= 0.5, got " + recall, recall >= 0.5);
            }
        }
        for (var r : rss) r.close();
    }

    /** Inline-vectors-only source graph with the same build parameters as
     *  {@link #buildFusedSourceGraph}, so sidecar-vs-fused comparisons share source quality. */
    /**
     * A source written with holes, as Cassandra's one-to-many layout writes them (node {@code i} at
     * ordinal {@code 7i}, every other ordinal a placeholder, so {@code getIdUpperBound()} is seven
     * times {@code size(0)}), merged with a dense source: every live node of both lands at a unique
     * ordinal with its vector, every hole and deleted node is {@link OrdinalMapper#OMITTED}.
     */
    @Test
    public void testCompactSourceWithHoles() throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.COSINE;
        int n = 3000;
        java.util.Random rnd = new java.util.Random(20261113);
        List<VectorFloat<?>> holed = seededVectors(rnd, n, dimension), dense = seededVectors(rnd, n, dimension);
        // holed source: node i written at ordinal stride*i, so all but one ordinal in stride is a hole
        int stride = 7;
        var ravv = new ListRandomAccessVectorValues(holed, dimension);
        var builder = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, vsf), dimension, 16, 100, 1.2f, 1.2f, true, true, simdExecutor, parallelExecutor);
        var graph = builder.build(ravv);
        Path holedPath = testDirectory.resolve("holes_src");
        Map<Integer, Integer> map = new HashMap<>();
        for (int i = 0; i < n; i++) map.put(i, stride * i);
        var wb = new OnDiskGraphIndexWriter.Builder(graph, holedPath).with(new InlineVectors(dimension)).withMap(map);
        try (var writer = wb.build()) {
            var sup = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            sup.put(FeatureId.INLINE_VECTORS, ordinal -> new InlineVectors.State(ravv.getVector(ordinal)));
            writer.write(sup);
        }
        Path densePath = buildPlainSourceGraph(dense, vsf, true, "holes_dense");
        try (var rs0 = ReaderSupplierFactory.open(holedPath); var rs1 = ReaderSupplierFactory.open(densePath)) {
            var g0 = OnDiskGraphIndex.load(rs0);
            var g1 = OnDiskGraphIndex.load(rs1);
            assertEquals(n, g0.size(0));
            assertEquals(stride * (n - 1) + 1, g0.getIdUpperBound());
            var live0 = new FixedBitSet(g0.getIdUpperBound());
            for (int i = 0; i < n; i++) if (i % 10 != 3) live0.set(stride * i);
            var live1 = new FixedBitSet(n);
            for (int i = 0; i < n; i++) if (i % 7 != 2) live1.set(i);
            int count = live0.cardinality() + live1.cardinality();
            Path out = testDirectory.resolve("holes_out");
            var compactor = new OnDiskGraphIndexCompactor(List.of(g0, g1), List.of(live0, live1), vsf, null);
            compactor.compact(out);
            var mappers = compactor.ordinalMappers();
            VectorFloat<?>[] expected = new VectorFloat<?>[count];
            for (int ord = 0; ord < g0.getIdUpperBound(); ord++) {
                int m = mappers.get(0).oldToNew(ord);
                if (live0.get(ord)) { assertTrue("ordinal " + m, m >= 0 && m < count); assertTrue("two nodes at " + m, expected[m] == null); expected[m] = holed.get(ord / stride); }
                else assertEquals(OrdinalMapper.OMITTED, m);
            }
            for (int ord = 0; ord < n; ord++) {
                int m = mappers.get(1).oldToNew(ord);
                if (live1.get(ord)) { assertTrue("ordinal " + m, m >= 0 && m < count); assertTrue("two nodes at " + m, expected[m] == null); expected[m] = dense.get(ord); }
                else assertEquals(OrdinalMapper.OMITTED, m);
            }
            try (var rs = ReaderSupplierFactory.open(out)) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals(count, merged.size(0));
                try (var view = merged.getView()) {
                    var v = vectorTypeSupport.createFloatVector(dimension);
                    for (int i = 0; i < count; i++) { view.getVectorInto(i, v, 0); assertVecEquals(expected[i], v, i); }
                }
            }
        }
    }

    /**
     * A caller may mark a source's gaps live (here every ordinal of the gapped source but its deleted nodes): the
     * compactor drops the gaps' placeholder records, whole and per shard, so the output holds only real nodes.
     */
    @Test
    public void testCompactSourceWithHolesMarkedLive() throws Exception {
        VectorSimilarityFunction vsf = VectorSimilarityFunction.COSINE;
        int n = 2000, stride = 5;
        java.util.Random rnd = new java.util.Random(20261208);
        List<VectorFloat<?>> holed = seededVectors(rnd, n, dimension), dense = seededVectors(rnd, n, dimension);
        var ravv = new ListRandomAccessVectorValues(holed, dimension);
        var builder = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, vsf), dimension, 16, 100, 1.2f, 1.2f, true, true, simdExecutor, parallelExecutor);
        var graph = builder.build(ravv);
        Path holedPath = testDirectory.resolve("holes_live_src");
        Map<Integer, Integer> map = new HashMap<>();
        for (int i = 0; i < n; i++) map.put(i, stride * i + 1); // a gap before every node, ordinal 0 included
        try (var writer = new OnDiskGraphIndexWriter.Builder(graph, holedPath).with(new InlineVectors(dimension)).withMap(map).build()) {
            var sup = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            sup.put(FeatureId.INLINE_VECTORS, ordinal -> new InlineVectors.State(ravv.getVector(ordinal)));
            writer.write(sup);
        }
        Path densePath = buildPlainSourceGraph(dense, vsf, true, "holes_live_dense");
        try (var rs0 = ReaderSupplierFactory.open(holedPath); var rs1 = ReaderSupplierFactory.open(densePath)) {
            var g0 = OnDiskGraphIndex.load(rs0);
            var g1 = OnDiskGraphIndex.load(rs1);
            var live0 = new FixedBitSet(g0.getIdUpperBound());
            live0.set(0, g0.getIdUpperBound());
            for (int i = 0; i < n; i += 9) live0.clear(stride * i + 1); // deleted nodes
            var live1 = new FixedBitSet(n);
            live1.set(0, n);
            int realLive0 = 0;
            for (int i = 0; i < n; i++) if (i % 9 != 0) realLive0++;
            int count = realLive0 + n;

            Path out = testDirectory.resolve("holes_live_out");
            var compactor = new OnDiskGraphIndexCompactor(List.of(g0, g1), List.of(live0, live1), vsf, null);
            compactor.compact(out);
            var mapper0 = compactor.ordinalMappers().get(0);
            VectorFloat<?>[] expected = new VectorFloat<?>[count];
            for (int ord = 0; ord < g0.getIdUpperBound(); ord++) {
                int m = mapper0.oldToNew(ord);
                boolean real = ord % stride == 1 && (ord / stride) % 9 != 0;
                if (!real) { assertEquals("ordinal " + ord, OrdinalMapper.OMITTED, m); continue; }
                assertTrue("ordinal " + m, m >= 0 && m < count);
                expected[m] = holed.get(ord / stride);
            }
            for (int ord = 0; ord < n; ord++) expected[compactor.ordinalMappers().get(1).oldToNew(ord)] = dense.get(ord);
            try (var rs = ReaderSupplierFactory.open(out)) {
                var merged = OnDiskGraphIndex.load(rs);
                assertEquals(count, merged.size(0));
                assertEquals(count, merged.getIdUpperBound());
                try (var view = merged.getView()) {
                    var v = vectorTypeSupport.createFloatVector(dimension);
                    for (int i = 0; i < count; i++) { view.getVectorInto(i, v, 0); assertVecEquals(expected[i], v, i); }
                }
            }

            // per shard: the caller's shard bitsets cover the gaps too
            var shard0 = live0.clone();
            var shard1 = live1.clone();
            Path shardOut = testDirectory.resolve("holes_live_shard");
            var shardMappers = new OnDiskGraphIndexCompactor(List.of(g0, g1), List.of(live0, live1), vsf, null)
                    .sharded().compactShard(List.of(shard0, shard1), shardOut);
            for (int ord = 0; ord < g0.getIdUpperBound(); ord++) {
                boolean real = ord % stride == 1 && (ord / stride) % 9 != 0;
                if (!real) assertEquals("shard ordinal " + ord, OrdinalMapper.OMITTED, shardMappers.get(0).oldToNew(ord));
            }
            try (var rs = ReaderSupplierFactory.open(shardOut)) {
                assertEquals(count, OnDiskGraphIndex.load(rs).size(0));
            }
        }
    }

    private Path buildPlainSourceGraph(List<VectorFloat<?>> vecs, VectorSimilarityFunction vsf, boolean hierarchy, String name) throws IOException {
        var ravv = new ListRandomAccessVectorValues(vecs, dimension);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
        var builder = new GraphIndexBuilder(bsp, dimension, 16, 100, 1.2f, 1.2f, hierarchy, true, simdExecutor, parallelExecutor);
        var graph = builder.build(ravv);
        Path path = testDirectory.resolve(name);
        var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, path);
        writerBuilder.with(new InlineVectors(dimension));
        try (var writer = writerBuilder.build()) {
            var writeSuppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            writeSuppliers.put(FeatureId.INLINE_VECTORS, ordinal -> new InlineVectors.State(ravv.getVector(ordinal)));
            writer.write(writeSuppliers);
        }
        return path;
    }

    /**
     * Sidecar-parity counterpart of {@link #testNearDuplicateMergeRecall()}: sources carry no fused
     * codes, so the merge must score cross-source hops from the pre-encoded code cache and still
     * reach the same recall bar on near-duplicate data.
     */
    @Test
    public void testSidecarParityNearDuplicateMerge() throws Exception {
        // COSINE: scored through PQVectors' cosine decoder over the code cache, then exact-rescored, with the full
        // parity stack (reassigned ordinals, code cache, reverse offers).
        sidecarParityMerge(VectorSimilarityFunction.COSINE);
    }

    @Test
    public void testSidecarParityLutScoring() throws Exception {
        // EUCLIDEAN: traversal scores through the cache-LUT (center-adjusted PQ), the path
        // production DOT/EUCLIDEAN merges take.
        sidecarParityMerge(VectorSimilarityFunction.EUCLIDEAN);
    }

    private void sidecarParityMerge(VectorSimilarityFunction vsf) throws Exception {
        int poolSize = 64;
        int perSource = 320;
        int nSrc = 3;
        List<VectorFloat<?>> pool = createRandomVectors(poolSize, dimension);
        var rnd = new java.util.Random(54321);

        List<VectorFloat<?>> all = new ArrayList<>();
        List<OnDiskGraphIndex> graphs = new ArrayList<>();
        List<ReaderSupplier> rss = new ArrayList<>();
        List<io.github.jbellis.jvector.quantization.CompressedVectors> compressed = new ArrayList<>();
        List<FixedBitSet> live = new ArrayList<>();
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            List<VectorFloat<?>> vecs = new ArrayList<>(perSource);
            for (int i = 0; i < perSource; i++) {
                VectorFloat<?> b = pool.get(i % poolSize);
                VectorFloat<?> v = vectorTypeSupport.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) {
                    v.set(d, b.get(d) + (float) (rnd.nextGaussian() * 1e-3));
                }
                vecs.add(v);
            }
            Path path = buildPlainSourceGraph(vecs, vsf, false, "sc_neardup_src_" + sIdx);
            rss.add(ReaderSupplierFactory.open(path));
            graphs.add(OnDiskGraphIndex.load(rss.get(sIdx)));
            var ravv = new ListRandomAccessVectorValues(vecs, dimension);
            ProductQuantization pq = ProductQuantization.compute(ravv, dimension / 2, 256, true, UNWEIGHTED, simdExecutor, parallelExecutor);
            compressed.add(pq.encodeAll(ravv, simdExecutor));
            var lv = new FixedBitSet(perSource);
            lv.set(0, perSource);
            live.add(lv);
            all.addAll(vecs);
        }

        var compactor = new OnDiskGraphIndexCompactor(graphs, compressed, live, vsf, null);
        var outputPath = testDirectory.resolve("sc_neardup_compacted_" + vsf);
        var pqOutPath = testDirectory.resolve("sc_neardup_pq_" + vsf);
        compactor.compact(outputPath, pqOutPath);

        // recall of the merged output vs brute force over the union
        int total = nSrc * perSource;
        var effective = compactor.ordinalMappers();
        int[] newToDataset = new int[total];
        for (int sIdx = 0; sIdx < nSrc; sIdx++) {
            for (int i = 0; i < perSource; i++) {
                int newOrd = effective.get(sIdx).oldToNew(i);
                newToDataset[newOrd] = sIdx * perSource + i;
            }
        }
        int topK = 10;
        List<VectorFloat<?>> queries = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            queries.add(all.get(rnd.nextInt(all.size())));
        }
        // Tie-aware ground truth: near-duplicate pools make top-K membership arbitrary among
        // equal-distance twins, so a result counts if its exact similarity clears the query's
        // kth-best similarity (minus float slack) rather than matching set identity.
        float[] kthSim = new float[queries.size()];
        for (int qi = 0; qi < queries.size(); qi++) {
            var q = queries.get(qi);
            float[] sims = new float[total];
            for (int i = 0; i < total; i++) {
                sims[i] = vsf.compare(q, all.get(i));
            }
            java.util.Arrays.sort(sims);
            kthSim[qi] = sims[total - topK];
        }
        try (ReaderSupplier rs = ReaderSupplierFactory.open(outputPath)) {
            var compactGraph = OnDiskGraphIndex.load(rs);
            List<VectorFloat<?>> reordered = new ArrayList<>(total);
            for (int n = 0; n < total; n++) {
                reordered.add(all.get(newToDataset[n]));
            }
            var reorderedRavv = new ListRandomAccessVectorValues(reordered, dimension);
            try (GraphSearcher searcher = new GraphSearcher(compactGraph)) {
                int hits = 0;
                for (int qi = 0; qi < queries.size(); qi++) {
                    SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(queries.get(qi), vsf, reorderedRavv);
                    SearchResult sr = searcher.search(ssp, topK, Bits.ALL);
                    for (var ns : sr.getNodes()) {
                        float sim = vsf.compare(queries.get(qi), all.get(newToDataset[ns.node]));
                        if (sim >= kthSim[qi] - 1e-6f) hits++;
                    }
                }
                double recall = (double) hits / (queries.size() * topK);
                System.out.printf("Sidecar-parity merge recall (tie-aware): %.4f%n", recall);
                assertTrue("sidecar-parity merge tie-aware recall should be >= 0.8, got " + recall, recall >= 0.8);
            }
        }
        // The merged sidecar must decode consistently under the retrained codebook.
        try (var rsCompressed = ReaderSupplierFactory.open(pqOutPath); var reader = rsCompressed.get()) {
            PQVectors mergedPqv = PQVectors.load(reader);
            assertEquals("merged PQVectors count", total, mergedPqv.count());
        }
        for (var r : rss) r.close();
    }

    /// Repro for #740: merging hierarchical sources whose dimension is below 8 throws.
    ///
    /// ## The bug
    ///
    /// When the sources have a hierarchy, the compactor builds cells and trains a "wide" PQ code
    /// for diversity comparisons with `wideSubspaces()` subspaces, which is
    /// `max(8, dimension / 4)`. `PQRetrainer.train` passes that straight to
    /// `ProductQuantization.compute`, which rejects more subspaces than dimensions
    /// (`getSubvectorSizesAndOffsets` throws `IllegalArgumentException`). So a hierarchical
    /// merge of 2- to 7-dimensional vectors, with at least 256 live vectors (the training
    /// minimum), fails before writing anything, even for a single source. Before #740 the same
    /// inputs compacted.
    ///
    /// ## The test
    ///
    /// Builds two hierarchical full-precision sources of 1,000 4-dimensional vectors each, compacts
    /// them, and expects an output graph holding every node. At `d5af1d7b` `compact()` throws
    /// `IllegalArgumentException: Number of subspaces must be less than or equal to the vector
    /// dimension`.
    @Test
    public void testCompactLowDimensionHierarchicalSources() throws Exception {
        dimension = 4;
        int perSource = 1000, nSrc = 2;
        var vsf = VectorSimilarityFunction.EUCLIDEAN;
        var rnd = new java.util.Random(20261013);
        List<ReaderSupplier> rss = new ArrayList<>();
        try {
            List<OnDiskGraphIndex> graphs = new ArrayList<>();
            List<FixedBitSet> live = new ArrayList<>();
            for (int s = 0; s < nSrc; s++) {
                Path path = buildPlainSourceGraph(seededVectors(rnd, perSource, dimension), vsf, true, "lowdim_src_" + s);
                rss.add(ReaderSupplierFactory.open(path));
                graphs.add(OnDiskGraphIndex.load(rss.get(s)));
                var lv = new FixedBitSet(perSource);
                lv.set(0, perSource);
                live.add(lv);
            }
            assertTrue("sources must have a hierarchy for cells", graphs.get(0).getMaxLevel() >= 1);
            var outputPath = testDirectory.resolve("lowdim_out");
            new OnDiskGraphIndexCompactor(graphs, live, vsf, null).compact(outputPath);
            try (ReaderSupplier rs = ReaderSupplierFactory.open(outputPath)) {
                assertEquals("merged node count", nSrc * perSource, OnDiskGraphIndex.load(rs).size(0));
            }
        } finally {
            for (var r : rss) r.close();
        }
    }

    /// Repro for #740: a failed level-0 pass returns while its tasks are still running, and the
    /// compactor then unmaps the memory those tasks read.
    ///
    /// ## The bug
    ///
    /// Level 0 runs through `runBatchesWithBackpressure`, which keeps up to `taskWindowSize`
    /// batches in flight. When one fails, `ecs.take().get()` throws and the method returns at once,
    /// without cancelling or waiting for the batches still running. The exception then unwinds
    /// through `compactGraphImpl`'s `finally`, which unmaps the level-1 hub chunks
    /// (`HubMap.close` calls `invokeCleaner`), and through `compact()`'s `finally`, which releases
    /// the scratch code-cache mappings and truncates the output file. The surviving tasks keep
    /// reading those mappings, through the cell walk, the wide decoder and the record writer. That
    /// is a SIGSEGV, or a SIGBUS once the file is truncated. Every merge now holds a raw-vector
    /// scratch mapping and, with a hierarchy, the hub mapping, so any failed or interrupted
    /// level-0 pass is exposed. The same happens when the caller is interrupted.
    ///
    /// ## The test
    ///
    /// Merges three hierarchical full-precision sources on a 4-thread pool. Their readers fail
    /// one level-0 read (a read made from `processBaseNode` on a pool thread) after 200 such
    /// reads. Once that has happened, every other level-0 read waits up to 2 s and then fails too,
    /// so the surviving tasks stop inside a source read rather than touching a released mapping.
    /// The failing read itself waits 300 ms before throwing, so the other workers reach a source
    /// read first. When `compact()` throws, no level-0 task may still be running. At `d5af1d7b`
    /// `compact()` returns while the other workers are still parked in their reads.
    @Test(timeout = 120_000)
    public void testFailedLevel0PassWaitsForItsTasks() throws Exception {
        int perSource = 3000, nSrc = 3;
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var rnd = new java.util.Random(20261013);
        var pool = new ForkJoinPool(4);
        var fault = new LevelZeroFault(200);
        List<ReaderSupplier> rss = new ArrayList<>();
        try {
            List<OnDiskGraphIndex> graphs = new ArrayList<>();
            List<FixedBitSet> live = new ArrayList<>();
            for (int s = 0; s < nSrc; s++) {
                var vecs = seededVectors(rnd, perSource, dimension);
                normalizeAll(vecs);
                Path path = buildPlainSourceGraph(vecs, vsf, true, "fault_src_" + s);
                rss.add(new FaultingReaderSupplier(ReaderSupplierFactory.open(path), fault));
                graphs.add(OnDiskGraphIndex.load(rss.get(s)));
                var lv = new FixedBitSet(perSource);
                lv.set(0, perSource);
                live.add(lv);
            }
            assertTrue("sources must have a hierarchy for cells", graphs.get(0).getMaxLevel() >= 1);
            var compactor = new OnDiskGraphIndexCompactor(graphs, live, vsf, pool);

            fault.armed = true;
            boolean threw = false;
            int stillRunning;
            try {
                compactor.compact(testDirectory.resolve("fault_out"));
            } catch (RuntimeException e) {
                threw = true;
            } finally {
                stillRunning = fault.parked.get();
                fault.released.countDown();
            }
            assertTrue("the injected level-0 read failure did not reach the caller", threw);
            assertTrue("the injected failure never happened", fault.failed.get());
            assertEquals("compact() returned while level-0 tasks were still running", 0, stillRunning);
        } finally {
            fault.released.countDown();
            pool.shutdown();
            pool.awaitTermination(30, TimeUnit.SECONDS);
            for (var r : rss) r.close();
        }
    }

    /// Fails the `failAfter`-th level-0 source read on a pool thread, then parks every later one.
    private static final class LevelZeroFault {
        private static final long PARK_MILLIS = 2000, FAIL_DELAY_MILLIS = 300;
        final int failAfter;
        volatile boolean armed;
        final AtomicInteger reads = new AtomicInteger();
        final AtomicBoolean failed = new AtomicBoolean();
        final AtomicInteger parked = new AtomicInteger();
        final CountDownLatch released = new CountDownLatch(1);

        LevelZeroFault(int failAfter) { this.failAfter = failAfter; }

        private static boolean inLevelZero() {
            return StackWalker.getInstance().walk(frames ->
                    frames.anyMatch(f -> f.getMethodName().equals("processBaseNode")));
        }

        void check() throws IOException {
            if (!armed || !(Thread.currentThread() instanceof ForkJoinWorkerThread) || !inLevelZero()) return;
            if (failed.get()) {
                parked.incrementAndGet();
                try {
                    released.await(PARK_MILLIS, TimeUnit.MILLISECONDS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    parked.decrementAndGet();
                }
                throw new IOException("injected: level-0 read after the failure");
            }
            if (reads.incrementAndGet() == failAfter && failed.compareAndSet(false, true)) {
                try {
                    Thread.sleep(FAIL_DELAY_MILLIS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                throw new IOException("injected level-0 read failure");
            }
        }
    }

    private static final class FaultingReaderSupplier implements ReaderSupplier {
        private final ReaderSupplier delegate;
        private final LevelZeroFault fault;

        FaultingReaderSupplier(ReaderSupplier delegate, LevelZeroFault fault) {
            this.delegate = delegate;
            this.fault = fault;
        }

        @Override public RandomAccessReader get() throws IOException { return new FaultingReader(delegate.get(), fault); }
        @Override public void prefetch(long offset, long length) { delegate.prefetch(offset, length); }
        @Override public void close() throws IOException { delegate.close(); }
    }

    private static final class FaultingReader implements RandomAccessReader {
        private final RandomAccessReader r;
        private final LevelZeroFault fault;

        FaultingReader(RandomAccessReader r, LevelZeroFault fault) {
            this.r = r;
            this.fault = fault;
        }

        @Override public void seek(long offset) throws IOException { r.seek(offset); }
        @Override public long getPosition() throws IOException { return r.getPosition(); }
        @Override public int readInt() throws IOException { fault.check(); return r.readInt(); }
        @Override public float readFloat() throws IOException { fault.check(); return r.readFloat(); }
        @Override public long readLong() throws IOException { fault.check(); return r.readLong(); }
        @Override public void readFully(byte[] bytes) throws IOException { fault.check(); r.readFully(bytes); }
        @Override public void readFully(ByteBuffer buffer) throws IOException { fault.check(); r.readFully(buffer); }
        @Override public void readFully(float[] floats) throws IOException { fault.check(); r.readFully(floats); }
        @Override public void readFully(long[] vector) throws IOException { fault.check(); r.readFully(vector); }
        @Override public void read(int[] ints, int offset, int count) throws IOException { fault.check(); r.read(ints, offset, count); }
        @Override public void read(float[] floats, int offset, int count) throws IOException { fault.check(); r.read(floats, offset, count); }
        @Override public void close() throws IOException { r.close(); }
        @Override public long length() throws IOException { return r.length(); }
    }

    /**
     * With DOT_PRODUCT and non-unit vectors, scores are (1 + dot) / 2 and can be negative. A node that scores
     * negative against every node of the other source is still linked to its best match there when compacted.
     */
    @Test
    public void testCompactLinksNodeWithOnlyNegativeSimilarities() throws Exception {
        checkCompactLinksNodeWithOnlyNegativeSimilarities(false);
    }

    /**
     * As above with hierarchical sources. Their level-0 candidates come from the cell join rather than a search; at
     * level 1 the odd node and its best match both exist, so the upper-layer search must link them too.
     */
    @Test
    public void testCompactLinksNodeWithOnlyNegativeSimilaritiesHierarchical() throws Exception {
        checkCompactLinksNodeWithOnlyNegativeSimilarities(true);
    }

    private void checkCompactLinksNodeWithOnlyNegativeSimilarities(boolean addHierarchy) throws Exception {
        int dim = 2;
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        // the larger source lies on an arc of radius 10 from angle 1 radian down to 0; the smaller holds the odd vector
        // (-10, 0), whose dot product with each vector of the larger source is -100 cos(angle), so between -54 and
        // -100, best for the arc's end at angle 1. At level 0 a node searches the larger sources, and only that
        // search scores the odd node against them. The smaller source also holds 12 vectors near length 20 opposite
        // that best match, so it has an upper layer when built with one; they score far below the odd node's best
        // match against it, so they cannot prune that edge. The odd node and its best match are both added second:
        // the builders draw levels from a fixed seed, and its second draw puts a node at level 1.
        List<VectorFloat<?>> large = new ArrayList<>();
        for (int i = 0; i < 50; i++) {
            double angle = 1 - i / 49.0;
            large.add(vectorTypeSupport.createFloatVector(new float[] {(float) (10 * Math.cos(angle)),
                                                                       (float) (10 * Math.sin(angle))}));
        }
        Collections.swap(large, 0, 1);
        VectorFloat<?> bestVec = large.get(1);
        VectorFloat<?> oddVec = vectorTypeSupport.createFloatVector(new float[] {-10f, 0f});
        List<VectorFloat<?>> small = new ArrayList<>();
        for (int i = 0; i < 12; i++) {
            double angle = Math.PI + 1 + (i - 5.5) * 0.01;
            small.add(vectorTypeSupport.createFloatVector(new float[] {(float) (20 * Math.cos(angle)),
                                                                       (float) (20 * Math.sin(angle))}));
        }
        small.add(1, oddVec);

        String suffix = addHierarchy ? "_hier" : "";
        Path largePath = buildSimpleSourceGraph(large, dim, vsf, "negative_large" + suffix, addHierarchy);
        Path smallPath = buildSimpleSourceGraph(small, dim, vsf, "negative_small" + suffix, addHierarchy);
        try (ReaderSupplier largeRs = ReaderSupplierFactory.open(largePath);
             ReaderSupplier smallRs = ReaderSupplierFactory.open(smallPath)) {
            List<OnDiskGraphIndex> graphs = new ArrayList<>(List.of(OnDiskGraphIndex.load(largeRs),
                                                                    OnDiskGraphIndex.load(smallRs)));
            try {
                for (var g : graphs) assertEquals(addHierarchy, g.isHierarchical());
                List<FixedBitSet> live = new ArrayList<>();
                for (var vecs : List.of(large, small)) {
                    var bits = new FixedBitSet(vecs.size());
                    bits.set(0, vecs.size());
                    live.add(bits);
                }
                var outputPath = testDirectory.resolve("negative_compacted" + suffix);
                new OnDiskGraphIndexCompactor(graphs, live, vsf, null).compact(outputPath);

                try (ReaderSupplier rs = ReaderSupplierFactory.open(outputPath);
                     var merged = OnDiskGraphIndex.load(rs);
                     var view = merged.getView()) {
                    // find both nodes by their vectors: the merge may renumber them
                    int odd = -1, best = -1;
                    var v = vectorTypeSupport.createFloatVector(dim);
                    for (int n = 0; n < merged.size(0); n++) {
                        view.getVectorInto(n, v, 0);
                        if (v.equals(oddVec)) odd = n;
                        if (v.equals(bestVec)) best = n;
                    }
                    assertTrue("the odd node is missing from the output", odd >= 0);
                    assertTrue("its best match is missing from the output", best >= 0);
                    assertTrue("the odd node has no edge to its best match", hasEdge(view, 0, odd, best));
                    if (addHierarchy) {
                        assertTrue("the odd node is not at level 1", atLevel(merged, 1, odd));
                        assertTrue("its best match is not at level 1", atLevel(merged, 1, best));
                        assertTrue("the odd node has no level-1 edge to its best match", hasEdge(view, 1, odd, best));
                    }
                }
            } finally {
                for (var g : graphs) g.close();
            }
        }
    }
    private static boolean hasEdge(OnDiskGraphIndex.View view, int level, int from, int to) {
        var it = view.getNeighborsIterator(level, from);
        while (it.hasNext()) {
            if (it.nextInt() == to) return true;
        }
        return false;
    }

    private static boolean atLevel(OnDiskGraphIndex graph, int level, int node) {
        if (level > graph.getMaxLevel()) return false;
        var it = graph.getNodes(level);
        while (it.hasNext()) {
            if (it.nextInt() == node) return true;
        }
        return false;
    }

    /** The cell walk's merge of sorted pair runs by cell partition is the sorted concatenation, for any run shapes and partition count. */
    @Test
    public void mergeSortedRunsIsTheSortedConcatenation() {
        var rnd = new java.util.Random(42);
        for (int trial = 0; trial < 40; trial++) {
            int runs = 1 + rnd.nextInt(6), cells = 1 + rnd.nextInt(50);
            long[][] run = new long[runs][];
            int[] counts = new int[runs];
            List<Long> all = new ArrayList<>();
            int node = 0;
            for (int r = 0; r < runs; r++) {
                counts[r] = rnd.nextInt(4) == 0 ? 0 : rnd.nextInt(3000);   // some tasks have no pairs
                run[r] = new long[counts[r] + rnd.nextInt(3)];             // capacity past the count, as a task's table has
                for (int i = 0; i < counts[r]; i++) {
                    long key = ((long) rnd.nextInt(cells) << 32) | (node++ & 0xFFFFFFFFL);   // keys are unique within a run and across runs
                    run[r][i] = key;
                    all.add(key);
                }
                java.util.Arrays.sort(run[r], 0, counts[r]);
            }
            long[] expected = all.stream().mapToLong(Long::longValue).sorted().toArray();
            for (int parts : new int[] {1, 2, 3, 8}) {
                long[] out = new long[expected.length];
                OnDiskGraphIndexCompactor.mergeSortedRuns(run, counts, out, parts, cells, java.util.concurrent.ForkJoinPool.commonPool());
                assertArrayEquals("trial " + trial + " parts " + parts, expected, out);
            }
        }
    }
}
