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
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestAffineInt8Vectors extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    /** Random vectors with an uneven spread across dimensions, plus {@code offset} times a shared direction. */
    private List<VectorFloat<?>> vectors(int count, int dimension, float offset) {
        var shared = TestUtil.normalRandomVector(getRandom(), dimension);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < count; i++) {
            var v = TestUtil.normalRandomVector(getRandom(), dimension);
            for (int d = 0; d < dimension; d += 7) v.set(d, v.get(d) * 4);
            for (int d = 0; d < dimension; d++) v.set(d, v.get(d) + offset * shared.get(d));
            list.add(v);
        }
        return list;
    }

    private static AffineInt8Quantization quantization(List<VectorFloat<?>> data, int dimension, VectorSimilarityFunction vsf) {
        var ravv = new ListRandomAccessVectorValues(data, dimension);
        var mean = AffineInt8Quantization.meanOf(ravv, IntStream.range(0, Math.min(1000, data.size())).toArray(), vsf);
        return new AffineInt8Quantization(dimension, vsf, mean);
    }

    private static AffineInt8Vectors encodeAll(List<VectorFloat<?>> data, int dimension, VectorSimilarityFunction vsf) {
        return quantization(data, dimension, vsf).encodeAll(new ListRandomAccessVectorValues(data, dimension), ForkJoinPool.commonPool());
    }

    /**
     * A bulk build: every vector encoded at once, a graph built with AINT8 scores, searched with them and reranked
     * exactly, finds the exact nearest neighbors as well as a graph built and searched with exact scores, for every
     * similarity and with and without hierarchy. The reference absorbs how hard the random vectors are for a graph.
     */
    @Test
    public void testBulkBuildFindsTheNearestNeighbors() throws Exception {
        int dimension = 48, k = 10;
        var data = vectors(2000, dimension, 2);
        var queries = vectors(100, dimension, 2);
        var ravv = new ListRandomAccessVectorValues(data, dimension);
        for (var vsf : VectorSimilarityFunction.values()) {
            var codes = encodeAll(data, dimension, vsf);
            var exactScores = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
            for (boolean hierarchy : new boolean[]{false, true}) {
                double recall = recall(BuildScoreProvider.aint8BuildScoreProvider(codes), hierarchy, data, queries, k,
                        vsf, q -> new DefaultSearchScoreProvider(codes.precomputedScoreFunctionFor(q, vsf),
                                ravv.rerankerFor(q, vsf)));
                double reference = recall(exactScores, hierarchy, data, queries, k, vsf,
                        exactScores::searchProviderFor);
                assertTrue(vsf + (hierarchy ? " hierarchy" : " flat") + " recall@10 " + recall + " vs " + reference
                        + " with exact scores", recall >= reference - 0.05);
            }
        }
    }

    /**
     * Recall@k of a graph built with {@code scores} and searched with the providers {@code search} gives. The graph is
     * built on one thread, so graphs built with different scores link the same nodes in the same order.
     */
    @SuppressWarnings("deprecation")
    private static double recall(BuildScoreProvider scores, boolean hierarchy, List<VectorFloat<?>> data,
                                 List<VectorFloat<?>> queries, int k, VectorSimilarityFunction vsf,
                                 Function<VectorFloat<?>, SearchScoreProvider> search) throws Exception {
        int dimension = data.get(0).length();
        int hits = 0;
        try (var builder = new GraphIndexBuilder(scores, dimension, 16, 64, 1.2f, 1.2f, hierarchy, false)) {
            for (int i = 0; i < data.size(); i++) builder.addGraphNode(i, scores.searchProviderFor(i));
            builder.cleanup();
            try (var searcher = new GraphSearcher(builder.getGraph())) {
                for (var q : queries) {
                    Set<Integer> exact = IntStream.range(0, data.size()).boxed()
                            .sorted(Comparator.comparingDouble(i -> -vsf.compare(q, data.get(i))))
                            .limit(k).collect(Collectors.toSet());
                    for (var ns : searcher.search(search.apply(q), k, 4 * k, Float.NEGATIVE_INFINITY,
                            Float.NEGATIVE_INFINITY, Bits.ALL).getNodes()) {
                        if (exact.contains(ns.node)) hits++;
                    }
                }
            }
        }
        return hits / (double) (k * queries.size());
    }

    /** Approximate scores are close to exact ones, for every similarity, with or without a shared offset. */
    @Test
    public void testScoresApproximateExactSimilarity() {
        int dimension = 384;
        for (float offset : new float[]{0, 3}) {
            var data = vectors(200, dimension, offset);
            for (var vsf : VectorSimilarityFunction.values()) {
                var codes = encodeAll(data, dimension, vsf);
                assertEquals(data.size(), codes.count());
                for (int t = 0; t < 20; t++) {
                    var q = data.get(t);
                    var sf = codes.scoreFunctionFor(q, vsf);
                    for (int i = 0; i < data.size(); i++) {
                        var v = data.get(i);
                        float exact = vsf.compare(q, v);
                        float approx = sf.similarityTo(i);
                        // errors scale with the centered lengths: about 1% of |q - m||v - m| for a dot product
                        double norms = Math.sqrt(VectorUtil.dotProduct(q, q) * VectorUtil.dotProduct(v, v));
                        double tolerance = vsf == VectorSimilarityFunction.DOT_PRODUCT ? 0.005 * norms
                                : vsf == VectorSimilarityFunction.COSINE ? 0.005
                                : 0.02 * exact + 1e-4;
                        assertEquals(vsf + " offset " + offset + " " + t + "/" + i, exact, approx, tolerance);
                    }
                }
            }
        }
    }

    /**
     * Centering spends the codes on what differs between vectors: with a large shared offset the score error is far
     * below that of codes over each vector's whole range (here, the same codes centered on zero).
     */
    @Test
    public void testCenteringReducesErrorOfOffsetData() {
        int dimension = 128;
        var data = vectors(300, dimension, 20);
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var centered = encodeAll(data, dimension, vsf);
        var uncentered = new AffineInt8Quantization(dimension, vsf, vts.createFloatVector(dimension))
                .encodeAll(new ListRandomAccessVectorValues(data, dimension), ForkJoinPool.commonPool());
        double errCentered = 0, errUncentered = 0;
        for (int t = 0; t < 30; t++) {
            var q = data.get(t);
            var a = centered.scoreFunctionFor(q, vsf);
            var b = uncentered.scoreFunctionFor(q, vsf);
            for (int i = 0; i < data.size(); i++) {
                float exact = vsf.compare(q, data.get(i));
                errCentered += Math.abs(a.similarityTo(i) - exact);
                errUncentered += Math.abs(b.similarityTo(i) - exact);
            }
        }
        assertTrue(errCentered + " vs " + errUncentered, errCentered * 4 < errUncentered);
    }

    /** Batch scores equal single scores exactly, and so do diversity scores of a stored vector. */
    @Test
    public void testBatchScoresEqualSingleScores() {
        int dimension = 100;
        var data = vectors(3000, dimension, 1);
        for (var vsf : VectorSimilarityFunction.values()) {
            var codes = encodeAll(data, dimension, vsf);
            int[] nodes = IntStream.range(0, 77).map(i -> (i * 1013) % data.size()).toArray();
            float[] batch = new float[nodes.length];
            for (var sf : List.of(codes.scoreFunctionFor(data.get(5), vsf), codes.diversityFunctionFor(2047, vsf))) {
                assertTrue(sf.supportsBatchScoring());
                sf.similarityTo(nodes, nodes.length, batch);
                for (int i = 0; i < nodes.length; i++) assertEquals(sf.similarityTo(nodes[i]), batch[i], 0f);
            }
        }
    }

    /** One thread batch-scores indexes of different dimensions, smallest first, as a node hosting several does. */
    @Test
    public void testBatchScoresAcrossDimensions() {
        for (int dimension : new int[]{ 2, 16, 100 }) {
            var data = vectors(200, dimension, 1);
            var codes = encodeAll(data, dimension, VectorSimilarityFunction.EUCLIDEAN);
            int[] nodes = IntStream.range(0, 64).toArray();
            float[] batch = new float[nodes.length];
            var sf = codes.scoreFunctionFor(data.get(5), VectorSimilarityFunction.EUCLIDEAN);
            sf.similarityTo(nodes, nodes.length, batch);
            for (int i = 0; i < nodes.length; i++) assertEquals(sf.similarityTo(nodes[i]), batch[i], 0f);
        }
    }

    /**
     * Codes span [-127, 127] over the centered vector's range, and each dequantized value is within half a step of the
     * vector's.
     */
    @Test
    public void testQuantizationUsesTheFullRange() {
        int dimension = 64;
        var data = vectors(50, dimension, 2);
        var q = quantization(data, dimension, VectorSimilarityFunction.DOT_PRODUCT);
        var v = data.get(7);
        byte[] row = q.encode(v).row;
        int min = 0, max = 0;
        float step = 0;
        for (int i = 0; i < dimension; i++) {
            min = Math.min(min, row[i]);
            max = Math.max(max, row[i]);
        }
        assertEquals(-127, min);
        assertEquals(127, max);
        // the step is the scale: the difference between dequantized values one code apart
        for (int i = 0; i < dimension; i++) step = Math.max(step, Math.abs(q.dequantize(row, 0, i) - v.get(i)));
        float range = 0;
        var mean = q.mean();
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        for (int i = 0; i < dimension; i++) {
            lo = Math.min(lo, v.get(i) - mean.get(i));
            hi = Math.max(hi, v.get(i) - mean.get(i));
        }
        range = hi - lo;
        assertTrue(step + " vs " + range, step <= range / 254 / 2 + 1e-6f);
    }

    @Test
    public void testZeroVectors() {
        var zero = vts.createFloatVector(16);
        var dot = new AffineInt8Vectors(new AffineInt8Quantization(16, VectorSimilarityFunction.DOT_PRODUCT, zero));
        dot.encodeAndSet(0, zero);
        dot.encodeAndSet(1, TestUtil.randomVector(getRandom(), 16));
        assertEquals(0.5f, dot.scoreFunctionFor(TestUtil.randomVector(getRandom(), 16), VectorSimilarityFunction.DOT_PRODUCT).similarityTo(0), 0f);
        var cosine = new AffineInt8Vectors(new AffineInt8Quantization(16, VectorSimilarityFunction.COSINE, zero));
        assertThrows(IllegalArgumentException.class, () -> cosine.encodeAndSet(0, zero));
        cosine.setZero(0);
        assertEquals(1, cosine.count());
    }

    @Test
    public void testScoringOtherSimilarityIsRejected() {
        var codes = new AffineInt8Vectors(new AffineInt8Quantization(8, VectorSimilarityFunction.COSINE, vts.createFloatVector(8)));
        codes.encodeAndSet(0, TestUtil.randomVector(getRandom(), 8));
        assertThrows(IllegalArgumentException.class, () -> codes.scoreFunctionFor(TestUtil.randomVector(getRandom(), 8), VectorSimilarityFunction.DOT_PRODUCT));
    }

    /** Values whose range overflows a float are rejected, as non-finite values are, rather than stored as zeros. */
    @Test
    public void testOverflowingRangeIsRejected() {
        var quantization = new AffineInt8Quantization(4, VectorSimilarityFunction.DOT_PRODUCT, vts.createFloatVector(4));
        var spread = vts.createFloatVector(4);
        spread.set(0, 3e38f);
        spread.set(1, -3e38f);
        assertThrows(IllegalArgumentException.class, () -> quantization.encode(spread));
        var high = vts.createFloatVector(4);
        for (int d = 0; d < 4; d++) high.set(d, 3e38f);
        assertThrows(IllegalArgumentException.class, () -> quantization.encode(high));
        var nan = vts.createFloatVector(4);
        nan.set(2, Float.NaN);
        assertThrows(IllegalArgumentException.class, () -> quantization.encode(nan));
    }

    /**
     * Rows stored inline with each node score a query as the quantization scores it, by the similarity they were
     * quantized for, which is the index's; any other is rejected, and so are rows quantized for another similarity.
     */
    @Test
    public void testInlineRowsRerankByTheirSimilarity() throws Exception {
        int dimension = 32, n = 200;
        var data = vectors(n, dimension, 3);
        var dir = Files.createTempDirectory("aint8-inline");
        try {
            for (var vsf : VectorSimilarityFunction.values()) {
                var other = vsf == VectorSimilarityFunction.EUCLIDEAN ? VectorSimilarityFunction.DOT_PRODUCT
                        : VectorSimilarityFunction.EUCLIDEAN;
                var quantization = quantization(data, dimension, vsf);
                var graph = new TestUtil.RandomlyConnectedGraphIndex(n, 8, getRandom()).withSimilarity(vsf);
                var path = dir.resolve("inline-" + vsf);
                try (var writer = new OnDiskGraphIndexWriter.Builder(graph, path)
                        .with(new InlineAffineInt8Vectors(quantization)).build()) {
                    writer.write(Feature.singleStateFactory(FeatureId.INLINE_AINT8_VECTORS,
                            node -> new InlineAffineInt8Vectors.State(quantization.encode(data.get(node)))));
                }
                try (var readers = new SimpleMappedReader.Supplier(path); var index = OnDiskGraphIndex.load(readers);
                     var view = index.getView()) {
                    var inline = (InlineAffineInt8Vectors) index.getFeatures().get(FeatureId.INLINE_AINT8_VECTORS);
                    var query = data.get(0);
                    var reranker = inline.rerankerFor(query, vsf, view);
                    byte[] queryRow = quantization.encode(query).row;
                    for (int node = 0; node < n; node += 17) {
                        assertEquals(vsf + " node " + node,
                                quantization.similarity(queryRow, 0, quantization.encode(data.get(node)).row, 0),
                                reranker.similarityTo(node), 0f);
                    }
                    assertThrows(IllegalArgumentException.class, () -> inline.rerankerFor(query, other, view));
                }
                var mismatched = new OnDiskGraphIndexWriter.Builder(graph, dir.resolve("mismatched-" + vsf))
                        .with(new InlineAffineInt8Vectors(quantization(data, dimension, other)));
                assertThrows(IllegalArgumentException.class, mismatched::build);
            }
        } finally {
            TestUtil.deleteQuietly(dir);
        }
    }

    @Test
    public void testWriteAndLoad() throws Exception {
        int dimension = 50;
        var data = vectors(2500, dimension, 1);
        var dir = Files.createTempDirectory("aint8");
        try {
            for (var vsf : VectorSimilarityFunction.values()) {
                var codes = encodeAll(data, dimension, vsf);
                var path = dir.resolve("aint8-" + vsf);
                try (var out = TestUtil.openBufferedWriter(path)) {
                    codes.write(out);
                }
                try (var readers = new SimpleMappedReader.Supplier(path); var in = readers.get()) {
                    var loaded = AffineInt8Vectors.load(in);
                    assertEquals(codes.getCompressor(), loaded.getCompressor());
                    assertEquals(codes.count(), loaded.count());
                    var a = codes.scoreFunctionFor(data.get(1), vsf);
                    var b = loaded.scoreFunctionFor(data.get(1), vsf);
                    for (int i = 0; i < data.size(); i++) assertEquals(a.similarityTo(i), b.similarityTo(i), 0f);
                }
            }
        } finally {
            TestUtil.deleteQuietly(dir);
        }
    }

    @Test
    public void testRetainedByteGrowth() {
        int dimension = 24;
        var data = vectors(16, dimension, 1);
        var quantization = quantization(data, dimension, VectorSimilarityFunction.DOT_PRODUCT);
        MutableCompressedVectors<VectorFloat<?>> vectors = new AffineInt8Vectors(quantization);

        // Initial write allocates chunk 0.
        long before = vectors.ramBytesUsed();
        long singleChunkGrowth = vectors.encodeAndSet(0, data.get(0));
        assertTrue(singleChunkGrowth > 0);
        assertEquals(vectors.ramBytesUsed() - before, singleChunkGrowth);

        // Subsequent writes in the same chunk and overwrites reuse storage.
        before = vectors.ramBytesUsed();
        assertEquals(0, vectors.setZero(1));
        assertEquals(0, vectors.encodeAndSet(1023, data.get(1)));
        assertEquals(0, vectors.encodeAndSet(0, data.get(2)));
        assertEquals(0, vectors.setZero(1023));
        assertEquals(before, vectors.ramBytesUsed());

        // Crossing a chunk boundary allocates one new chunk.
        before = vectors.ramBytesUsed();
        long nextChunkGrowth = vectors.encodeAndSet(1024, data.get(3));
        assertEquals(singleChunkGrowth, nextChunkGrowth);
        assertEquals(vectors.ramBytesUsed() - before, nextChunkGrowth);

        // Sparse write past initial 16-chunk array allocates intervening chunks and expands the array.
        before = vectors.ramBytesUsed();
        long sparseGrowth = vectors.setZero(20 * 1024);
        assertTrue(sparseGrowth > 19L * singleChunkGrowth);
        assertEquals(vectors.ramBytesUsed() - before, sparseGrowth);

        // Writing into an intervening chunk allocated by the sparse write returns zero.
        before = vectors.ramBytesUsed();
        assertEquals(0, vectors.encodeAndSet(10 * 1024, data.get(4)));
        assertEquals(0, vectors.setZero(1024));
        assertEquals(before, vectors.ramBytesUsed());
    }

    /** {@link AffineInt8Vectors#set} reports the same retained growth as {@link AffineInt8Vectors#encodeAndSet}. */
    @Test
    public void testSetRetainedByteGrowth() {
        int dimension = 24;
        var data = vectors(16, dimension, 1);
        var quantization = quantization(data, dimension, VectorSimilarityFunction.DOT_PRODUCT);
        var vectors = new AffineInt8Vectors(quantization);
        var rows = new AffineInt8Quantization.Encoded[8];
        for (int i = 0; i < rows.length; i++) rows[i] = quantization.encode(data.get(i));

        // A new chunk allocation is the retained byte delta, and matches encodeAndSet on a fresh store.
        var viaEncode = new AffineInt8Vectors(quantization);
        long before = vectors.ramBytesUsed();
        long singleChunkGrowth = vectors.set(0, rows[0]);
        assertTrue(singleChunkGrowth > 0);
        assertEquals(viaEncode.encodeAndSet(0, data.get(0)), singleChunkGrowth);
        assertEquals(vectors.ramBytesUsed() - before, singleChunkGrowth);
        assertRow(vectors, 0, rows[0]);

        // Writes into that chunk, including an overwrite, reuse its storage.
        before = vectors.ramBytesUsed();
        assertEquals(0, vectors.set(1, rows[1]));
        assertEquals(0, vectors.set(1023, rows[2]));
        assertEquals(0, vectors.set(0, rows[3]));
        assertEquals(before, vectors.ramBytesUsed());
        assertRow(vectors, 0, rows[3]);
        assertRow(vectors, 1, rows[1]);
        assertRow(vectors, 1023, rows[2]);

        // The next chunk is a new allocation of the same size.
        before = vectors.ramBytesUsed();
        long nextChunkGrowth = vectors.set(1024, rows[4]);
        assertEquals(singleChunkGrowth, nextChunkGrowth);
        assertEquals(vectors.ramBytesUsed() - before, nextChunkGrowth);
        assertRow(vectors, 1024, rows[4]);

        // A sparse ordinal past the initial 16-chunk array allocates the gap and expands the array.
        before = vectors.ramBytesUsed();
        long sparseGrowth = vectors.set(20 * 1024, rows[5]);
        assertTrue(sparseGrowth > 19L * singleChunkGrowth);
        assertEquals(vectors.ramBytesUsed() - before, sparseGrowth);
        assertRow(vectors, 20 * 1024, rows[5]);

        // A chunk the sparse write already allocated, and an overwrite, add nothing.
        before = vectors.ramBytesUsed();
        assertEquals(0, vectors.set(10 * 1024, rows[6]));
        assertEquals(0, vectors.set(1024, rows[7]));
        assertEquals(before, vectors.ramBytesUsed());
        assertRow(vectors, 10 * 1024, rows[6]);
        assertRow(vectors, 1024, rows[7]);
    }

    private static void assertRow(AffineInt8Vectors vectors, int ordinal, AffineInt8Quantization.Encoded encoded) {
        byte[] row = new byte[encoded.row.length];
        vectors.getRow(ordinal, row, 0);
        assertArrayEquals(encoded.row, row);
    }

    /** Vectors added from many threads, past several chunk growths, are all stored as a single thread stores them. */
    @Test
    public void testConcurrentInserts() {
        int dimension = 24, n = 20_000;
        var data = vectors(n, dimension, 1);
        var quantization = quantization(data, dimension, VectorSimilarityFunction.DOT_PRODUCT);
        var codes = new AffineInt8Vectors(quantization);
        long beforeBytes = codes.ramBytesUsed();
        long reportedGrowth = IntStream.range(0, n).parallel().mapToLong(i -> codes.encodeAndSet(i, data.get(i))).sum();
        assertEquals(n, codes.count());
        assertTrue(reportedGrowth > 0);
        assertEquals(codes.ramBytesUsed() - beforeBytes, reportedGrowth);
        byte[] row = new byte[quantization.rowBytes()];
        for (int i = 0; i < n; i += 97) {
            codes.getRow(i, row, 0);
            assertArrayEquals(quantization.encode(data.get(i)).row, row);
        }
        assertFalse(codes.ramBytesUsed() < (long) n * quantization.rowBytes());
    }
}
