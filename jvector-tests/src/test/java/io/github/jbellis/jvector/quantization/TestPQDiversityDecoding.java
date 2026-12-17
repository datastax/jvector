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
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

/**
 * Diversity scores from decoded PQ vectors (PQDiversityDecoder) match the pair kernel's for every similarity, at the
 * subspace widths the providers decode and for mixed and odd widths they pad to those, for immutable and mutable vectors
 * of a model with a non-zero global centroid.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestPQDiversityDecoding extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int SUBSPACES = 16, VECTORS = 2000;

    @Test
    public void testScoresMatchPairKernel() {
        // {dimension, decoded width}: uniform widths, then mixed (8/7, 4/3) and odd (3, 7) widths padded to 8 or 4.
        int[][] cases = {{64, 4}, {96, 6}, {128, 8}, {192, 12}, {123, 8}, {59, 4}, {48, 4}, {112, 8}};
        for (int[] testCase : cases) {
            int dimension = testCase[0], width = testCase[1];
            var random = new Random(dimension);
            List<VectorFloat<?>> vectors = randomVectors(random, dimension);
            var ravv = new ListRandomAccessVectorValues(vectors, dimension);
            var pq = ProductQuantization.compute(ravv, SUBSPACES, 256, true);
            var mutable = new MutablePQVectors(pq);
            for (int i = 0; i < VECTORS; i++) mutable.encodeAndSet(i, vectors.get(i));
            for (PQVectors pqv : new PQVectors[] {pq.encodeAll(ravv, ForkJoinPool.commonPool()), mutable}) {
                for (var vsf : VectorSimilarityFunction.values()) {
                    if (VectorUtil.pqDecodeSupported(width)) {
                        var layout = pq.codebookLayout();
                        assertEquals("dimension " + dimension + " layout width", width, layout.minWidth);
                        assertEquals("dimension " + dimension + " layout width", width, layout.maxWidth);
                        assertNotNull("dimension " + dimension + " should decode", PQDiversityDecoder.create(pqv, vsf));
                    }
                    for (int prune = 0; prune < 100; prune++) {
                        pqv.beginDiversityPrune();
                        int[] neighbors = random.ints(8, 0, VECTORS).toArray();
                        // Several candidates per prune, so neighbors and candidates are reused as rows.
                        for (int c = 0; c < 4; c++) {
                            int candidate = random.nextInt(VECTORS);
                            var scores = pqv.diversityFunctionFor(candidate, vsf);
                            for (int neighbor : neighbors) {
                                assertEquals("dimension " + dimension + " " + vsf + " " + candidate + "/" + neighbor,
                                             pairScore(pqv, vsf, candidate, neighbor), scores.similarityTo(neighbor), 1e-5f);
                            }
                        }
                    }
                }
            }
        }
    }

    /** Prunes larger than the decoder's row limit, and score functions of two vector sets used in turn on one thread. */
    @Test
    public void testLargePrunesAndInterleavedVectors() {
        int width = 8, dimension = SUBSPACES * width;
        var random = new Random(7);
        List<VectorFloat<?>> vectors = randomVectors(random, dimension);
        var ravv = new ListRandomAccessVectorValues(vectors, dimension);
        var pq = ProductQuantization.compute(ravv, SUBSPACES, 256, true);
        PQVectors first = pq.encodeAll(ravv, ForkJoinPool.commonPool());
        var second = new MutablePQVectors(pq);
        for (int i = 0; i < VECTORS; i++) second.encodeAndSet(i, vectors.get((i + 1) % VECTORS));
        for (var vsf : VectorSimilarityFunction.values()) {
            first.beginDiversityPrune();
            // A thread's score function is valid until its next one, so each comparison takes its own.
            for (int i = 0; i < VECTORS; i++) {
                assertEquals(vsf + " first " + i, pairScore(first, vsf, 3, i), first.diversityFunctionFor(3, vsf).similarityTo(i), 1e-5f);
                assertEquals(vsf + " second " + i, pairScore(second, vsf, 3, i), second.diversityFunctionFor(3, vsf).similarityTo(i), 1e-5f);
            }
        }
    }

    /** A code that changes between prunes is decoded again. */
    @Test
    public void testNewPruneSeesChangedCodes() {
        int width = 8, dimension = SUBSPACES * width;
        var random = new Random(42);
        List<VectorFloat<?>> vectors = randomVectors(random, dimension);
        var pq = ProductQuantization.compute(new ListRandomAccessVectorValues(vectors, dimension), SUBSPACES, 256, true);
        var pqv = new MutablePQVectors(pq);
        for (int i = 0; i < VECTORS; i++) pqv.encodeAndSet(i, vectors.get(i));
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        pqv.beginDiversityPrune();
        pqv.diversityFunctionFor(0, vsf).similarityTo(1);
        pqv.encodeAndSet(1, vectors.get(2));
        pqv.beginDiversityPrune();
        assertEquals(pairScore(pqv, vsf, 0, 1), pqv.diversityFunctionFor(0, vsf).similarityTo(1), 1e-5f);
    }

    /** With assertions on, a decoded-row score function used on a thread other than its creator's fails fast. */
    @Test
    public void testScoreFunctionStaysOnItsThread() throws Exception {
        boolean assertions = false;
        assert assertions = true;
        assumeTrue("needs -ea", assertions);
        int dimension = SUBSPACES * 8;
        List<VectorFloat<?>> vectors = randomVectors(new Random(3), dimension);
        var ravv = new ListRandomAccessVectorValues(vectors, dimension);
        var pq = ProductQuantization.compute(ravv, SUBSPACES, 256, true);
        PQVectors pqv = pq.encodeAll(ravv, ForkJoinPool.commonPool());
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        assumeTrue("needs decode-once at width 8", VectorUtil.pqDecodeSupported(8));
        pqv.beginDiversityPrune();
        var scores = pqv.diversityFunctionFor(0, vsf);
        scores.similarityTo(1);
        var thrown = new AtomicReference<Throwable>();
        var other = new Thread(() -> {
            try {
                scores.similarityTo(2);
            } catch (Throwable t) {
                thrown.set(t);
            }
        });
        other.start();
        other.join();
        assertTrue("expected an AssertionError, got " + thrown.get(), thrown.get() instanceof AssertionError);
    }

    /** A decoder keeps only live threads' rows: a thread joining it drops those of threads that have exited. */
    @Test
    public void testExitedThreadsReleaseTheirRows() throws Exception {
        int dimension = SUBSPACES * 8;
        List<VectorFloat<?>> vectors = randomVectors(new Random(4), dimension);
        var ravv = new ListRandomAccessVectorValues(vectors, dimension);
        PQVectors pqv = ProductQuantization.compute(ravv, SUBSPACES, 256, true).encodeAll(ravv, ForkJoinPool.commonPool());
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        assumeTrue("needs decode-once at width 8", VectorUtil.pqDecodeSupported(8));
        var thrown = new AtomicReference<Throwable>();
        for (int i = 0; i < 4; i++) {
            var worker = new Thread(() -> {
                try {
                    pqv.beginDiversityPrune();
                    pqv.diversityFunctionFor(0, vsf).similarityTo(1);
                } catch (Throwable t) {
                    thrown.set(t);
                }
            });
            worker.start();
            worker.join();
        }
        assertEquals(null, thrown.get());
        pqv.beginDiversityPrune();
        pqv.diversityFunctionFor(0, vsf).similarityTo(1);
        assertEquals("only this thread's rows remain", 1, pqv.diversityDecoder(vsf).scratchCount());
    }

    /**
     * A thread whose locals are erased between prunes, as the common pool on JDK 24 and later does between tasks, keeps
     * one scratch in a decoder rather than adding one per erase, and still scores correctly.
     */
    @Test
    public void testErasedThreadLocalsKeepOneScratch() throws Exception {
        int dimension = SUBSPACES * 8;
        List<VectorFloat<?>> vectors = randomVectors(new Random(6), dimension);
        var ravv = new ListRandomAccessVectorValues(vectors, dimension);
        PQVectors pqv = ProductQuantization.compute(ravv, SUBSPACES, 256, true).encodeAll(ravv, ForkJoinPool.commonPool());
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        assumeTrue("needs decode-once at width 8", VectorUtil.pqDecodeSupported(8));
        var field = PQDiversityDecoder.class.getDeclaredField("SCRATCH");
        field.setAccessible(true);
        var threadScratch = (ThreadLocal<?>) field.get(null);
        for (int erase = 0; erase < 4; erase++) {
            pqv.beginDiversityPrune();
            assertEquals(pairScore(pqv, vsf, 0, 1), pqv.diversityFunctionFor(0, vsf).similarityTo(1), 1e-5f);
            threadScratch.remove(); // what such a pool does to its thread between tasks
        }
        assertEquals("one scratch for this thread", 1, pqv.diversityDecoder(vsf).scratchCount());
    }

    /** Prunes of different row layouts taking turns on one thread share the thread's rows, padding included. */
    @Test
    public void testLayoutsTakeTurns() {
        var random = new Random(5);
        var sets = new ArrayList<PQVectors>();
        // 8, 6 and 12 floats per subspace: rows of 128, 128 (96 decoded, 32 padding) and 192 floats.
        for (int dimension : new int[] {SUBSPACES * 8, SUBSPACES * 6, SUBSPACES * 12}) {
            List<VectorFloat<?>> vectors = randomVectors(random, dimension);
            var ravv = new ListRandomAccessVectorValues(vectors, dimension);
            sets.add(ProductQuantization.compute(ravv, SUBSPACES, 256, true).encodeAll(ravv, ForkJoinPool.commonPool()));
        }
        for (var vsf : VectorSimilarityFunction.values()) {
            for (int prune = 0; prune < 60; prune++) {
                var pqv = sets.get(random.nextInt(sets.size()));
                pqv.beginDiversityPrune();
                for (int c = 0; c < 4; c++) {
                    int candidate = random.nextInt(VECTORS);
                    var scores = pqv.diversityFunctionFor(candidate, vsf);
                    for (int n = 0; n < 12; n++) {
                        int neighbor = random.nextInt(VECTORS);
                        assertEquals(vsf + " prune " + prune, pairScore(pqv, vsf, candidate, neighbor), scores.similarityTo(neighbor), 1e-5f);
                    }
                }
            }
        }
    }

    private static List<VectorFloat<?>> randomVectors(Random random, int dimension) {
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < VECTORS; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian() * 0.1f + 0.3f);
            vectors.add(v);
        }
        return vectors;
    }

    /** The pair kernel's score, scaled as PQVectors.diversityFunctionFor scales it. */
    private static float pairScore(PQVectors pqv, VectorSimilarityFunction vsf, int a, int b) {
        var pq = pqv.pq;
        var layout = pq.codebookLayout();
        var chunkA = pqv.getChunk(a);
        var chunkB = pqv.getChunk(b);
        int offsetA = pqv.getOffsetInChunk(a), offsetB = pqv.getOffsetInChunk(b);
        float pair = VectorUtil.pqCodePairSimilarity(vsf != VectorSimilarityFunction.EUCLIDEAN, layout.codebooks,
                pq.getClusterCount(), layout.subspaceOffsets, layout.subspaceWidths, layout.minWidth, layout.maxWidth,
                layout.dimBase, chunkA, offsetA, chunkB, offsetB);
        switch (vsf) {
            case DOT_PRODUCT:
                return (1 + pair) / 2;
            case COSINE:
                float norms = pq.reconstructedSquaredNorm(chunkA, offsetA) * pq.reconstructedSquaredNorm(chunkB, offsetB);
                return (1 + pair / (float) Math.sqrt(norms)) / 2;
            default:
                return 1 / (1 + pair);
        }
    }
}
