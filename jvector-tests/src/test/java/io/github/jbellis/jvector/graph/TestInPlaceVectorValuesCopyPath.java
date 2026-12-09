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
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.Assert.assertEquals;

/**
 * An {@link InPlaceVectorValues} whose vectors have no address is scored through the copy path on every provider,
 * including those that score nothing in place, with exactly the scores of a heap source. (Scoring at real addresses
 * is tested with the Java 22 providers, in the native module.)
 */
public class TestInPlaceVectorValuesCopyPath {
    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int SIZE = 200, DIM = 19;

    private static final class Unstored implements InPlaceVectorValues {
        private final ListRandomAccessVectorValues heap;

        Unstored(ListRandomAccessVectorValues heap) { this.heap = heap; }

        @Override public ByteOrder storedByteOrder() { return ByteOrder.BIG_ENDIAN; }
        @Override public long storedAddress(int node) { return 0; }
        @Override public int size() { return heap.size(); }
        @Override public int dimension() { return heap.dimension(); }
        @Override public VectorFloat<?> getVector(int node) { return heap.getVector(node); }
        @Override public boolean isValueShared() { return false; }
        @Override public Unstored copy() { return this; }
    }

    private static void assertSameScores(ScoreFunction expected, ScoreFunction actual, String where) {
        int[] nodes = new int[SIZE];
        for (int i = 0; i < SIZE; i++) nodes[i] = (i * 3) % SIZE;
        float[] batch = new float[SIZE], expectedBatch = new float[SIZE];
        expected.similarityTo(nodes, SIZE, expectedBatch);
        actual.similarityTo(nodes, SIZE, batch);
        for (int i = 0; i < SIZE; i++) {
            assertEquals(where, expected.similarityTo(nodes[i]), actual.similarityTo(nodes[i]), 0f);
            // The heap batch may score four at a time, rounding differently from single scores.
            assertEquals(where + " batch", expectedBatch[i], batch[i], 1e-5f);
        }
    }

    @Test
    public void unstoredVectorsScoreAsHeapVectors() {
        Random random = new Random(1301);
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < SIZE; i++) {
            var v = VTS.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian());
            vectors.add(v);
        }
        var heap = new ListRandomAccessVectorValues(vectors, DIM);
        var source = new Unstored(heap);
        for (var vsf : VectorSimilarityFunction.values()) {
            var heapBsp = BuildScoreProvider.randomAccessScoreProvider(heap, vsf);
            var bsp = BuildScoreProvider.randomAccessScoreProvider(source, vsf);
            assertSameScores(heapBsp.diversityScoreFunctionFor(5), bsp.diversityScoreFunctionFor(5), vsf + " diversity");
            assertSameScores(heapBsp.searchProviderFor(vectors.get(7)).scoreFunction(),
                             bsp.searchProviderFor(vectors.get(7)).scoreFunction(), vsf + " query");
            assertSameScores(heap.rerankerFor(vectors.get(9), vsf), source.rerankerFor(vectors.get(9), vsf), vsf + " reranker");
        }
    }
}
