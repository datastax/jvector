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
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** PQ codes read one at a time from a store the provider does not own score exactly as the provider's own copies do. */
@com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope(com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope.Scope.NONE)
public class TestSuppliedPQVectors extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    @Test
    public void scoresLikeTheResidentCodes() {
        int dim = 32, n = 500;
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            var v = vts.createFloatVector(dim);
            for (int d = 0; d < dim; d++) v.set(d, (float) randomGaussian());
            vectors.add(v);
        }
        var ravv = new ListRandomAccessVectorValues(vectors, dim);
        var pq = ProductQuantization.compute(ravv, 8, 256, true);
        PQVectors resident = (PQVectors) pq.encodeAll(ravv);
        // the codes in a byte store the provider does not see
        int codeSize = pq.compressedVectorSize();
        byte[] store = new byte[n * codeSize];
        for (int i = 0; i < n; i++) {
            ByteSequence<?> code = resident.get(i);
            for (int b = 0; b < codeSize; b++) store[i * codeSize + b] = code.get(b);
        }
        var supplied = new SuppliedPQVectors(pq, n, (ordinal, dst) -> System.arraycopy(store, ordinal * codeSize, dst, 0, codeSize));
        assertEquals(n, supplied.count());
        for (var vsf : new VectorSimilarityFunction[] {VectorSimilarityFunction.DOT_PRODUCT, VectorSimilarityFunction.EUCLIDEAN, VectorSimilarityFunction.COSINE}) {
            for (int q = 0; q < 5; q++) {
                var expected = resident.precomputedScoreFunctionFor(vectors.get(q), vsf);
                var actual = supplied.precomputedScoreFunctionFor(vectors.get(q), vsf);
                for (int i = 0; i < n; i++) assertEquals(vsf + " " + q + " vs " + i, expected.similarityTo(i), actual.similarityTo(i), 1e-6f);
            }
        }
        // get() hands out an independent copy; two in a row do not alias
        var a = supplied.get(1); var b = supplied.get(2);
        assertNotSame(a, b);
        assertTrue(a.equalTo(resident.get(1)));
        // the decode-once diversity path, where the layout supports it; pair scoring, which holds one code, is refused
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        if (!pq.scoresPairsByTable()) {
            var expected = resident.diversityFunctionFor(3, vsf);
            var actual = supplied.diversityFunctionFor(3, vsf);
            for (int i = 0; i < n; i += 11) assertEquals("diversity 3 vs " + i, expected.similarityTo(i), actual.similarityTo(i), 1e-5f);
        } else {
            assertThrows(UnsupportedOperationException.class, () -> supplied.diversityFunctionFor(3, vsf));
        }
    }

    /**
     * The bulk {@code encodeTo(vectors, count, codes)} writes the codes the per-vector encoder writes (the block encoder's
     * summation order may differ only where two centroids are equally near within float rounding, which random data does
     * not produce), and skips null slots as the default does.
     */
    @Test
    public void bulkEncodeMatchesPerVectorEncode() {
        int dim = 48, n = 400;
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            var v = vts.createFloatVector(dim);
            for (int d = 0; d < dim; d++) v.set(d, (float) randomGaussian());
            vectors.add(v);
        }
        var ravv = new ListRandomAccessVectorValues(vectors, dim);
        var pq = ProductQuantization.compute(ravv, 12, 64, true);
        VectorFloat<?>[] batch = new VectorFloat<?>[n];
        ByteSequence<?>[] codes = new ByteSequence<?>[n];
        for (int i = 0; i < n; i++) {
            if (i % 37 == 5) continue;   // a hole the bulk encoder must skip
            batch[i] = vectors.get(i);
            codes[i] = vts.createByteSequence(pq.compressedVectorSize());
        }
        pq.encodeTo(batch, n, codes);
        var one = vts.createByteSequence(pq.compressedVectorSize());
        for (int i = 0; i < n; i++) {
            if (batch[i] == null) continue;
            pq.encodeTo(vectors.get(i), one);
            for (int b = 0; b < one.length(); b++) assertEquals("vector " + i + " byte " + b, one.get(b), codes[i].get(b));
        }
    }
}
