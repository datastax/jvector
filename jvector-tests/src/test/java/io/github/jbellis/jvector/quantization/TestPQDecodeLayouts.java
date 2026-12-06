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

import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

/**
 * Decoding reads the row-major codebook copy while a build holds it ({@link ProductQuantization#codebookLayout}) and
 * gathers from the transposed codebooks otherwise: both give each centroid exactly, for even and uneven subspace
 * widths (padded or not, as the provider lays them out), with and without a global centroid, and decoding never
 * makes the copy itself.
 */
public class TestPQDecodeLayouts {
    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();

    @Test
    public void decodeMatchesCodebooksWithAndWithoutLiveLayout() {
        Random random = new Random(3);
        // dimension and subspace counts: even widths, and dim % M != 0 (widths differ by one)
        int[][] shapes = {{32, 8}, {37, 8}, {100, 32}, {30, 4}, {7, 3}};
        for (int[] shape : shapes) {
            int dim = shape[0], M = shape[1], k = 256;
            int[][] sizes = ProductQuantization.getSubvectorSizesAndOffsets(dim, M);
            for (boolean centered : new boolean[]{false, true}) {
                var codebooks = new VectorFloat<?>[M];
                for (int m = 0; m < M; m++) {
                    codebooks[m] = VTS.createFloatVector(k * sizes[m][0]);
                    for (int i = 0; i < codebooks[m].length(); i++) codebooks[m].set(i, (float) random.nextGaussian());
                }
                VectorFloat<?> mean = null;
                if (centered) {
                    mean = VTS.createFloatVector(dim);
                    for (int i = 0; i < dim; i++) mean.set(i, (float) random.nextGaussian());
                }
                var pq = new ProductQuantization(codebooks, k, sizes, mean, KMeansPlusPlusClusterer.UNWEIGHTED);
                var codes = new io.github.jbellis.jvector.vector.types.ByteSequence<?>[50];
                for (int n = 0; n < codes.length; n++) {
                    codes[n] = VTS.createByteSequence(M);
                    for (int m = 0; m < M; m++) codes[n].set(m, (byte) random.nextInt(k));
                }
                String where = "dim=" + dim + " M=" + M + " centered=" + centered;

                assertNull(where, pq.liveCodebookLayout());
                checkDecode(pq, codebooks, sizes, mean, codes, where + " (gathered)");
                assertNull(where + ": decoding made a layout", pq.liveCodebookLayout());

                assertNotNull(pq.codebookLayout()); // as a build's diversity scoring does
                checkDecode(pq, codebooks, sizes, mean, codes, where + " (live layout)");

                pq.releaseBuildCaches();
                assertNull(where, pq.liveCodebookLayout());
                checkDecode(pq, codebooks, sizes, mean, codes, where + " (released)");
            }
        }
    }

    /** Direct (table-free) scoring gives the same scores whether or not a build's layout is live. */
    @Test
    public void directScoresMatchWithAndWithoutLiveLayout() {
        Random random = new Random(5);
        int dim = 37, M = 8, k = 256, n = 300;
        int[][] sizes = ProductQuantization.getSubvectorSizesAndOffsets(dim, M);
        var codebooks = new VectorFloat<?>[M];
        for (int m = 0; m < M; m++) {
            codebooks[m] = VTS.createFloatVector(k * sizes[m][0]);
            for (int i = 0; i < codebooks[m].length(); i++) codebooks[m].set(i, (float) random.nextGaussian());
        }
        var pq = new ProductQuantization(codebooks, k, sizes, null, KMeansPlusPlusClusterer.UNWEIGHTED);
        var codes = new io.github.jbellis.jvector.vector.types.ByteSequence<?>[n];
        for (int i = 0; i < n; i++) {
            codes[i] = VTS.createByteSequence(M);
            for (int m = 0; m < M; m++) codes[i].set(m, (byte) random.nextInt(k));
        }
        var pqv = pq.createCompressedVectors(codes);
        var query = VTS.createFloatVector(dim);
        for (int i = 0; i < dim; i++) query.set(i, (float) random.nextGaussian());
        for (var vsf : VectorSimilarityFunction.values()) {
            var gathered = pqv.scoreFunctionFor(query, vsf);
            float[] expected = new float[n];
            for (int i = 0; i < n; i++) expected[i] = gathered.similarityTo(i);
            pq.codebookLayout();
            var fromLayout = pqv.scoreFunctionFor(query, vsf);
            for (int i = 0; i < n; i++) {
                assertEquals(vsf + " node " + i, expected[i], fromLayout.similarityTo(i), 1e-5f * Math.max(1f, Math.abs(expected[i])));
            }
            pq.releaseBuildCaches();
        }
    }

    /** Writing gives the same bytes whether or not a build's row-major copy is live, and loads back to an equal model. */
    @Test
    public void writeMatchesWithAndWithoutLiveLayout() throws java.io.IOException {
        Random random = new Random(7);
        int[][] shapes = {{32, 8}, {37, 8}, {100, 32}, {7, 3}};
        for (int[] shape : shapes) {
            int dim = shape[0], M = shape[1], k = 256;
            int[][] sizes = ProductQuantization.getSubvectorSizesAndOffsets(dim, M);
            var codebooks = new VectorFloat<?>[M];
            for (int m = 0; m < M; m++) {
                codebooks[m] = VTS.createFloatVector(k * sizes[m][0]);
                for (int i = 0; i < codebooks[m].length(); i++) codebooks[m].set(i, (float) random.nextGaussian());
            }
            var pq = new ProductQuantization(codebooks, k, sizes, null, KMeansPlusPlusClusterer.UNWEIGHTED);
            byte[] transposed = write(pq);
            pq.codebookLayout(); // as a build writing its index
            byte[] fromLayout = write(pq);
            pq.releaseBuildCaches();
            String where = "dim=" + dim + " M=" + M;
            org.junit.Assert.assertArrayEquals(where, transposed, fromLayout);
            var loaded = ProductQuantization.load(new io.github.jbellis.jvector.disk.ByteBufferReader(java.nio.ByteBuffer.wrap(fromLayout)));
            assertEquals(where, pq, loaded);
        }
    }

    private static byte[] write(ProductQuantization pq) throws java.io.IOException {
        var buffer = java.nio.ByteBuffer.allocate(pq.compressorSize() + 64);
        pq.write(new io.github.jbellis.jvector.disk.ByteBufferIndexWriter(buffer), io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex.CURRENT_VERSION);
        return java.util.Arrays.copyOf(buffer.array(), buffer.position());
    }

    private static void checkDecode(ProductQuantization pq, VectorFloat<?>[] codebooks, int[][] sizes, VectorFloat<?> mean,
                                    io.github.jbellis.jvector.vector.types.ByteSequence<?>[] codes, String where) {
        int dim = pq.getOriginalDimension();
        var decoded = VTS.createFloatVector(dim);
        for (var code : codes) {
            pq.decode(code, decoded);
            for (int m = 0; m < sizes.length; m++) {
                int width = sizes[m][0], offset = sizes[m][1], c = Byte.toUnsignedInt(code.get(m));
                for (int t = 0; t < width; t++) {
                    float expected = codebooks[m].get(c * width + t) + (mean == null ? 0 : mean.get(offset + t));
                    // decoding copies, then adds the centroid with the provider's add: exact either way
                    assertEquals(where + " m=" + m + " t=" + t, expected, decoded.get(offset + t), 0f);
                }
            }
        }
    }
}
