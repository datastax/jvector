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
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.function.IntUnaryOperator;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Bulk encoding of in-memory vectors (in blocks, vectors in SIMD lanes) picks a nearest centroid in every subspace,
 * and the same one as single-vector encoding wherever the nearest centroid is not tied within float rounding.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestPQBlockEncoding extends RandomizedTest {
    private static final double TIE = 1e-5;

    @Test
    public void bulkEncodingPicksNearestCentroids() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random random = new Random(1901);
        // uneven widths (3 and 4, 7 and 8), a width above the vector length, and blocks around the block size
        int[][] cases = {{28, 8}, {30, 4}, {96, 12}, {40, 2}};
        for (int[] c : cases) {
            int dimension = c[0], subspaces = c[1];
            for (int count : new int[]{1, 33, ProductQuantization.ENCODE_BLOCK + 7}) {
                List<VectorFloat<?>> vectors = new ArrayList<>();
                for (int i = 0; i < Math.max(count, 300); i++) {
                    var v = vts.createFloatVector(dimension);
                    for (int j = 0; j < dimension; j++) v.set(j, (float) random.nextGaussian());
                    vectors.add(v);
                }
                var ravv = new ListRandomAccessVectorValues(vectors, dimension);
                for (boolean centered : new boolean[]{false, true}) {
                    var pq = ProductQuantization.compute(ravv, subspaces, 256, centered);
                    // positions map to ordinals in reverse with repeats
                    IntUnaryOperator mapping = i -> (vectors.size() - 1 - i) / 2;
                    var codes = PQVectors.encodeAndBuild(pq, count, mapping, ravv, ForkJoinPool.commonPool());
                    String where = "dimension=" + dimension + " subspaces=" + subspaces + " count=" + count + " centered=" + centered;
                    for (int i = 0; i < count; i++) {
                        var vector = vectors.get(mapping.applyAsInt(i));
                        var single = pq.encode(vector);
                        for (int m = 0, offset = 0; m < subspaces; offset += pq.getSubvectorSize(m), m++) {
                            int chosen = Byte.toUnsignedInt(codes.get(i).get(m));
                            double[] d = distances(pq, m, offset, vector);
                            double best = Double.MAX_VALUE, second = Double.MAX_VALUE;
                            for (double x : d) {
                                if (x < best) { second = best; best = x; } else if (x < second) second = x;
                            }
                            assertTrue(where + " vector=" + i + " m=" + m, d[chosen] <= best * (1 + TIE) + TIE);
                            if (second > best * (1 + TIE) + TIE) {
                                assertEquals(where + " vector=" + i + " m=" + m, Byte.toUnsignedInt(single.get(m)), chosen);
                            }
                        }
                    }
                }
            }
        }
    }

    private static double[] distances(ProductQuantization pq, int m, int offset, VectorFloat<?> vector) {
        var codebook = pq.getCodebookVector(m);
        var centroid = pq.getGlobalCentroid();
        int width = pq.getSubvectorSize(m), k = pq.getClusterCount();
        double[] d = new double[k];
        for (int c = 0; c < k; c++) {
            for (int j = 0; j < width; j++) {
                double x = vector.get(offset + j) - (centroid == null ? 0 : centroid.get(offset + j));
                double diff = x - codebook.get(c * width + j);
                d[c] += diff * diff;
            }
        }
        return d;
    }
}
