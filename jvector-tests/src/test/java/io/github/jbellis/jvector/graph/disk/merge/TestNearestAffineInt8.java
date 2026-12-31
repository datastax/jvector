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

package io.github.jbellis.jvector.graph.disk.merge;

import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import org.junit.Test;

import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

public class TestNearestAffineInt8 {
    /**
     * Every hit, no other row, and its distance, for dimensions, blocks and query counts that leave every kind of tail
     * and take both ways through the native kernel: few queries, and enough of them to pack the rows. The queries come
     * from the same array as the rows, or from another with another stride.
     */
    @Test
    public void findsExactlyTheRowsBelowEachBar() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random r = new Random(4);
        long found = 0;
        for (int dimension : new int[] {1, 7, 32, 100, 384, 1000, 3000}) {
            var quantization = new AffineInt8Quantization(dimension, VectorSimilarityFunction.EUCLIDEAN, vts.createFloatVector(dimension));
            int n = 150, stride = dimension + 16 + (dimension % 2) * 5;
            byte[] rows = new byte[n * stride];
            int otherStride = stride + 12;
            byte[] others = new byte[n * otherStride]; // the same vectors
            var expected = new Int8Rows(n, dimension);
            for (int i = 0; i < n; i++) {
                float[] v = new float[dimension];
                for (int d = 0; d < dimension; d++) v[d] = (float) r.nextGaussian();
                byte[] row = quantization.encode(vts.createFloatVector(v)).row;
                System.arraycopy(row, 0, rows, i * stride, row.length);
                System.arraycopy(row, 0, others, i * otherStride, row.length);
                expected.set(i, rows, i * stride);
            }
            for (int trial = 0; trial < 60; trial++) {
                int count = 1 + r.nextInt(64), first = r.nextInt(n - count + 1), q = 1 + r.nextInt(23);
                int[] queries = new int[q], hitCounts = new int[q], hitRows = new int[q * count];
                float[] bars = new float[q], hitDistances = new float[q * count], d = new float[n];
                for (int i = 0; i < q; i++) {
                    queries[i] = r.nextInt(n);
                    bars[i] = i % 5 == 0 ? Float.POSITIVE_INFINITY : i % 5 == 1 ? 0 : 2 * dimension * (0.7f + 0.6f * r.nextFloat());
                }
                boolean same = trial % 2 == 0;
                VectorUtil.nearestAffineInt8(same ? rows : others, same ? stride : otherStride, queries, q, rows, stride, dimension,
                                             first, count, bars, hitCounts, hitRows, hitDistances);
                for (int i = 0; i < q; i++) {
                    expected.distances(expected, queries[i], n, d);
                    float slack = 1e-5f * dimension; // rounding may differ in the last bit or two
                    int h = i * count, end = h + hitCounts[i];
                    for (int row = first; row < first + count; row++) {
                        if (h < end && hitRows[h] == row) {
                            assertEquals(d[row], hitDistances[h], slack);
                            assertTrue(hitDistances[h] < bars[i]);
                            h++;
                            found++;
                        } else {
                            assertTrue("missed row " + row, d[row] >= bars[i] - slack);
                        }
                    }
                    assertEquals(end, h);
                }
            }
        }
        assertTrue(found > 10_000);
    }

    /** Counts that leave every tail, vectors in any of the arrays, some empty, and at any offset, with and without others to fetch. */
    @Test
    public void distancesToScatteredVectors() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random r = new Random(6);
        for (int dimension : new int[] {1, 7, 32, 100, 384, 1000, 3000}) {
            var quantization = new AffineInt8Quantization(dimension, VectorSimilarityFunction.EUCLIDEAN, vts.createFloatVector(dimension));
            int n = 30, bytes = dimension + 16;
            var expected = new Int8Rows(4 * n, dimension);
            byte[][] arrays = new byte[4][];
            int[] offsets = new int[4 * n];
            for (int a = 0; a < 4; a++) {
                int stride = bytes + 3 * a;
                arrays[a] = new byte[a == 3 ? 0 : a + n * stride - 3 * a]; // the last vector ends where the array does
                for (int i = 0; i < n && a < 3; i++) {
                    float[] v = new float[dimension];
                    for (int d = 0; d < dimension; d++) v[d] = (float) r.nextGaussian();
                    System.arraycopy(quantization.encode(vts.createFloatVector(v)).row, 0, arrays[a], offsets[a * n + i] = a + i * stride, bytes);
                    expected.set(a * n + i, arrays[a], offsets[a * n + i]);
                }
            }
            for (int count = 0; count < 40; count++) {
                int own = r.nextInt(3 * n), nextCount = r.nextInt(3) * r.nextInt(50);
                int[] others = r.ints(count, 0, 3 * n).toArray();
                long[] where = new long[count + 2], next = new long[nextCount];
                for (int i = 0; i < count; i++) where[i] = (long) offsets[others[i]] << 2 | others[i] / n;
                for (int i = 0; i < nextCount; i++) next[i] = (long) offsets[i % n] << 2;
                float[] distances = new float[count + 1];
                distances[count] = -7;
                VectorUtil.affineInt8Distances(arrays[own / n], offsets[own], arrays, where, count, dimension, next, nextCount, distances);
                for (int i = 0; i < count; i++) {
                    assertEquals(expected.distance(own, arrays[others[i] / n], offsets[others[i]]), distances[i], 1e-5f * dimension);
                }
                assertEquals(-7, distances[count], 0);
            }
            long[] past = {(long) (arrays[1].length - bytes + 1) << 2 | 1};
            assertThrows(IndexOutOfBoundsException.class,
                         () -> VectorUtil.affineInt8Distances(arrays[0], 0, arrays, past, 1, dimension, past, 0, new float[1]));
        }
    }

    /** The extreme codes, whose sums of products are the largest, and an all-infinite bar, which every row is below. */
    @Test
    public void extremeCodesDoNotOverflow() {
        for (int dimension : new int[] {16, 384, 2048}) {
            int n = 64, stride = dimension + 16;
            byte[] rows = new byte[n * stride];
            for (int i = 0; i < n; i++) {
                for (int d = 0; d < dimension; d++) rows[i * stride + d] = (byte) (i % 2 == 0 ? -128 : 127);
                MergeLayout.putFloat(rows, i * stride + dimension, 1); // scale 1 and offset 0, so a product is the codes' own
                MergeLayout.putFloat(rows, i * stride + dimension + 8, dimension * (i % 2 == 0 ? -128f : 127f));
                MergeLayout.putFloat(rows, i * stride + dimension + 12, dimension * (i % 2 == 0 ? 128f * 128 : 127f * 127));
            }
            int[] queries = new int[n], hitCounts = new int[n], hitRows = new int[n * n];
            float[] bars = new float[n], hitDistances = new float[n * n];
            for (int i = 0; i < n; i++) {
                queries[i] = i;
                bars[i] = Float.POSITIVE_INFINITY;
            }
            VectorUtil.nearestAffineInt8(rows, stride, queries, n, rows, stride, dimension, 0, n, bars, hitCounts, hitRows, hitDistances);
            for (int i = 0; i < n; i++) {
                assertEquals(n, hitCounts[i]);
                for (int j = 0; j < n; j++) {
                    assertEquals(j, hitRows[i * n + j]);
                    assertEquals(i % 2 == j % 2 ? 0f : dimension * 255f * 255f, hitDistances[i * n + j], 0f);
                }
            }
        }
    }
}
