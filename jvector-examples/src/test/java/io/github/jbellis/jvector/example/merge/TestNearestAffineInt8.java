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

package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import org.junit.Test;

import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class TestNearestAffineInt8 {
    /** Every hit, no other row, and its distance, for dimensions, blocks and query counts that leave every kind of tail. */
    @Test
    public void findsExactlyTheRowsBelowEachBar() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random r = new Random(4);
        long found = 0;
        for (int dimension : new int[] {1, 7, 32, 100, 384, 1000}) {
            var quantization = new AffineInt8Quantization(dimension, VectorSimilarityFunction.EUCLIDEAN, vts.createFloatVector(dimension));
            int n = 150, stride = dimension + 16 + (dimension % 2) * 5;
            byte[] rows = new byte[n * stride];
            var expected = new Int8Rows(n, dimension);
            for (int i = 0; i < n; i++) {
                float[] v = new float[dimension];
                for (int d = 0; d < dimension; d++) v[d] = (float) r.nextGaussian();
                byte[] row = quantization.encode(vts.createFloatVector(v)).row;
                System.arraycopy(row, 0, rows, i * stride, row.length);
                expected.set(i, rows, i * stride);
            }
            for (int trial = 0; trial < 60; trial++) {
                int count = 1 + r.nextInt(64), first = r.nextInt(n - count + 1), q = 1 + r.nextInt(13);
                int[] queries = new int[q], hitCounts = new int[q], hitRows = new int[q * count], dots = new int[n];
                float[] bars = new float[q], hitDistances = new float[q * count], d = new float[n];
                for (int i = 0; i < q; i++) {
                    queries[i] = r.nextInt(n);
                    bars[i] = i % 5 == 0 ? Float.POSITIVE_INFINITY : i % 5 == 1 ? 0 : 2 * dimension * (0.7f + 0.6f * r.nextFloat());
                }
                VectorUtil.nearestAffineInt8(rows, stride, dimension, queries, q, first, count, bars, hitCounts, hitRows, hitDistances);
                for (int i = 0; i < q; i++) {
                    expected.distances(expected, queries[i], n, dots, d);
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
}
