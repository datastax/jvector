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
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;
import java.util.Random;
import static org.junit.Assert.assertEquals;

public class TestPQClosestCentroid extends RandomizedTest {
    @Test
    public void testEncodingMatchesPreviousScanWithAndWithoutCentering() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var support = VectorizationProvider.getInstance().getVectorUtilSupport();
        Random random = new Random(1702);
        int[][] sizes = {{3, 0}, {8, 3}, {17, 11}};
        VectorFloat<?>[] codebooks = new VectorFloat<?>[sizes.length];
        for (int m = 0; m < sizes.length; m++) {
            codebooks[m] = vts.createFloatVector(256 * sizes[m][0]);
            for (int i = 0; i < codebooks[m].length(); i++) codebooks[m].set(i, random.nextFloat() * 4 - 2);
        }
        for (boolean centered : new boolean[]{false, true}) {
            var mean = centered ? vts.createFloatVector(28) : null;
            if (mean != null) for (int i = 0; i < mean.length(); i++) mean.set(i, random.nextFloat());
            var pq = new ProductQuantization(codebooks, 256, sizes, mean, KMeansPlusPlusClusterer.UNWEIGHTED);
            for (int query = 0; query < 200; query++) {
                var point = vts.createFloatVector(28);
                for (int i = 0; i < point.length(); i++) point.set(i, random.nextFloat() * 4 - 2);
                var actual = pq.encode(point);
                var referencePoint = mean == null ? point : VectorUtil.sub(point, mean);
                for (int m = 0; m < sizes.length; m++) {
                    float best = Float.MAX_VALUE;
                    int winner = 0;
                    for (int c = 0; c < 256; c++) {
                        float distance = support.squareDistance(referencePoint, sizes[m][1], codebooks[m], c * sizes[m][0], sizes[m][0]);
                        if (distance < best) { best = distance; winner = c; }
                    }
                    assertEquals(winner, Byte.toUnsignedInt(actual.get(m)));
                }
            }
        }
    }

    /**
     * Every provider picks a nearest centroid at each subspace width around the SIMD widths (the Panama encode width
     * follows the widest subspace), with mixed widths in one model and centroid counts that leave a partial vector.
     * The encode kernels deliberately do not use the preferred width. Native runs at 128 bits, and Panama at 128 bits
     * or at 256 bits for 8-15 dimension subspaces: 512-bit multiply-adds between other per-insert work lowered Ice Lake
     * clocks and slowed graph inserts, and a Panama encode width other than the one the distance kernels use for those
     * subspaces made the JIT box vectors (32x builds took 30-50% longer).
     */
    @Test
    public void testTransposedEncodingAcrossSubspaceWidths() throws Exception {
        var providers = new java.util.ArrayList<VectorizationProvider>();
        providers.add(VectorizationProvider.getInstance());
        if (ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
            providers.add((VectorizationProvider) Class.forName("io.github.jbellis.jvector.vector.PanamaVectorizationProvider")
                                                       .getConstructor().newInstance());
        }
        Random random = new Random(1703);
        for (var provider : providers) {
            var vts = provider.getVectorTypeSupport();
            var support = provider.getVectorUtilSupport();
            for (int widest = 1; widest <= 17; widest++) {
                for (int k : new int[]{1, 100, 256}) {
                    int[] sizes = {widest, Math.max(1, widest - 1), 3};
                    int[] offsets = {0, sizes[0], sizes[0] + sizes[1]};
                    int dimension = offsets[2] + sizes[2];
                    var transposed = vts.createFloatVector(k * dimension);
                    for (int i = 0; i < transposed.length(); i++) transposed.set(i, random.nextFloat() * 4 - 2);
                    var center = vts.createFloatVector(dimension);
                    for (int i = 0; i < dimension; i++) center.set(i, random.nextFloat());
                    var point = vts.createFloatVector(dimension);
                    for (int i = 0; i < dimension; i++) point.set(i, random.nextFloat() * 4 - 2);
                    var codes = vts.createByteSequence(sizes.length);
                    float total = support.closestCentroidsTransposed(transposed, sizes, offsets, k, point, center, codes);
                    double expectedTotal = 0;
                    for (int m = 0; m < sizes.length; m++) {
                        double best = Double.MAX_VALUE;
                        for (int c = 0; c < k; c++) best = Math.min(best, distance(transposed, sizes[m], offsets[m], k, c, point, center));
                        double chosen = distance(transposed, sizes[m], offsets[m], k, Byte.toUnsignedInt(codes.get(m)), point, center);
                        String where = provider.getClass().getSimpleName() + " widest=" + widest + " k=" + k + " m=" + m;
                        assertEquals(where, best, chosen, 1e-5 * (1 + best));
                        expectedTotal += best;
                    }
                    assertEquals(expectedTotal, total, 1e-4 * (1 + expectedTotal));
                }
            }
        }
    }

    private static double distance(VectorFloat<?> transposed, int size, int offset, int k, int c, VectorFloat<?> point,
                                   VectorFloat<?> center) {
        double sum = 0;
        for (int t = 0; t < size; t++) {
            double d = transposed.get(k * offset + t * k + c) - (point.get(offset + t) - center.get(offset + t));
            sum += d * d;
        }
        return sum;
    }

    @Test
    public void testUnsignedCentroidCodesAndFirstTie() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var codebook = vts.createFloatVector(256 * 8);
        for (int c = 0; c < 256; c++) for (int d = 0; d < 8; d++) codebook.set(c * 8 + d, c);
        var pq = new ProductQuantization(new VectorFloat<?>[]{codebook}, 256, new int[][]{{8, 0}}, null, KMeansPlusPlusClusterer.UNWEIGHTED);
        for (int c : new int[]{0, 127, 128, 255}) {
            var point = vts.createFloatVector(8);
            for (int d = 0; d < 8; d++) point.set(d, c);
            assertEquals(c, Byte.toUnsignedInt(pq.encode(point).get(0)));
        }
        var midpoint = vts.createFloatVector(8);
        for (int d = 0; d < 8; d++) midpoint.set(d, 127.5f);
        assertEquals(127, Byte.toUnsignedInt(pq.encode(midpoint).get(0)));
    }
    @Test
    public void testFiniteDistanceAssertionIsPreserved() {
        org.junit.Assume.assumeTrue(VectorUtil.class.desiredAssertionStatus());
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        // Centroids are checked where they are built, in k-means
        var points = new VectorFloat<?>[]{vts.createFloatVector(new float[]{0})};
        var badCentroids = vts.createFloatVector(new float[]{0, Float.POSITIVE_INFINITY});
        org.junit.Assert.assertThrows(AssertionError.class,
                () -> new KMeansPlusPlusClusterer(points, badCentroids, KMeansPlusPlusClusterer.UNWEIGHTED));
        // Each encoded point is checked through its selected distance
        var centroids = vts.createFloatVector(new float[]{0, 1});
        var pq = new ProductQuantization(new VectorFloat<?>[]{centroids}, 2,
                new int[][]{{1, 0}}, null, KMeansPlusPlusClusterer.UNWEIGHTED);
        var badPoint = vts.createFloatVector(new float[]{Float.POSITIVE_INFINITY});
        org.junit.Assert.assertThrows(AssertionError.class, () -> pq.encode(badPoint));
    }

}
