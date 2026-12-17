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

package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The single-point PQ encoder from transposed codebooks ({@code closestCentroidsTransposed}) picks, in every
 * provider, the first minimum of the same provider's EUCLIDEAN query table: both compute each distance with the same
 * operations, so the choice and the returned sum match exactly. Splits and cluster counts cover whole groups of
 * vectors, single vectors and masked tails, at both encode widths: Panama and native run 256 bits when the widest
 * subspace has 8 to 15 dimensions ({8, 8, 8} and {7, 9, 1}) and 128 bits otherwise.
 */
class TransposedClosestCentroidsTest {
    private static final int[][] SPLITS = {{2, 2, 2, 2}, {4, 4, 4}, {8, 8, 8}, {16, 16}, {32}, {3, 3, 2}, {7, 9, 1},
                                           {24, 25}, {1}};
    private static final int[] CLUSTER_COUNTS = {256, 64, 16, 10, 100, 1};

    @Test
    void defaultMatchesItsTable() {
        check(new DefaultVectorUtilSupport(), new ArrayVectorProvider());
    }

    @Test
    void panamaMatchesItsTable() {
        check(new PanamaVectorUtilSupport(), new ArrayVectorProvider());
    }

    @Test
    void nativeMatchesItsTable() {
        assumeTrue(VectorizationProvider.getInstance() instanceof NativeVectorizationProvider,
                   "Native jvector provider not available");
        check(new NativeVectorUtilSupport(), new MemorySegmentVectorProvider());
    }

    private static void check(VectorUtilSupport support, VectorTypeSupport types) {
        Random random = new Random(1709);
        for (int[] split : SPLITS) {
            int dimension = Arrays.stream(split).sum();
            int[] offsets = new int[split.length];
            for (int m = 1; m < split.length; m++) offsets[m] = offsets[m - 1] + split[m - 1];
            for (int k : CLUSTER_COUNTS) {
                for (boolean duplicates : new boolean[]{false, true}) {
                    var transposed = types.createFloatVector(k * dimension);
                    for (int i = 0; i < transposed.length(); i++) transposed.set(i, (float) random.nextGaussian());
                    if (duplicates) {
                        // every second centroid repeats the one before it: equal distances must keep the first
                        for (int m = 0; m < split.length; m++) {
                            for (int t = 0, row = k * offsets[m]; t < split[m]; t++, row += k) {
                                for (int c = 1; c < k; c += 2) transposed.set(row + c, transposed.get(row + c - 1));
                            }
                        }
                    }
                    for (int point = 0; point < 20; point++) {
                        var query = types.createFloatVector(dimension);
                        var center = types.createFloatVector(dimension);
                        for (int i = 0; i < dimension; i++) {
                            query.set(i, (float) random.nextGaussian());
                            center.set(i, point % 2 == 0 ? 0 : (float) random.nextGaussian());
                        }
                        var table = types.createFloatVector(split.length * k);
                        support.calculatePartialSumsTransposed(transposed, split, offsets, k, query, center,
                                                               VectorSimilarityFunction.EUCLIDEAN, table);
                        ByteSequence<?> codes = types.createByteSequence(split.length + 3).slice(2, split.length);
                        float total = support.closestCentroidsTransposed(transposed, split, offsets, k, query, center, codes);
                        float expectedTotal = 0;
                        for (int m = 0; m < split.length; m++) {
                            int nearest = 0;
                            float min = Float.POSITIVE_INFINITY;
                            for (int c = 0; c < k; c++) {
                                float d = table.get(m * k + c);
                                if (d < min) {
                                    min = d;
                                    nearest = c;
                                }
                            }
                            expectedTotal += min;
                            String where = "split=" + Arrays.toString(split) + " k=" + k + " m=" + m
                                           + " duplicates=" + duplicates;
                            assertEquals(nearest, Byte.toUnsignedInt(codes.get(m)), where);
                            if (duplicates) assertEquals(0, nearest % 2, where);
                        }
                        assertEquals(expectedTotal, total, "split=" + Arrays.toString(split) + " k=" + k);
                    }
                }
            }
        }
    }

    /** A non-finite point gives a non-finite sum (what the caller's assertion checks), whatever the codes. */
    @Test
    void nonFinitePointGivesNonFiniteSum() {
        var types = new ArrayVectorProvider();
        for (VectorUtilSupport support : new VectorUtilSupport[]{new DefaultVectorUtilSupport(), new PanamaVectorUtilSupport()}) {
            var transposed = types.createFloatVector(new float[]{0, 1, 2, 3});
            for (float bad : new float[]{Float.POSITIVE_INFINITY, Float.NaN}) {
                var codes = types.createByteSequence(1);
                float total = support.closestCentroidsTransposed(transposed, new int[]{1}, new int[]{0}, 4,
                                                                 types.createFloatVector(new float[]{bad}),
                                                                 types.createFloatVector(1), codes);
                assertFalse(Float.isFinite(total));
            }
        }
    }

    @Test
    void panamaRejectsBadArguments() {
        var panama = new PanamaVectorUtilSupport();
        var types = new ArrayVectorProvider();
        var v = types.createFloatVector(8);
        var codes = types.createByteSequence(2);
        assertThrows(IllegalArgumentException.class,
                () -> panama.closestCentroidsTransposed(v, new int[]{4, 4}, new int[]{0}, 1, v, v, codes));
        assertThrows(IllegalArgumentException.class,
                () -> panama.closestCentroidsTransposed(v, new int[]{8}, new int[]{0}, 0, v, v, codes));
        assertThrows(IndexOutOfBoundsException.class,
                () -> panama.closestCentroidsTransposed(v, new int[]{8}, new int[]{0}, 2, v, v, codes));
        assertThrows(IndexOutOfBoundsException.class,
                () -> panama.closestCentroidsTransposed(v, new int[]{4, 4}, new int[]{0, 4}, 1, v, v,
                                                        types.createByteSequence(1)));
    }
}
