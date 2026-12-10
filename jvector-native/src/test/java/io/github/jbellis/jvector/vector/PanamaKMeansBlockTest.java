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

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The Panama k-means block kernels (points stored one dimension per row) give the same results as a scalar loop in
 * the same arithmetic order, for every width, block size and centroid count, including ties and non-finite values,
 * by squared distance and by the anisotropic loss.
 */
class PanamaKMeansBlockTest {
    private static final int[] DIMENSIONS = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 32, 65};
    // around one and two groups of vector lanes at every width, and a full block
    private static final int[] COUNTS = {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 300, 2048};

    private final PanamaVectorUtilSupport panama = new PanamaVectorUtilSupport();
    private final ArrayVectorProvider vectors = new ArrayVectorProvider();

    /** Coordinate j of point i at j * count + i. */
    private static float[] block(float[][] points, int dim) {
        int count = points.length;
        float[] block = new float[count * dim];
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < dim; j++) block[j * count + i] = points[i][j];
        }
        return block;
    }

    private static float distance(float[] point, float[] centroids, int at, int dim) {
        float sum = 0;
        for (int j = 0; j < dim; j++) {
            float d = point[j] - centroids[at + j];
            sum = Math.fma(d, d, sum);
        }
        return sum;
    }

    private static float dot(float[] point, float[] centroids, int at, int dim) {
        float sum = 0;
        for (int j = 0; j < dim; j++) sum = Math.fma(point[j], centroids[at + j], sum);
        return sum;
    }

    /** The anisotropic loss as VectorUtilSupport.tryClosestCentroidsAnisotropic defines it. */
    private static float anisotropicLoss(float dot, float xn, float cn, float pcm) {
        float parallel = dot - xn;
        float residual = cn - 2 * dot + xn;
        float parallelError = parallel * parallel;
        return pcm * parallelError + (residual - parallelError);
    }

    private static int nearest(float[] point, float[] centroids, int centroidCount, int dim) {
        return nearest(point, centroids, centroidCount, dim, null, 0, 0);
    }

    /** The first nearest centroid: by squared distance when cn is null, else by the anisotropic loss. */
    private static int nearest(float[] point, float[] centroids, int centroidCount, int dim, float[] cn, float xn, float pcm) {
        float best = Float.POSITIVE_INFINITY;
        int index = 0;
        for (int c = 0; c < centroidCount; c++) {
            float d = cn == null ? distance(point, centroids, c * dim, dim)
                    : anisotropicLoss(dot(point, centroids, c * dim, dim), xn, cn[c], pcm);
            if (d < best) {
                best = d;
                index = c;
            }
        }
        return index;
    }

    private static float[] values(Random random, int n, boolean integral) {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = integral ? random.nextInt(33) - 16 : (float) random.nextGaussian();
        return v;
    }

    @Test
    void closestCentroidsMatchScalarScan() {
        scanMatches(new Random(1801), false);
    }

    @Test
    void anisotropicClosestCentroidsMatchScalarScan() {
        scanMatches(new Random(1803), true);
    }

    private void scanMatches(Random random, boolean anisotropic) {
        for (int dim : DIMENSIONS) {
            for (int count : COUNTS) {
                for (int centroidCount : new int[]{1, 2, 17, 256}) {
                    for (boolean integral : new boolean[]{true, false}) {
                        float[][] points = new float[count][];
                        for (int i = 0; i < count; i++) points[i] = values(random, dim, integral);
                        float[] block = block(points, dim), codebook = values(random, centroidCount * dim + 3, integral);
                        float[] originalBlock = block.clone(), originalCodebook = codebook.clone();
                        // squared norms as inputs, with slack past the regions the kernel may read
                        float[] xn = new float[count + 3], cn = new float[centroidCount + 3];
                        for (int i = 0; i < count; i++) xn[i] = dot(points[i], points[i], 0, dim);
                        for (int c = 0; c < centroidCount; c++) cn[c] = dot(codebook, codebook, c * dim, dim) + (integral ? 0 : 0.25f);
                        float pcm = integral ? 3 : 4.75f;
                        int[] nearest = new int[count + 2];
                        Arrays.fill(nearest, -7);
                        String where = "dim=" + dim + " count=" + count + " centroids=" + centroidCount + " integral=" + integral;
                        boolean done = anisotropic
                                ? panama.tryClosestCentroidsAnisotropic(vectors.createFloatVector(block), count, dim, vectors.createFloatVector(xn),
                                                                        vectors.createFloatVector(codebook), vectors.createFloatVector(cn),
                                                                        centroidCount, pcm, nearest)
                                : panama.tryClosestCentroids(vectors.createFloatVector(block), count, dim,
                                                             vectors.createFloatVector(codebook), centroidCount, nearest);
                        assertTrue(done, where);
                        for (int i = 0; i < count; i++) {
                            int expected = anisotropic ? nearest(points[i], codebook, centroidCount, dim, cn, xn[i], pcm)
                                    : nearest(points[i], codebook, centroidCount, dim);
                            assertEquals(expected, nearest[i], where + " point=" + i);
                        }
                        assertEquals(-7, nearest[count], where);
                        assertEquals(-7, nearest[count + 1], where);
                        assertArrayEquals(originalBlock, block, where);
                        assertArrayEquals(originalCodebook, codebook, where);
                    }
                }
            }
        }
    }

    @Test
    void closestCentroidsKeepFirstTieAndNonFiniteBehavior() {
        float[][] cases = {{2, -2, 3}, {Float.NaN, 1, -1}, {Float.POSITIVE_INFINITY, Float.NaN}, {Float.MAX_VALUE, Float.MAX_VALUE},
                           {-0.0f, 0.0f}, {Float.NaN, Float.NaN}, {1, -1, 1, -1}};
        for (int dim : new int[]{1, 2, 4, 8}) {
            for (int count : new int[]{1, 32, 33}) {
                float[][] points = new float[count][dim];
                for (float[] centroidValues : cases) {
                    // each centroid repeats its value in every dimension
                    float[] codebook = new float[centroidValues.length * dim];
                    for (int i = 0; i < codebook.length; i++) codebook[i] = centroidValues[i / dim];
                    int[] nearest = new int[count];
                    assertTrue(panama.tryClosestCentroids(vectors.createFloatVector(block(points, dim)), count, dim,
                                                          vectors.createFloatVector(codebook), centroidValues.length, nearest));
                    for (int i = 0; i < count; i++) {
                        assertEquals(nearest(points[i], codebook, centroidValues.length, dim), nearest[i],
                                     "dim=" + dim + " count=" + count + " centroids=" + Arrays.toString(centroidValues));
                    }
                }
            }
        }
    }

    @Test
    void updateMinimaMatchesScalarLoop() {
        Random random = new Random(1802);
        for (int dim : DIMENSIONS) {
            for (int count : COUNTS) {
                for (boolean integral : new boolean[]{true, false}) {
                    float[][] points = new float[count][];
                    for (int i = 0; i < count; i++) points[i] = values(random, dim, integral);
                    float[] block = block(points, dim);
                    float[] centroids = values(random, 3 * dim + 1, integral);
                    int centroidOffset = dim + 1, offset = 5;
                    float[] start = new float[offset + count + 3];
                    for (int i = 0; i < start.length; i++) {
                        start[i] = i % 5 == 0 ? Float.MAX_VALUE : integral ? random.nextInt(600) : (float) Math.abs(random.nextGaussian() * dim);
                    }
                    float[] expected = start.clone();
                    double expectedSum = 0, magnitude = 0;
                    for (int i = 0; i < count; i++) {
                        float d = distance(points[i], centroids, centroidOffset, dim);
                        expected[offset + i] = Math.min(expected[offset + i], d);
                        expectedSum += expected[offset + i];
                        magnitude += Math.abs(expected[offset + i]);
                    }
                    var minima = vectors.createFloatVector(start.clone());
                    String where = "dim=" + dim + " count=" + count + " integral=" + integral;
                    float sum = panama.tryUpdateMinima(vectors.createFloatVector(block), count, dim,
                                                       vectors.createFloatVector(centroids), centroidOffset, minima, offset);
                    for (int i = 0; i < start.length; i++) assertEquals(expected[i], minima.get(i), where + " index=" + i);
                    // the kernel adds in another order: allow one float rounding per addition
                    assertEquals(expectedSum, sum, count * Math.ulp((float) magnitude), where);
                }
            }
        }
    }

    /** Nearest and second-nearest by a scalar scan in the kernel's order; returns {nearest, gap bits}. */
    private static int[] nearestTwo(float[] point, float[] centroids, int centroidCount, int dim) {
        float best = Float.POSITIVE_INFINITY, second = Float.POSITIVE_INFINITY;
        int index = 0;
        for (int c = 0; c < centroidCount; c++) {
            float d = distance(point, centroids, c * dim, dim);
            if (d < best) {
                second = best;
                best = d;
                index = c;
            } else if (d < second) {
                second = d;
            }
        }
        return new int[]{index, Float.floatToIntBits(second - best)};
    }

    @Test
    void closestTwoCentroidsMatchScalarScan() {
        Random random = new Random(1804);
        for (int dim : DIMENSIONS) {
            for (int count : COUNTS) {
                for (int centroidCount : new int[]{1, 2, 3, 17, 256}) {
                    // integral values make many exact ties, between nearest and second as well
                    for (boolean integral : new boolean[]{true, false}) {
                        float[][] points = new float[count][];
                        for (int i = 0; i < count; i++) points[i] = values(random, dim, integral);
                        float[] block = block(points, dim), codebook = values(random, centroidCount * dim + 3, integral);
                        int[] nearest = new int[count + 2];
                        float[] gaps = new float[count + 2];
                        Arrays.fill(nearest, -7);
                        Arrays.fill(gaps, -7);
                        String where = "dim=" + dim + " count=" + count + " centroids=" + centroidCount + " integral=" + integral;
                        assertTrue(panama.tryClosestTwoCentroids(vectors.createFloatVector(block), count, dim,
                                                                 vectors.createFloatVector(codebook), centroidCount, nearest, gaps), where);
                        for (int i = 0; i < count; i++) {
                            int[] expected = nearestTwo(points[i], codebook, centroidCount, dim);
                            assertEquals(expected[0], nearest[i], where + " point=" + i);
                            assertEquals(Float.intBitsToFloat(expected[1]), gaps[i], where + " point=" + i);
                            // and the nearest agrees with the single-nearest kernel's definition
                            assertEquals(nearest(points[i], codebook, centroidCount, dim), nearest[i], where + " point=" + i);
                        }
                        assertEquals(-7, nearest[count], where);
                        assertEquals(-7, gaps[count], where);
                    }
                }
            }
        }
    }

    @Test
    void rejectsInvalidRegions() {
        var block = vectors.createFloatVector(64);
        var centroids = vectors.createFloatVector(32);
        var minima = vectors.createFloatVector(16);
        int[] nearest = new int[16];
        assertThrows(IllegalArgumentException.class, () -> panama.tryClosestCentroids(block, 16, 4, centroids, 0, nearest));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestCentroids(block, 17, 4, centroids, 8, nearest));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestCentroids(block, 16, 4, centroids, 9, nearest));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestCentroids(block, 16, 4, centroids, 8, new int[15]));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestCentroids(block, -1, 4, centroids, 8, nearest));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestCentroidsAnisotropic(block, 16, 4, minima, centroids,
                                                                                               vectors.createFloatVector(7), 8, 2, nearest));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestCentroidsAnisotropic(block, 16, 4, vectors.createFloatVector(15),
                                                                                               centroids, minima, 8, 2, nearest));
        assertThrows(IllegalArgumentException.class, () -> panama.tryClosestCentroidsAnisotropic(block, 16, 4, minima, centroids, minima,
                                                                                              0, 2, nearest));
        assertThrows(IllegalArgumentException.class, () -> panama.tryClosestTwoCentroids(block, 16, 4, centroids, 0, nearest, new float[16]));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestTwoCentroids(block, 17, 4, centroids, 8, nearest, new float[17]));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestTwoCentroids(block, 16, 4, centroids, 9, nearest, new float[16]));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryClosestTwoCentroids(block, 16, 4, centroids, 8, nearest, new float[15]));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryUpdateMinima(block, 17, 4, centroids, 0, minima, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryUpdateMinima(block, 16, 4, centroids, 29, minima, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> panama.tryUpdateMinima(block, 16, 4, centroids, 0, minima, 1));
    }
}
