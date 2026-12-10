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

import io.github.jbellis.jvector.vector.Matrix;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.IntFunction;

import static io.github.jbellis.jvector.vector.VectorUtil.*;
import static java.lang.Math.max;

/**
 * A KMeans++ implementation for float vectors.  Optimizes to use SIMD vector instructions if available.
 */
public class KMeansPlusPlusClusterer {
    private static final org.slf4j.Logger LOG = org.slf4j.LoggerFactory.getLogger(KMeansPlusPlusClusterer.class);

    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    // Observability flags (disabled by default)
    private static final boolean VERBOSE_KMEANS =
            Boolean.getBoolean("jvector.kmeans.verbose");

    private static final boolean VERBOSE_KMEANS_TIMING =
            Boolean.getBoolean("jvector.kmeans.timing");

    public static final float UNWEIGHTED = -1.0f;

    // Points per block. Each kernel call covers one block: bulk work, yet enough calls that C2 compiles the kernels
    // before much work runs in the interpreter or C1, where every Vector API operation allocates.
    private static final int BLOCK = 2048;

    // number of centroids to compute
    private final int k;

    // the points to train on, in blocks of up to BLOCK, each stored one dimension per row (see blocks)
    private final VectorFloat<?>[] blocks;
    private final int pointCount;
    private final int dimension;
    // each block's squared point norms, for anisotropic assignment; null for unweighted clustering
    private final VectorFloat<?>[] blockNormsSquared;
    // points grouped by cluster for the anisotropic centroid update, reused across rounds (see updateCentroidsAnisotropic)
    private int[] clusterOrder;
    private int[] clusterStarts;
    // the cluster each point is assigned to
    private final int[] assignments;
    // the centroids of each cluster, as one big k*M-dimension vector
    private final VectorFloat<?> centroids;

    // the threshold of relevance for anisotropic angular distance shaping, -1.0 < anisotropicThreshold <= 1.0
    private final float anisotropicThreshold;

    // used to accelerate updating clusters by unweighted L2 distance.  (not used for anisotropic clustering)
    private final int[] centroidDenoms; // the number of points assigned to each cluster
    private final VectorFloat<?>[] centroidNums; // the sum of all points assigned to each cluster

    /**
     * Constructs a KMeansPlusPlusFloatClusterer with the specified points and number of clusters.
     *
     * @param points the points to cluster (points[n][i] is the ith component of the nth point)
     * @param k number of clusters.
     */
    public KMeansPlusPlusClusterer(VectorFloat<?>[] points, int k) {
        this(points, k, UNWEIGHTED);
    }

    public KMeansPlusPlusClusterer(VectorFloat<?>[] points, int k, float anisotropicThreshold) {
        this(points, byDimension(points), k, anisotropicThreshold);
    }

    private KMeansPlusPlusClusterer(VectorFloat<?>[] points, VectorFloat<?>[] blocks, int k, float anisotropicThreshold) {
        this(blocks, points.length, dimensionOf(points),
             chooseInitialCentroids(blocks, points.length, dimensionOf(points), k), anisotropicThreshold);
    }

    /**
     * Constructs a KMeansPlusPlusFloatClusterer with the specified points and initial centroids.
     * <p>
     * The initial centroids provided as a parameter are copied before modification.
     *
     * @param points the points to cluster (points[n][i] is the ith component of the nth point)
     * @param centroids the initial centroids.
     * @param anisotropicThreshold the threshold of relevance for anisotropic angular distance shaping, giving
     *        higher priority to parallel error.  Anisotropic shaping requires that your dataset be normalized
     *        to unit length.  Use a threshold of `UNWEIGHTED` for normal isotropic L2 distance.
     *        anisotropicThreshold is only valid when the supplied points are normalized to unit length.
     */
    public KMeansPlusPlusClusterer(VectorFloat<?>[] points, VectorFloat<?> centroids, float anisotropicThreshold) {
        this(byDimension(points), points.length, points[0].length(), centroids, anisotropicThreshold);
    }

    /**
     * K-means over {@code pointCount} points of the given dimension held only in blocks (see {@link #blocks}), with
     * k-means++ seeding, unweighted or anisotropic as {@code anisotropicThreshold} says. Callers whose points are parts
     * of other vectors, like PQ subspaces, then need not copy each point into a vector of its own.
     */
    static KMeansPlusPlusClusterer ofBlocks(VectorFloat<?>[] blocks, int pointCount, int dimension, int k,
                                            float anisotropicThreshold) {
        return new KMeansPlusPlusClusterer(blocks, pointCount, dimension,
                                           chooseInitialCentroids(blocks, pointCount, dimension, k),
                                           anisotropicThreshold);
    }

    /**
     * As {@link #ofBlocks(VectorFloat[], int, int, int, float)}, starting from the given centroids (which are copied).
     */
    static KMeansPlusPlusClusterer ofBlocks(VectorFloat<?>[] blocks, int pointCount, int dimension,
                                            VectorFloat<?> centroids, float anisotropicThreshold) {
        return new KMeansPlusPlusClusterer(blocks, pointCount, dimension, centroids, anisotropicThreshold);
    }

    private KMeansPlusPlusClusterer(VectorFloat<?>[] blocks, int pointCount, int dimension, VectorFloat<?> centroids,
                                    float anisotropicThreshold) {
        if (Float.isNaN(anisotropicThreshold) || anisotropicThreshold < -1.0 || anisotropicThreshold >= 1.0) {
            // We use the weight function I(t >= T) from section 3.2 of the AVQ paper, which only considers
            // quantization loss when the dot product is above a threshold T.  For unit vectors, the dot product
            // is between -1 and 1, so the valid range for T is -1 <= t < 1.
            throw new IllegalArgumentException("Valid range for anisotropic threshold T is -1.0 <= t < 1.0");
        }

        this.blocks = blocks;
        this.pointCount = pointCount;
        this.dimension = dimension;
        this.k = centroids.length() / dimension;
        this.centroids = centroids.copy();
        assertFinite(this.centroids);
        this.anisotropicThreshold = anisotropicThreshold;
        this.blockNormsSquared = anisotropicThreshold == UNWEIGHTED ? null : normsSquared(blocks, pointCount, dimension);

        centroidDenoms = new int[k];
        // initialize with empty vectors
        centroidNums = new VectorFloat<?>[k];
        for (int i = 0; i < centroidNums.length; i++) {
            centroidNums[i] = vectorTypeSupport.createFloatVector(dimension);
        }
        assignments = new int[pointCount];

        initializeAssignedPoints();
    }

    /**
     * Compute the parallel cost multiplier for a given threshold and squared norm.
     * <p>
     * This uses the approximation derived in Theorem 3.4 of
     * "Accelerating Large-Scale Inference with Anisotropic Vector Quantization".
     */
    static float computeParallelCostMultiplier(double threshold, int dimensions) {
        assert Double.isFinite(threshold) : "threshold=" + threshold;
        // It's not completely clear that computing the PCM from a dot product threshold is better
        // than just allowing the user to specify the PCM directly, but it works well enough,
        // and it's arguably easier to reason about.
        double parallelCost = threshold * threshold; // we would divide by norm squared if we supported non-unit vectors
        double perpendicularCost = (1 - parallelCost) / (dimensions - 1);
        return (float) max(1.0, (parallelCost / perpendicularCost));
    }

    /**
     * Performs clustering on the provided set of points.
     *
     * @return a VectorFloat of cluster centroids.
     */
    public VectorFloat<?> cluster(int unweightedIterations, int anisotropicIterations) {

        final int n = pointCount;
        final int threshold = Math.max(1, (int) (0.01 * n));

        // ------------------------------------------------------------
        // Unweighted (isotropic) k-means phase
        // ------------------------------------------------------------
        for (int i = 0; i < unweightedIterations; i++) {

            long t0 = VERBOSE_KMEANS_TIMING ? System.nanoTime() : 0L;
            int changedCount = clusterOnceUnweighted();
            long t1 = VERBOSE_KMEANS_TIMING ? System.nanoTime() : 0L;

            if (VERBOSE_KMEANS) {
                LOG.info(String.format("KMeans unweighted iter %d: %d/%d reassigned (%.3f%%)",
                        i,
                        changedCount,
                        n,
                        100.0 * changedCount / n)
                );
            }

            if (VERBOSE_KMEANS_TIMING) {
                LOG.info(String.format("  time = %.3f ms",
                        (t1 - t0) * 1e-6)
                );
            }

            if (changedCount <= threshold) {
                if (VERBOSE_KMEANS) {
                    LOG.info("KMeans unweighted converged early");
                }
                break;
            }
        }

        // ------------------------------------------------------------
        // Anisotropic refinement phase
        // ------------------------------------------------------------
        for (int i = 0; i < anisotropicIterations; i++) {

            long t0 = VERBOSE_KMEANS_TIMING ? System.nanoTime() : 0L;
            int changedCount = clusterOnceAnisotropic();
            long t1 = VERBOSE_KMEANS_TIMING ? System.nanoTime() : 0L;

            if (VERBOSE_KMEANS) {
                LOG.info(String.format("KMeans anisotropic iter %d: %d/%d reassigned (%.3f%%)",
                        i,
                        changedCount,
                        n,
                        100.0 * changedCount / n)
                );
            }

            if (VERBOSE_KMEANS_TIMING) {
                LOG.info(String.format("  time = %.3f ms",
                        (t1 - t0) * 1e-6)
                );
            }

            if (changedCount <= threshold) {
                if (VERBOSE_KMEANS) {
                    LOG.info("KMeans anisotropic converged early");
                }
                break;
            }
        }

        return centroids;
    }

    // This is broken out as a separate public method to allow implementing OPQ efficiently
    public int clusterOnceUnweighted() {
        updateCentroidsUnweighted();
        assertFinite(centroids); // once per iteration, so tryClosestCentroid need not rescan centroids
        return updateAssignedPointsUnweighted();
    }
    public int clusterOnceAnisotropic() {
        updateCentroidsAnisotropic();
        return updateAssignedPointsAnisotropic();
    }

    /**
     * Chooses the initial centroids for clustering.
     * The first centroid is chosen randomly from the data points. Subsequent centroids
     * are selected with a probability proportional to the square of their distance
     * to the nearest existing centroid. This ensures that the centroids are spread out
     * across the data and not initialized too closely to each other, leading to better
     * convergence and potentially improved final clusterings.
     *
     * @return an array of initial centroids.
     */
    private static VectorFloat<?> chooseInitialCentroids(VectorFloat<?>[] blocks, int pointCount, int dimension, int k) {
        return chooseInitialCentroids(blocks, pointCount, dimension, k, ThreadLocalRandom.current());
    }

    /** As above, sampling from the given random, so a seeded caller (e-means) gets a reproducible seeding. */
    static VectorFloat<?> chooseInitialCentroids(VectorFloat<?>[] blocks, int pointCount, int dimension, int k,
                                                 java.util.Random random) {
        if (k <= 0) {
            throw new IllegalArgumentException("Number of clusters must be positive.");
        }
        if (k > pointCount) {
            throw new IllegalArgumentException(String.format("Number of clusters %d cannot exceed number of points %d", k, pointCount));
        }

        VectorFloat<?> centroids = vectorTypeSupport.createFloatVector(k * dimension);

        float[] distances = new float[pointCount];
        Arrays.fill(distances, Float.MAX_VALUE);
        VectorFloat<?> minima = vectorTypeSupport.createFloatVector(distances);
        float[] blockSums = new float[blocks.length];

        // Choose the first centroid randomly
        copyPoint(blocks, pointCount, dimension, random.nextInt(pointCount), centroids, 0);
        updateMinima(blocks, pointCount, dimension, centroids, 0, minima, blockSums);

        // For each subsequent centroid
        for (int i = 1; i < k; i++) {
            float totalDistance = 0;
            for (float blockSum : blockSums) {
                totalDistance += blockSum;
            }

            int selectedIdx = select(minima, blockSums, random.nextFloat() * totalDistance);
            if (selectedIdx == -1) {
                selectedIdx = random.nextInt(pointCount);
            }

            copyPoint(blocks, pointCount, dimension, selectedIdx, centroids, i * dimension);

            // Update distances, but only if the new centroid provides a closer distance
            updateMinima(blocks, pointCount, dimension, centroids, i * dimension, minima, blockSums);
        }
        assertFinite(centroids);
        return centroids;
    }

    private static int dimensionOf(VectorFloat<?>[] points) {
        return points.length == 0 ? 0 : points[0].length();
    }

    private static VectorFloat<?>[] byDimension(VectorFloat<?>[] points) {
        return blocks(i -> points[i], points.length, 0, dimensionOf(points), null);
    }

    /**
     * Copies coordinates [offset, offset + dimension) of the points into blocks of up to BLOCK points, each stored one
     * dimension per row: coordinate j of the block's point i is at j * count + i. The k-means kernels then put one
     * point in each SIMD lane, so a point's dimension (often 2-8 in PQ subspaces) is only a loop count. A non-null
     * center has its same coordinates subtracted from each point as it is copied, so no centered copy of the points
     * is needed.
     */
    static VectorFloat<?>[] blocks(IntFunction<VectorFloat<?>> point, int pointCount, int offset, int dimension,
                                   VectorFloat<?> center) {
        float[] centerSlice = null;
        if (center != null) {
            centerSlice = new float[dimension];
            for (int j = 0; j < dimension; j++) {
                centerSlice[j] = center.get(offset + j);
            }
        }
        var blocks = new VectorFloat<?>[(pointCount + BLOCK - 1) / BLOCK];
        for (int b = 0; b < blocks.length; b++) {
            int from = b * BLOCK, count = Math.min(BLOCK, pointCount - from);
            var block = vectorTypeSupport.createFloatVector(count * dimension);
            fillBlock(point, from, count, offset, dimension, centerSlice, block);
            blocks[b] = block;
        }
        return blocks;
    }

    /**
     * Copies one block for {@link #blocks}. A method of its own, called once per block, so the JIT compiles it from
     * whole calls; as a loop inside blocks, it was compiled on stack mid-call with the block loop's exit unseen, and
     * every thread deoptimized when it left that loop. A non-null centerSlice is subtracted from each point; the
     * centered and plain copies are separate loops so neither tests for a center per value.
     */
    private static void fillBlock(IntFunction<VectorFloat<?>> point, int from, int count, int offset, int dimension,
                                  float[] centerSlice, VectorFloat<?> block) {
        if (centerSlice == null) {
            for (int i = 0; i < count; i++) {
                var vector = point.apply(from + i);
                for (int j = 0; j < dimension; j++) {
                    float x = vector.get(offset + j);
                    assert Float.isFinite(x) : "point " + (from + i) + " contains non-finite value";
                    block.set(j * count + i, x);
                }
            }
        } else {
            for (int i = 0; i < count; i++) {
                var vector = point.apply(from + i);
                for (int j = 0; j < dimension; j++) {
                    float x = vector.get(offset + j) - centerSlice[j];
                    assert Float.isFinite(x) : "point " + (from + i) + " contains non-finite value";
                    block.set(j * count + i, x);
                }
            }
        }
    }

    /** Copies point i out of the blocks into dest at destOffset. */
    private static void copyPoint(VectorFloat<?>[] blocks, int pointCount, int dimension, int i, VectorFloat<?> dest, int destOffset) {
        int b = i / BLOCK, t = i - b * BLOCK, count = Math.min(BLOCK, pointCount - b * BLOCK);
        for (int j = 0; j < dimension; j++) {
            dest.set(destOffset + j, blocks[b].get(j * count + t));
        }
    }

    /** Lowers each point's minimum to its squared distance from one centroid; records each block's sum of minima. */
    private static void updateMinima(VectorFloat<?>[] blocks, int pointCount, int dimension, VectorFloat<?> centroids,
                                     int centroidOffset, VectorFloat<?> minima, float[] blockSums) {
        for (int b = 0; b < blocks.length; b++) {
            int from = b * BLOCK, count = Math.min(BLOCK, pointCount - from);
            float sum = VectorUtil.tryUpdateMinima(blocks[b], count, dimension, centroids, centroidOffset, minima, from);
            if (sum < 0) {
                sum = 0;
                for (int i = 0; i < count; i++) {
                    float distance = 0;
                    for (int j = 0; j < dimension; j++) {
                        float d = blocks[b].get(j * count + i) - centroids.get(centroidOffset + j);
                        distance += d * d;
                    }
                    float min = Math.min(minima.get(from + i), distance);
                    minima.set(from + i, min);
                    sum += min;
                }
            }
            blockSums[b] = sum;
        }
    }

    /** The first point at which the running sum of minima reaches r (within 1e-6), skipping whole blocks by their sums. */
    private static int select(VectorFloat<?> minima, float[] blockSums, float r) {
        for (int b = 0; b < blockSums.length; b++) {
            if (r - blockSums[b] >= 1e-6) {
                r -= blockSums[b];
                continue;
            }
            for (int j = b * BLOCK, end = Math.min(minima.length(), j + BLOCK); j < end; j++) {
                r -= minima.get(j);
                if (r < 1e-6) {
                    return j;
                }
            }
        }
        return -1;
    }

    /** Each block's squared point norms. */
    private static VectorFloat<?>[] normsSquared(VectorFloat<?>[] blocks, int pointCount, int dimension) {
        var norms = new VectorFloat<?>[blocks.length];
        for (int b = 0; b < blocks.length; b++) {
            int count = Math.min(BLOCK, pointCount - b * BLOCK);
            norms[b] = vectorTypeSupport.createFloatVector(count);
            for (int i = 0; i < count; i++) {
                float sum = 0;
                for (int j = 0; j < dimension; j++) {
                    float x = blocks[b].get(j * count + i);
                    sum += x * x;
                }
                norms[b].set(i, sum);
            }
        }
        return norms;
    }

    /**
     * Writes the closest centroid of each point of block b, which holds count points, into nearest: by squared
     * distance when centroidNormsSquared is null, otherwise by the anisotropic loss with that parallel cost multiplier.
     */
    private void closestCentroids(int b, int count, VectorFloat<?> centroidNormsSquared, float pcm, int[] nearest) {
        boolean done = centroidNormsSquared == null
                ? VectorUtil.tryClosestCentroids(blocks[b], count, dimension, centroids, k, nearest)
                : VectorUtil.tryClosestCentroidsAnisotropic(blocks[b], count, dimension, blockNormsSquared[b], centroids,
                                                            centroidNormsSquared, k, pcm, nearest);
        if (done) {
            return;
        }
        for (int i = 0; i < count; i++) {
            float minDistance = Float.POSITIVE_INFINITY;
            int nearestCluster = 0;
            for (int c = 0; c < k; c++) {
                float sum = 0;
                for (int j = 0; j < dimension; j++) {
                    float x = blocks[b].get(j * count + i), y = centroids.get(c * dimension + j);
                    sum += centroidNormsSquared == null ? (x - y) * (x - y) : x * y;
                }
                float distance = centroidNormsSquared == null ? sum
                        : anisotropicLoss(sum, blockNormsSquared[b].get(i), centroidNormsSquared.get(c), pcm);
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestCluster = c;
                }
            }
            nearest[i] = nearestCluster;
        }
    }

    /** The anisotropic loss from c.x and the squared norms, as {@link VectorUtil#tryClosestCentroidsAnisotropic} defines it. */
    private static float anisotropicLoss(float dot, float xNormSquared, float cNormSquared, float pcm) {
        float parallel = dot - xNormSquared;
        float residual = cNormSquared - 2 * dot + xNormSquared;
        float parallelError = parallel * parallel;
        return pcm * parallelError + (residual - parallelError);
    }

    /**
     * Adds point t of a block holding count points to newSum and, when oldSum is not null, subtracts it from oldSum:
     * the same per-coordinate float additions as adding and subtracting the point as a vector.
     */
    private void addToSum(VectorFloat<?> block, int count, int t, VectorFloat<?> newSum, VectorFloat<?> oldSum) {
        for (int j = 0, at = t; j < dimension; j++, at += count) {
            float x = block.get(at);
            newSum.set(j, newSum.get(j) + x);
            if (oldSum != null) {
                oldSum.set(j, oldSum.get(j) - x);
            }
        }
    }

    /**
     * Assigns points to the nearest cluster.  The results are stored as ordinals in `assignments`.
     * This method should only be called once after initial centroids are chosen.
     */
    private void initializeAssignedPoints() {
        int[] nearest = new int[BLOCK];
        for (int b = 0; b < blocks.length; b++) {
            int from = b * BLOCK, count = Math.min(BLOCK, pointCount - from);
            closestCentroids(b, count, null, 0, nearest);
            for (int t = 0; t < count; t++) {
                var newAssignment = nearest[t];
                centroidDenoms[newAssignment] = centroidDenoms[newAssignment] + 1;
                addToSum(blocks[b], count, t, centroidNums[newAssignment], null);
                assignments[from + t] = newAssignment;
            }
        }
    }

    /**
     * Assigns points to the nearest cluster.  The results are stored as ordinals in `assignments`,
     * and `centroidNums` and `centroidDenoms` are updated to accelerate centroid recomputation.
     * <p>
     * This method relies on valid assignments existing from either initializeAssignedPoints or
     * a previous invocation of this method.
     *
     * @return the number of points that changed clusters
     */
    private int updateAssignedPointsUnweighted() {
        int changedCount = 0;
        int[] nearest = new int[BLOCK];

        for (int b = 0; b < blocks.length; b++) {
            int from = b * BLOCK, count = Math.min(BLOCK, pointCount - from);
            closestCentroids(b, count, null, 0, nearest);
            for (int t = 0; t < count; t++) {
                int i = from + t;
                var oldAssignment = assignments[i];
                var newAssignment = nearest[t];

                if (newAssignment != oldAssignment) {
                    centroidDenoms[oldAssignment] = centroidDenoms[oldAssignment] - 1;
                    centroidDenoms[newAssignment] = centroidDenoms[newAssignment] + 1;
                    addToSum(blocks[b], count, t, centroidNums[newAssignment], centroidNums[oldAssignment]);
                    assignments[i] = newAssignment;
                    changedCount++;
                }
            }
        }

        return changedCount;
    }

    /**
     * Assigns points to the nearest cluster.  Only `assignments` are updated, there is no precomputation
     * done for the centroid updates.
     *
     * @return the number of points that changed clusters
     */
    private int updateAssignedPointsAnisotropic() {
        float pcm = computeParallelCostMultiplier(anisotropicThreshold, dimension);
        var centroidNormsSquared = vectorTypeSupport.createFloatVector(k);
        for (int c = 0; c < k; c++) {
            centroidNormsSquared.set(c, dotProduct(centroids, c * dimension, centroids, c * dimension, dimension));
        }

        int changedCount = 0;
        int[] nearest = new int[BLOCK];
        for (int b = 0; b < blocks.length; b++) {
            int from = b * BLOCK, count = Math.min(BLOCK, pointCount - from);
            closestCentroids(b, count, centroidNormsSquared, pcm, nearest);
            for (int t = 0; t < count; t++) {
                if (nearest[t] != assignments[from + t]) {
                    changedCount++;
                    assignments[from + t] = nearest[t];
                }
            }
        }
        return changedCount;
    }

    @SuppressWarnings({"AssertWithSideEffects", "ConstantConditions"})
    private static void assertFinite(VectorFloat<?> vector) {
        boolean assertsEnabled = false;
        assert assertsEnabled = true;

        if (assertsEnabled) {
            for (int i = 0; i < vector.length(); i++) {
                assert Float.isFinite(vector.get(i)) : "vector " + vector + " contains non-finite value";
            }
        }
    }

    /**
     * Calculates centroids from centroidNums/centroidDenoms updated during point assignment
     */
    private void updateCentroidsUnweighted() {
        for (int i = 0; i < k; i++) {
            var denom = centroidDenoms[i];
            if (denom == 0) {
                // no points assigned to this cluster
                initializeCentroidToRandomPoint(i);
            } else {
                var sum = centroidNums[i];
                float multiplier = 1.0f / centroidDenoms[i];
                if (!VectorUtil.tryScaleTo(sum, centroids, i * sum.length(), multiplier)) {
                    var centroid = sum.copy();
                    scale(centroid, multiplier);
                    centroids.copyFrom(centroid, 0, i * centroid.length(), centroid.length());
                }
            }
        }
    }

    private void initializeCentroidToRandomPoint(int i) {
        var random = ThreadLocalRandom.current();
        copyPoint(blocks, pointCount, dimension, random.nextInt(pointCount), centroids, i * dimension);
    }

    // Uses the algorithm given in appendix 7.5 of "Accelerating Large-Scale Inference with Anisotropic Vector Quantization"
    private void updateCentroidsAnisotropic() {
        int dimensions = dimension;
        float pcm = computeParallelCostMultiplier(anisotropicThreshold, dimensions);
        // in most places we simplify
        //   loss = pcm' * parallel + ocm' * orthogonal
        // with pcm = pcm' / ocm', so
        //   loss ~ pcm * parallel + orthogonal
        // here we invert that as ocm = 1 / pcm
        float orthogonalCostMultiplier = 1.0f / pcm;

        // group the points by cluster, in ascending order within each, so we don't have to make `k` passes over
        // `assignments`: cluster c's points are clusterOrder[clusterStarts[c] .. clusterStarts[c + 1])
        if (clusterOrder == null) {
            clusterOrder = new int[pointCount];
            clusterStarts = new int[k + 1];
        }
        Arrays.fill(clusterStarts, 0);
        for (int assignment : assignments) {
            clusterStarts[assignment + 1]++;
        }
        for (int c = 0; c < k; c++) {
            clusterStarts[c + 1] += clusterStarts[c];
        }
        int[] next = Arrays.copyOf(clusterStarts, k);
        for (int i = 0; i < assignments.length; i++) {
            clusterOrder[next[assignments[i]]++] = i;
        }

        var point = vectorTypeSupport.createFloatVector(dimensions);
        for (int i = 0; i < k; i++) {
            int size = clusterStarts[i + 1] - clusterStarts[i];
            if (size == 0) {
                // no points assigned to this cluster
                initializeCentroidToRandomPoint(i);
                continue;
            }

            // Calculate the mean and outer product sums for all points in the cluster k
            var mean = vectorTypeSupport.createFloatVector(dimensions);
            var outerProdSums = new Matrix(dimensions, dimensions);
            for (int at = clusterStarts[i]; at < clusterStarts[i + 1]; at++) {
                // the point copied out of its block, so the operations below are the same as on the point itself
                copyPoint(blocks, pointCount, dimension, clusterOrder[at], point, 0);
                // update mean
                addInPlace(mean, point);
                // update outer product sum with x x^T / |x|^2, in place: the same float operations per entry as
                // scaling a copy of x by x_r, scaling that by 1 / |x|^2 and adding it
                float denom = dotProduct(point, point);
                if (denom > 0) {
                    float inverse = 1.0f / denom;
                    for (int r = 0; r < dimensions; r++) {
                        float xr = point.get(r);
                        for (int col = 0; col < dimensions; col++) {
                            outerProdSums.addTo(r, col, point.get(col) * xr * inverse);
                        }
                    }
                }
            }
            outerProdSums.scale((1 - orthogonalCostMultiplier) / size);
            scale(mean, 1.0f / size);

            // Add (orthogonalCostMultiplier * I) factor
            for (int j = 0; j < dimensions; j++) {
                outerProdSums.addTo(j, j, orthogonalCostMultiplier);
            }

            // Invert the matrix and multiply with the mean to find the new centroid
            var invertedMatrix = outerProdSums.invert();
            centroids.copyFrom(invertedMatrix.multiply(mean), 0, i * dimensions, dimensions);
        }
    }

    /**
     * Computes the centroid of a list of points.
     */
    public static VectorFloat<?> centroidOf(List<VectorFloat<?>> points) {
        if (points.isEmpty()) {
            throw new IllegalArgumentException("Can't compute centroid of empty points list");
        }

        VectorFloat<?> centroid = sum(points);
        scale(centroid, 1.0f / points.size());

        return centroid;
    }

    public VectorFloat<?> getCentroids() {
        return centroids;
    }
}
