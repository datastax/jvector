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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.util.Arrays;
import java.util.Random;

/**
 * Prototype of e-means ("E-Means: Scaling Laws for Mini-Batch K-Means", arXiv:2611.09501), following the
 * reference NumpyEmeans in faiss/contrib/e_means.
 * <ul>
 *   <li>Each cluster keeps a running mass N and position c. A batch with n rows of mean m in a cluster
 *       updates N' = γN + αn and c' = c + (αn / N')(m - c), the sum-and-count EMA of the paper's Eq. 2.</li>
 *   <li>α follows a cosine decay from α0 to {@value #ALPHA_MIN_FACTOR}·α0 (Eq. 5). Batch size and α0 come
 *       from the fitted laws in base.py.</li>
 *   <li>Every {@value #CHECK_UNUSED_EVERY} batches, clusters are revived by splitting donors, see {@link Revival}.
 *       A split places the two halves at c ∓ s·u along the donor's long axis u (tracked with Oja's rule), with
 *       s = sqrt(2|U| / (πN)), the half-means of a Gaussian along u.</li>
 *   <li>The result is the mean of each cluster's rows in the last epoch; clusters with none keep their position.</li>
 * </ul>
 * Differences from the reference: positions are kept in double rather than FP32, and with cost-based revival
 * the last epoch drops the pre-split rows of the two clusters of a split (the reference's
 * {@code closing_handover=False} path) instead of handing them to their second-nearest centroid.
 * <p>
 * Single-threaded and isotropic L2 only; seeded, so a run is reproducible.
 */
@Experimental
public class EMeansClusterer {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    /** How clusters that are not pulling their weight are moved. */
    public enum Revival {
        /**
         * The reference default. Tracks each cluster's removal cost R, the EMA of d2 - d1 over its rows (the
         * distance increase if its rows went to their second-nearest centroid). Clusters with R &lt;= 0 or
         * R &lt; {@value #REMOVAL_THRESHOLD}·median(R) move to split the donors with the longest axes, as long as
         * the split gain (2/π)|U| exceeds R. Needs the second-nearest distance in every assignment.
         */
        COST,
        /** The paper's Algorithm 1: revive clusters with N &lt; 0.1·mean(N), splitting donors sampled by mass. */
        MASS,
        NONE
    }

    static final double ALPHA_MIN_FACTOR = 0.1;
    static final int CHECK_UNUSED_EVERY = 5;
    static final double UNUSED_THRESHOLD = 0.1;
    static final double REMOVAL_THRESHOLD = 0.3;
    private static final double SPLIT_GAIN = 2.0 / Math.PI;
    private static final double INIT_USAGE = 1.0 / 65536; // 2^-16, as in the reference
    private static final double MIN_AXIS_SCALE = 1.0 / (1L << 32);

    private final VectorFloat<?>[] points;
    private final int k;
    private final int dim;
    private final int epochs;
    private final int batchSize;
    private final double alpha0;
    private final Revival revival;
    private final Random random;      // initialization and shuffling
    private final Random splitRandom; // axes and donor sampling

    private final double[] usage;    // N_j
    private final double[] means;    // c_j, k * dim
    private final float[] centroidArray; // float copy of means, row-major, for the Oja residuals
    private final VectorFloat<?> centroids; // float copy of means returned to callers

    // revival statistics (null with Revival.NONE)
    private final double[] removal;   // R_j
    private final double[] axisSums;  // U_j / axisScale, k * dim
    private double axisScale = 1;
    private final double[] axes;      // unit long axis per cluster, k * dim

    private int splits;
    private float lastGap;

    /** Reference defaults: scaling-law batch size and α0, uniform init, cost-based revival. */
    public EMeansClusterer(VectorFloat<?>[] points, int k, int epochs, long seed) {
        this(points, k, epochs, 0, Double.NaN, seed, false, Revival.COST);
    }

    /**
     * @param batchSize rows per update, or 0 for the batch law
     * @param alpha0 initial step in (0, 1], or NaN for the step law at the resolved batch size
     * @param kMeansPlusPlusInit seed centroids by k-means++ instead of uniform sampling (the reference default);
     *        costs about one pass over the data
     */
    public EMeansClusterer(VectorFloat<?>[] points, int k, int epochs, int batchSize, double alpha0, long seed,
                           boolean kMeansPlusPlusInit, Revival revival) {
        if (k <= 0 || k > points.length) {
            throw new IllegalArgumentException("k must be in [1, " + points.length + "], got " + k);
        }
        if (epochs <= 0 || batchSize < 0) {
            throw new IllegalArgumentException("epochs must be positive and batchSize non-negative");
        }
        this.points = points;
        this.k = k;
        this.dim = points[0].length();
        this.epochs = epochs;
        int n = points.length;
        this.batchSize = batchSize == 0 ? autoBatchSize(n, k, dim, epochs) : Math.min(batchSize, n);
        this.alpha0 = Double.isNaN(alpha0) ? autoAlpha0(n, k, this.batchSize, epochs) : alpha0;
        if (!(this.alpha0 > 0 && this.alpha0 <= 1)) {
            throw new IllegalArgumentException("alpha0 must be in (0, 1], got " + this.alpha0);
        }
        this.revival = k > 1 ? revival : Revival.NONE;
        this.random = new Random(seed);
        this.splitRandom = new Random(seed * 1000003 + 0x9E3779B9L);
        this.usage = new double[k];
        this.means = new double[k * dim];
        this.centroidArray = new float[k * dim];
        this.centroids = vts.createFloatVector(k * dim);
        if (this.revival != Revival.NONE) {
            removal = new double[k];
            axisSums = new double[k * dim];
            axes = new double[k * dim];
            for (int j = 0; j < k; j++) {
                double norm2 = 0;
                for (int i = 0; i < dim; i++) {
                    double g = splitRandom.nextGaussian();
                    axes[j * dim + i] = g;
                    norm2 += g * g;
                }
                double inv = 1 / Math.sqrt(norm2);
                for (int i = 0; i < dim; i++) axes[j * dim + i] *= inv;
            }
        } else {
            removal = axisSums = axes = null;
        }
        if (kMeansPlusPlusInit) {
            initializeKMeansPlusPlus();
        } else {
            initializeUniform();
        }
        Arrays.fill(usage, INIT_USAGE);
    }

    /**
     * Batch law (Eq. 7, base.py constants): the "quality" fit for d &lt;= 16, which is 1/8 of the "throughput"
     * fit used above that. Rounded to the nearest power of two, then capped at n / 2 (quality) or n / 2 rounded
     * to a power of two (throughput).
     */
    public static int autoBatchSize(int n, int k, int dim, int epochs) {
        boolean quality = dim <= 16;
        double c = quality ? 0.00439175 : 0.035134;
        double raw = c * Math.pow(k, 0.134749) * Math.pow(n, 0.876473) * Math.pow(epochs, 0.813344);
        long b = roundPowerOfTwo(raw);
        b = Math.min(b, quality ? n / 2 : roundPowerOfTwo(n / 2.0));
        return (int) Math.max(1, Math.min(b, n));
    }

    /** Step law (Eq. 6, base.py constants), clamped to [1e-4, 1]. */
    public static double autoAlpha0(int n, int k, int batchSize, int epochs) {
        double a = 0.8244 * Math.pow(k, -0.4617) * Math.pow(batchSize, 0.9003)
                   * Math.pow(n, -0.4498) * Math.pow(epochs, -0.1057);
        return Math.max(1e-4, Math.min(1.0, a));
    }

    private static long roundPowerOfTwo(double value) {
        if (value <= 1) return 1;
        long low = Long.highestOneBit((long) Math.floor(value));
        long high = 2 * low;
        return value / low < high / value ? low : high;
    }

    public int getBatchSize() {
        return batchSize;
    }

    public double getAlpha0() {
        return alpha0;
    }

    /** Number of splits during {@link #cluster()}. */
    public int getSplits() {
        return splits;
    }

    private void initializeUniform() {
        int n = points.length;
        int[] order = identity(n);
        for (int j = 0; j < k; j++) {
            int pick = j + random.nextInt(n - j);
            int tmp = order[j];
            order[j] = order[pick];
            order[pick] = tmp;
            setFromPoint(j, points[order[j]]);
        }
    }

    /**
     * k-means++ seeding: each next centroid is a point sampled with probability proportional to D². Shares
     * {@link KMeansPlusPlusClusterer}'s blocked seeding, whose distance updates use the provider's SIMD kernel.
     */
    private void initializeKMeansPlusPlus() {
        int n = points.length;
        var blocks = KMeansPlusPlusClusterer.blocks(i -> points[i], n, 0, dim, null);
        var seeds = KMeansPlusPlusClusterer.chooseInitialCentroids(blocks, n, dim, k, random);
        for (int j = 0; j < k; j++) {
            for (int i = 0; i < dim; i++) {
                means[j * dim + i] = seeds.get(j * dim + i);
            }
            syncCentroid(j);
        }
    }

    private void setFromPoint(int j, VectorFloat<?> p) {
        for (int i = 0; i < dim; i++) {
            means[j * dim + i] = p.get(i);
        }
        syncCentroid(j);
    }

    /** Runs all epochs and returns k*dim centroids. */
    public VectorFloat<?> cluster() {
        int n = points.length;
        int batchesPerEpoch = (n + batchSize - 1) / batchSize;
        long totalSteps = (long) epochs * batchesPerEpoch;
        boolean track = revival != Revival.NONE;
        boolean cost = revival == Revival.COST;

        int[] order = identity(n);
        int[] batchCounts = new int[k];
        double[] batchSums = new double[k * dim];
        double[] batchAxis = track ? new double[k * dim] : null;
        double[] batchRemoval = cost ? new double[k] : null;
        int[] touched = new int[Math.min(k, batchSize)];
        // each batch, one dimension per row, for the provider's block kernels; nearest and gap per batch row
        VectorFloat<?> block = vts.createFloatVector(batchSize * dim);
        int[] batchNearest = new int[batchSize];
        float[] batchGaps = cost ? new float[batchSize] : null;
        float[] row = new float[dim];
        double[] y = new double[dim];
        double[] passSums = null;
        double[] passCounts = null;
        splits = 0;

        long step = 0;
        for (int epoch = 0; epoch < epochs; epoch++) {
            boolean lastEpoch = epoch == epochs - 1;
            if (lastEpoch) {
                passSums = new double[k * dim];
                passCounts = new double[k];
            }
            shuffle(order);
            for (int start = 0; start < n; start += batchSize) {
                int end = Math.min(n, start + batchSize);
                double fraction = (double) Math.min(step, totalSteps) / Math.max(1, totalSteps);
                double alpha = alpha0 * (ALPHA_MIN_FACTOR + (1 - ALPHA_MIN_FACTOR) * 0.5 * (1 + Math.cos(Math.PI * fraction)));
                double decay = 1 - alpha;

                // accumulate against the centroids as of the batch start
                boolean bulk = assignBatch(order, start, end, block, batchNearest, batchGaps);
                int touchedCount = 0;
                for (int b = start; b < end; b++) {
                    var p = points[order[b]];
                    for (int i = 0; i < dim; i++) row[i] = p.get(i);
                    int a;
                    double margin = 0;
                    if (bulk) {
                        a = batchNearest[b - start];
                        if (cost) margin = batchGaps[b - start];
                    } else if (cost) {
                        a = nearestTwo(p);
                        margin = lastGap;
                    } else {
                        a = nearest(p);
                    }
                    if (batchCounts[a]++ == 0) {
                        touched[touchedCount++] = a;
                    }
                    int base = a * dim;
                    for (int i = 0; i < dim; i++) {
                        batchSums[base + i] += row[i];
                    }
                    if (track) {
                        // Oja term p·y with y = x - c_a and p = <y, axis_a>
                        double proj = 0;
                        for (int i = 0; i < dim; i++) {
                            y[i] = row[i] - centroidArray[base + i];
                            proj += y[i] * axes[base + i];
                        }
                        for (int i = 0; i < dim; i++) {
                            batchAxis[base + i] += proj * y[i];
                        }
                        if (cost && Double.isFinite(margin)) {
                            batchRemoval[a] += margin;
                        }
                    }
                }

                // removal statistics and axes
                if (track) {
                    if (cost) {
                        for (int j = 0; j < k; j++) {
                            removal[j] = decay * removal[j] + alpha * batchRemoval[j];
                        }
                    }
                    double scale = axisScale * decay;
                    if (!(scale > MIN_AXIS_SCALE)) {
                        for (int i = 0; i < axisSums.length; i++) axisSums[i] *= scale;
                        scale = 1;
                    }
                    axisScale = scale;
                    double weight = alpha / scale;
                    for (int q = 0; q < touchedCount; q++) {
                        int a = touched[q];
                        int base = a * dim;
                        double norm2 = 0;
                        for (int i = 0; i < dim; i++) {
                            axisSums[base + i] += weight * batchAxis[base + i];
                            norm2 += axisSums[base + i] * axisSums[base + i];
                            batchAxis[base + i] = 0;
                        }
                        if (norm2 > 0) {
                            double inv = 1 / Math.sqrt(norm2);
                            for (int i = 0; i < dim; i++) axes[base + i] = axisSums[base + i] * inv;
                        }
                        if (cost) batchRemoval[a] = 0;
                    }
                }

                // last-epoch totals for the closing means
                if (lastEpoch) {
                    for (int q = 0; q < touchedCount; q++) {
                        int a = touched[q];
                        passCounts[a] += batchCounts[a];
                        int base = a * dim;
                        for (int i = 0; i < dim; i++) passSums[base + i] += batchSums[base + i];
                    }
                }

                // EMA update (Eq. 2). With alpha = 1 the masses are replaced, not decayed.
                boolean replace = alpha == 1;
                if (!replace) {
                    for (int j = 0; j < k; j++) usage[j] *= decay;
                }
                for (int q = 0; q < touchedCount; q++) {
                    int a = touched[q];
                    int count = batchCounts[a];
                    double mass = (replace ? 0 : usage[a]) + alpha * count;
                    double w = alpha * count / mass;
                    int base = a * dim;
                    for (int i = 0; i < dim; i++) {
                        double mean = batchSums[base + i] / count;
                        means[base + i] = w == 1 ? mean : means[base + i] + w * (mean - means[base + i]);
                        batchSums[base + i] = 0;
                    }
                    usage[a] = mass;
                    batchCounts[a] = 0;
                    syncCentroid(a);
                }

                if (track && (step + 1) % CHECK_UNUSED_EVERY == 0) {
                    if (cost) {
                        reviveByCost(passSums, passCounts);
                    } else {
                        reviveByMass();
                    }
                }
                step++;
            }
        }

        // closing means
        for (int j = 0; j < k; j++) {
            if (passCounts[j] <= 0) continue;
            int base = j * dim;
            for (int i = 0; i < dim; i++) {
                means[base + i] = passSums[base + i] / passCounts[j];
            }
            syncCentroid(j);
        }
        return centroids;
    }

    private double axisNorm(int j) {
        int base = j * dim;
        double norm2 = 0;
        for (int i = 0; i < dim; i++) norm2 += axisSums[base + i] * axisSums[base + i];
        return axisScale * Math.sqrt(norm2);
    }

    /** base.py _choose_removal_splits: move cheap-to-remove centroids to split the longest donors. */
    private void reviveByCost(double[] passSums, double[] passCounts) {
        double median = median(removal);
        Integer[] candidates = java.util.stream.IntStream.range(0, k)
                .filter(j -> removal[j] <= 0 || removal[j] < REMOVAL_THRESHOLD * median)
                .boxed().toArray(Integer[]::new);
        if (candidates.length == 0) return;
        Arrays.sort(candidates, (a, b) -> Double.compare(removal[a], removal[b])); // stable
        boolean[] isCandidate = new boolean[k];
        for (int j : candidates) isCandidate[j] = true;
        double[] norms = new double[k];
        for (int j = 0; j < k; j++) norms[j] = axisNorm(j);
        Integer[] donors = java.util.stream.IntStream.range(0, k)
                .filter(j -> usage[j] > 0 && !isCandidate[j])
                .boxed().toArray(Integer[]::new);
        Arrays.sort(donors, (a, b) -> Double.compare(norms[b], norms[a])); // stable, longest first
        int pairs = Math.min(candidates.length, donors.length);
        int paid = 0;
        while (paid < pairs) {
            double r = removal[candidates[paid]];
            if (!(r <= 0 || SPLIT_GAIN * norms[donors[paid]] > r)) break;
            paid++;
        }
        for (int q = 0; q < paid; q++) {
            split(donors[q], candidates[q], norms[donors[q]]);
            if (passSums != null) {
                // a split in the last epoch: neither end keeps rows from before it
                for (int j : new int[]{donors[q], candidates[q]}) {
                    passCounts[j] = 0;
                    Arrays.fill(passSums, j * dim, (j + 1) * dim, 0);
                }
            }
        }
    }

    /** Algorithm 1 line 9: revive N_j &lt; τ·mean(N) by splitting donors sampled without replacement by mass. */
    private void reviveByMass() {
        double total = 0;
        for (double u : usage) total += u;
        double threshold = total * UNUSED_THRESHOLD / k;
        int unusedCount = 0;
        int[] unused = new int[k];
        int donorCount = 0;
        for (int j = 0; j < k; j++) {
            if (usage[j] < threshold) unused[unusedCount++] = j;
            else if (usage[j] > 0) donorCount++;
        }
        int nsplit = Math.min(unusedCount, donorCount);
        if (nsplit == 0) return;
        // Gumbel top-k: keys log N - log(-log u)
        double[] keys = new double[k];
        Integer[] byKey = new Integer[k];
        for (int j = 0; j < k; j++) {
            double u = Math.max(splitRandom.nextDouble(), Double.MIN_NORMAL);
            keys[j] = usage[j] >= threshold && usage[j] > 0 ? Math.log(usage[j]) - Math.log(-Math.log(u)) : Double.NEGATIVE_INFINITY;
            byKey[j] = j;
        }
        Arrays.sort(byKey, (a, b) -> Double.compare(keys[b], keys[a]));
        double[] norms = new double[k];
        for (int j = 0; j < k; j++) norms[j] = axisNorm(j);
        for (int q = 0; q < nsplit; q++) {
            split(byKey[q], unused[q], norms[byKey[q]]);
        }
    }

    /** Splits donor along its axis into donor and target, halving the donor's mass and statistics. */
    private void split(int donor, int target, double axisNorm) {
        int dBase = donor * dim;
        int tBase = target * dim;
        double mass = usage[donor];
        boolean valid = axisNorm > 0 && mass > 0 && Double.isFinite(axisNorm) && Double.isFinite(mass);
        double spread = valid ? Math.sqrt(2.0 * axisNorm / mass / Math.PI) : 0;
        boolean same = true;
        for (int i = 0; i < dim; i++) {
            double c = means[dBase + i];
            double off = spread * axes[dBase + i];
            float lo = (float) (c - off);
            float hi = (float) (c + off);
            same &= lo == hi;
            means[dBase + i] = lo;
            means[tBase + i] = hi;
        }
        if (same) {
            // coincident copies: separate along one coordinate
            float v = (float) means[tBase];
            float next = Math.nextUp(v);
            means[tBase] = Float.isFinite(next) ? next : Math.nextDown(v);
        }
        usage[donor] = usage[target] = mass / 2;
        removal[donor] /= 2;
        removal[target] = removal[donor];
        for (int i = 0; i < dim; i++) {
            axisSums[dBase + i] /= 2;
            axisSums[tBase + i] = axisSums[dBase + i];
            axes[tBase + i] = axes[dBase + i];
        }
        syncCentroid(donor);
        syncCentroid(target);
        splits++;
    }

    private static double median(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        int m = sorted.length / 2;
        return sorted.length % 2 == 1 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
    }

    private void syncCentroid(int j) {
        int base = j * dim;
        for (int i = 0; i < dim; i++) {
            float v = (float) means[base + i];
            centroidArray[base + i] = v;
            centroids.set(base + i, v);
        }
    }

    /**
     * Assigns points order[start..end) to their nearest centroids with the provider's block kernel: copies them into
     * block one dimension per row (coordinate i of batch row b at i * count + b), then writes each row's nearest
     * centroid into nearest and, when gaps is non-null, its second-nearest minus nearest squared distance into gaps.
     * Returns false, leaving the per-point search to the caller, when the provider has no such kernel.
     */
    private boolean assignBatch(int[] order, int start, int end, VectorFloat<?> block, int[] nearest, float[] gaps) {
        int count = end - start;
        for (int b = 0; b < count; b++) {
            var p = points[order[start + b]];
            for (int i = 0, at = b; i < dim; i++, at += count) {
                block.set(at, p.get(i));
            }
        }
        return gaps == null
               ? VectorUtil.tryClosestCentroids(block, count, dim, centroids, k, nearest)
               : VectorUtil.tryClosestTwoCentroids(block, count, dim, centroids, k, nearest, gaps);
    }

    private int nearest(VectorFloat<?> point) {
        int bulk = VectorUtil.tryClosestCentroid(point, 0, centroids, k, dim);
        if (bulk >= 0) return bulk;
        float best = Float.MAX_VALUE;
        int bestIdx = 0;
        for (int j = 0; j < k; j++) {
            float d = VectorUtil.squareL2Distance(point, 0, centroids, j * dim, dim);
            if (d < best) {
                best = d;
                bestIdx = j;
            }
        }
        return bestIdx;
    }

    /** Nearest centroid by per-centroid provider distances; sets {@link #lastGap} to d2 - d1. Ties keep the lower index. */
    private int nearestTwo(VectorFloat<?> point) {
        float d1 = Float.POSITIVE_INFINITY, d2 = Float.POSITIVE_INFINITY;
        int best = 0;
        for (int j = 0; j < k; j++) {
            float d = VectorUtil.squareL2Distance(point, 0, centroids, j * dim, dim);
            if (d < d2) {
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                    best = j;
                } else {
                    d2 = d;
                }
            }
        }
        lastGap = d2 - d1;
        return best;
    }

    private void shuffle(int[] a) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    private static int[] identity(int n) {
        int[] a = new int[n];
        Arrays.setAll(a, i -> i);
        return a;
    }

    /** Mean squared L2 distance from each point to its nearest centroid. */
    public static double meanSquaredError(VectorFloat<?>[] points, VectorFloat<?> centroids, int k) {
        int dim = points[0].length();
        double total = 0;
        for (var p : points) {
            int j = VectorUtil.tryClosestCentroid(p, 0, centroids, k, dim);
            float best;
            if (j >= 0) {
                best = VectorUtil.squareL2Distance(p, 0, centroids, j * dim, dim);
            } else {
                best = Float.MAX_VALUE;
                for (int c = 0; c < k; c++) {
                    best = Math.min(best, VectorUtil.squareL2Distance(p, 0, centroids, c * dim, dim));
                }
            }
            total += best;
        }
        return total / points.length;
    }
}
