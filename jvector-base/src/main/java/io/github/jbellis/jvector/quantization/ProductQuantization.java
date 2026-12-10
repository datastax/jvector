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

import io.github.jbellis.jvector.annotations.VisibleForTesting;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.management.GraphIndexBuilderConfig;
import io.github.jbellis.jvector.graph.VectorAccess;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.util.Accountable;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.util.ScratchBuffers;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.agrona.collections.IntHashSet;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.SplittableRandom;
import java.util.concurrent.Callable;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Logger;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer.UNWEIGHTED;
import static io.github.jbellis.jvector.util.MathUtil.square;
import static io.github.jbellis.jvector.vector.VectorUtil.dotProduct;
import static io.github.jbellis.jvector.vector.VectorUtil.sub;
import static java.lang.Math.sqrt;

/**
 * Product Quantization for float vectors.  Supports arbitrary source and target dimensionality;
 * in particular, the source does not need to be evenly divisible by the target.
 */
public class ProductQuantization implements VectorCompressor<ByteSequence<?>>, Accountable {
    private static final int MAGIC = 0x75EC4012; // JVECTOR, with some imagination

    protected static final Logger LOG = Logger.getLogger(ProductQuantization.class.getName());

    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();
    static final int DEFAULT_CLUSTERS = 256; // number of clusters per subspace = one byte's worth
    public static final int K_MEANS_ITERATIONS = 6;
    public static final int MAX_PQ_TRAINING_SET_SIZE = 128000;

    // The codebooks, transposed: subspace m starts at clusterCount * offset(m), and dimension t of its centroid c is at
    // t * clusterCount + c from there, so one vector load covers the same dimension of consecutive centroids. The only
    // copy the model keeps: query tables and encoding read it directly, and callers that need a subspace's centroids
    // one after another (row-major) copy that subspace (see copyCodebook).
    final VectorFloat<?> transposedCodebooks;
    final int M; // number of subspaces
    private final int clusterCount; // centroids per subspace
    final int originalDimension;
    final VectorFloat<?> globalCentroid;
    final int[][] subvectorSizesAndOffsets;
    final float anisotropicThreshold; // anisotropic threshold, or UNWEIGHTED
    private final float[][] centroidNormsSquared; // precomputed norms of the centroids, for encoding
    // The largest length of any reconstruction this model has encoded or holds codes for. Unknown for a model loaded
    // from a format that did not store it, since it cannot know the lengths of the codes encoded before.
    private final io.github.jbellis.jvector.util.MaxVectorLength maxEncoded = new io.github.jbellis.jvector.util.MaxVectorLength();
    /** The first on-disk format version that stores {@link #maxEncodedNorm}. */
    static final int MAX_NORM_VERSION = 7;
    private final AtomicReference<VectorFloat<?>> partialSquaredMagnitudes; // for cosine partials
    // Codebooks back to back with per-dimension lookups, created on first diversity scoring.
    private final AtomicReference<CodebookLayout> codebookLayout = new AtomicReference<>();
    // Whether the provider scores this model's code pairs faster from a centroid-pair table (see PQVectors).
    private final boolean scoresPairsByTable;
    // The narrowest and widest subspace, in floats.
    private final int minSubspaceWidth, maxSubspaceWidth;
    private final int[] subspaceSizes, subspaceOffsets; // subvectorSizesAndOffsets as two flat arrays, for query tables
    private final VectorFloat<?> zeroCenter; // the table kernels' center for queries that are already centered

    /**
     * Initializes the codebooks by clustering the input data using Product Quantization.
     *
     * @param ravv the vectors to quantize
     * @param M number of subspaces
     * @param globallyCenter whether to center the vectors globally before quantization
     *                       (not recommended when using the quantization for dot product)
     */
    public static ProductQuantization compute(RandomAccessVectorValues ravv, int M, int clusterCount, boolean globallyCenter) {
        return compute(ravv, M, clusterCount, globallyCenter, UNWEIGHTED, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    public static ProductQuantization compute(RandomAccessVectorValues ravv, int M, int clusterCount, boolean globallyCenter, float anisotropicThreshold) {
        return compute(ravv, M, clusterCount, globallyCenter, anisotropicThreshold, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    /**
     * Initializes the codebooks by clustering the input data using Product Quantization.
     *
     * @param ravv the vectors to quantize
     * @param M number of subspaces
     * @param clusterCount number of clusters per subspace
     * @param globallyCenter whether to center the vectors globally before quantization
     *                       (not recommended when using the quantization for dot product)
     * @param anisotropicThreshold the threshold of relevance for anisotropic angular distance shaping, giving
     *        higher priority to parallel error.  Anisotropic shaping requires that your dataset be normalized
     *        to unit length.  Use a threshold of UNWEIGHTED for isotropic distance
     *        (i.e. normal, unweighted L2 distance).
     * @param simdExecutor     ForkJoinPool instance for SIMD operations, best is to use a pool with the size of
     *                         the number of physical cores.
     * @param parallelExecutor ForkJoinPool instance for parallel stream operations
     */
    public static ProductQuantization compute(RandomAccessVectorValues ravv,
                                              int M,
                                              int clusterCount,
                                              boolean globallyCenter,
                                              float anisotropicThreshold,
                                              ForkJoinPool simdExecutor,
                                              ForkJoinPool parallelExecutor)
    {
        checkClusterCount(clusterCount);

        if (ravv.size() < clusterCount) {
            throw new IllegalArgumentException("Cannot train PQ with %d clusters on %d points, supply more training vectors or lower cluster count.");
        }
        var subvectorSizesAndOffsets = getSubvectorSizesAndOffsets(ravv.dimension(), M);
        var vectors = extractTrainingVectors(ravv, parallelExecutor);

        // The training vectors are centered as each subspace is copied into k-means blocks, never as a full copy.
        VectorFloat<?> globalCentroid = globallyCenter ? KMeansPlusPlusClusterer.centroidOf(vectors) : null;

        // derive the codebooks
        var codebooks = createCodebooks(vectors, subvectorSizesAndOffsets, clusterCount, anisotropicThreshold,
                                        simdExecutor, globalCentroid);
        return new ProductQuantization(codebooks, clusterCount, subvectorSizesAndOffsets, globalCentroid, anisotropicThreshold);
    }

    static List<VectorFloat<?>> extractTrainingVectors(RandomAccessVectorValues ravv, ForkJoinPool parallelExecutor) {
        final IntStream ordinalStream;

        if (ravv.size() <= MAX_PQ_TRAINING_SET_SIZE) {
            ordinalStream = IntStream.range(0, ravv.size());
        } else {
            // Uses Floyd’s sampling algorithm to select MAX_PQ_TRAINING_SET_SIZE random ordinals from 0 to ravv.size()
            // while only iterating MAX_PQ_TRAINING_SET_SIZE times.
            SplittableRandom rng = new SplittableRandom(1);
            IntHashSet ordinals = new IntHashSet(MAX_PQ_TRAINING_SET_SIZE);
            // j runs from (ravv.size() - MAX_PQ_TRAINING_SET_SIZE) to ravv.size() (exclusive)
            for (int j = ravv.size() - MAX_PQ_TRAINING_SET_SIZE; j < ravv.size(); j++) {
                int t = rng.nextInt(j + 1); // uniform in [0, j]
                if (ordinals.contains(t)) {
                    ordinals.add(j);
                } else {
                    ordinals.add(t);
                }
            }
            int[] ordinalArray = new int[ordinals.size()];
            IntHashSet.IntIterator it = ordinals.iterator();
            for (int i = 0; i < ordinals.size(); i++) {
                assert it.hasNext();
                ordinalArray[i] = it.next();
            }
            assert !it.hasNext();
            ordinalStream = IntStream.of(ordinalArray);
        }

        return VectorAccess.copySelected(ravv, ordinalStream.toArray(), parallelExecutor);
    }

    /**
     * Create a new PQ by fine-tuning this one with the data in `ravv`, keeping this one's anisotropic threshold
     */
    public ProductQuantization refine(RandomAccessVectorValues ravv) {
        return refine(ravv, 1, anisotropicThreshold, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    /**
     * Create a new PQ by fine-tuning this one with the data in `ravv`
     *
     * @param lloydsRounds number of Lloyd's iterations to run against
     *                     the new data.  Suggested values are 1 or 2.
     * @param anisotropicThreshold the threshold the refined PQ clusters with and keeps; pass
     *                     {@link #getAnisotropicThreshold()} to keep this one's.  Anisotropic rounds cost more than
     *                     unweighted ones and need unit-length vectors.
     */
    public ProductQuantization refine(RandomAccessVectorValues ravv,
                                      int lloydsRounds,
                                      float anisotropicThreshold,
                                      ForkJoinPool simdExecutor,
                                      ForkJoinPool parallelExecutor)
    {
        if (lloydsRounds < 0) {
            throw new IllegalArgumentException("lloydsRounds must be non-negative");
        }
        if (ravv.dimension() != originalDimension) {
            throw new IllegalArgumentException(String.format(
                    "Cannot refine a PQ of dimension %d with vectors of dimension %d",
                    originalDimension, ravv.dimension()));
        }

        var subvectorSizesAndOffsets = getSubvectorSizesAndOffsets(ravv.dimension(), M);
        var vectors = extractTrainingVectors(ravv, parallelExecutor);

        Callable<VectorFloat<?>[]> callable = () -> IntStream.range(0, M).parallel().mapToObj(m -> {
            var blocks = subvectorBlocks(vectors, m, subvectorSizesAndOffsets, globalCentroid);
            var clusterer = KMeansPlusPlusClusterer.ofBlocks(blocks, vectors.size(), subvectorSizesAndOffsets[m][0],
                                                             getCodebookVector(m), anisotropicThreshold);
            return clusterer.cluster(anisotropicThreshold == UNWEIGHTED ? lloydsRounds : 0,
                                     anisotropicThreshold == UNWEIGHTED ? 0 : lloydsRounds);
        }).toArray(VectorFloat<?>[]::new);
        var refinedCodebooks = simdExecutor.submit(callable).join();

        return new ProductQuantization(refinedCodebooks, clusterCount, subvectorSizesAndOffsets, globalCentroid, anisotropicThreshold);
    }

    /** A model from row-major codebooks: subspace m's centroid c at {@code c * width(m)} of {@code codebooks[m]}. */
    ProductQuantization(VectorFloat<?>[] codebooks, int clusterCount, int[][] subvectorSizesAndOffsets, VectorFloat<?> globalCentroid, float anisotropicThreshold) {
        this(transpose(codebooks, clusterCount, subvectorSizesAndOffsets),
             centroidNormsSquared(codebooks, clusterCount, subvectorSizesAndOffsets), clusterCount, subvectorSizesAndOffsets, globalCentroid, anisotropicThreshold);
    }

    private ProductQuantization(VectorFloat<?> transposedCodebooks, float[][] centroidNormsSquared, int clusterCount,
                                int[][] subvectorSizesAndOffsets, VectorFloat<?> globalCentroid, float anisotropicThreshold) {
        checkClusterCount(clusterCount);

        this.transposedCodebooks = transposedCodebooks;
        this.centroidNormsSquared = centroidNormsSquared;
        this.globalCentroid = globalCentroid;
        this.M = subvectorSizesAndOffsets.length;
        this.clusterCount = clusterCount;
        this.subvectorSizesAndOffsets = subvectorSizesAndOffsets;
        this.originalDimension = Arrays.stream(subvectorSizesAndOffsets).mapToInt(m -> m[0]).sum();
        this.subspaceSizes = Arrays.stream(subvectorSizesAndOffsets).mapToInt(m -> m[0]).toArray();
        this.subspaceOffsets = Arrays.stream(subvectorSizesAndOffsets).mapToInt(m -> m[1]).toArray();
        if (globalCentroid != null && globalCentroid.length() != originalDimension) {
            var msg = String.format("Global centroid length %d does not match vector dimensionality %d", globalCentroid.length(), originalDimension);
            throw new IllegalArgumentException(msg);
        }
        this.zeroCenter = vectorTypeSupport.createFloatVector(originalDimension);
        this.anisotropicThreshold = anisotropicThreshold;
        this.partialSquaredMagnitudes = new AtomicReference<>(null);
        this.minSubspaceWidth = Arrays.stream(subvectorSizesAndOffsets).mapToInt(m -> m[0]).min().orElse(0);
        this.maxSubspaceWidth = Arrays.stream(subvectorSizesAndOffsets).mapToInt(m -> m[0]).max().orElse(0);
        this.scoresPairsByTable = usesPairTable(GraphIndexBuilderConfig.getInstance().getPqPairScoring(), minSubspaceWidth);
    }

    /** Row-major codebooks transposed into one vector, laid out as {@link #transposedCodebooks}. */
    private static VectorFloat<?> transpose(VectorFloat<?>[] codebooks, int k, int[][] subvectorSizesAndOffsets) {
        int dimension = 0;
        for (int[] sizeAndOffset : subvectorSizesAndOffsets) dimension += sizeAndOffset[0];
        VectorFloat<?> transposed = vectorTypeSupport.createFloatVector(k * dimension);
        for (int m = 0; m < subvectorSizesAndOffsets.length; m++) {
            transposeInto(codebooks[m], k, subvectorSizesAndOffsets[m][0], transposed, k * subvectorSizesAndOffsets[m][1]);
        }
        return transposed;
    }

    /** Copies one subspace's row-major codebook of {@code k} centroids into its transposed place at {@code base}. */
    private static void transposeInto(VectorFloat<?> codebook, int k, int width, VectorFloat<?> transposed, int base) {
        float[] from = arrayOf(codebook), to = arrayOf(transposed);
        // dimension by dimension: writes are contiguous, reads step by the (small) subvector width
        if (from != null && to != null) {
            for (int t = 0; t < width; t++) {
                int at = base + t * k;
                for (int c = 0; c < k; c++) {
                    to[at + c] = from[c * width + t];
                }
            }
            return;
        }
        for (int t = 0; t < width; t++) {
            for (int c = 0; c < k; c++) {
                transposed.set(base + t * k + c, codebook.get(c * width + t));
            }
        }
    }

    /** Each centroid's squared norm, {@code [m][c]}, from row-major codebooks. */
    private static float[][] centroidNormsSquared(VectorFloat<?>[] codebooks, int k, int[][] subvectorSizesAndOffsets) {
        float[][] norms = new float[subvectorSizesAndOffsets.length][];
        for (int m = 0; m < norms.length; m++) {
            norms[m] = centroidNormsSquared(codebooks[m], k, subvectorSizesAndOffsets[m][0]);
        }
        return norms;
    }

    private static float[] centroidNormsSquared(VectorFloat<?> codebook, int k, int width) {
        float[] norms = new float[k];
        for (int j = 0; j < k; j++) {
            norms[j] = dotProduct(codebook, j * width, codebook, j * width, width);
        }
        return norms;
    }

    /**
     * Copies subspace {@code m}'s codebook into {@code dest} row-major, centroid {@code c} at {@code c * width(m)}, for
     * code that reads one centroid's dimensions together.
     */
    void copyCodebook(int m, VectorFloat<?> dest) {
        int width = subspaceSizes[m], base = clusterCount * subspaceOffsets[m];
        float[] to = arrayOf(dest);
        if (to != null) {
            copyCodebook(m, to);
            return;
        }
        for (int t = 0; t < width; t++) {
            for (int c = 0; c < clusterCount; c++) {
                dest.set(c * width + t, transposedCodebooks.get(base + t * clusterCount + c));
            }
        }
    }

    /** As {@link #copyCodebook(int, VectorFloat)}, into an array. */
    private void copyCodebook(int m, float[] dest) {
        int width = subspaceSizes[m], base = clusterCount * subspaceOffsets[m];
        float[] from = arrayOf(transposedCodebooks);
        // dimension by dimension: reads are contiguous, writes step by the (small) subvector width
        for (int t = 0; t < width; t++) {
            int at = base + t * clusterCount;
            if (from != null) {
                for (int c = 0; c < clusterCount; c++) dest[c * width + t] = from[at + c];
            } else {
                for (int c = 0; c < clusterCount; c++) dest[c * width + t] = transposedCodebooks.get(at + c);
            }
        }
    }

    /** A vector's backing array, for the copy loops, or null if it has none (the loops then go element by element). */
    private static float[] arrayOf(VectorFloat<?> v) {
        return v instanceof FloatArray ? ((FloatArray) v).array() : null;
    }

    @Override
    public ImmutablePQVectors createCompressedVectors(Object[] compressedVectors) {
        return new ImmutablePQVectors(this, (ByteSequence<?>[]) compressedVectors, compressedVectors.length, 1);
    }

    /**
     * Encodes the given vectors in parallel using the PQ codebooks. If a vector is missing (null), it will be encoded
     * as a zero vector.
     */
    @Override
    public PQVectors encodeAll(RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
        return PQVectors.encodeAndBuild(this, ravv.size(), ravv, simdExecutor);
    }

    /**
     * Encodes the input vector using the PQ codebooks, weighing parallel loss more than orthogonal loss, into
     * the given ByteSequence.
     */
    private void encodeAnisotropic(VectorFloat<?> vector, ByteSequence<?> result) {
        // compute the residuals from each subvector to each corresponding codebook centroid
        float[] residuals = computeResiduals(vector);
        assert residuals.length == 2 * M * clusterCount : "Residuals length mismatch " + residuals.length;
        // start with centroids that minimize the residual norms
        initializeToMinResidualNorms(residuals, result);
        // sum the initial parallel residual component
        float parallelResidualComponentSum = 0;
        for (int i = 0; i < result.length(); i++) {
            int centroidIdx = Byte.toUnsignedInt(result.get(i));
            parallelResidualComponentSum += residuals[2 * (i * clusterCount + centroidIdx) + 1];
        }

        // SCANN sorts the subspaces by residual norm here (and adds a sorted->original subspace index map),
        // presumably with the intent to help this converge faster, but profiling shows that almost 90% of the
        // cost of this method is computeResiduals + initializeToMinResidualNorms, so we're not going to bother.

        // Optimize until convergence
        int MAX_ITERATIONS = 10; // borrowed from SCANN code without experimenting w/ other values
        for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
            // loop over each subspace
            boolean changed = false;
            for (int i = 0; i < M; i++) {
                int oldIdx = Byte.toUnsignedInt(result.get(i));
                CoordinateDescentResult cdr = optimizeSingleSubspace(residuals, 2 * i * clusterCount, oldIdx,
                                                                     parallelResidualComponentSum);
                if (cdr.newCenterIdx != oldIdx) {
                    parallelResidualComponentSum = cdr.newParallelResidualComponent;
                    result.set(i, (byte) cdr.newCenterIdx);
                    changed = true;
                }
            }
            // Done if nothing changed this iteration
            if (!changed) {
                break;
            }
        }
    }

    /** {@code base} is this subspace's first index in {@code residuals} (see {@link #computeResiduals}). */
    private CoordinateDescentResult optimizeSingleSubspace(float[] residuals, int base, int oldIdx,
                                                           float oldParallelResidualSum) {
        // (this is global to all subspaces but it's not worth stashing in a field)
        float pcm = KMeansPlusPlusClusterer.computeParallelCostMultiplier(anisotropicThreshold, originalDimension);

        float oldResidualNormSquared = residuals[base + 2 * oldIdx];
        float oldParallelComponent = residuals[base + 2 * oldIdx + 1];

        float bestCostDelta = 0;
        int bestIndex = oldIdx;
        float bestParallelResidualSum = oldParallelResidualSum;

        // loop over potential new centers
        for (int thisIdx = 0; thisIdx < clusterCount; thisIdx++) {
            if (thisIdx == oldIdx) {
                continue;
            }

            // compute the new parallel residual sum and parallel norm delta
            int rs = base + 2 * thisIdx;
            float thisParallelResidualSum = oldParallelResidualSum - oldParallelComponent + residuals[rs + 1];
            float parallelNormDelta = square(thisParallelResidualSum) - square(oldParallelResidualSum);
            // quit early if new parallel norm is worse than the old
            if (parallelNormDelta > 0) {
                continue;
            }

            // compute the total cost delta
            float residualNormDelta = residuals[rs] - oldResidualNormSquared;
            float perpendicularNormDelta = residualNormDelta - parallelNormDelta;
            float costDelta = pcm * parallelNormDelta + perpendicularNormDelta;

            // save the new center if it's the best so far
            if (costDelta < bestCostDelta) {
                bestCostDelta = costDelta;
                bestIndex = thisIdx;
                bestParallelResidualSum = thisParallelResidualSum;
            }
        }

        return new CoordinateDescentResult(bestIndex, bestParallelResidualSum);
    }

    /**
     * Wraps the two values we want to return from optimizeSingleSubspace
     */
    private static class CoordinateDescentResult {
        final int newCenterIdx;
        final float newParallelResidualComponent;

        CoordinateDescentResult(int newCenterIdx, float newParallelResidualComponent) {
            this.newCenterIdx = newCenterIdx;
            this.newParallelResidualComponent = newParallelResidualComponent;
        }
    }

    /**
     * @return codebook ordinals representing the cluster centroids for each subspace that minimize the residual norm
     */
    private void initializeToMinResidualNorms(float[] residualStats, ByteSequence<?> dest) {
        // for each subspace
        for (int i = 0; i < M; i++) {
            int minIndex = -1;
            double minNormSquared = Double.MAX_VALUE;
            // find the centroid with the smallest residual norm in this subspace
            for (int j = 0; j < clusterCount; j++) {
                if (residualStats[2 * (i * clusterCount + j)] < minNormSquared) {
                    minNormSquared = residualStats[2 * (i * clusterCount + j)];
                    minIndex = j;
                }
            }
            dest.set(i, (byte) minIndex);
        }
    }

    /**
     * @return the parallel-cost residuals for each subspace and cluster, as (residual norm squared, parallel residual
     * component) pairs at {@code 2 * (subspace * clusterCount + cluster)}
     */
    private float[] computeResiduals(VectorFloat<?> vector) {
        float[] residuals = new float[2 * M * clusterCount];
        // every centroid's dot product with the vector's slice, in one table call
        VectorFloat<?> centroidDots = vectorTypeSupport.createFloatVector(M * clusterCount);
        calculatePartialSums(vector, VectorSimilarityFunction.DOT_PRODUCT, centroidDots);

        float inverseNorm = (float) (1.0 / sqrt(dotProduct(vector, vector)));
        for (int i = 0; i < M; i++) {
            float xNormSquared = dotProduct(vector, subspaceOffsets[i], vector, subspaceOffsets[i], subspaceSizes[i]);

            for (int j = 0; j < clusterCount; j++) {
                computeResidual(residuals, 2 * (i * clusterCount + j), centroidDots.get(i * clusterCount + j),
                                centroidNormsSquared[i][j], xNormSquared, inverseNorm);
            }
        }

        return residuals;
    }

    /** Writes the residual after subtracting a cluster centroid from a [sub]vector to {@code residuals[at, at + 1]}. */
    private static void computeResidual(float[] residuals, int at, float cDotX, float cNormSquared, float xNormSquared,
                                        float inverseNorm) {
        float residualNormSquared = cNormSquared - 2 * cDotX + xNormSquared;
        float parallelErrorSubtotal = cDotX - xNormSquared;
        float parallelResidualComponent = square(parallelErrorSubtotal) * inverseNorm;
        residuals[at] = residualNormSquared;
        residuals[at + 1] = parallelResidualComponent;
    }

    /** Writes each subspace's nearest centroid to {@code dest}, for a vector not yet centered (the kernel centers it). */
    private void encodeUnweighted(VectorFloat<?> vector, ByteSequence<?> dest) {
        VectorUtil.closestCentroidsTransposed(transposedCodebooks, subspaceSizes, subspaceOffsets, clusterCount, vector,
                                                     globalCentroid == null ? zeroCenter : globalCentroid, dest);
    }

    /** Vectors per block in bulk encoding (see {@link #encodeBlock}). */
    static final int ENCODE_BLOCK = 2048;

    /**
     * Encodes {@code count} vectors at once into {@code codes}, as {@link #encodeTo} would encode each one; a null
     * vector gets a zero code. Unweighted codes take one subspace at a time with the vectors in SIMD lanes, using the
     * same block kernel as k-means training, which reads {@code codebooks} ({@link #rowMajorCodebooks}; null for
     * anisotropic models, which never read them). Anisotropic codes, or a provider without that kernel, use encodeTo.
     */
    void encodeBlock(VectorFloat<?>[] vectors, int count, ByteSequence<?>[] codes, VectorFloat<?>[] codebooks) {
        if (anisotropicThreshold > UNWEIGHTED || !encodeBlockUnweighted(vectors, count, codes, codebooks)) {
            for (int i = 0; i < count; i++) {
                if (vectors[i] == null) {
                    codes[i].zero();
                } else {
                    encodeTo(vectors[i], codes[i]);
                }
            }
        }
    }

    /** Returns false, leaving codes to be overwritten, when the provider has no block kernel. */
    private boolean encodeBlockUnweighted(VectorFloat<?>[] vectors, int count, ByteSequence<?>[] codes,
                                          VectorFloat<?>[] codebooks) {
        int maxWidth = 0;
        for (int[] sizeAndOffset : subvectorSizesAndOffsets) {
            maxWidth = Math.max(maxWidth, sizeAndOffset[0]);
        }
        // coordinate j of the block's vector i at j * count + i, as the kernel expects
        VectorFloat<?> block = vectorTypeSupport.createFloatVector(maxWidth * count);
        int[] nearest = new int[count];
        for (int m = 0; m < M; m++) {
            if (!encodeSubspace(m, vectors, count, block, codebooks, nearest, codes)) {
                return false;
            }
        }
        for (int i = 0; i < count; i++) {
            if (vectors[i] == null) {
                codes[i].zero();
            } else {
                recordCode(codes[i], 0);
            }
        }
        return true;
    }

    /**
     * Encodes subspace m of the block's vectors: copies their coordinates, less the global centroid's (a null vector as
     * zeros), into block, then writes each one's nearest centroid. A method of its own, called once per subspace, so the
     * JIT compiles it from whole calls; as a loop inside encodeBlockUnweighted, it was compiled on stack mid-call with
     * the subspace loop's exit unseen, and every thread deoptimized when it left that loop.
     */
    private boolean encodeSubspace(int m, VectorFloat<?>[] vectors, int count, VectorFloat<?> block,
                                   VectorFloat<?>[] codebooks, int[] nearest, ByteSequence<?>[] codes) {
        int width = subvectorSizesAndOffsets[m][0], offset = subvectorSizesAndOffsets[m][1];
        for (int i = 0; i < count; i++) {
            VectorFloat<?> vector = vectors[i];
            for (int j = 0; j < width; j++) {
                float x = 0;
                if (vector != null) {
                    x = vector.get(offset + j);
                    // as encodeTo asserts its chosen distances finite; one compare on a value this loop already reads
                    assert Float.isFinite(x) : "a vector in the block contains a non-finite value";
                    if (globalCentroid != null) {
                        x -= globalCentroid.get(offset + j);
                    }
                }
                block.set(j * count + i, x);
            }
        }
        if (!VectorUtil.tryClosestCentroids(block, count, width, codebooks[m], clusterCount, nearest)) {
            return false;
        }
        for (int i = 0; i < count; i++) {
            codes[i].set(m, (byte) nearest[i]);
        }
        return true;
    }

    /**
     * Encodes the input vector using the PQ codebooks.
     * @return one byte per subspace
     */
    @Override
    public ByteSequence<?> encode(VectorFloat<?> vector) {
        var result = vectorTypeSupport.createByteSequence(M);
        encodeTo(vector, result);
        return result;
    }

    @Override
    public void encodeTo(VectorFloat<?> vector, ByteSequence<?> dest) {
        if (anisotropicThreshold > UNWEIGHTED)
            encodeAnisotropic(globalCentroid == null ? vector : sub(vector, globalCentroid), dest);
        else
            encodeUnweighted(vector, dest);
        recordCode(dest, 0);
    }

    /**
     * Codebooks back to back, row-major, for code-pair scoring (and decoding while a build holds them). If the provider asks for a stride
     * ({@link VectorUtil#pqCodePairStride}), each centroid is zero-padded to it, so every subspace has one width;
     * the zeros do not change dot products or squared distances.
     */
    static final class CodebookLayout {
        final VectorFloat<?> codebooks;
        final int[] subspaceOffsets, subspaceWidths, dimBase;
        final int minWidth, maxWidth;
        private final int clusterCount;

        CodebookLayout(ProductQuantization pq) {
            int dim = pq.originalDimension, k = pq.clusterCount;
            clusterCount = k;
            // one subspace's codebook at a time, row-major
            VectorFloat<?> codebook = vectorTypeSupport.createFloatVector(k * pq.maxSubspaceWidth);
            int narrowest = pq.minSubspaceWidth, widest = pq.maxSubspaceWidth;
            int stride = VectorUtil.pqCodePairStride(narrowest, widest);
            subspaceOffsets = new int[pq.M];
            subspaceWidths = new int[pq.M];
            if (stride > 0 && (stride != narrowest || stride != widest)) {
                codebooks = vectorTypeSupport.createFloatVector(k * pq.M * stride);
                dimBase = new int[0]; // only 1-float layouts use it, and those are never padded
                for (int m = 0; m < pq.M; m++) {
                    int width = pq.subvectorSizesAndOffsets[m][0];
                    subspaceOffsets[m] = m * stride;
                    subspaceWidths[m] = stride;
                    pq.copyCodebook(m, codebook);
                    for (int c = 0; c < k; c++) {
                        codebooks.copyFrom(codebook, c * width, (m * k + c) * stride, width);
                    }
                }
                minWidth = maxWidth = stride;
                return;
            }
            codebooks = vectorTypeSupport.createFloatVector(k * dim);
            dimBase = new int[dim];
            for (int m = 0; m < pq.M; m++) {
                int width = pq.subvectorSizesAndOffsets[m][0], off = pq.subvectorSizesAndOffsets[m][1];
                subspaceOffsets[m] = off;
                subspaceWidths[m] = width;
                pq.copyCodebook(m, codebook);
                codebooks.copyFrom(codebook, 0, k * off, k * width);
                for (int t = 0; t < width; t++) dimBase[off + t] = k * off + t;
            }
            minWidth = narrowest;
            maxWidth = widest;
        }

        /** Where subspace {@code m}'s centroid {@code c} starts in {@link #codebooks}: its floats follow, in order. */
        int centroidStart(int m, int c) {
            return clusterCount * subspaceOffsets[m] + c * subspaceWidths[m];
        }

        long ramBytesUsed() {
            return RamUsageEstimator.shallowSizeOf(this) + codebooks.ramBytesUsed()
                    + RamUsageEstimator.sizeOf(subspaceOffsets) + RamUsageEstimator.sizeOf(subspaceWidths)
                    + RamUsageEstimator.sizeOf(dimBase);
        }
    }

    /**
     * Drops the padded codebook copy that diversity scoring in builds reads ({@link #codebookLayout}), so a model kept
     * for search does not hold it. Scorers already made keep their copy; the next one makes it again. Decoding reads the
     * copy while it is live, and never makes one.
     */
    void releaseBuildCaches() {
        codebookLayout.set(null);
    }

    CodebookLayout codebookLayout() {
        CodebookLayout layout = codebookLayout.get();
        if (layout != null) return layout;
        // Built once; concurrent first callers wait for it.
        synchronized (codebookLayout) {
            layout = codebookLayout.get();
            if (layout == null) {
                layout = new CodebookLayout(this);
                codebookLayout.set(layout);
            }
            return layout;
        }
    }

    /** Whether code pairs are scored by table under the given mode (see {@link GraphIndexBuilderConfig#getPqPairScoring()}). */
    static boolean usesPairTable(String mode, int minSubspaceWidth) {
        switch (mode) {
            case "table": return true;
            case "direct": return false;
            default: return VectorUtil.pqCodePairUsesTable(minSubspaceWidth);
        }
    }

    /**
     * Whether code pairs are scored from a centroid-pair table ({@link #createCodebookPartialSums}) rather than from the
     * codebooks: chosen when this model is created (see {@link #usesPairTable}).
     */
    boolean scoresPairsByTable() {
        return scoresPairsByTable;
    }

    /**
     * Fills the query table: for subspace {@code m} and centroid {@code c}, {@code partialSums[m * clusterCount + c]}
     * is the dot product (DOT_PRODUCT) or squared distance (EUCLIDEAN) of the centroid and the query's slice.
     */
    public void calculatePartialSums(VectorFloat<?> query, VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
        VectorUtil.calculatePartialSumsTransposed(transposedCodebooks, subspaceSizes, subspaceOffsets, clusterCount, query,
                                                  zeroCenter, vsf, partialSums);
    }

    /**
     * As {@link #calculatePartialSums} for a query that is not yet centered: the table of {@code query - globalCentroid}
     * (or of {@code query} without a global centroid). The transposed kernels center it as they go, with the same
     * arithmetic as subtracting first, so the query is not copied.
     */
    public void calculateCenteredPartialSums(VectorFloat<?> query, VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
        VectorUtil.calculatePartialSumsTransposed(transposedCodebooks, subspaceSizes, subspaceOffsets, clusterCount, query,
                                                  globalCentroid == null ? zeroCenter : globalCentroid, vsf, partialSums);
    }

    /** The squared length of the reconstruction of the code at {@code offset}, relative to the global centroid. */
    float reconstructedSquaredNorm(ByteSequence<?> code, int offset) {
        float sum = 0;
        for (int m = 0; m < M; m++) sum += centroidNormsSquared[m][Byte.toUnsignedInt(code.get(offset + m))];
        return sum;
    }

    /** Counts the code at {@code offset} in {@link #maxEncodedNorm}. */
    void recordCode(ByteSequence<?> code, int offset) {
        maxEncoded.recordSquared(reconstructedSquaredNorm(code, offset));
    }

    /**
     * The largest length of the reconstruction, relative to the global centroid if any, of any vector this model has
     * encoded or holds codes for, including vectors encoded before it was saved and loaded. With the centered query's
     * length it bounds every dot product PQ scores, which adaptive stopping needs to read PQ scores as distances.
     * NaN until the model encodes or holds a code; positive infinity when unknown, for a model loaded from a format
     * older than version {@value #MAX_NORM_VERSION}, which did not store it. In both cases dot-product searches stop
     * by the standard rule.
     */
    public float maxEncodedNorm() {
        return maxEncoded.get();
    }

    /**
     * Decodes the quantized representation (ByteSequence) to its approximate original vector.
     */
    public void decode(ByteSequence<?> encoded, VectorFloat<?> target) {
        decodeCentered(encoded, target);

        if (globalCentroid != null) {
            // Add back the global centroid to get the approximate original vector.
            VectorUtil.addInPlace(target, globalCentroid);
        }
    }

    /**
     * Decodes the quantized representation (ByteSequence) to its approximate original vector, relative to the global centroid.
     */
    void decodeCentered(ByteSequence<?> encoded, VectorFloat<?> target) {
        // A build's row-major copy, when one is live, holds each centroid in one piece; otherwise gather it.
        CodebookLayout layout = codebookLayout.get();
        if (layout != null) {
            for (int m = 0; m < M; m++) {
                int centroidIndex = Byte.toUnsignedInt(encoded.get(m));
                target.copyFrom(layout.codebooks, layout.centroidStart(m, centroidIndex), subvectorSizesAndOffsets[m][1], subvectorSizesAndOffsets[m][0]);
            }
            return;
        }
        float[] from = arrayOf(transposedCodebooks), to = arrayOf(target);
        for (int m = 0; m < M; m++) {
            int width = subspaceSizes[m], offset = subspaceOffsets[m];
            int at = clusterCount * offset + Byte.toUnsignedInt(encoded.get(m));
            for (int t = 0; t < width; t++, at += clusterCount) {
                if (from != null && to != null) to[offset + t] = from[at];
                else target.set(offset + t, transposedCodebooks.get(at));
            }
        }
    }

    /**
     * The row-major codebook copy a build holds ({@link #codebookLayout}), or null when none is live; never makes one,
     * so reads outside a build do not keep a second copy of the codebooks.
     */
    CodebookLayout liveCodebookLayout() {
        return codebookLayout.get();
    }

    /**
     * The live build copy's backing array when it holds every subspace unpadded, at {@code clusterCount * offset(m)}
     * in the order {@link #write} stores it; otherwise null. Never makes a copy.
     */
    private float[] unpaddedLiveLayout() {
        CodebookLayout layout = codebookLayout.get();
        if (layout == null) return null;
        for (int m = 0; m < M; m++) {
            if (layout.subspaceWidths[m] != subspaceSizes[m] || layout.subspaceOffsets[m] != subspaceOffsets[m]) return null;
        }
        return arrayOf(layout.codebooks);
    }

    /** The dot product of subspace {@code m}'s centroid {@code c} and {@code v}'s slice, from {@code layout} if live. */
    float centroidDotProduct(CodebookLayout layout, int m, int c, VectorFloat<?> v) {
        int width = subspaceSizes[m], offset = subspaceOffsets[m];
        if (layout != null) return VectorUtil.dotProduct(layout.codebooks, layout.centroidStart(m, c), v, offset, width);
        float sum = 0;
        for (int t = 0, at = clusterCount * offset + c; t < width; t++, at += clusterCount) {
            sum += transposedCodebooks.get(at) * v.get(offset + t);
        }
        return sum;
    }

    /** The squared distance of subspace {@code m}'s centroid {@code c} and {@code v}'s slice, from {@code layout} if live. */
    float centroidSquareDistance(CodebookLayout layout, int m, int c, VectorFloat<?> v) {
        int width = subspaceSizes[m], offset = subspaceOffsets[m];
        if (layout != null) return VectorUtil.squareL2Distance(layout.codebooks, layout.centroidStart(m, c), v, offset, width);
        float sum = 0;
        for (int t = 0, at = clusterCount * offset + c; t < width; t++, at += clusterCount) {
            float diff = transposedCodebooks.get(at) - v.get(offset + t);
            sum += diff * diff;
        }
        return sum;
    }

    /** The squared norm of subspace {@code m}'s centroid {@code c}. */
    float centroidNormSquared(int m, int c) {
        return centroidNormsSquared[m][c];
    }

    /**
     * @return how many bytes we are compressing to
     */
    public int getSubspaceCount() {
        return M;
    }

    /**
     * @return number of clusters per subspace
     */
    public int getClusterCount() {
        return clusterCount;
    }

    /**
     * @return the anisotropic threshold this model was trained with, or {@link KMeansPlusPlusClusterer#UNWEIGHTED}
     */
    public float getAnisotropicThreshold() {
        return anisotropicThreshold;
    }

    /** Width of subspace {@code m}'s subvectors. */
    public int getSubvectorSize(int m) {
        return subvectorSizesAndOffsets[m][0];
    }

    /**
     * Every subspace's codebook, row-major, as {@link #encodeBlock} reads them: a copy made for one bulk encode and
     * dropped after it, so the model keeps only the transposed codebooks.
     */
    VectorFloat<?>[] rowMajorCodebooks() {
        VectorFloat<?>[] codebooks = new VectorFloat<?>[M];
        for (int m = 0; m < M; m++) codebooks[m] = getCodebookVector(m);
        return codebooks;
    }

    /**
     * A copy of subspace {@code m}'s codebook: {@code clusterCount} contiguous subvectors. The model keeps its codebooks
     * transposed, so each call allocates and fills a new vector; copy once rather than calling this per vector.
     */
    public VectorFloat<?> getCodebookVector(int m) {
        VectorFloat<?> codebook = vectorTypeSupport.createFloatVector(clusterCount * subspaceSizes[m]);
        copyCodebook(m, codebook);
        return codebook;
    }

    /** The global centroid subtracted before encoding, or {@code null} when not center-adjusted. */
    public VectorFloat<?> getGlobalCentroid() {
        return globalCentroid;
    }

    /**
     * Experimental: selects the clusterer used to train new codebooks. {@code "kmeans"} (default) runs
     * k-means++ seeding plus {@link #K_MEANS_ITERATIONS} Lloyd iterations; {@code "emeans"} runs
     * {@link EMeansClusterer} for {@link #E_MEANS_EPOCHS} epochs. Only isotropic training uses e-means;
     * anisotropic training and {@code refine} always use Lloyd. Read on each call, so one JVM can compare both.
     */
    public static final String CLUSTERER_PROPERTY = "jvector.pq.clusterer";
    static final int E_MEANS_EPOCHS = 3;
    static final long E_MEANS_SEED = 0x5EEDL;

    static boolean useEMeans(float anisotropicThreshold) {
        String v = System.getProperty(CLUSTERER_PROPERTY, "kmeans").trim().toLowerCase(java.util.Locale.ROOT);
        switch (v) {
            case "kmeans":
                return false;
            case "emeans":
                if (anisotropicThreshold != UNWEIGHTED) {
                    LOG.warning(CLUSTERER_PROPERTY + "=emeans does not support anisotropic training; using Lloyd");
                    return false;
                }
                return true;
            default:
                throw new IllegalArgumentException(CLUSTERER_PROPERTY + " must be kmeans or emeans, got " + v);
        }
    }

    static VectorFloat<?>[] createCodebooks(List<VectorFloat<?>> vectors, int[][] subvectorSizeAndOffset, int clusters,
                                            float anisotropicThreshold, ForkJoinPool simdExecutor,
                                            VectorFloat<?> globalCentroid) {
        int M = subvectorSizeAndOffset.length;
        boolean eMeans = useEMeans(anisotropicThreshold);
        Callable<VectorFloat<?>[]> callable = () -> IntStream.range(0, M).parallel().mapToObj(m -> {
            if (eMeans) {
                // fixed seed per subspace keeps training reproducible regardless of thread scheduling
                return new EMeansClusterer(centeredSubvectors(vectors, m, subvectorSizeAndOffset, globalCentroid),
                                           clusters, E_MEANS_EPOCHS, E_MEANS_SEED + m).cluster();
            }
            var blocks = subvectorBlocks(vectors, m, subvectorSizeAndOffset, globalCentroid);
            var clusterer = KMeansPlusPlusClusterer.ofBlocks(blocks, vectors.size(), subvectorSizeAndOffset[m][0],
                                                             clusters, anisotropicThreshold);
            return clusterer.cluster(K_MEANS_ITERATIONS, anisotropicThreshold == UNWEIGHTED ? 0 : K_MEANS_ITERATIONS);
        }).toArray(VectorFloat<?>[]::new);
        return simdExecutor.submit(callable).join();
    }

    /**
     * Subspace m of the vectors in k-means blocks, less the global centroid's coordinates when it is non-null, without
     * a vector per subvector.
     */
    private static VectorFloat<?>[] subvectorBlocks(List<VectorFloat<?>> vectors, int m, int[][] subvectorSizeAndOffset,
                                                    VectorFloat<?> globalCentroid) {
        return KMeansPlusPlusClusterer.blocks(vectors::get, vectors.size(), subvectorSizeAndOffset[m][1],
                                              subvectorSizeAndOffset[m][0], globalCentroid);
    }

    /** Subspace m of each vector, less the global centroid's coordinates when it is non-null, for e-means. */
    private static VectorFloat<?>[] centeredSubvectors(List<VectorFloat<?>> vectors, int m, int[][] subvectorSizeAndOffset,
                                                       VectorFloat<?> globalCentroid) {
        int size = subvectorSizeAndOffset[m][0], offset = subvectorSizeAndOffset[m][1];
        var subvectors = new VectorFloat<?>[vectors.size()];
        for (int i = 0; i < subvectors.length; i++) {
            var subvector = vectorTypeSupport.createFloatVector(size);
            subvector.copyFrom(vectors.get(i), offset, 0, size);
            if (globalCentroid != null) {
                for (int j = 0; j < size; j++) {
                    subvector.set(j, subvector.get(j) - globalCentroid.get(offset + j));
                }
            }
            subvectors[i] = subvector;
        }
        return subvectors;
    }

    /**
     * Extracts the m-th subvector from a single vector.
     */
    static VectorFloat<?> getSubVector(VectorFloat<?> vector, int m, int[][] subvectorSizeAndOffset) {
        VectorFloat<?> subvector = vectorTypeSupport.createFloatVector(subvectorSizeAndOffset[m][0]);
        subvector.copyFrom(vector, subvectorSizeAndOffset[m][1], 0, subvectorSizeAndOffset[m][0]);
        return subvector;
    }

    /**
     * Splits the vector dimension into M subvectors of roughly equal size.
     */
    @VisibleForTesting
    static int[][] getSubvectorSizesAndOffsets(int dimensions, int M) {
        if (M > dimensions) {
            throw new IllegalArgumentException("Number of subspaces must be less than or equal to the vector dimension");
        }
        int[][] sizes = new int[M][];
        int baseSize = dimensions / M;
        int remainder = dimensions % M;
        // distribute the remainder among the subvectors
        int offset = 0;
        for (int i = 0; i < M; i++) {
            int size = baseSize + (i < remainder ? 1 : 0);
            sizes[i] = new int[]{size, offset};
            offset += size;
        }
        return sizes;
    }

    /** A query table buffer for one search, to give back to {@link ScratchBuffers} when the search ends. */
    VectorFloat<?> borrowPartialSums() {
        return ScratchBuffers.borrowFloats(M * clusterCount);
    }

    /** Every centroid's squared norm, at {@code m * clusterCount + c}, for cosine scoring; made on first use. */
    VectorFloat<?> partialSquaredMagnitudes() {
        VectorFloat<?> magnitudes = partialSquaredMagnitudes.get();
        if (magnitudes != null) return magnitudes;
        magnitudes = vectorTypeSupport.createFloatVector(M * clusterCount);
        for (int m = 0; m < M; m++) {
            for (int c = 0; c < clusterCount; c++) magnitudes.set(m * clusterCount + c, centroidNormsSquared[m][c]);
        }
        // small; a racing duplicate is cheap and only the first is kept
        partialSquaredMagnitudes.compareAndSet(null, magnitudes);
        return partialSquaredMagnitudes.get();
    }

    public void write(IndexWriter out, int version) throws IOException
    {
        if (version > OnDiskGraphIndex.CURRENT_VERSION) {
            throw new IllegalArgumentException("Unsupported serialization version " + version);
        }
        if (version < 3 && anisotropicThreshold != UNWEIGHTED) {
            throw new IllegalArgumentException("Anisotropic threshold is only supported in serialization version 3 and above");
        }

        if (version >= 3) {
            out.writeInt(MAGIC);
            out.writeInt(version);
        }

        if (globalCentroid == null) {
            out.writeInt(0);
        } else {
            out.writeInt(globalCentroid.length());
            vectorTypeSupport.writeFloatVector(out, globalCentroid);
        }

        out.writeInt(M);
        assert Arrays.stream(subvectorSizesAndOffsets).mapToInt(m -> m[0]).sum() == originalDimension;
        assert M == subvectorSizesAndOffsets.length;
        for (var a : subvectorSizesAndOffsets) {
            out.writeInt(a[0]);
        }

        if (version >= 3) {
            out.writeFloat(anisotropicThreshold);
        }

        out.writeInt(clusterCount);
        // each subspace's codebook row-major, written in bulk: straight from a build's unpadded row-major copy while
        // one is live (a build writing its index), otherwise transposed through one buffer
        float[] rowMajor = unpaddedLiveLayout();
        float[] codebook = rowMajor != null ? null : new float[clusterCount * maxSubspaceWidth];
        for (int m = 0; m < M; m++) {
            int width = subspaceSizes[m];
            if (rowMajor != null) {
                out.writeFloats(rowMajor, clusterCount * subspaceOffsets[m], clusterCount * width);
                continue;
            }
            copyCodebook(m, codebook);
            out.writeFloats(codebook, 0, clusterCount * width);
        }

        if (version >= MAX_NORM_VERSION) {
            out.writeFloat(maxEncodedNorm());
        }
    }

    /**
     * Creates a vector to hold partial sums for a single codebook.
     * The partial sums are the dot products of each subvector centroid in the codebook with the other subvector centroids.
     * Since the dot product is commutative, we only need to store the upper triangle of the matrix.
     * There are M codebooks, and each codebook has k centroids, so the total number of partial sums is M * k * (k+1) / 2.
     *
     * @return a vector to hold partial sums for a single codebook
     */
    public VectorFloat<?> createCodebookPartialSums(VectorSimilarityFunction vectorSimilarityFunction) {
        VectorFloat<?> partialSums = vectorTypeSupport.createFloatVector(getSubspaceCount() * getClusterCount() * (getClusterCount() + 1) / 2);
        int index = 0;
        // one subspace's codebook at a time, row-major
        VectorFloat<?> codebook = vectorTypeSupport.createFloatVector(clusterCount * maxSubspaceWidth);
        for (int m = 0; m < M; m++) {
            int size = subvectorSizesAndOffsets[m][0];
            copyCodebook(m, codebook);
            for (int i = 0; i < clusterCount; i++) {
                for (int j = i; j < clusterCount; j++) {

                    float sum = vectorSimilarityFunction == VectorSimilarityFunction.EUCLIDEAN ?
                            VectorUtil.squareL2Distance(codebook, i * size, codebook, j * size, size) :
                            VectorUtil.dotProduct(codebook, i * size, codebook, j * size, size);

                    partialSums.set(index++, sum);
                }
            }
        }

        return partialSums;
    }

    @Override
    public int compressorSize() {
        return compressorSize(OnDiskGraphIndex.CURRENT_VERSION);
    }

    /** The bytes {@link #write} writes at {@code version}, which must be 3 or later. */
    public int compressorSize(int version) {
        int size = version >= MAX_NORM_VERSION ? Float.BYTES : 0; // largest encoded length
        size += Integer.BYTES; // MAGIC
        size += Integer.BYTES; // STORAGE_VERSION
        size += Integer.BYTES; // globalCentroidLength
        if (globalCentroid != null) {
            size += Float.BYTES * globalCentroid.length();
        }
        size += Integer.BYTES; // M
        size += Integer.BYTES * M; // subvectorSizesAndOffsets (only the sizes are written)
        size += Float.BYTES; // anisotropicThreshold
        size += Integer.BYTES; // clusterCount
        size += Float.BYTES * clusterCount * originalDimension; // codebooks
        return size;
    }

    public static ProductQuantization load(RandomAccessReader in) throws IOException {
        int maybeMagic = in.readInt();
        int version;
        int globalCentroidLength;
        if (maybeMagic != MAGIC) {
            // JVector 1+2 format, no magic or version, starts straight off with the centroid length
            version = 0;
            globalCentroidLength = maybeMagic;
        } else {
            version = in.readInt();
            globalCentroidLength = in.readInt();
        }

        VectorFloat<?> globalCentroid = null;
        if (globalCentroidLength > 0) {
            globalCentroid = vectorTypeSupport.readFloatVector(in, globalCentroidLength);
        }

        int M = in.readInt();
        int[][] subvectorSizes = new int[M][];
        int offset = 0;
        for (int i = 0; i < M; i++) {
            subvectorSizes[i] = new int[2];
            int size = in.readInt();
            subvectorSizes[i][0] = size;
            subvectorSizes[i][1] = offset;
            offset += size;
        }

        float anisotropicThreshold;
        if (version < 3) {
            anisotropicThreshold = UNWEIGHTED;
        } else {
            anisotropicThreshold = in.readFloat();
        }

        int clusters = in.readInt();
        // Each subspace's codebook is read into one reusable buffer and transposed into place, so loading never holds
        // a second full copy of the codebooks.
        int widest = 0;
        for (int[] sizeAndOffset : subvectorSizes) widest = Math.max(widest, sizeAndOffset[0]);
        VectorFloat<?> codebook = vectorTypeSupport.createFloatVector(clusters * widest);
        VectorFloat<?> transposed = vectorTypeSupport.createFloatVector(clusters * offset);
        float[][] centroidNormsSquared = new float[M][];
        for (int m = 0; m < M; m++) {
            int width = subvectorSizes[m][0];
            vectorTypeSupport.readFloatVector(in, clusters * width, codebook, 0);
            centroidNormsSquared[m] = centroidNormsSquared(codebook, clusters, width);
            transposeInto(codebook, clusters, width, transposed, clusters * subvectorSizes[m][1]);
        }

        var pq = new ProductQuantization(transposed, centroidNormsSquared, clusters, subvectorSizes, globalCentroid, anisotropicThreshold);
        if (version >= MAX_NORM_VERSION) {
            pq.maxEncoded.restore(in.readFloat());
        } else {
            // Older formats did not store the largest length, so codes encoded with this model have unknown lengths.
            pq.maxEncoded.markUnknown();
        }
        return pq;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        ProductQuantization that = (ProductQuantization) o;
        return M == that.M
                && originalDimension == that.originalDimension
                && Objects.equals(globalCentroid, that.globalCentroid)
                && Arrays.deepEquals(subvectorSizesAndOffsets, that.subvectorSizesAndOffsets)
                && transposedCodebooks.equals(that.transposedCodebooks)
                && anisotropicThreshold == that.anisotropicThreshold;
    }

    @Override
    public int hashCode() {
        int result = Objects.hash(M, originalDimension);
        result = 31 * result + transposedCodebooks.hashCode();
        result = 31 * result + Objects.hashCode(globalCentroid);
        result = 31 * result + Arrays.deepHashCode(subvectorSizesAndOffsets);
        return result;
    }

    /**
     * @return the centroid of the codebooks
     */
    public VectorFloat<?> getOrComputeCentroid() {
        if (globalCentroid != null) {
            return globalCentroid;
        }

        // typically we only precompute the centroid for Euclidean similarity
        var centroid = vectorTypeSupport.createFloatVector(originalDimension);
        // dimension j of every centroid is contiguous in the transposed codebooks; summed in centroid order
        for (int j = 0; j < originalDimension; j++) {
            float sum = 0;
            for (int c = 0, at = clusterCount * j; c < clusterCount; c++) sum += transposedCodebooks.get(at + c);
            centroid.set(j, sum);
        }
        VectorUtil.scale(centroid, 1.0f / M);
        return centroid;
    }

    @Override
    public int compressedVectorSize() {
        return M;
    }

    /**
     * Retained model storage: codebooks, centroid, subspace layout, centroid norms and, once created, the cosine
     * magnitudes and codebook layout. Per-thread scratch is excluded. Reading this allocates nothing.
     */
    @Override
    public long ramBytesUsed() {
        long size = RamUsageEstimator.shallowSizeOf(this) + transposedCodebooks.ramBytesUsed()
                + RamUsageEstimator.shallowSizeOf(subvectorSizesAndOffsets)
                + RamUsageEstimator.shallowSizeOf(centroidNormsSquared)
                + RamUsageEstimator.shallowSizeOf(partialSquaredMagnitudes);
        for (int[] subvector : subvectorSizesAndOffsets) size += RamUsageEstimator.sizeOf(subvector);
        for (float[] norms : centroidNormsSquared) size += RamUsageEstimator.sizeOf(norms);
        if (globalCentroid != null) size += globalCentroid.ramBytesUsed();
        size += zeroCenter.ramBytesUsed();
        VectorFloat<?> magnitudes = partialSquaredMagnitudes.get();
        if (magnitudes != null) size += magnitudes.ramBytesUsed();
        size += RamUsageEstimator.shallowSizeOf(codebookLayout);
        CodebookLayout layout = codebookLayout.get();
        if (layout != null) size += layout.ramBytesUsed();
        size += RamUsageEstimator.sizeOf(subspaceSizes) + RamUsageEstimator.sizeOf(subspaceOffsets);
        size += maxEncoded.ramBytesUsed();
        return size;
    }

    @Override
    public String toString() {
        if (anisotropicThreshold == UNWEIGHTED) {
            return String.format("ProductQuantization(M=%d, clusters=%d, centered=%s)", M, clusterCount, globalCentroid != null);
        }
        return String.format("ProductQuantization(M=%d, clusters=%d, centered=%s, anisotropicT=%.3f, eta=%.1f)",
                             M,
                             clusterCount,
                             globalCentroid != null,
                             anisotropicThreshold,
                             KMeansPlusPlusClusterer.computeParallelCostMultiplier(anisotropicThreshold, originalDimension));
    }

    private static void checkClusterCount(int clusterCount) {
        if (clusterCount > 256) {
            throw new IllegalArgumentException("Too many PQ clusters: " + clusterCount + " > 256");
        }
        if (clusterCount < 256) {
            LOG.warning("Using less than 256 PQ clusters will not reduce the memory footprint.");
        }
    }

    public int getOriginalDimension() {
        return originalDimension;
    }

    @Override
    public double reconstructionError(VectorFloat<?> vector) {
        var code = vectorTypeSupport.createByteSequence(M);
        var centered = globalCentroid == null ? vector : sub(vector, globalCentroid);

        if (anisotropicThreshold > UNWEIGHTED)
            encodeAnisotropic(centered, code);
        else
            encodeUnweighted(vector, code);

        CodebookLayout layout = codebookLayout.get();
        float sum = 0;
        for (int m = 0; m < M; m++) {
            sum += centroidSquareDistance(layout, m, Byte.toUnsignedInt(code.get(m)), centered);
        }

        return sum / vector.length();
    }
}
