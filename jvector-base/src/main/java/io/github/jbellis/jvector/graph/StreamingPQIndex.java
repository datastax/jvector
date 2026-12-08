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

package io.github.jbellis.jvector.graph;

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer;
import io.github.jbellis.jvector.quantization.MutablePQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import java.util.Objects;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;

/**
 * A {@link StreamingIndex} with PQ codes: an in-memory graph index that is built and searched while vectors stream
 * in, holding no copy of the vectors.
 *
 * <p>The caller owns the vectors and supplies them through a {@link RandomAccessVectorValues} that can read any
 * ordinal it has added. Once the index has its codebooks it keeps only the graph and a PQ code per vector, in
 * {@link MutablePQVectors}: the graph is built and searched with PQ scores, and the best candidates of each search
 * are reranked with exact scores read from the caller's vectors.</p>
 *
 * <p><b>Codebooks.</b> An index starts with codebooks the caller passes in ({@link #withModel}), typically the
 * {@link #model} of an earlier index over the same kind of data, or cold ({@link #coldStart}). A cold index is a graph
 * built and searched with exact scores until {@link Options#trainingCount} vectors have been added; it then computes
 * its codebooks once ({@link ProductQuantization#compute}), in the background, on a uniform sample of them, gives
 * every vector in the graph its code and switches to PQ scores without rebuilding the graph (see
 * {@link AbstractTrainedStreamingIndex}). The codebooks are fixed for the life of the index. An index that never
 * reaches its training count keeps exact scores and works normally; with {@link Options#finishModelAtFlush} it
 * computes its codebooks at {@link #prepareForFlush} when it has at least as many vectors as clusters.</p>
 *
 * <p><b>Concurrency.</b> {@link #add}, {@link #markDeleted} and {@link #search} may be called from many threads.
 * Each ordinal is added once, and its vector must be readable, unchanged, from the caller's vectors from before the
 * call until {@link #close} returns, also after {@link #markDeleted}: inserts and searches pass through deleted nodes
 * until graph cleanup removes them. An index dropped without {@code close} may still train later, when a training it
 * queued gets its turn, and read the vectors then. A search sees every vector whose {@code add} returned before the
 * search began, and may see vectors being added concurrently.</p>
 */
@Experimental
public final class StreamingPQIndex extends AbstractTrainedStreamingIndex<MutablePQVectors> {
    /**
     * Points per cluster in the default training count. k-means is commonly trained on 39 to 256 points per cluster
     * (FAISS warns below 39 and samples at most 256). 64 gives each cluster well over the minimum while a cold index
     * switches to codes early (16,384 vectors for 256 clusters); bulk training ({@link ProductQuantization#compute})
     * still samples up to {@link ProductQuantization#MAX_PQ_TRAINING_SET_SIZE}.
     */
    public static final int DEFAULT_POINTS_PER_CLUSTER = 64;

    /** Settings for a streaming index; the defaults suit most data. */
    public static final class Options {
        /**
         * Vectors a cold index takes before it computes its codebooks; 0 means {@link #DEFAULT_POINTS_PER_CLUSTER}
         * times the cluster count. At least the cluster count.
         */
        public int trainingCount = 0;
        /** Whether the codebooks center the vectors globally; null centers them for EUCLIDEAN only. */
        public Boolean globallyCenter = null;
        /** The anisotropic threshold of the codebooks ({@link ProductQuantization#compute}); unweighted by default. */
        public float anisotropicThreshold = KMeansPlusPlusClusterer.UNWEIGHTED;
        /**
         * Whether {@link #prepareForFlush} computes the codebooks of an index that never reached its training count,
         * for a caller that writes the index's codes, if it has at least as many vectors as clusters.
         */
        public boolean finishModelAtFlush = false;
    }

    /**
     * The model an index hands to the next index over the same data: its codebooks and the similarity they were
     * trained and scored for, which the next index takes as its own.
     */
    public static final class Model {
        private final ProductQuantization codebooks;
        private final VectorSimilarityFunction similarity;

        /**
         * @param codebooks  the codebooks
         * @param similarity the similarity the codebooks were trained for, which an index made with them takes
         */
        public Model(ProductQuantization codebooks, VectorSimilarityFunction similarity) {
            this.codebooks = Objects.requireNonNull(codebooks, "codebooks");
            this.similarity = Objects.requireNonNull(similarity, "similarity");
        }

        /** The codebooks. */
        public ProductQuantization codebooks() {
            return codebooks;
        }

        /** The similarity of an index made with this model. */
        public VectorSimilarityFunction similarityFunction() {
            return similarity;
        }
    }

    private final int subspaces;
    private final int clusterCount;
    private final Options options;

    private StreamingPQIndex(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                             Function<BuildScoreProvider, GraphIndexBuilder> builders, ProductQuantization model,
                             int subspaces, int clusterCount, Options options) {
        super(vectors, similarity, builders,
                model == null ? null : newLive(new MutablePQVectors(model), similarity),
                options.trainingCount > 0 ? options.trainingCount : (long) DEFAULT_POINTS_PER_CLUSTER * clusterCount,
                options.finishModelAtFlush);
        this.subspaces = subspaces;
        this.clusterCount = clusterCount;
        this.options = options;
    }

    /**
     * An index that encodes vectors with {@code model}'s codebooks from the start, taking the model's similarity as
     * its own.
     * The model is shared, not copied, and each index using it counts it in {@link #ramBytesUsed}, so indexes that
     * share one model together report it more than once.
     *
     * @param vectors  the caller's vectors, read by ordinal; see the class comment
     * @param builders creates the graph builder from the index's score provider, with the caller's graph settings
     *                 (degree, beam width, hierarchy, executors)
     */
    public static StreamingPQIndex withModel(RandomAccessVectorValues vectors, Model model,
                                             Function<BuildScoreProvider, GraphIndexBuilder> builders,
                                             Options options) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        var codebooks = model.codebooks;
        if (codebooks.getOriginalDimension() != vectors.dimension())
            throw new IllegalArgumentException("Model dimension does not match the vectors");
        return new StreamingPQIndex(vectors, model.similarity, builders, codebooks, codebooks.getSubspaceCount(),
                codebooks.getClusterCount(), options);
    }

    /**
     * An index that starts cold; see the class comment.
     *
     * @param subspaces    PQ subspaces (bytes per code)
     * @param clusterCount clusters per subspace, at most 256
     */
    public static StreamingPQIndex coldStart(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                             int subspaces, int clusterCount,
                                             Function<BuildScoreProvider, GraphIndexBuilder> builders,
                                             Options options) {
        Objects.requireNonNull(options, "options");
        if (subspaces < 1 || subspaces > vectors.dimension())
            throw new IllegalArgumentException("subspaces must be between 1 and the dimension, got " + subspaces);
        if (clusterCount < 1 || clusterCount > 256)
            throw new IllegalArgumentException("clusterCount must be between 1 and 256, got " + clusterCount);
        if (options.trainingCount > 0 && options.trainingCount < clusterCount)
            throw new IllegalArgumentException("trainingCount must be at least the cluster count, " + clusterCount);
        return new StreamingPQIndex(vectors, similarity, builders, null, subspaces, clusterCount, options);
    }

    private static Live<MutablePQVectors> newLive(MutablePQVectors codes, VectorSimilarityFunction similarity) {
        return new Live<>(codes, BuildScoreProvider.pqBuildScoreProvider(similarity, codes),
                codes.getCompressor().compressedVectorSize());
    }

    @Override
    protected Live<MutablePQVectors> live(MutablePQVectors codes) {
        return newLive(codes, similarity);
    }

    /** Computes the codebooks; null when the sample has fewer vectors than clusters. */
    @Override
    protected MutablePQVectors train(RandomAccessVectorValues sample, boolean atFlush) {
        if (sample.size() < clusterCount) return null;
        boolean center = options.globallyCenter != null ? options.globallyCenter
                : similarity == VectorSimilarityFunction.EUCLIDEAN;
        var pq = ProductQuantization.compute(sample, subspaces, clusterCount, center, options.anisotropicThreshold,
                PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
        return new MutablePQVectors(pq);
    }

    @Override
    protected long modelHeapBytes(MutablePQVectors codes) {
        return codes.getCompressor().ramBytesUsed();
    }

    @Override
    protected long nativeBytesUsed(MutablePQVectors codes) {
        return 0;
    }

    // ---------------------------------------------------------------------------------------------
    // Accessors

    /** The model to hand to the next index over the same data, or null while the index scores exactly. */
    public Model model() {
        var codes = liveCodes();
        return codes == null ? null : new Model(codes.getCompressor(), similarity);
    }

    /** The index's codes, or null while it scores exactly. */
    public MutablePQVectors codes() {
        return liveCodes();
    }
}
