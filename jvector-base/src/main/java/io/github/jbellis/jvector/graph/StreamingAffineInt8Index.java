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
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.util.Objects;
import java.util.function.Function;
import java.util.stream.IntStream;

/**
 * A {@link StreamingIndex} with Affine INT8 (AINT8) codes (see {@link AffineInt8Quantization}): an in-memory graph
 * index that is built and searched while vectors stream in, holding no copy of the vectors.
 *
 * <p>The caller owns the vectors and supplies them through a {@link RandomAccessVectorValues} that can read any
 * ordinal it has added. Once the index has its mean it keeps only the graph and an AINT8 row per vector, in
 * {@link AffineInt8Vectors}: the graph is built and searched with AINT8 scores, which read a quarter of the bytes of
 * full-precision scores, and the best candidates of each search are reranked with exact scores read from the caller's
 * vectors.</p>
 *
 * <p><b>The mean.</b> AINT8 centers vectors on a fixed mean, its only model. An index starts with a {@link Model} the
 * caller passes in ({@link #withModel}), typically the {@link #model} of an earlier index over the same kind of data,
 * or cold ({@link #coldStart}). A cold index is a graph built and searched with exact scores until
 * {@link Options#trainingCount} vectors have been added; it then takes the mean of a uniform sample of them (for
 * COSINE, of the vectors scaled to unit length), gives every vector in the graph its row and switches to AINT8 scores
 * without rebuilding the graph (see {@link AbstractTrainedStreamingIndex}). The mean is fixed for the life of the
 * index. Meanwhile the index keeps the running mean of every vector it adds, which {@link #model} combines with the
 * mean it started from and hands on.</p>
 *
 * <p><b>Concurrency.</b> {@link #add}, {@link #markDeleted} and {@link #search} may be called from many threads.
 * Each ordinal is added once, and its vector must be readable, unchanged, from the caller's vectors from before the
 * call until {@link #close} returns, also after {@link #markDeleted}: inserts and searches pass through deleted nodes
 * until graph cleanup removes them. An index dropped without {@code close} may still train later, when a training it
 * queued gets its turn, and read the vectors then. A search sees every vector whose {@code add} returned before the
 * search began, and may see vectors being added concurrently.</p>
 *
 * <p>Similarity: DOT_PRODUCT, EUCLIDEAN or COSINE, fixed when the index is created. A COSINE index rejects zero
 * vectors and queries with IllegalArgumentException.</p>
 */
@Experimental
public final class StreamingAffineInt8Index extends AbstractTrainedStreamingIndex<AffineInt8Vectors> {
    /**
     * Vectors a cold index takes before it fixes its mean, unless {@link Options#trainingCount} sets another. The mean
     * of 1,024 vectors estimates each dimension's mean to about 1/32 of its standard deviation; centering only removes
     * what the vectors share, and scores are correct for any fixed mean, so more vectors would only delay the switch.
     */
    public static final int DEFAULT_TRAINING_COUNT = 1024;

    /** Settings for a streaming index; the defaults suit most data. */
    public static final class Options {
        /** Vectors a cold index takes before it fixes its mean; 0 means {@link #DEFAULT_TRAINING_COUNT}. */
        public int trainingCount = 0;
        /**
         * Whether {@link #prepareForFlush} fixes the mean of an index that never reached its training count, for a
         * caller that writes the index's rows.
         */
        public boolean finishModelAtFlush = false;
    }

    /**
     * The mean an index centers its vectors on (for COSINE, the mean of unit-length vectors), how many vectors it
     * averages, so that the means of successive indexes can be combined, and the similarity of the index, which an
     * index made with the model takes as its own.
     */
    public static final class Model {
        private final VectorFloat<?> mean;
        private final long count;
        private final VectorSimilarityFunction similarity;

        /**
         * @param mean       the mean; copied
         * @param count      the vectors it averages, at least 1
         * @param similarity the similarity of the index whose vectors the mean averages
         */
        public Model(VectorFloat<?> mean, long count, VectorSimilarityFunction similarity) {
            Objects.requireNonNull(mean, "mean");
            if (count < 1) throw new IllegalArgumentException("count must be positive, got " + count);
            this.mean = mean.copy();
            this.count = count;
            this.similarity = Objects.requireNonNull(similarity, "similarity");
        }

        /** The similarity of an index made with this model. */
        public VectorSimilarityFunction similarityFunction() {
            return similarity;
        }

        /** The mean, as a new vector. */
        public VectorFloat<?> mean() {
            return mean.copy();
        }

        /** The vectors the mean averages. */
        public long count() {
            return count;
        }
    }

    /** The mean the index started from, combined into {@link #model}; null for a cold index. */
    private final Model initial;

    private StreamingAffineInt8Index(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                     Function<BuildScoreProvider, GraphIndexBuilder> builders, Model model,
                                     Options options) {
        super(vectors, similarity, builders,
                model == null ? null : newLive(new AffineInt8Vectors(
                        new AffineInt8Quantization(vectors.dimension(), similarity, model.mean))),
                options.trainingCount > 0 ? options.trainingCount : DEFAULT_TRAINING_COUNT,
                options.finishModelAtFlush, true);
        this.initial = model;
    }

    /**
     * An index that encodes vectors centered on {@code model}'s mean from the start, taking the model's similarity as
     * its own.
     *
     * @param vectors  the caller's vectors, read by ordinal; see the class comment
     * @param builders creates the graph builder from the index's score provider, with the caller's graph settings
     *                 (degree, beam width, hierarchy, executors)
     */
    public static StreamingAffineInt8Index withModel(RandomAccessVectorValues vectors, Model model,
                                                     Function<BuildScoreProvider, GraphIndexBuilder> builders,
                                                     Options options) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        if (model.mean.length() != vectors.dimension())
            throw new IllegalArgumentException("Model dimension does not match the vectors");
        return new StreamingAffineInt8Index(vectors, model.similarity, builders, model, options);
    }

    /** An index that starts cold; see the class comment. */
    public static StreamingAffineInt8Index coldStart(RandomAccessVectorValues vectors,
                                                     VectorSimilarityFunction similarity,
                                                     Function<BuildScoreProvider, GraphIndexBuilder> builders,
                                                     Options options) {
        Objects.requireNonNull(options, "options");
        return new StreamingAffineInt8Index(vectors, similarity, builders, null, options);
    }

    private static Live<AffineInt8Vectors> newLive(AffineInt8Vectors codes) {
        return new Live<>(codes, codes.buildScoreProvider(), codes.getCompressedSize());
    }

    @Override
    protected Live<AffineInt8Vectors> live(AffineInt8Vectors codes) {
        return newLive(codes);
    }

    /** The mean of the sample (for COSINE, of its vectors scaled to unit length); null for an empty sample. */
    @Override
    protected AffineInt8Vectors train(RandomAccessVectorValues sample, boolean atFlush) {
        if (sample.size() == 0) return null;
        var mean = AffineInt8Quantization.meanOf(sample, IntStream.range(0, sample.size()).toArray(), similarity);
        return new AffineInt8Vectors(new AffineInt8Quantization(sample.dimension(), similarity, mean));
    }

    @Override
    protected long modelHeapBytes(AffineInt8Vectors codes) {
        return codes.getCompressor().ramBytesUsed();
    }

    @Override
    protected long retainedHeapBytes() {
        return initial == null ? 0 : MODEL_BYTES + initial.mean.ramBytesUsed();
    }

    private static final long MODEL_BYTES = RamUsageEstimator.shallowSizeOfInstance(Model.class);

    @Override
    protected long nativeBytesUsed(AffineInt8Vectors codes) {
        return 0;
    }

    // ---------------------------------------------------------------------------------------------
    // Accessors

    /**
     * The mean to hand to the next index over the same kind of data, or null while the index scores exactly: the
     * mean the index started from (if any) combined with the running mean of every vector it added, weighted by their
     * counts. Call while no vectors are being added, such as at flush.
     */
    public Model model() {
        if (!hasModel()) return null;
        VectorFloat<?> added = modelMean();
        long addedCount = modelMeanCount();
        if (added == null || addedCount == 0) return initial;
        if (initial == null) return new Model(added, addedCount, similarity);
        long total = initial.count + addedCount;
        var mean = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(added.length());
        for (int d = 0; d < added.length(); d++) {
            mean.set(d, (float) (((double) initial.mean.get(d) * initial.count + (double) added.get(d) * addedCount)
                    / total));
        }
        return new Model(mean, total, similarity);
    }

    /** The index's AINT8 rows, or null while it scores exactly. */
    public AffineInt8Vectors codes() {
        return liveCodes();
    }
}
