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
import io.github.jbellis.jvector.graph.similarity.PreparedQuery;
import io.github.jbellis.jvector.graph.similarity.QueryPreparer;
import io.github.jbellis.jvector.quantization.ASHQueryProjection;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.MutableASHVectors;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Objects;
import java.util.function.Function;

/**
 * A {@link StreamingIndex} with ASH codes: an in-memory graph index that is built and searched while vectors stream
 * in, holding no copy of the vectors.
 *
 * <p>The caller owns the vectors and supplies them through a {@link RandomAccessVectorValues} that can read any
 * ordinal it has added. Once the index has its model it keeps only the graph and an ASH code per vector: the graph is
 * built and searched with ASH scores, and the best candidates of each search are reranked with exact scores read from
 * the caller's vectors.</p>
 *
 * <p><b>Model.</b> An index starts with a model the caller passes in ({@link #withModel}), typically the
 * {@link #model} of an earlier index over the same kind of data, or cold ({@link #coldStart}). A cold index is a graph
 * built and searched with exact scores until {@link Options#trainingCount} vectors have been added; it then trains
 * its model once, in the background, on a uniform sample of them, gives every vector in the graph its code and
 * switches to ASH scores without rebuilding the graph (see {@link AbstractTrainedStreamingIndex}). The model is fixed
 * for the life of the index. An index that never reaches its training count keeps exact scores and works normally;
 * with {@link Options#finishModelAtFlush} it trains its model at {@link #prepareForFlush}.</p>
 *
 * <p><b>Concurrency.</b> {@link #add}, {@link #markDeleted} and {@link #search} may be called from many threads.
 * Each ordinal is added once, and its vector must be readable, unchanged, from the caller's vectors from before the
 * call until {@link #close} returns, also after {@link #markDeleted}: inserts and searches pass through deleted nodes
 * until graph cleanup removes them. An index dropped without {@code close} may still train later, when a training it
 * queued gets its turn, and read the vectors then. A search sees every vector whose {@code add} returned before the
 * search began, and may see vectors being added concurrently.</p>
 *
 * <p>Similarity: the index's similarity, DOT_PRODUCT, EUCLIDEAN or COSINE, is fixed when it is created; its model is
 * trained for it, and every scorer uses it. Vectors need not be unit length. A COSINE index rejects zero vectors and
 * queries with IllegalArgumentException; callers validate them first.</p>
 */
@Experimental
public final class StreamingASHIndex extends AbstractTrainedStreamingIndex<MutableASHVectors> {
    /** Settings for a streaming index; the defaults suit most data. */
    public static final class Options {
        /**
         * Vectors a cold index takes before it trains its model; 0 means 10 times the dimension, the training size of
         * the ASH paper (M. Tepper and T. Willke, arXiv:2606.07870, Section 3): 10x oversampling, enough for the
         * cross-covariance the projection is learned from to converge to its expected value.
         */
        public int trainingCount = 0;
        /** The optimizer of the trained model. */
        public int optimizer = AsymmetricHashing.ITQ;
        /**
         * How the trained model projects queries ({@link AsymmetricHashing#setQueryOptions}); null keeps the
         * {@code jvector.ash.queryProjection} default.
         */
        public ASHQueryProjection queryProjection = null;
        /**
         * The largest group of concurrent queries the trained model projects together; 0 keeps the
         * {@code jvector.ash.queryBatchSize} default.
         */
        public int queryBatchSize = 0;
        /**
         * Whether {@link #prepareForFlush} trains the model of an index that never reached its training count, for a
         * caller that writes the index's codes. It trains on the vectors the index has, with a random projection when
         * they are no more than the projected dimensions.
         */
        public boolean finishModelAtFlush = false;
    }

    private final int encodedBits;
    private final int bitsPerDimension;
    private final Options options;

    private StreamingASHIndex(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                              Function<BuildScoreProvider, GraphIndexBuilder> builders, AsymmetricHashing model,
                              int encodedBits, int bitsPerDimension, Options options) {
        super(vectors, similarity, builders, model == null ? null : newLive(new MutableASHVectors(model)),
                options.trainingCount > 0 ? options.trainingCount : 10L * vectors.dimension(),
                options.finishModelAtFlush);
        this.encodedBits = encodedBits;
        this.bitsPerDimension = bitsPerDimension;
        this.options = options;
    }

    /**
     * An index that encodes vectors with {@code model} from the start. Its similarity is the model's.
     * The model is shared, not copied, and each index using it counts it in {@link #ramBytesUsed}, so indexes that
     * share one model together report it more than once.
     *
     * @param vectors  the caller's vectors, read by ordinal; see the class comment
     * @param builders creates the graph builder from the index's score provider, with the caller's graph settings
     *                 (degree, beam width, hierarchy, executors)
     */
    public static StreamingASHIndex withModel(RandomAccessVectorValues vectors, AsymmetricHashing model,
                                              Function<BuildScoreProvider, GraphIndexBuilder> builders,
                                              Options options) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        if (model.originalDimension != vectors.dimension())
            throw new IllegalArgumentException("Model dimension does not match the vectors");
        return new StreamingASHIndex(vectors, model.similarityFunction(), builders, model, model.encodedBits,
                model.bitsPerDimension, options);
    }

    /**
     * An index that starts cold; see the class comment. Its model is trained with {@link Options#optimizer} and one
     * landmark; for more landmarks, train a model and start the index with {@link #withModel}.
     *
     * @param encodedBits      ASH code size, including the header
     * @param bitsPerDimension stored bits per projected dimension
     */
    public static StreamingASHIndex coldStart(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                              int encodedBits, int bitsPerDimension,
                                              Function<BuildScoreProvider, GraphIndexBuilder> builders,
                                              Options options) {
        Objects.requireNonNull(options, "options");
        AsymmetricHashing.projectedDimensions(vectors.dimension(), encodedBits, bitsPerDimension);
        if (options.optimizer != AsymmetricHashing.ITQ && options.optimizer != AsymmetricHashing.RANDOM)
            throw new IllegalArgumentException("Unknown optimizer " + options.optimizer);
        return new StreamingASHIndex(vectors, similarity, builders, null, encodedBits, bitsPerDimension, options);
    }

    private static Live<MutableASHVectors> newLive(MutableASHVectors codes) {
        return new Live<>(codes, codes.buildScoreProvider(), codes.bytesPerVector());
    }

    @Override
    protected Live<MutableASHVectors> live(MutableASHVectors codes) {
        return newLive(codes);
    }

    /**
     * Trains the model with the options' optimizer, or at a flush on no more vectors than the projected dimensions,
     * a random projection, which needs no more.
     */
    @Override
    protected MutableASHVectors train(RandomAccessVectorValues sample, boolean atFlush) {
        int projected = (encodedBits - AsymmetricHashing.HEADER_BITS) / bitsPerDimension;
        int optimizer = atFlush && sample.size() <= projected ? AsymmetricHashing.RANDOM : options.optimizer;
        AsymmetricHashing model;
        try {
            model = AsymmetricHashing.initialize(sample, similarity, optimizer, encodedBits, 1, bitsPerDimension,
                    PhysicalCoreExecutor.pool());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        if (options.queryProjection != null || options.queryBatchSize > 0) {
            var projection = options.queryProjection != null ? options.queryProjection : model.getQueryProjection();
            model.setQueryOptions(projection, options.queryBatchSize > 0 ? options.queryBatchSize
                    : model.getQueryBatchSize());
        }
        return new MutableASHVectors(model);
    }

    @Override
    protected long modelHeapBytes(MutableASHVectors codes) {
        return codes.modelHeapBytes();
    }

    @Override
    protected long nativeBytesUsed(MutableASHVectors codes) {
        return codes.nativeBytesUsed();
    }

    // ---------------------------------------------------------------------------------------------
    // Searching

    /**
     * A preparer that projects queries for this index, several at once when they arrive together, as a queued
     * search does; null while the index scores exactly, when there is nothing to prepare.
     */
    public QueryPreparer queryPreparer() {
        var codes = liveCodes();
        return codes == null ? null : codes.queryPreparer();
    }

    /** As {@link #search(io.github.jbellis.jvector.vector.types.VectorFloat, int, int, Bits)}, for a query prepared
     * by this index's {@link #queryPreparer}. */
    public SearchResult search(PreparedQuery query, int topK, int rerankK, Bits acceptOrds) {
        var codes = liveCodes(); // a preparer exists only once the index has its codes
        if (codes == null) throw new IllegalStateException("The index has no model to prepare queries for");
        var vector = query.queryVector();
        return search(withCodes(codes.scoreFunctionFor(query), vector), topK, rerankK, acceptOrds);
    }

    // ---------------------------------------------------------------------------------------------
    // Accessors

    /** The model, or null while the index scores exactly; hand it to the next index over the same kind of data. */
    public AsymmetricHashing model() {
        var codes = liveCodes();
        return codes == null ? null : codes.getCompressor();
    }

    /** The index's codes, or null while it scores exactly. */
    public MutableASHVectors codes() {
        return liveCodes();
    }
}
