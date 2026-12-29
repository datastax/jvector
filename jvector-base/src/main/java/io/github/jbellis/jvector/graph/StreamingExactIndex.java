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
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.util.Objects;
import java.util.function.Function;

/**
 * A {@link StreamingIndex} of full-precision (FP) or INT8 vectors, scored exactly: a graph over the caller's vectors,
 * built and searched with exact scores read from them. It has no model and keeps no codes and no copy of the
 * vectors. Over an {@link InPlaceVectorValues} source, where the vector provider scores in place, every score reads
 * the stored vector where it is.
 *
 * <p>{@link #add}, {@link #markDeleted} and {@link #search} may be called from many threads; each ordinal is added
 * once, and its vector must be readable from the caller's vectors, unchanged, from before the call until the index
 * is discarded. A COSINE index needs vectors and queries that are not zero, as graph builds do.</p>
 *
 * @param <V> {@link VectorFloat} for FP vectors, {@link ByteSequence} for INT8 vectors
 */
@Experimental
public final class StreamingExactIndex<V> extends AbstractStreamingIndex<V> {
    private final BuildScoreProvider scores;
    private final Function<V, SearchScoreProvider> queries;

    private StreamingExactIndex(BuildScoreProvider scores, Function<V, SearchScoreProvider> queries,
                                Function<BuildScoreProvider, GraphIndexBuilder> builders) {
        super(builders.apply(scores));
        // the provider's copies of the caller's vectors serve the graph until the caller closes the builder
        builder.closeWith(scores);
        this.scores = scores;
        this.queries = queries;
    }

    /**
     * An index of the caller's FP vectors, scored as {@link BuildScoreProvider#randomAccessScoreProvider} scores them.
     *
     * @param builders creates the graph builder from the index's score provider, with the caller's graph settings
     *                 (degree, beam width, hierarchy, executors)
     */
    public static StreamingExactIndex<VectorFloat<?>> forFloats(
            RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
            Function<BuildScoreProvider, GraphIndexBuilder> builders) {
        var scores = BuildScoreProvider.randomAccessScoreProvider(Objects.requireNonNull(vectors, "vectors"),
                Objects.requireNonNull(similarity, "similarity"));
        return new StreamingExactIndex<VectorFloat<?>>(scores, scores::searchProviderFor,
                Objects.requireNonNull(builders, "builders"));
    }

    /**
     * An index of the caller's INT8 vectors, scored as {@link BuildScoreProvider#byteVectorScoreProvider} scores them.
     *
     * @param builders creates the graph builder from the index's score provider, with the caller's graph settings
     *                 (degree, beam width, hierarchy, executors)
     */
    public static StreamingExactIndex<ByteSequence<?>> forBytes(
            RandomAccessByteVectorValues vectors, ByteVectorSimilarityFunction similarity,
            Function<BuildScoreProvider, GraphIndexBuilder> builders) {
        var scores = BuildScoreProvider.byteVectorScoreProvider(Objects.requireNonNull(vectors, "vectors"),
                Objects.requireNonNull(similarity, "similarity"));
        return new StreamingExactIndex<ByteSequence<?>>(scores, scores::searchProviderFor,
                Objects.requireNonNull(builders, "builders"));
    }

    /**
     * Adds the caller's vector at {@code ordinal} to the graph.
     *
     * @return the heap the graph node took, plus any growth of the index's per-thread scratch since last reported
     */
    @Override
    public long add(int ordinal) {
        return builder.addGraphNode(ordinal, scores.searchProviderFor(ordinal)) + chargeScratch(ordinal);
    }

    /** The {@code topK} nearest vectors to {@code query}, from a graph search for {@code rerankK} with exact scores. */
    @Override
    public SearchResult search(V query, int topK, int rerankK, Bits acceptOrds) {
        return search(queries.apply(query), topK, rerankK, acceptOrds);
    }

    /** Exact scores of {@code query}. */
    @Override
    public SearchScoreProvider searchScoreProviderFor(V query) {
        return queries.apply(query);
    }

    /** True: the index has no model to wait for. */
    @Override
    public boolean hasModel() {
        return true;
    }

    /** Nothing to do: the index has no model or codes. */
    @Override
    public void prepareForFlush() {
    }

    /** Nothing to do: the index runs no background work. */
    @Override
    public void close() {
    }

    /** The graph and the per-thread scratch of inserts and searches; the caller's vectors are not counted. */
    @Override
    public long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOfInstance(StreamingExactIndex.class) + builder.getGraph().ramBytesUsed()
                + scratchBytes();
    }
}
