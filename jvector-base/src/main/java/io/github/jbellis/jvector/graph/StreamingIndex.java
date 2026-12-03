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
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Accountable;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.types.VectorFloat;

/**
 * An in-memory graph index built and searched while vectors stream in, holding compressed copies of the vectors but
 * not the vectors themselves: the caller owns them and supplies them through a {@link RandomAccessVectorValues}, and
 * searches rerank their best candidates with exact scores read from it. {@link StreamingASHIndex} (ASH codes)
 * implements it.
 *
 * <p>An index may start cold, without the model its codes need (for ASH a trained projection). A cold index records
 * the ordinals it is given and searches them exactly; once it has its model it encodes them, builds its graph, and
 * continues with compressed scores. {@link #hasModel} tells which.</p>
 *
 * <p>{@link #add}, {@link #markDeleted} and {@link #search} may be called from many threads; each ordinal is added
 * once, and its vector must be readable from the caller's vectors from before the call until the index is
 * discarded.</p>
 */
@Experimental
public interface StreamingIndex extends Accountable {
    /**
     * Adds the caller's vector at {@code ordinal}.
     *
     * @return the heap the insert added to the index
     */
    long add(int ordinal);

    /** Marks {@code ordinal} deleted: searches no longer return it, and graph cleanup removes it. */
    void markDeleted(int ordinal);

    /**
     * The {@code topK} nearest vectors to {@code query}: a graph search for {@code rerankK} candidates with compressed
     * scores, reranked with exact scores; exact over the recorded vectors while the index is cold.
     */
    SearchResult search(VectorFloat<?> query, int topK, int rerankK, Bits acceptOrds);

    /**
     * The scores for searching {@link #graph} with a searcher of the caller's own, such as one that resumes searches:
     * compressed scores reranked with exact scores. While the index is cold its graph is empty; search with
     * {@link #search} until {@link #hasModel}.
     */
    SearchScoreProvider searchScoreProviderFor(VectorFloat<?> query);

    /** True once the index has the model its codes need, and searches use its graph. */
    boolean hasModel();

    /**
     * The mean of every vector added, kept as vectors arrive, so writing the index needs no pass over the vectors to
     * center them (as NVQ does). Null before any vector with a value was added.
     */
    VectorFloat<?> mean();

    /**
     * Readies the index to be written, with every vector encoded under its final model; a cold index fixes its model
     * now. Call only while no vectors are being added.
     */
    void prepareForFlush();

    /** The graph; empty while the index is cold. */
    OnHeapGraphIndex graph();

    /** The graph builder, for finishing the graph (cleanup) or writing it; see {@link #graph}. */
    GraphIndexBuilder builder();
}
