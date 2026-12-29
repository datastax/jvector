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

/**
 * An in-memory graph index built and searched while vectors stream in, holding no copy of the vectors: the caller
 * owns them and supplies them by ordinal ({@link RandomAccessVectorValues}, or {@link RandomAccessByteVectorValues}
 * for INT8), and every exact score is read from them.
 *
 * <p>Every index starts as a graph over the caller's vectors, built and searched with exact scores. Indexes with a
 * trained model ({@link StreamingASHIndex}, {@link StreamingPQIndex}) train it once, in the background, when enough
 * vectors have arrived; they then give every vector in the graph a code and switch to scoring with the codes,
 * reranked with exact scores, without rebuilding the graph. An index given a model when it is created starts with
 * the codes. Indexes without a model ({@link StreamingExactIndex}) keep exact scores. {@link #hasModel} tells which
 * scores an index uses.</p>
 *
 * <p>{@link #add}, {@link #markDeleted} and {@link #search} may be called from many threads; each ordinal is added
 * once, and its vector must be readable from the caller's vectors, unchanged, from before the call until
 * {@link #close} returns, also after {@link #markDeleted}: inserts and searches pass through deleted nodes until graph
 * cleanup removes them. An index with a model to train that is dropped without {@code close} may still train later,
 * when a training it queued gets its turn, and read the vectors then; an index without one may be dropped once its
 * searches end.</p>
 *
 * @param <V> the type of the caller's vectors and queries
 */
@Experimental
public interface StreamingIndex<V> extends Accountable, AutoCloseable {
    /**
     * Adds the caller's vector at {@code ordinal}.
     *
     * @return the heap the insert added to the index, including memory allocated outside inserts (a model, codes, and
     *         per-thread search scratch), which is recounted on some inserts and charged with headroom, so the sum
     *         errs high; {@link #ramBytesUsed} is the exact current figure
     */
    long add(int ordinal);

    /** Marks {@code ordinal} deleted: searches no longer return it, and graph cleanup removes it. */
    void markDeleted(int ordinal);

    /**
     * The {@code topK} nearest vectors to {@code query}: a graph search for {@code rerankK} candidates, scored with
     * the index's codes and reranked with exact scores, or scored exactly while the index has no codes.
     */
    SearchResult search(V query, int topK, int rerankK, Bits acceptOrds);

    /**
     * The scores {@link #search} uses, for searching {@link #graph} with a searcher of the caller's own, such as one
     * that resumes searches. The scores are chosen when this is called, so a provider made before the index switches
     * to codes keeps scoring exactly.
     */
    SearchScoreProvider searchScoreProviderFor(V query);

    /** True when searches score with the index's codes; always true for an index without a model. */
    boolean hasModel();

    /**
     * Readies the index to be written: waits for a training or encoding already under way to finish, so the index
     * has one model or none. Call only while no vectors are being added.
     */
    void prepareForFlush();

    /** The graph. */
    OnHeapGraphIndex graph();

    /**
     * The graph builder, for finishing the graph (cleanup) or writing it; see {@link #prepareForFlush}. The caller
     * closes it once done with the graph, including searches over it; {@link #close} does not. Closing it first stops
     * the index's background work as {@link #close} does, then releases the per-thread copies the index made of the
     * caller's vectors, but not the vectors themselves.
     */
    GraphIndexBuilder builder();

    /**
     * Stops background work that reads the caller's vectors (training, encoding) and waits for it to end, so the
     * caller may then free the vectors once its own searches over the index have finished. Call once no vectors are
     * being added; the index is not used afterwards.
     */
    @Override
    void close();
}
