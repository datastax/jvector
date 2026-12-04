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

import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;

import java.util.Objects;

/**
 * What every {@link StreamingIndex} shares: the graph, built with the caller's graph settings, its deletes, and
 * searches over it with the scores an implementation chooses per search.
 *
 * @param <V> the type of the caller's vectors and queries
 */
abstract class AbstractStreamingIndex<V> implements StreamingIndex<V> {
    protected final GraphIndexBuilder builder;
    private final ExplicitThreadLocal<GraphSearcher> searchers;

    protected AbstractStreamingIndex(GraphIndexBuilder builder) {
        this.builder = Objects.requireNonNull(builder, "builder");
        this.searchers = ExplicitThreadLocal.withInitial(() -> new GraphSearcher(builder.getGraph()));
    }

    /**
     * Marks {@code ordinal} deleted: searches no longer return it, and graph cleanup removes it. Its vector, and its
     * code if it has one, stay in use until then, since searches and inserts may still pass through it.
     */
    @Override
    public void markDeleted(int ordinal) {
        builder.markNodeDeleted(ordinal);
    }

    /** A search of the graph for {@code rerankK} candidates with {@code scores}, returning the best {@code topK}. */
    protected final SearchResult search(SearchScoreProvider scores, int topK, int rerankK, Bits acceptOrds) {
        var searcher = searchers.get();
        searcher.setView(builder.getGraph().getView());
        // No threshold or rerank floor: unclamped dot-product scores can be negative.
        return searcher.search(scores, topK, rerankK, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, acceptOrds);
    }

    @Override
    public OnHeapGraphIndex graph() {
        return (OnHeapGraphIndex) builder.getGraph();
    }

    @Override
    public GraphIndexBuilder builder() {
        return builder;
    }
}
