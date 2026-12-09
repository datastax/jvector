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
import java.util.concurrent.ThreadLocalRandom;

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
        try {
            // No threshold or rerank floor: unclamped dot-product scores can be negative.
            return searcher.search(scores, topK, rerankK, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY,
                    acceptOrds);
        } finally {
            // Gives back the search's scratch now, rather than keeping its score functions until this thread's next
            // search.
            searcher.endSearch();
        }
    }

    /**
     * Heap the index keeps besides its graph, for its life: the builder's per-thread scratch and in-progress
     * inserts, and each searching thread's searcher. It grows with the threads that use the index.
     */
    protected long scratchBytes() {
        return builder.ramBytesUsed() - builder.getGraph().ramBytesUsed() + searchers.sum(GraphSearcher::ramBytesUsed);
    }

    /**
     * Whether the insert of {@code ordinal} recounts memory allocated outside inserts: up to 4096, while threads start
     * and their scratch grows, at ordinals 0 to 7 and then four per doubling (8, 10, 12, 14, 16, 20, ...), so the index
     * grows by at most a quarter between recounts; then every 4096th, and on about one other insert in 4096 for
     * callers whose ordinals are not sequential.
     */
    protected static boolean recountDue(int ordinal) {
        return ordinal < 8 || (ordinal <= 4096 && (ordinal & ((Integer.highestOneBit(ordinal) >>> 2) - 1)) == 0)
                || (ordinal & 4095) == 0 || (ThreadLocalRandom.current().nextInt() & 4095) == 0;
    }

    /**
     * Memory outside inserts as charged to them, at twice its size when recounted: per-thread scratch, and the graph's
     * memory beyond what each insert reports for its node, such as its per-node completion times. Both grow by
     * doubling arrays, so this covers their growth until the next recount and inserts err high, never low.
     */
    protected long chargedScratchBytes() {
        var graph = graph();
        long nodes = 0;
        for (int level = 0; level <= graph.getMaxLevel(); level++) {
            nodes += graph.size(level) * graph.ramBytesUsedOneNode(level);
        }
        return 2 * (scratchBytes() + Math.max(0, graph.ramBytesUsed() - nodes));
    }

    /** The growth of {@link #chargedScratchBytes} since it was last reported, for the insert of {@code ordinal}. */
    protected long chargeScratch(int ordinal) {
        if (!recountDue(ordinal)) return 0;
        synchronized (scratchCharges) {
            long delta = Math.max(0, chargedScratchBytes() - reportedScratch);
            reportedScratch += delta;
            return delta;
        }
    }

    private final Object scratchCharges = new Object();
    private long reportedScratch;

    @Override
    public OnHeapGraphIndex graph() {
        return (OnHeapGraphIndex) builder.getGraph();
    }

    @Override
    public GraphIndexBuilder builder() {
        return builder;
    }
}
