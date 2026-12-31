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
package io.github.jbellis.jvector.graph.disk.merge;

import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.graph.TreeSafeOrphanReconnect;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;

import java.util.concurrent.ForkJoinPool;

/** What the merge's two graphs under repair, the base layer and the layers above it, have in common. */
abstract class RepairGraph implements TreeSafeOrphanReconnect.Graph {
    /** How widely the repair searches for an unreached node's neighborhood: the graph builder's default beam width. */
    private static final int BEAM_WIDTH = 100;

    private EdgeRule rule;

    @Override
    public final float diversityThreshold(float score, float alpha) {
        return rule.threshold(score, alpha);
    }

    @Override
    public final float nextAlpha(float alpha) {
        return rule.next(alpha);
    }

    /** The neighbors of {@code node}, in an array that does not change. */
    abstract int[] list(int level, int node);

    abstract void setList(int level, int node, int[] list);

    /** Told of each edge added. */
    void linked(int level, int from, int to) {
    }

    abstract CodeScores.Codes codes();

    /** Makes every node of every layer reachable from the entry node in that layer. */
    final void repair(EdgeRule rule, ForkJoinPool pool, AtomicFixedBitSet visited, int[] parent) throws Exception {
        this.rule = rule;
        try (var searchers = ExplicitThreadLocal.withInitial(() -> {
            var searcher = new GraphSearcher.Builder(getView()).build();
            searcher.usePruning(false);
            return searcher;
        })) {
            new TreeSafeOrphanReconnect(this, new CodeScores(rule.codes, codes()), rule.last(), BEAM_WIDTH, pool, searchers, true).run(visited, parent);
        }
    }

    @Override
    public final NodesIterator getNeighborsIterator(int level, int node) {
        return new NodesIterator.ArrayNodesIterator(list(level, node));
    }

    @Override
    public final boolean replaceEdge(int level, int from, int evict, int to, float score) {
        if (from == to) return false;
        int[] old = list(level, from);
        int slot = evict < 0 && old.length < getDegree(level) ? old.length : -1;
        for (int i = 0; i < old.length; i++) {
            if (old[i] == to) return false;
            if (evict >= 0 && old[i] == evict) slot = i;
        }
        if (slot < 0) return false;
        int[] list = java.util.Arrays.copyOf(old, Math.max(old.length, slot + 1));
        list[slot] = to;
        setList(level, from, list);
        linked(level, from, to);
        return true;
    }

    @Override
    public final ImmutableGraphIndex.View getView() {
        return new SearchView();
    }

    /** The graph as one search sees it: the nodes at hand, with the edges replaced so far. */
    private final class SearchView implements ImmutableGraphIndex.View {
        @Override
        public NodesIterator getNeighborsIterator(int level, int node) {
            return new NodesIterator.ArrayNodesIterator(isAtHand(level, node) ? list(level, node) : new int[0]);
        }

        @Override
        public void processNeighbors(int level, int node, ScoreFunction f, ImmutableGraphIndex.IntMarker visited, ImmutableGraphIndex.NeighborProcessor p) {
            if (!isAtHand(level, node)) return;
            for (int v : list(level, node)) if (visited.mark(v)) p.process(v, f.similarityTo(v));
        }

        @Override public int size() { return RepairGraph.this.getIdUpperBound(); }
        @Override public ImmutableGraphIndex.NodeAtLevel entryNode() { return RepairGraph.this.entryNode(); }
        @Override public Bits liveNodes() { return Bits.ALL; }
        @Override public boolean contains(int level, int node) { throw new UnsupportedOperationException(); }
        @Override public void close() { }
    }
}
