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
import io.github.jbellis.jvector.graph.ImmutableGraphIndex.NodeAtLevel;
import io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;
import io.github.jbellis.jvector.util.FixedBitSet;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;
import java.util.concurrent.ForkJoinPool;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;

/**
 * Tree-Safe Orphan Reconnect: makes every node reachable from the entry node in every layer.
 * <p>
 * One walk from the entry node marks the reachable nodes and records the edge each was first reached through
 * (its parent). Each node left unmarked is reinserted: the marked nodes it already links to each get an edge to
 * it, then a search for its vector, which can only visit marked nodes, finds the neighborhood later searches for it
 * will reach, and the diverse members of that neighborhood each get an edge to it, as an insertion's backlinks
 * would. The node also gets edges back to the marked nodes that linked to it, as an insertion's own neighbors
 * would, so a search that enters its group can also leave it. The walk then resumes from it, which marks its
 * whole unreached group. A full marked node makes room by dropping its worst edge that is not a parent edge, so
 * every marked node keeps its path from the entry node and no repair can strand another node: one pass suffices.
 * The edges out of an unmarked node are not on any marked node's path, so they may change freely.
 * <p>
 * A graph that does not fit in memory is repaired a part at a time: {@link Graph#prepare} brings in what a batch needs, and
 * only nodes {@link Graph#isAtHand at hand} are searched or take edges. A node none of them could link is tried again
 * elsewhere for as long as {@link Graph#widen} offers more.
 * <p>
 * One instance repairs one graph, once, while nothing else changes it. Internal to the library: public only so that
 * writers in other packages can repair the graphs they produce.
 */
@Experimental
public final class TreeSafeOrphanReconnect {
    private static final Logger logger = LoggerFactory.getLogger(TreeSafeOrphanReconnect.class);

    /** Orphans whose repair searches run in parallel before their edges are added; small, so few miss each other. */
    private static final int REPAIR_BATCH = 256;
    /** Batches of fewer orphans are prepared on the calling thread: handing them to the pool costs more than it saves. */
    private static final int MIN_PARALLEL_BATCH = 16;
    /** Link choices per task when an orphan that searched again has its choices made in parallel. */
    private static final int CHOICE_CHUNK = 4;
    /** In a link choice's upper half: the node taking the edge has a free slot, so nothing is evicted. */
    private static final int FREE_SLOT = -2;
    /** Nodes per task when a walk frontier is expanded in parallel; smaller frontiers are expanded on the calling thread. */
    private static final int WALK_CHUNK = 256;

    /** The graph under repair. Several threads may read it at once; {@link #replaceEdge} and {@link #walk} run alone. */
    public interface Graph {
        /** Exclusive upper bound of the node ids. */
        int getIdUpperBound();

        int getMaxLevel();

        NodeAtLevel entryNode();

        /** The most neighbors a node may have in {@code level}. */
        int getDegree(int level);

        /** The largest degree of any level. */
        int maxDegree();

        NodesIterator getNodes(int level);

        /** A view for a search to read the graph through; it sees the edges replaced so far. */
        ImmutableGraphIndex.View getView();

        NodesIterator getNeighborsIterator(int level, int node);

        /** As {@link MutableGraphIndex#replaceEdge}. */
        boolean replaceEdge(int level, int fromNode, int evictNode, int toNode, float score);

        /**
         * Marks in {@code visited} every node of {@code level} that the marked node {@code start} reaches through
         * unmarked nodes, and records in {@code parent} the node each was first reached from, for a graph whose storage
         * suits another order than the repair's own breadth-first walk. Returns false, having done nothing, to have
         * that walk run instead.
         */
        default boolean walk(int level, int start, AtomicFixedBitSet visited, int[] parent) {
            return false;
        }

        /**
         * Brings in what the repair of {@code orphans[from]} reads, and returns how many of {@code orphans[from, to)} to
         * repair as one batch with it, from 1 to {@code most}. May reorder {@code orphans[from, to)}: a batch searches in
         * parallel, but an orphan whose neighborhood another of its batch has changed searches again on one thread, so
         * those of a batch should be far apart.
         */
        default int prepare(int level, int[] orphans, int from, int to, int most) {
            return Math.min(most, to - from);
        }

        /**
         * Whether an orphan whose neighborhood another of its batch has changed searches again with the next batch, in
         * parallel, rather than at once on the calling thread: worth it where that happens to many. The first of a batch
         * never has to, so every batch gets some done.
         */
        default boolean searchesAgainInNextBatch() {
            return false;
        }

        /** Whether {@code node}'s list and what scores its neighbors are in memory, so that it may be searched and take edges. */
        default boolean isAtHand(int level, int node) {
            return true;
        }

        /** Where the search for {@code node}'s neighborhood in {@code level} starts. */
        default NodeAtLevel searchEntry(int level, int node) {
            return entryNode();
        }

        /** The score with a node already chosen above which the diversity rule drops a candidate that scores {@code score}. */
        default float diversityThreshold(float score, float alpha) {
            return VamanaDiversityProvider.diversityThreshold(score, alpha);
        }

        /** The alpha of the diversity rule's round after the one for {@code alpha}; 0 after the last; NaN to choose as {@link VamanaDiversityProvider} does. */
        default float nextAlpha(float alpha) {
            return Float.NaN;
        }

        /** Told of a node that nothing at hand could link, while the node is still at hand. */
        default void setAside(int level, int node) {
        }

        /** Whether {@link #prepare} will bring in another part for the nodes set aside, for them to be tried again. */
        default boolean widen(int level) {
            return false;
        }
    }

    private final Graph graph;
    private final BuildScoreProvider scoreProvider;
    private final float alpha;
    private final int beamWidth;
    private final ForkJoinPool parallelExecutor;
    private final ExplicitThreadLocal<GraphSearcher> searchers;
    /**
     * Whether the orphan repair uses the link choices made alongside its parallel searches; tests turn this off to
     * check that the graph is the same when every choice is made as its edge is added.
     */
    private final boolean reuseLinkChoices;

    public TreeSafeOrphanReconnect(Graph graph, BuildScoreProvider scoreProvider, float alpha, int beamWidth,
                                   ForkJoinPool parallelExecutor, ExplicitThreadLocal<GraphSearcher> searchers,
                                   boolean reuseLinkChoices) {
        this.graph = graph;
        this.scoreProvider = scoreProvider;
        this.alpha = alpha;
        this.beamWidth = beamWidth;
        this.parallelExecutor = parallelExecutor;
        this.searchers = searchers;
        this.reuseLinkChoices = reuseLinkChoices;
    }

    /** Repairs every layer, top down. */
    public void run() {
        run(new AtomicFixedBitSet(graph.getIdUpperBound()), new int[graph.getIdUpperBound()]);
    }

    /** As {@link #run()}, with the marks and the parents a walk of the top layer has left so far, if any. */
    public void run(AtomicFixedBitSet visited, int[] parent) {
        int upper = graph.getIdUpperBound();
        var saturated = new FixedBitSet(upper); // nodes whose lists hold only tree edges, per layer
        var linked = new FixedBitSet(upper); // nodes that took an edge so far in a batch
        // parent is reused per layer: read only for nodes claimed in the same layer
        var diversity = new VamanaDiversityProvider(scoreProvider, alpha);
        var farther = new Farther(graph.maxDegree()); // eviction candidates, reused by every link in this repair
        // top down, so each repair search descends through layers already repaired
        for (int level = graph.getMaxLevel(); level >= 0; level--) {
            reconnectOrphans(level, visited, saturated, linked, parent, diversity, farther);
            visited.clear();
            saturated.clear();
        }
    }

    /** Makes every node of {@code level} reachable from the entry node in that layer. */
    private void reconnectOrphans(int level, AtomicFixedBitSet visited, FixedBitSet saturated, FixedBitSet linked,
                                  int[] parent, VamanaDiversityProvider diversity, Farther farther) {
        int entry = graph.entryNode().node;
        parent[entry] = -1; // the array may hold another node's id, a valid ordinal
        visited.set(entry);
        walk(level, entry, visited, parent);

        int[] orphans = new int[16];
        int count = 0;
        for (var nodes = graph.getNodes(level); nodes.hasNext(); ) {
            int node = nodes.nextInt();
            if (!visited.get(node)) {
                if (count == orphans.length) {
                    orphans = Arrays.copyOf(orphans, 2 * count);
                }
                orphans[count++] = node;
            }
        }
        if (count == 0) {
            return;
        }

        // The searches, diversity selections and eviction choices only read the graph, so each batch runs them in
        // parallel against the nodes marked before it; the edges are then added one orphan at a time, as tree safety
        // requires. A candidate stays marked and keeps its tree edges, and each edge is checked against the
        // candidate's list when added. Only a node that took an edge in the batch can lead a search to nodes marked
        // since, or lose an edge: an orphan whose results include one searches again, so nearby orphans find each
        // other (and do not all bridge from the same nodes) as they would one at a time, and a choice made for a node
        // that took an edge is made again when used.
        int reinserted = 0, unrepaired = 0, searchedAgain = 0;
        var candidates = new NodeArray[REPAIR_BATCH];
        var selected = new FixedBitSet[REPAIR_BATCH];
        var choices = new LinkChoices[REPAIR_BATCH];
        int failed = 0; // gathered at the front of the array, to be tried again
        for (int start = 0; start < count || retry(level, failed); ) {
            if (start >= count) { // another round, over the nodes that nothing at hand could link
                count = failed;
                start = failed = 0;
            }
            if (visited.get(orphans[start])) {
                start++; // reached through an orphan reinserted earlier
                continue;
            }
            int[] batch = orphans;
            int from = start, n = graph.prepare(level, orphans, start, count, REPAIR_BATCH);
            start += n;
            IntConsumer prepare = i -> {
                int node = batch[from + i];
                if (visited.get(node)) {
                    candidates[i] = null; // reached through an orphan reinserted earlier
                } else {
                    candidates[i] = searchMarked(level, node, visited, saturated);
                    selected[i] = selectDiverse(level, candidates[i], diversity);
                    if (choices[i] == null) {
                        choices[i] = new LinkChoices(graph.maxDegree());
                    }
                    chooseEvictions(level, node, candidates[i], selected[i], visited, parent, choices[i], false, null);
                }
            };
            if (n < MIN_PARALLEL_BATCH) {
                for (int i = 0; i < n; i++) {
                    prepare.accept(i);
                }
            } else {
                parallelExecutor.submit(() -> IntStream.range(0, n).parallel().forEach(prepare)).join();
            }
            linked.clear();
            int[] again = graph.searchesAgainInNextBatch() ? new int[n] : null;
            int putOff = 0;
            for (int i = 0; i < n; i++) {
                int node = batch[from + i];
                if (candidates[i] == null || visited.get(node)) {
                    continue; // reached through an orphan reinserted earlier in this batch
                }
                var found = candidates[i];
                var diverse = selected[i];
                if (again != null && anyMember(found, linked)) {
                    again[putOff++] = node;
                    continue;
                }
                if (anyMember(found, linked)) {
                    found = searchMarked(level, node, visited, saturated);
                    diverse = selectDiverse(level, found, diversity);
                    chooseEvictions(level, node, found, diverse, visited, parent, choices[i], true, farther);
                    searchedAgain++;
                }
                if (reinsertTreeSafe(level, node, found, diverse, visited, saturated, linked, parent, diversity,
                                     choices[i], farther)) {
                    reinserted++;
                    walk(level, node, visited, parent);
                } else {
                    graph.setAside(level, node);
                    orphans[failed++] = node; // at or before this batch, which has been read this far
                }
            }
            if (putOff > 0) { // over the end of this batch, of which at least as many are done with
                start -= putOff;
                System.arraycopy(again, 0, orphans, start, putOff);
                searchedAgain += putOff;
            }
        }
        unrepaired = failed;
        logger.debug("Reinserted {} unreachable nodes in layer {} ({} searched again, {} left unreachable)",
                     reinserted, level, searchedAgain, unrepaired);
        if (unrepaired > 0) {
            logger.warn("{} nodes in layer {} are still unreachable from the entry node after reconnection", unrepaired, level);
        }
    }

    private boolean retry(int level, int failed) {
        return failed > 0 && graph.widen(level);
    }

    /** Marks every node reachable from {@code start} in {@code level} through unmarked nodes, recording parents. */
    private void walk(int level, int start, AtomicFixedBitSet visited, int[] parent) {
        if (graph.walk(level, start, visited, parent)) {
            return;
        }
        int[] frontier = {start};
        int size = 1;
        while (size > 0) {
            // small frontiers (most resumed walks) are cheaper expanded here than handed to the pool;
            // wide levels are split into a few chunks per thread
            int chunks = size < WALK_CHUNK ? 1 : Math.min(4 * parallelExecutor.getParallelism(), (size + WALK_CHUNK - 1) / WALK_CHUNK);
            int[][] found = new int[chunks][];
            int[] current = frontier;
            int n = size;
            if (chunks == 1) {
                found[0] = expand(level, current, 0, n, visited, parent);
            } else {
                parallelExecutor.submit(() -> IntStream.range(0, chunks).parallel().forEach(c ->
                        found[c] = expand(level, current, (int) ((long) n * c / chunks), (int) ((long) n * (c + 1) / chunks),
                                          visited, parent))).join();
            }
            size = 0;
            for (int[] f : found) {
                size += f[0];
            }
            frontier = new int[size];
            int at = 0;
            for (int[] f : found) {
                System.arraycopy(f, 1, frontier, at, f[0]);
                at += f[0];
            }
        }
    }

    /**
     * Claims the unmarked neighbors in {@code level} of {@code frontier[from, to)}, recording their parents.
     *
     * @return the claimed nodes after a leading count: {@code {count, node, node, ...}}
     */
    private int[] expand(int level, int[] frontier, int from, int to, AtomicFixedBitSet visited, int[] parent) {
        int[] buffer = new int[1 + (to - from)];
        int count = 0;
        for (int i = from; i < to; i++) {
            int node = frontier[i];
            for (var it = graph.getNeighborsIterator(level, node); it.hasNext(); ) {
                int neighbor = it.nextInt();
                if (!visited.get(neighbor) && !visited.getAndSet(neighbor)) {
                    parent[neighbor] = node; // read only after the walk joins
                    if (count + 1 == buffer.length) {
                        buffer = Arrays.copyOf(buffer, 2 * buffer.length);
                    }
                    buffer[++count] = neighbor;
                }
            }
        }
        buffer[0] = count;
        return buffer;
    }

    /**
     * Gives the unmarked {@code node} edges in {@code level}, each added tree-safely: first from the marked nodes it
     * already links to, then from the diverse members ({@code selected}) of the neighborhood a search for it found
     * ({@code candidates}). The first node that takes an edge becomes its parent.
     *
     * @return false if no edge could be added
     */
    private boolean reinsertTreeSafe(int level, int node, NodeArray candidates, FixedBitSet selected,
                                     AtomicFixedBitSet visited, FixedBitSet saturated, FixedBitSet linked, int[] parent,
                                     VamanaDiversityProvider diversity, LinkChoices choices, Farther farther) {
        // The orphan's own out-neighbors were found with the vector it was inserted with, so they suit it even when a
        // search for its stored (possibly compressed) vector lands elsewhere. Until one takes an edge, each may evict.
        // A marked out-neighbor is also already a way back out of the orphan's group.
        int first = -1;
        boolean hasExit = false;
        for (var it = graph.getNeighborsIterator(level, node); it.hasNext(); ) {
            int neighbor = it.nextInt();
            if (!visited.get(neighbor)) {
                continue;
            }
            hasExit = true;
            if (!graph.isAtHand(level, neighbor)) {
                continue;
            }
            float score = neighborScore(node, neighbor, choices);
            if (linkTreeSafe(level, neighbor, node, score, visited, parent, first < 0, linked, choices, farther)) {
                linked.set(neighbor);
                if (first < 0) {
                    first = neighbor;
                }
            }
        }
        // The search's neighborhood gets its own forced link, so the orphan is also reachable from the region a search
        // for it reaches, independent of its own neighbors.
        var takers = new NodeArray(4); // grows: every node that takes an edge here gets an exit back
        int fromSearch = linkCandidates(level, node, candidates, selected, visited, parent, linked, takers, choices,
                                        farther);
        if (first < 0) {
            first = fromSearch;
        }
        // Until the orphan has a link, a candidate refuses only if its list holds nothing but tree edges, as hubs can
        // once many orphans hang from them (unnormalized DOT_PRODUCT makes the largest vectors everyone's nearest).
        // Tree edges are never removed, so it stays full for the rest of this layer: mark it saturated, and search
        // again past every saturated node. Each round marks at least one more node, so it ends.
        while (first < 0 && candidates.size() > 0) {
            for (int i = 0; i < candidates.size(); i++) {
                saturated.set(candidates.getNode(i));
            }
            candidates = searchMarked(level, node, visited, saturated);
            first = linkCandidates(level, node, candidates, selectDiverse(level, candidates, diversity), visited,
                                   parent, linked, takers, choices, farther);
        }
        if (first < 0) {
            return false;
        }
        // Edges back to the region that now links to it, so a search that reaches the orphan's group can leave it;
        // without one, a group whose only ties to the rest point inward can hold a search that enters it. The first
        // may evict, unless the orphan already links to a marked node.
        for (int i = 0; i < takers.size(); i++) {
            if (addExit(level, node, takers.getNode(i), takers.getScore(i), !hasExit, farther)) {
                hasExit = true;
            }
        }
        parent[node] = first;
        visited.set(node);
        return true;
    }

    /** Whether any of {@code nodes} is in {@code set}. */
    private static boolean anyMember(NodeArray nodes, FixedBitSet set) {
        for (int i = 0; i < nodes.size(); i++) {
            if (set.get(nodes.getNode(i))) {
                return true;
            }
        }
        return false;
    }

    /** The diverse members of {@code candidates}, as an insertion would select its neighbors. */
    private FixedBitSet selectDiverse(int level, NodeArray candidates, VamanaDiversityProvider diversity) {
        var selected = new FixedBitSet(Math.max(1, candidates.size()));
        if (candidates.size() > 0) {
            if (Float.isNaN(graph.nextAlpha(1))) {
                diversity.retainDiverse(candidates, graph.getDegree(level), 0, selected);
            } else {
                retainDiverse(candidates, graph.getDegree(level), selected);
            }
        }
        return selected;
    }

    /** Selects as {@link VamanaDiversityProvider#retainDiverse} does, by the graph's own rule. */
    private void retainDiverse(NodeArray candidates, int maxDegree, FixedBitSet selected) {
        int count = 0;
        for (float a = 1; a > 0 && count < maxDegree; a = graph.nextAlpha(a)) {
            for (int i = 0; i < candidates.size() && count < maxDegree; i++) {
                if (selected.get(i)) {
                    continue;
                }
                float threshold = graph.diversityThreshold(candidates.getScore(i), a);
                var score = scoreProvider.diversityScoreFunctionFor(candidates.getNode(i));
                boolean diverse = true;
                for (int j = 0; j < candidates.size() && diverse; j++) {
                    diverse = !selected.get(j) || !(score.similarityTo(candidates.getNode(j)) > threshold);
                }
                if (diverse) {
                    selected.set(i);
                    count++;
                }
            }
        }
    }

    /**
     * Links {@code node} tree-safely from the {@code selected} candidates, then, if none took an edge, from any other
     * one, adding each that takes an edge to {@code linked} and {@code takers}. The first link may evict a non-tree edge whether or not
     * the orphan already has one.
     *
     * @return the first candidate that took an edge, or -1
     */
    private int linkCandidates(int level, int node, NodeArray candidates, FixedBitSet selected,
                               AtomicFixedBitSet visited, int[] parent, FixedBitSet linked, NodeArray takers,
                               LinkChoices choices, Farther farther) {
        int first = -1;
        for (int i = 0; i < candidates.size(); i++) {
            if (selected.get(i) && linkTreeSafe(level, candidates.getNode(i), node, candidates.getScore(i), visited,
                                                parent, first < 0, linked, choices, farther)) {
                linked.set(candidates.getNode(i));
                takers.insertSorted(candidates.getNode(i), candidates.getScore(i));
                if (first < 0) {
                    first = candidates.getNode(i);
                }
            }
        }
        // no diverse candidate could take an edge (small or fragmented graphs): any other search result
        for (int i = 0; first < 0 && i < candidates.size(); i++) {
            if (!selected.get(i) && linkTreeSafe(level, candidates.getNode(i), node, candidates.getScore(i), visited,
                                                 parent, true, linked, choices, farther)) {
                linked.set(candidates.getNode(i));
                takers.insertSorted(candidates.getNode(i), candidates.getScore(i));
                first = candidates.getNode(i);
            }
        }
        return first;
    }

    /**
     * Searches {@code level} for {@code node}'s own vector, descending the layers above it as insertion does, and
     * returns the marked nodes found that are not {@code excluded}, best first. The descent carries every node it
     * visits into the layer searched, the marked entry node among them, so a marked node is found unless excluded.
     */
    private NodeArray searchMarked(int level, int node, AtomicFixedBitSet visited, Bits excluded) {
        var ssp = scoreProvider.searchProviderFor(node);
        Bits marked = other -> other != node && visited.get(other) && (excluded == null || !excluded.get(other)) && graph.isAtHand(level, other);
        var start = graph.searchEntry(level, node);
        try (var gs = searchers.get()) {
            gs.setView(graph.getView());
            gs.initializeInternal(ssp, start, marked);
            var accepted = Bits.intersectionOf(marked, gs.getView().liveNodes());
            for (int lvl = start.level; lvl > level; lvl--) {
                gs.searchOneLayer(ssp, 1, Float.NEGATIVE_INFINITY, lvl, Bits.ALL);
                gs.setEntryPointsFromPreviousLayer();
            }
            // scores can be negative (DOT_PRODUCT on unnormalized vectors), so no threshold
            gs.searchOneLayer(ssp, beamWidth, Float.NEGATIVE_INFINITY, level, accepted);
            var candidates = new NodeArray(gs.approximateResults.size());
            gs.approximateResults.foreach(candidates::insertSorted);
            return candidates;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Adds {@code from -> node} in {@code level} without removing a walk-tree edge: into a free slot, else in place
     * of the farthest non-tree neighbor that {@code node} makes redundant under the alpha rule, as diversity pruning
     * would. Only when {@code mustLink} (the node has no link yet) does it fall back to the farthest non-tree neighbor.
     * The choice comes from {@code choices} when it was made for {@code from} in this batch and {@code from} has
     * taken no edge since (it is not {@code linked}); otherwise it is made here. A stored choice is still the one made
     * here because, within a batch, a marked node's list changes only when it takes an edge in this method (an
     * orphan's exits change only the orphan's list), and a node's walk parent is written once, when the node is first
     * reached: so a marked node that has taken no edge keeps the list and tree children its choice was made from.
     * An assert checks the part that is cheap to check: a stored choice's edge is added.
     */
    private boolean linkTreeSafe(int level, int from, int node, float score, AtomicFixedBitSet visited, int[] parent,
                                 boolean mustLink, FixedBitSet linked, LinkChoices choices, Farther farther) {
        int c = !reuseLinkChoices || linked.get(from) ? -1 : choices.indexOf(from);
        long choice;
        if (c >= 0) {
            choice = choices.choices[c];
        } else if (linked.get(from) && links(level, from, node)) {
            return false; // took this node earlier in the same reinsertion: nothing to choose
        } else {
            choice = linkChoice(level, from, node, visited, parent, farther);
        }
        int evict = (int) (choice >> 32);
        if (evict == FREE_SLOT) {
            boolean added = graph.replaceEdge(level, from, -1, node, score);
            assert added || c < 0 : "a stored link choice is stale";
            return added;
        }
        if (evict < 0 && mustLink) {
            evict = (int) choice; // the fallback
        }
        if (evict < 0) {
            return false;
        }
        boolean added = graph.replaceEdge(level, from, evict, node, score);
        assert added || c < 0 : "a stored link choice is stale";
        return added;
    }

    /**
     * {@code node}'s diversity score to its marked out-neighbor: the score stored when its choices were made, if the
     * neighbor was marked then, else scored here (an entry made for a search result stores no score).
     */
    private float neighborScore(int node, int neighbor, LinkChoices choices) {
        int c = choices.indexOf(neighbor);
        if (c >= 0 && !Float.isNaN(choices.scores[c])) {
            return choices.scores[c];
        }
        return scoreProvider.diversityScoreFunctionFor(node).similarityTo(neighbor);
    }

    /** Whether {@code from} already has the edge {@code from -> node} in {@code level}. */
    private boolean links(int level, int from, int node) {
        for (var it = graph.getNeighborsIterator(level, from); it.hasNext(); ) {
            if (it.nextInt() == node) {
                return true;
            }
        }
        return false;
    }

    /**
     * How {@link #linkTreeSafe} would add {@code from -> node} in {@code level} given {@code from}'s list now: the
     * neighbor to evict for being redundant (or -1, or {@link #FREE_SLOT}) in the upper half, and the farthest
     * non-tree neighbor (or -1), the fallback when the node must link, in the lower half. Only reads the graph.
     * <p>
     * <b>Never hold two diversity score functions at once:</b> a build score provider may give each thread one function
     * and repoint it on the thread's next {@code diversityScoreFunctionFor} call (PQ build scores do), so a function
     * taken earlier would then score from the wrong node. {@code from}'s scores are therefore all taken first, and
     * {@code node}'s function only afterwards, in {@link #redundantFarthest}.
     */
    private long linkChoice(int level, int from, int node, AtomicFixedBitSet visited, int[] parent, Farther farther) {
        var it = graph.getNeighborsIterator(level, from);
        if (it.size() < graph.getDegree(level)) {
            return (long) FREE_SLOT << 32;
        }
        // compare in one score space: the diversity scores from "from", as pruning does
        var fromSf = scoreProvider.diversityScoreFunctionFor(from);
        float toNode = fromSf.similarityTo(node);
        int fallback = -1;
        float fallbackScore = Float.POSITIVE_INFINITY;
        farther.count = 0;
        while (it.hasNext()) {
            int neighbor = it.nextInt();
            if (visited.get(neighbor) && parent[neighbor] == from) {
                continue; // a walk-tree edge (parent[] is stale for unmarked nodes)
            }
            float s = fromSf.similarityTo(neighbor);
            if (s < fallbackScore) {
                fallback = neighbor;
                fallbackScore = s;
            }
            if (s < toNode) {
                farther.add(neighbor, s);
            }
        }
        return ((long) redundantFarthest(node, farther) << 32) | (fallback & 0xFFFFFFFFL);
    }

    /**
     * Makes, for the unmarked {@code node}, the link choices of its marked out-neighbors (with its scores to them) and
     * of its {@code selected} candidates. Choosing scores each full list against the node, most of a repair's work,
     * while adding the edges must run one orphan at a time, so the choices are made beforehand: alongside other
     * orphans' searches, or, for an orphan that searched {@code again}, for its new candidates only, split across the
     * pool when there are many. Its earlier choices stay: one for a node that has not taken an edge since is still
     * the choice linkTreeSafe would make, and one for a node that has is not used. {@code farther} is the calling
     * thread's scratch when searching {@code again} (the thread adding edges), and null on a pool thread.
     */
    private void chooseEvictions(int level, int node, NodeArray candidates, FixedBitSet selected,
                                 AtomicFixedBitSet visited, int[] parent, LinkChoices choices, boolean again,
                                 Farther farther) {
        if (!again) {
            choices.count = 0;
            // the node's scores first, then the other functions (see linkChoice: never hold two at once)
            var nodeSf = scoreProvider.diversityScoreFunctionFor(node);
            for (var it = graph.getNeighborsIterator(level, node); it.hasNext(); ) {
                int neighbor = it.nextInt();
                if (visited.get(neighbor) && graph.isAtHand(level, neighbor)) {
                    choices.add(neighbor, nodeSf.similarityTo(neighbor));
                }
            }
        }
        int first = again ? choices.count : 0;
        for (int i = 0; i < candidates.size(); i++) {
            int candidate = candidates.getNode(i);
            if (selected.get(i) && choices.indexOf(candidate) < 0) {
                choices.add(candidate, Float.NaN);
            }
        }
        int count = choices.count;
        if (again && count - first >= MIN_PARALLEL_BATCH) {
            // a few targets per task, so each task allocates one scratch rather than one per target
            int chunks = (count - first + CHOICE_CHUNK - 1) / CHOICE_CHUNK;
            parallelExecutor.submit(() -> IntStream.range(0, chunks).parallel().forEach(k -> {
                var scratch = new Farther(graph.maxDegree());
                for (int c = first + k * CHOICE_CHUNK, end = Math.min(count, c + CHOICE_CHUNK); c < end; c++) {
                    choices.choices[c] = linkChoice(level, choices.targets[c], node, visited, parent, scratch);
                }
            })).join();
        } else if (first < count) {
            var scratch = farther != null ? farther : new Farther(graph.maxDegree());
            for (int c = first; c < count; c++) {
                choices.choices[c] = linkChoice(level, choices.targets[c], node, visited, parent, scratch);
            }
        }
    }

    /**
     * One orphan's link choices (see {@link #linkChoice}), made before its edges are added, with its scores to its
     * marked out-neighbors. Reused for the orphan in the same batch slot of each later batch in the layer.
     */
    private static final class LinkChoices {
        int[] targets;
        long[] choices;
        float[] scores;
        int count;

        LinkChoices(int capacity) {
            targets = new int[2 * capacity];
            choices = new long[2 * capacity];
            scores = new float[2 * capacity];
        }

        void add(int target, float score) {
            if (count == targets.length) {
                targets = Arrays.copyOf(targets, 2 * count);
                choices = Arrays.copyOf(choices, 2 * count);
                scores = Arrays.copyOf(scores, 2 * count);
            }
            targets[count] = target;
            scores[count++] = score;
        }

        int indexOf(int target) {
            for (int i = 0; i < count; i++) {
                if (targets[i] == target) {
                    return i;
                }
            }
            return -1;
        }
    }

    /**
     * Adds {@code node -> to} in {@code level} for the unmarked {@code node}: into a free slot, else in place of the
     * farthest neighbor that {@code to} makes redundant under the alpha rule, or, when {@code mustLink}, the farthest
     * neighbor. No marked node's path runs through an unmarked node's edges, so any of them may give way; a node it
     * drops that is still unmarked is reinserted later in the same pass.
     */
    private boolean addExit(int level, int node, int to, float score, boolean mustLink, Farther farther) {
        var it = graph.getNeighborsIterator(level, node);
        if (it.size() < graph.getDegree(level)) {
            return graph.replaceEdge(level, node, -1, to, score); // refuses an edge the node already has
        }
        if (!graph.isAtHand(level, node)) { // its neighbors cannot be scored: it gives one up only if it must
            int last = -1;
            while (it.hasNext()) {
                last = it.nextInt();
            }
            return mustLink && graph.replaceEdge(level, node, last, to, score);
        }
        // the node's scores first, then the other function (see linkTreeSafe: never hold two at once)
        var nodeSf = scoreProvider.diversityScoreFunctionFor(node);
        float toScore = nodeSf.similarityTo(to);
        int fallback = -1;
        float fallbackScore = Float.POSITIVE_INFINITY;
        farther.count = 0;
        while (it.hasNext()) {
            int neighbor = it.nextInt();
            float s = nodeSf.similarityTo(neighbor);
            if (s < fallbackScore) {
                fallback = neighbor;
                fallbackScore = s;
            }
            if (s < toScore) {
                farther.add(neighbor, s);
            }
        }
        int evict = redundantFarthest(to, farther);
        if (evict < 0 && mustLink) {
            evict = fallback;
        }
        // refused if the node already links to "to"
        return evict >= 0 && graph.replaceEdge(level, node, evict, to, score);
    }

    /**
     * The second pass of {@link #linkTreeSafe} and {@link #addExit}: of the list owner's neighbors in {@code farther}
     * (farther from it than {@code added}, with the owner's scores), the farthest that {@code added} makes redundant
     * under the alpha rule, or -1. The caller has finished with the owner's diversity score function, so taking
     * {@code added}'s here cannot repoint one still in use (see linkTreeSafe: never hold two at once).
     */
    private int redundantFarthest(int added, Farther farther) {
        if (farther.count == 0) {
            return -1;
        }
        var addedSf = scoreProvider.diversityScoreFunctionFor(added);
        int evict = -1;
        float evictScore = Float.POSITIVE_INFINITY;
        for (int i = 0; i < farther.count; i++) {
            float s = farther.scores[i];
            if (s < evictScore && addedSf.similarityTo(farther.nodes[i]) > graph.diversityThreshold(s, alpha)) {
                evict = farther.nodes[i];
                evictScore = s;
            }
        }
        return evict;
    }

    /**
     * A list owner's neighbors that are farther from it than a node being added, with the owner's scores, kept between
     * the two passes of linkTreeSafe and addExit so that no two diversity score functions are in use at once. One
     * serves a whole repair, which adds edges on one thread; it starts at the largest degree and grows if ever needed.
     */
    private static final class Farther {
        int[] nodes;
        float[] scores;
        int count;

        Farther(int capacity) {
            nodes = new int[capacity];
            scores = new float[capacity];
        }

        void add(int node, float score) {
            if (count == nodes.length) {
                nodes = Arrays.copyOf(nodes, 2 * count + 1);
                scores = Arrays.copyOf(scores, 2 * count + 1);
            }
            nodes[count] = node;
            scores[count++] = score;
        }
    }
}
