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

import io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider;
import io.github.jbellis.jvector.annotations.Experimental;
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
 * Tree-Safe Orphan Reconnect: makes every node reachable from the entry node in every layer, for any graph whose
 * edges can be replaced one at a time: the builder's in-memory graph after {@code cleanup()}, and the on-disk graph
 * the compactor writes.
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
 */
@Experimental
public final class GraphReconnector {
    private static final Logger logger = LoggerFactory.getLogger(GraphReconnector.class);

    /** Orphans whose repair searches run in parallel before their edges are added; small, so few miss each other. */
    private static final int REPAIR_BATCH = 256;
    /** Below this many, a batch's searches run on the calling thread. */
    private static final int MIN_PARALLEL_BATCH = 16;
    /** Frontier size from which a walk's expansion is split across the pool. */
    private static final int WALK_CHUNK = 256;

    /**
     * Replaces, in {@code level}, {@code fromNode -> evictNode} by {@code fromNode -> toNode} (adds it when
     * {@code evictNode} is -1); false if refused (the edge exists, the list is full, or the edge to evict is gone).
     * Called from the one thread that adds edges while other threads read the graph through their views.
     */
    @FunctionalInterface
    public interface EdgeReplacer {
        boolean replaceEdge(int level, int fromNode, int evictNode, int toNode, float score);
    }

    private final ImmutableGraphIndex graph;
    private final EdgeReplacer edges;
    private final BuildScoreProvider scoreProvider;
    private final float alpha;
    private final int beamWidth;
    private final ForkJoinPool parallelExecutor;
    private final ExplicitThreadLocal<GraphSearcher> searchers;
    private ExplicitThreadLocal<ImmutableGraphIndex.View> views;

    /**
     * @param graph         the graph to repair; its views read the edges as {@code edges} changes them
     * @param edges         replaces one edge of one node
     * @param scoreProvider the scores the graph was built with: search providers for the repair searches, diversity
     *                      score functions for the alpha rule that chooses which edge gives way
     * @param alpha         the diversity alpha the graph was pruned with
     * @param beamWidth     the repair searches' beam
     * @param parallelExecutor runs the walk's expansions and a batch's searches
     * @param searchers     one searcher per thread over {@code graph}; closed by their owner, not here
     */
    public GraphReconnector(ImmutableGraphIndex graph, EdgeReplacer edges, BuildScoreProvider scoreProvider, float alpha,
                            int beamWidth, ForkJoinPool parallelExecutor, ExplicitThreadLocal<GraphSearcher> searchers) {
        this.graph = graph;
        this.edges = edges;
        this.scoreProvider = scoreProvider;
        this.alpha = alpha;
        this.beamWidth = beamWidth;
        this.parallelExecutor = parallelExecutor;
        this.searchers = searchers;
        this.views = ExplicitThreadLocal.withInitial(graph::getView);
    }

    /** This thread's view of the graph, one per thread for the whole repair (the views are read-only and stateless). */
    private ImmutableGraphIndex.View view() {
        return views.get();
    }

    private void closeViews() {
        var v = views;
        views = null;
        if (v == null) return;
        try {
            v.close();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /** Repairs layers {@code topLevel} down to 0; returns how many nodes were reinserted. */
    public int reconnect(int topLevel) {
        int upper = graph.getIdUpperBound();
        var visited = new AtomicFixedBitSet(upper);
        var saturated = new FixedBitSet(upper); // nodes whose lists hold only tree edges, per layer
        var linked = new FixedBitSet(upper); // nodes that took an edge so far in a batch
        int[] parent = new int[upper]; // reused per layer: read only for nodes claimed in the same layer
        var diversity = new VamanaDiversityProvider(scoreProvider, alpha);
        var farther = new Farther(graph.maxDegree()); // eviction candidates, reused by every link in this repair
        // top down, so each repair search descends through layers already repaired
        int reinserted = 0;
        try {
            for (int level = topLevel; level >= 0; level--) {
                reinserted += reconnectOrphans(level, visited, saturated, linked, parent, diversity, farther);
                visited.clear();
                saturated.clear();
            }
        } finally {
            closeViews();
        }
        return reinserted;
    }

    /** Makes every node of {@code level} reachable from the entry node in that layer. */
    private int reconnectOrphans(int level, AtomicFixedBitSet visited, FixedBitSet saturated, FixedBitSet linked,
                                  int[] parent, VamanaDiversityProvider diversity, Farther farther) {
        int entry = view().entryNode().node;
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
            return 0;
        }

        // The searches and diversity selections only read the graph, so each batch runs them in parallel against the
        // nodes marked before it; the edges are then added one orphan at a time, as tree safety requires. A candidate
        // stays marked and keeps its tree edges, and each edge is checked against the candidate's list when added.
        // Only a node that took an edge in the batch can lead a search to nodes marked since, or lose an edge: an
        // orphan whose results include one searches again, so nearby orphans find each other (and do not all bridge
        // from the same nodes) as they would one at a time.
        int reinserted = 0, unrepaired = 0, searchedAgain = 0;
        var candidates = new NodeArray[REPAIR_BATCH];
        var selected = new FixedBitSet[REPAIR_BATCH];
        for (int start = 0; start < count; start += REPAIR_BATCH) {
            int[] batch = orphans;
            int from = start, n = Math.min(REPAIR_BATCH, count - start);
            IntConsumer prepare = i -> {
                int node = batch[from + i];
                if (visited.get(node)) {
                    candidates[i] = null; // reached through an orphan reinserted earlier
                } else {
                    candidates[i] = searchMarked(level, node, visited, saturated);
                    selected[i] = selectDiverse(level, candidates[i], diversity);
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
            for (int i = 0; i < n; i++) {
                int node = batch[from + i];
                if (candidates[i] == null || visited.get(node)) {
                    continue; // reached through an orphan reinserted earlier in this batch
                }
                var found = candidates[i];
                var diverse = selected[i];
                if (anyMember(found, linked)) {
                    found = searchMarked(level, node, visited, saturated);
                    diverse = selectDiverse(level, found, diversity);
                    searchedAgain++;
                }
                if (reinsertTreeSafe(level, node, found, diverse, visited, saturated, linked, parent, diversity, farther)) {
                    reinserted++;
                    walk(level, node, visited, parent);
                } else {
                    unrepaired++;
                }
            }
        }
        logger.debug("Reinserted {} unreachable nodes in layer {} ({} searched again, {} left unreachable)",
                     reinserted, level, searchedAgain, unrepaired);
        if (unrepaired > 0) {
            logger.warn("{} nodes in layer {} are still unreachable from the entry node after reconnection", unrepaired, level);
        }
        return reinserted;
    }

    /** Marks every node reachable from {@code start} in {@code level} through unmarked nodes, recording parents. */
    private void walk(int level, int start, AtomicFixedBitSet visited, int[] parent) {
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
            for (var it = view().getNeighborsIterator(level, node); it.hasNext(); ) {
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
                                     VamanaDiversityProvider diversity, Farther farther) {
        // The orphan's own out-neighbors were found with the vector it was inserted with, so they suit it even when a
        // search for its stored (possibly compressed) vector lands elsewhere. Until one takes an edge, each may evict.
        // A marked out-neighbor is also already a way back out of the orphan's group.
        int first = -1;
        boolean hasExit = false;
        // a copy of the orphan's list: a view may hand out an iterator over its own buffer, which the reads
        // linkTreeSafe makes through the same view would overwrite
        var it = view().getNeighborsIterator(level, node);
        int[] out = new int[Math.max(1, it.size())];
        int outs = 0;
        while (it.hasNext()) {
            if (outs == out.length) out = Arrays.copyOf(out, 2 * outs);   // a view may report fewer than it yields
            out[outs++] = it.nextInt();
        }
        for (int i = 0; i < outs; i++) {
            int neighbor = out[i];
            if (!visited.get(neighbor)) {
                continue;
            }
            hasExit = true;
            float score = scoreProvider.diversityScoreFunctionFor(node).similarityTo(neighbor);
            if (linkTreeSafe(level, neighbor, node, score, visited, parent, first < 0, farther)) {
                linked.set(neighbor);
                if (first < 0) {
                    first = neighbor;
                }
            }
        }
        // The search's neighborhood gets its own forced link, so the orphan is also reachable from the region a search
        // for it reaches, independent of its own neighbors.
        var takers = new NodeArray(4); // grows: every node that takes an edge here gets an exit back
        int fromSearch = linkCandidates(level, node, candidates, selected, visited, parent, linked, takers, farther);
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
                                   parent, linked, takers, farther);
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
            diversity.retainDiverse(candidates, graph.getDegree(level), 0, selected);
        }
        return selected;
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
                               Farther farther) {
        int first = -1;
        for (int i = 0; i < candidates.size(); i++) {
            if (selected.get(i) && linkTreeSafe(level, candidates.getNode(i), node, candidates.getScore(i), visited,
                                                parent, first < 0, farther)) {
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
                                                 parent, true, farther)) {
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
        Bits marked = other -> other != node && visited.get(other) && (excluded == null || !excluded.get(other));
        var gs = searchers.get();   // pooled: its owner closes it
        gs.setView(view());
        gs.initializeInternal(ssp, view().entryNode(), marked);
        var accepted = Bits.intersectionOf(marked, gs.getView().liveNodes());
        for (int lvl = view().entryNode().level; lvl > level; lvl--) {
            gs.searchOneLayer(ssp, 1, Float.NEGATIVE_INFINITY, lvl, Bits.ALL);
            gs.setEntryPointsFromPreviousLayer();
        }
        // scores can be negative (DOT_PRODUCT on unnormalized vectors), so no threshold
        gs.searchOneLayer(ssp, beamWidth, Float.NEGATIVE_INFINITY, level, accepted);
        var candidates = new NodeArray(gs.approximateResults.size());
        gs.approximateResults.foreach(candidates::insertSorted);
        return candidates;
    }

    /**
     * Adds {@code from -> node} in {@code level} without removing a walk-tree edge: into a free slot, else in place
     * of the farthest non-tree neighbor that {@code node} makes redundant under the alpha rule, as diversity pruning
     * would. Only when {@code mustLink} (the node has no link yet) does it fall back to the farthest non-tree neighbor.
     * <p>
     * <b>Never hold two diversity score functions at once:</b> a build score provider may give each thread one function
     * and repoint it on the thread's next {@code diversityScoreFunctionFor} call (PQ build scores do), so a function
     * taken earlier would then score from the wrong node. {@code from}'s scores are therefore all taken first, and
     * {@code node}'s function only afterwards, in {@link #redundantFarthest}.
     */
    private boolean linkTreeSafe(int level, int from, int node, float score, AtomicFixedBitSet visited,
                                 int[] parent, boolean mustLink, Farther farther) {
        var it = view().getNeighborsIterator(level, from);
        if (it.size() < graph.getDegree(level)) {
            return edges.replaceEdge(level, from, -1, node, score);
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
        int evict = redundantFarthest(node, farther);
        if (evict < 0 && mustLink) {
            evict = fallback;
        }
        return evict >= 0 && edges.replaceEdge(level, from, evict, node, score);
    }

    /**
     * Adds {@code node -> to} in {@code level} for the unmarked {@code node}: into a free slot, else in place of the
     * farthest neighbor that {@code to} makes redundant under the alpha rule, or, when {@code mustLink}, the farthest
     * neighbor. No marked node's path runs through an unmarked node's edges, so any of them may give way; a node it
     * drops that is still unmarked is reinserted later in the same pass.
     */
    private boolean addExit(int level, int node, int to, float score, boolean mustLink, Farther farther) {
        var it = view().getNeighborsIterator(level, node);
        if (it.size() < graph.getDegree(level)) {
            return edges.replaceEdge(level, node, -1, to, score); // refuses an edge the node already has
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
        return evict >= 0 && edges.replaceEdge(level, node, evict, to, score);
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
            if (s < evictScore && addedSf.similarityTo(farther.nodes[i]) > VamanaDiversityProvider.diversityThreshold(s, alpha)) {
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
