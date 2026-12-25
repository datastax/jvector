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
package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.graph.ImmutableGraphIndex.NodeAtLevel;
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
import org.agrona.collections.Int2ObjectHashMap;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;
import java.util.BitSet;
import java.util.stream.IntStream;

/**
 * The merged base layer, by position, as the orphan repair reads and edits it. The unreached nodes come in order of
 * position, so those of an interval are repaired together, with the interval in memory: its nodes' lists, and the
 * vectors of its nodes and of all their neighbours. Only its own nodes are searched and take edges. A node that none of
 * them could link is tried again in the interval after its own, then in the one after that, and so on around the graph;
 * but if that was because none of its own interval was reached, only until one of them is, which can link the others.
 * Nothing is written: the lists that changed are left in {@link #lists} for the index writer.
 */
final class BaseRepair extends RepairGraph implements CodeScores.Codes {
    interface Loader {
        /** Reads the merged lists of interval {@code p}. */
        void lists(int p, ProvisionalInterval into) throws IOException;
    }

    /** What a list takes in {@link #lists}, its object, its place in the table and its share of empty places included. */
    private static final int LIST_OVERHEAD = 48;
    /** Unreached nodes repaired together: a few for every thread, and few enough to be far apart in an interval. */
    private static final int BATCH = 32;
    private static final long RESERVE = 1 << 20;

    private final MergeLayout layout;
    private final int entry;
    private final Interval interval;
    private final ProvisionalInterval stored;
    private final Loader loader;
    private final Workers loaders;
    private final MemoryBudget budget;
    private final BaseWalk walk;
    private final WorkingCodes working;
    private int loaded = -1, shift, spreadFrom, spreadTo;
    private long unreserved;
    /** Lists by position: those of every unreached node, and those the repair changed. */
    final Int2ObjectHashMap<int[]> lists = new Int2ObjectHashMap<>();
    /** Intervals none of whose nodes was reached when their repair was tried. */
    private final BitSet unreachedIntervals = new BitSet();
    // Codes of nodes at an end of an edge between intervals, or that will be, for when the other end's is in memory
    private final Int2ObjectHashMap<byte[]> away = new Int2ObjectHashMap<>();
    int loads, unreached;

    BaseRepair(MergeLayout layout, int entry, Interval interval, ProvisionalInterval stored, Loader loader, Workers loaders, MemoryBudget budget, BaseWalk walk, WorkingCodes working) throws IOException {
        this.layout = layout;
        this.entry = entry;
        this.interval = interval;
        this.stored = stored;
        this.loader = loader;
        this.loaders = loaders;
        this.budget = budget;
        this.walk = walk;
        this.working = working;
        // The repair follows the edges of unreached nodes wherever they are.
        for (int p = 0; p < layout.intervals; p++) {
            boolean read = false;
            for (int u = layout.start(p); u < layout.end(p); u++) {
                if (walk.visited.get(u)) continue;
                if (!read) loader.lists(p, stored);
                read = true;
                unreached++;
                setList(0, u, copy(u - layout.start(p)));
            }
        }
    }

    private int[] copy(int i) {
        int[] list = new int[stored.count(i)];
        for (int e = 0; e < list.length; e++) list[e] = stored.edge(i, e);
        return list;
    }

    private void reserve(long bytes) {
        for (; unreserved < bytes; unreserved += RESERVE) budget.reserve("the lists the orphan repair changes", RESERVE); // until the index is written
        unreserved -= bytes;
    }

    @Override
    int[] list(int level, int node) {
        int[] list = lists.get(node);
        return list != null ? list : copy(node - interval.start);
    }

    @Override
    void setList(int level, int node, int[] list) {
        if (lists.put(node, list) == null) reserve(LIST_OVERHEAD + Integer.BYTES * layout.degree);
    }

    @Override
    CodeScores.Codes codes() {
        return this;
    }

    @Override
    public byte[] array(int node) {
        int at = interval.locate(node);
        return at == Interval.ABSENT ? away.get(node) : interval.vectors(at);
    }

    @Override
    public int offset(int node) {
        int at = interval.locate(node);
        return at == Interval.ABSENT ? 0 : interval.offset(at);
    }

    /** The walk from the entry node is done; the ones from repaired nodes go over the unreached nodes' lists, all in memory. */
    @Override
    public boolean walk(int level, int start, AtomicFixedBitSet visited, int[] parent) {
        return start == entry;
    }

    @Override
    public int prepare(int level, int[] orphans, int from, int to, int most) {
        int own = layout.intervalOf(orphans[from]), p = (own + shift) % layout.intervals;
        if (from >= spreadTo || from < spreadFrom) spread(orphans, from, to, own);
        boolean alone = shift > 0 && unreachedIntervals.get(own);
        if (alone && anyReached(own)) {
            alone = false;
            p = own;
        }
        if (p != loaded) {
            try {
                interval.load(p, null, loaders);
                loader.lists(p, stored);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            loaded = p;
            loads++;
        }
        return alone ? 1 : Math.min(Math.min(most, BATCH), spreadTo - from);
    }

    /** Orders the interval's orphans, which are next to each other, so that every batch of them reaches across the interval. */
    private void spread(int[] orphans, int from, int to, int own) {
        int end = from + 1;
        while (end < to && layout.intervalOf(orphans[end]) == own) end++;
        int n = end - from, batches = (n + BATCH - 1) / BATCH, at = from;
        int[] sorted = Arrays.copyOfRange(orphans, from, end);
        for (int b = 0; b < batches; b++) for (int i = b; i < n; i += batches) orphans[at++] = sorted[i];
        spreadFrom = from;
        spreadTo = end;
    }

    /** In one interval, most of a batch would search again. */
    @Override
    public boolean searchesAgainInNextBatch() {
        return true;
    }

    private boolean anyReached(int p) {
        for (int u = layout.start(p); u < layout.end(p); u++) if (walk.visited.get(u)) return true;
        return false;
    }

    @Override
    public boolean isAtHand(int level, int node) {
        return node >= interval.start && node < interval.end;
    }

    /**
     * The nearest of a sample of the interval's reached nodes, half of them from around the node's place in the order.
     * It stands in for the descent through the layers above, which leads to nodes that are not in memory.
     */
    @Override
    public NodeAtLevel searchEntry(int level, int node) {
        int size = interval.end - interval.start, best = -1, sample = 256;
        var score = new CodeScores(working, this).scoreFunctionFor(node);
        float bestScore = Float.NEGATIVE_INFINITY;
        int near = isAtHand(level, node) ? node - sample / 2 : interval.start;
        for (int i = 0; i < 2 * sample; i++) {
            int u = i < sample ? near + i : interval.start + (int) ((long) size * (i - sample) / sample);
            if (!isAtHand(level, u) || !walk.visited.get(u)) continue;
            float s = score.similarityTo(u);
            if (s > bestScore) {
                best = u;
                bestScore = s;
            }
        }
        for (int u = interval.start; best < 0 && u < interval.end; u++) if (walk.visited.get(u)) best = u;
        return new NodeAtLevel(0, best < 0 ? interval.start : best);
    }

    @Override
    public void setAside(int level, int node) {
        int own = layout.intervalOf(node);
        if (loaded == own) unreachedIntervals.set(own, !anyReached(own));
        keepCode(node);
    }

    @Override
    void linked(int level, int from, int to) {
        if (layout.intervalOf(from) != layout.intervalOf(to)) keepCode(to);
    }

    private void keepCode(int node) {
        if (away.containsKey(node)) return;
        reserve(LIST_OVERHEAD + layout.codeBytes);
        int at = offset(node);
        away.put(node, Arrays.copyOfRange(array(node), at, at + layout.codeBytes));
    }

    @Override
    public boolean widen(int level) {
        spreadTo = 0;
        return ++shift < layout.intervals;
    }

    @Override public int getIdUpperBound() { return layout.nodes; }
    @Override public int getMaxLevel() { return 0; }
    @Override public NodeAtLevel entryNode() { return new NodeAtLevel(0, entry); }
    @Override public int getDegree(int level) { return layout.degree; }
    @Override public int maxDegree() { return layout.degree; }
    @Override public NodesIterator getNodes(int level) {
        return NodesIterator.fromPrimitiveIterator(IntStream.range(0, layout.nodes).iterator(), layout.nodes);
    }
}
