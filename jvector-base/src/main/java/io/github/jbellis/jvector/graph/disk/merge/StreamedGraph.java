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

import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import org.agrona.collections.Int2ObjectHashMap;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Presents the merged graph, its base layer sorted by id on disk and the layers above in memory, so that JVector's parallel index writer
 * can write it without the base layer ever being in memory. Each view reads ahead from the node last asked for, so a view should
 * be asked for nodes in order. The writer opens a view for every task and closes them all at its end, so what is read ahead
 * belongs to the thread, not the view: a thread uses one view at a time.
 */
final class StreamedGraph implements ImmutableGraphIndex {
    static final int WINDOW = 4096;

    /** What one thread's read-ahead holds at most. */
    static long windowBytes(MergeLayout layout, int runs) {
        return (long) WINDOW * layout.finalBytes + runs * 2L * (Disk.PAGE + layout.finalBytes);
    }

    private final MergeLayout layout;
    private final int start, bound, nodes; // where the output's ordinals begin among those of all outputs, by which its edges are stored; how many there are; and how many nodes
    private final int[] placeOf; // by ordinal among those of all outputs, -1 at gaps; null if there are none
    private final int dimension, entry;
    private final VectorSimilarityFunction similarity;
    private final ExternalSorter adjacency;
    private final UpperLayers.Layer[] upper;
    private final Int2ObjectHashMap<int[]> changed; // base-layer lists, by id, that replace the sorted ones

    StreamedGraph(MergeLayout layout, int start, int bound, int nodes, int[] placeOf, int dimension, int entry, VectorSimilarityFunction similarity, ExternalSorter adjacency, UpperLayers.Layer[] upper, Int2ObjectHashMap<int[]> changed) {
        this.layout = layout;
        this.start = start;
        this.bound = bound;
        this.nodes = nodes;
        this.placeOf = placeOf;
        this.dimension = dimension;
        this.entry = entry;
        this.similarity = similarity;
        this.adjacency = adjacency;
        this.upper = upper;
        this.changed = changed;
    }

    private final List<ExternalSorter.Segments> opened = new ArrayList<>();
    private final ThreadLocal<ExternalSorter.Segments> readAhead = ThreadLocal.withInitial(this::open);

    private ExternalSorter.Segments open() {
        var segments = adjacency.new Segments();
        synchronized (opened) {
            opened.add(segments);
        }
        return segments;
    }

    private boolean isGap(int ordinal) {
        return placeOf != null && placeOf[start + ordinal] < 0;
    }

    /** The graph's ordinals are the output's already; this tells the writer where the gaps are. */
    OrdinalMapper ordinals() {
        return new OrdinalMapper() {
            @Override public int maxOrdinal() { return bound - 1; }
            @Override public int oldToNew(int ordinal) { return ordinal; }
            @Override public int newToOld(int ordinal) { return isGap(ordinal) ? OMITTED : ordinal; }
        };
    }

    private final class StreamedView implements View {
        private ExternalSorter.Segments segments; // the thread's, from the first base-layer node asked for
        private ExternalSorter.Cursor cursor;
        private final int[] neighbors = new int[layout.degree];
        private int next = -1;

        @Override
        public NodesIterator getNeighborsIterator(int level, int node) {
            if (level > 0) {
                var layer = upper[level - 1];
                int i = Arrays.binarySearch(layer.ids, node);
                return new NodesIterator.ArrayNodesIterator(Arrays.copyOfRange(layer.edges, i * layer.degree, i * layer.degree + layer.counts[i]));
            }
            if (cursor != null && node > next && next >= 0) while (cursor.hasNext() && cursor.key() < start + node) cursor.advance(); // over gaps
            if (cursor == null || node < next || !cursor.hasNext()) {
                int from = start + node, end = start + (int) Math.min(bound, (long) node + WINDOW);
                segments = readAhead.get();
                try {
                    segments.load(from, end);
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
                cursor = segments.cursor(from, end);
            }
            if (!cursor.hasNext() || cursor.key() != start + node) throw new IllegalStateException("no edges for node " + node);
            int at = cursor.offset(), n = MergeLayout.getInt(segments.data(), at + MergeLayout.FINAL_DEGREE);
            MergeLayout.getInts(segments.data(), at + MergeLayout.FINAL_ADJACENCY, neighbors, 0, n);
            cursor.advance();
            next = node + 1;
            int[] list = changed.isEmpty() ? null : changed.get(start + node);
            if (list != null) System.arraycopy(list, 0, neighbors, 0, n = list.length);
            for (int i = 0; i < n; i++) neighbors[i] -= start;
            return new NodesIterator.ArrayNodesIterator(neighbors, n);
        }

        @Override public void processNeighbors(int level, int node, ScoreFunction f, IntMarker visited, NeighborProcessor p) {
            throw new UnsupportedOperationException();
        }
        @Override public int size() { return nodes; }
        @Override public NodeAtLevel entryNode() { return new NodeAtLevel(upper.length, entry); }
        @Override public Bits liveNodes() { return Bits.ALL; }
        @Override public boolean contains(int level, int node) {
            return level == 0 ? node >= 0 && node < bound && !isGap(node) : level <= upper.length && upper[level - 1].contains(node);
        }
        @Override public void close() { }
    }

    @Override public View getView() { return new StreamedView(); }
    @Override public NodesIterator getNodes(int level) {
        if (level == 0) throw new UnsupportedOperationException();
        return new NodesIterator.ArrayNodesIterator(upper[level - 1].ids);
    }
    @Override public int maxDegree() { return maxDegrees().stream().mapToInt(d -> d).max().getAsInt(); }
    @Override public List<Integer> maxDegrees() {
        return IntStream.rangeClosed(0, upper.length).mapToObj(this::getDegree).collect(Collectors.toList());
    }
    @Override public int getDimension() { return dimension; }
    @Override public VectorSimilarityFunction similarityFunction() { return similarity; }
    @Override public int getIdUpperBound() { return bound; }
    @Override public boolean isHierarchical() { return upper.length > 0; }
    @Override public int getMaxLevel() { return upper.length; }
    @Override public int getDegree(int level) { return level == 0 ? layout.degree : upper[level - 1].degree; }
    @Override public double getAverageDegree(int level) { throw new UnsupportedOperationException(); }
    @Override public int size(int level) { return level == 0 ? nodes : upper[level - 1].ids.length; }
    @Override public long ramBytesUsed() { return 0; }
    /** Gives back what the threads read ahead; none may still use a view. */
    @Override
    public void close() {
        synchronized (opened) {
            for (var s : opened) s.close();
        }
    }
}
