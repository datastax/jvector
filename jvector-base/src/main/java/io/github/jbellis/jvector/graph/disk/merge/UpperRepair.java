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

import io.github.jbellis.jvector.graph.ImmutableGraphIndex.NodeAtLevel;
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;

import java.util.Arrays;
import java.util.concurrent.ForkJoinPool;

/**
 * The merged layers above the base layer as the orphan repair reads and edits them. They are in memory, so the repair is
 * the graph builder's as it is. Here a node is its place in the first layer's order by position, which its code has in
 * {@code codes}, and layer L is level L - 1.
 */
final class UpperRepair extends RepairGraph implements CodeScores.Codes {
    private final UpperLayers.Layer[] layers;
    private final int[] ids, nodeAt, positionOf; // ids of the first layer, ascending, and the maps between them and places
    private final byte[] codes;
    private final int codesFrom, codeBytes;
    private final NodeAtLevel entry;

    /**
     * @param codes the nodes' in order of their places, from {@code codesFrom}
     * @param entry the id of the merged graph's entry node, which is in every layer
     */
    UpperRepair(UpperLayers.Layer[] layers, int[] ids, int[] nodeAt, int[] positionOf, byte[] codes, int codesFrom, int codeBytes, int entry) {
        this.layers = layers;
        this.ids = ids;
        this.nodeAt = nodeAt;
        this.positionOf = positionOf;
        this.codes = codes;
        this.codesFrom = codesFrom;
        this.codeBytes = codeBytes;
        this.entry = new NodeAtLevel(layers.length - 1, place(entry));
    }

    static long bytes(int nodes) {
        return nodes * 4L + nodes / 2;
    }

    private int place(int id) {
        return positionOf[Arrays.binarySearch(ids, id)];
    }

    void run(EdgeRule rule, ForkJoinPool pool) throws Exception {
        repair(rule, pool, new AtomicFixedBitSet(ids.length), new int[ids.length]);
    }

    /** Where {@code node}'s list is in its layer. */
    private int index(int level, int node) {
        return level == 0 ? nodeAt[node] : Arrays.binarySearch(layers[level].ids, ids[nodeAt[node]]);
    }

    @Override
    int[] list(int level, int node) {
        var layer = layers[level];
        int i = index(level, node);
        int[] list = new int[layer.counts[i]];
        for (int e = 0; e < list.length; e++) list[e] = place(layer.edges[i * layer.degree + e]);
        return list;
    }

    @Override
    void setList(int level, int node, int[] list) {
        var layer = layers[level];
        int i = index(level, node);
        layer.counts[i] = list.length;
        for (int e = 0; e < list.length; e++) layer.edges[i * layer.degree + e] = ids[nodeAt[list[e]]];
    }

    @Override CodeScores.Codes codes() { return this; }
    @Override public byte[] array(int node) { return codes; }
    @Override public int offset(int node) { return codesFrom + node * codeBytes; }
    @Override public int getIdUpperBound() { return ids.length; }
    @Override public int getMaxLevel() { return layers.length - 1; }
    @Override public NodeAtLevel entryNode() { return entry; }
    @Override public int getDegree(int level) { return layers[level].degree; }
    @Override public int maxDegree() { return Arrays.stream(layers).mapToInt(l -> l.degree).max().getAsInt(); }
    @Override public NodesIterator getNodes(int level) {
        int[] nodes = new int[layers[level].ids.length];
        for (int i = 0; i < nodes.length; i++) nodes[i] = level == 0 ? i : place(layers[level].ids[i]);
        return new NodesIterator.ArrayNodesIterator(nodes);
    }
}
