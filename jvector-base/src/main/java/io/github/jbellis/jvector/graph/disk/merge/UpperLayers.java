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

import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.BitSet;
import java.util.concurrent.ForkJoinPool;

/**
 * Merges the layers above the base layer. A node keeps the layers its source gave it. Each layer is merged like the
 * base layer, by {@link TilePruner} and then {@link Reconciler}, except that it is small enough, a few per cent of the
 * nodes for the first and far fewer above, to be one {@link Interval} in memory. The scan of the base layer leaves
 * the codes of these nodes here, so nothing is read for them. Their one copy is put in the order of the first layer to
 * merge that, which is therefore the last.
 */
final class UpperLayers {
    /** One merged layer. */
    static final class Layer {
        final int degree;
        /** The layer's nodes, ascending: their ids, and once all layers are merged their ordinals in the output. */
        final int[] ids;
        /** Per node, in the order of {@link #ids}: its degree, and its neighbours, named as in {@link #ids}. */
        final int[] counts, edges;

        Layer(int[] ids, int degree) {
            this.ids = ids;
            this.degree = degree;
            counts = new int[ids.length];
            edges = new int[Math.multiplyExact(ids.length, degree)];
        }

        boolean contains(int id) {
            return Arrays.binarySearch(ids, id) >= 0;
        }

        /** Puts the nodes in ascending order again, after they were renamed. */
        void sort() {
            boolean sorted = true;
            for (int i = 1; i < ids.length && sorted; i++) sorted = ids[i - 1] < ids[i];
            if (sorted) return;
            long[] order = new long[ids.length];
            for (int i = 0; i < order.length; i++) order[i] = (long) ids[i] << 32 | i;
            Arrays.sort(order);
            int[] oldCounts = counts.clone(), oldEdges = edges.clone();
            for (int i = 0; i < order.length; i++) {
                int from = (int) order[i];
                ids[i] = (int) (order[i] >>> 32);
                counts[i] = oldCounts[from];
                System.arraycopy(oldEdges, from * degree, edges, i * degree, degree);
            }
        }
    }

    private static final long SORT_BYTES = 8 << 20;

    private final MergeSources sources;
    private final Selection selection;
    private final Probes probesOf;
    private final int codeBytes, probes;
    // Every node above the base layer, ascending, with its vector, key and next nearest cells
    private final BitSet members;
    private final int[] ids, near;
    private final int[] maxLevels; // by output
    private int[] ordinals; // in the output, by index into ids
    private byte[] codes;
    private final long[] keys;
    private int[] firstNodeAt, firstPositionOf; // the first layer's order, which the codes are left in

    UpperLayers(MergeSources sources, Selection selection, Probes probesOf, MergeLayout layout) {
        this.sources = sources;
        this.selection = selection;
        this.probesOf = probesOf;
        codeBytes = layout.codeBytes;
        probes = layout.probes;
        int level = 0;
        for (var g : sources.graphs) level = Math.max(level, g.getMaxLevel());
        maxLevels = new int[selection.outputs];
        for (; level > 0; level--) {
            for (int id : idsOf(level)) maxLevels[selection.output(id)] = Math.max(maxLevels[selection.output(id)], level);
        }
        ids = idsOf(1);
        members = new BitSet(selection.ids);
        for (int id : ids) members.set(id);
        codes = new byte[Math.multiplyExact(ids.length, codeBytes)];
        near = new int[ids.length * (probes - 1)];
        keys = new long[ids.length];
    }

    /** What the nodes above the base layer take until they are merged. */
    static long keptBytes(MemoryPlan.Graphs g, MergeLayout layout) {
        long n = g.layerNodes.length == 0 ? 0 : g.layerNodes[0];
        return n * (layout.codeBytes + Long.BYTES + (long) Integer.BYTES * (layout.probes + 1)) + g.ids / 8;
    }

    /** What the merged layers take. */
    static long mergedBytes(MemoryPlan.Graphs g) {
        long bytes = 0;
        for (int l = 0; l < g.layerNodes.length; l++) bytes += (long) g.layerNodes[l] * Integer.BYTES * (2 + g.layerDegrees[l]);
        return bytes;
    }

    /** What merging takes besides, without its sorters and what they sort. The first layer, merged last, needs the most. */
    private static long scratchBytes(MemoryPlan.Graphs g, MergeLayout layout, MergeOptions o) {
        if (g.layerNodes.length == 0) return 0;
        long n = g.layerNodes[0], degree = g.layerDegrees[0];
        int most = java.util.Arrays.stream(g.layerDegrees).max().getAsInt();
        var layer = new MergeLayout((int) n, most, layout.codeBytes, (int) n, 0, layout.probes);
        // The sort by position and its two maps; an interval without its vectors; its provisional edges
        return n * (24 + 2 * Integer.BYTES + Integer.BYTES * (degree + layout.probes) + Integer.BYTES * (1 + degree) + 1) + UpperRepair.bytes((int) n)
               + (TilePruner.bytes(layer, o) + Reconciler.bytes(layer, o)) * o.threads;
    }

    /** What merging takes in all besides the kept and the merged. The new edges are not known before; this many were never seen. */
    static long workBytes(MemoryPlan.Graphs g, MergeLayout layout, MergeOptions o) {
        long n = g.layerNodes.length == 0 ? 0 : g.layerNodes[0];
        return scratchBytes(g, layout, o) + 2 * SORT_BYTES + n * 24 * MergeLayout.LINK_BYTES + (1 << 20);
    }

    /** The highest layer that keeps a node of {@code output}. */
    int maxLevel(int output) {
        return maxLevels[output];
    }

    /** Where searches start: the entry node of the source with the most layers, or if it is left out, another of the highest layer. */
    int entry(int output) {
        for (int s = 0; s < sources.count; s++) {
            var graph = sources.graphs[s];
            if (graph.getMaxLevel() != maxLevels[output]) continue;
            try (var view = graph.getView()) {
                int id = selection.id(sources.base(s) + view.entryNode().node, output);
                if (id >= 0) return id;
            } catch (IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        }
        for (int id : idsOf(maxLevels[output])) if (selection.output(id) == output) return id;
        throw new IllegalStateException("no node in layer " + maxLevels[output]);
    }

    /** The ids of a layer's nodes that are merged, ascending. */
    private int[] idsOf(int level) {
        int n = 0;
        for (var g : sources.graphs) if (level <= g.getMaxLevel()) n += g.size(level);
        int[] all = new int[n]; // or more, if nodes go into several outputs
        int at = 0;
        for (int s = 0; s < sources.count; s++) {
            if (level > sources.graphs[s].getMaxLevel()) continue;
            for (var it = sources.graphs[s].getNodes(level); it.hasNext(); ) {
                int place = it.nextInt() + sources.base(s);
                for (int o = 0; o < selection.outputs; o++) {
                    int id = selection.id(place, o);
                    if (id < 0) continue;
                    if (at == all.length) all = Arrays.copyOf(all, 2 * at);
                    all[at++] = id;
                }
            }
        }
        if (at < all.length) all = Arrays.copyOf(all, at);
        Arrays.sort(all);
        return all;
    }

    /** Once the scan is done: the ordinals of these layers' nodes in their outputs, by which {@link #merge} then names them. */
    void rename(int[] positionOf, int[] ordinalAt, int[] ordinalStarts) {
        ordinals = new int[ids.length];
        for (int i = 0; i < ids.length; i++) ordinals[i] = ordinalAt[positionOf[ids[i]]] - ordinalStarts[selection.output(ids[i])];
    }

    private int ordinal(int id) {
        return ordinals[Arrays.binarySearch(ids, id)];
    }

    boolean contains(int id) {
        return members.get(id);
    }

    /** Keeps what the scan found for a node of these layers; safe to call from several threads. */
    void keep(int id, long key, byte[] record, int codeAt, int nearAt) {
        int i = Arrays.binarySearch(ids, id);
        keys[i] = key;
        System.arraycopy(record, codeAt, codes, i * codeBytes, codeBytes);
        MergeLayout.getInts(record, nearAt, near, i * (probes - 1), probes - 1);
    }

    /** Once the scan is done: see {@link WorkingCodes#adjust}. */
    void adjust(WorkingCodes working) {
        for (int i = 0; i < ids.length; i++) working.adjust(codes, i * codeBytes);
    }

    /** Merges every layer; layer L of an output is at its index L - 1. The vectors are released. */
    Layer[][] merge(MemoryPlan.Graphs graphs, MergeLayout base, MergeOptions options, EdgeRule rule, int cells, Path dir, Disk disk, Workers workers, Workers sorters, ForkJoinPool pool, MemoryBudget budget) throws IOException {
        var layers = new Layer[selection.outputs][];
        for (int o = 0; o < layers.length; o++) layers[o] = new Layer[maxLevels[o]];
        try (var lease = budget.reserve("the upper layers' merge", scratchBytes(graphs, base, options))) {
            for (int level = Arrays.stream(maxLevels).max().getAsInt(); level >= 1; level--) {
                var layer = merge(level, options, rule, cells, dir, disk, workers, sorters, budget);
                for (int o = 0; o < layers.length; o++) if (level <= maxLevels[o]) layers[o][level - 1] = layers.length == 1 ? layer : of(layer, o);
            }
            for (int o = 0, first = 0; options.reconnect && o < layers.length; o++) {
                if (layers[o].length == 0) continue;
                int[] own = layers[o][0].ids;
                int[] nodeAt = firstNodeAt, positionOf = firstPositionOf;
                if (layers.length > 1) { // its nodes are together in the order of all
                    nodeAt = new int[own.length];
                    positionOf = new int[own.length];
                    for (int i = 0; i < own.length; i++) {
                        positionOf[i] = firstPositionOf[Arrays.binarySearch(ids, own[i])] - first;
                        nodeAt[positionOf[i]] = i;
                    }
                }
                new UpperRepair(layers[o], own, nodeAt, positionOf, codes, first * codeBytes, codeBytes, entry(o)).run(rule, pool);
                first += own.length;
            }
        } catch (IOException | RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException(e);
        }
        codes = null;
        for (var ofOutput : layers) {
            for (var layer : ofOutput) {
                for (int i = 0; i < layer.ids.length; i++) {
                    layer.ids[i] = ordinal(layer.ids[i]);
                    for (int e = i * layer.degree; e < i * layer.degree + layer.counts[i]; e++) layer.edges[e] = ordinal(layer.edges[e]);
                }
                layer.sort(); // chosen ordinals may be in another order
            }
        }
        return layers;
    }

    /** The part of a layer that is of {@code output}, which no edge leaves. */
    private Layer of(Layer all, int output) {
        int n = 0;
        for (int id : all.ids) if (selection.output(id) == output) n++;
        var part = new Layer(new int[n], all.degree);
        for (int i = 0, at = 0; i < all.ids.length; i++) {
            if (selection.output(all.ids[i]) != output) continue;
            part.ids[at] = all.ids[i];
            part.counts[at] = all.counts[i];
            System.arraycopy(all.edges, i * all.degree, part.edges, at++ * all.degree, all.degree);
        }
        return part;
    }

    /** Moves the code at {@code from[i]} to place i, for all, following each cycle of moves with one code set aside. */
    static void permute(byte[] codes, int codeBytes, int[] from) {
        byte[] aside = new byte[codeBytes];
        var done = new BitSet(from.length);
        for (int first = done.nextClearBit(0); first < from.length; first = done.nextClearBit(first)) {
            System.arraycopy(codes, first * codeBytes, aside, 0, codeBytes);
            int to = first;
            for (; from[to] != first; to = from[to]) {
                System.arraycopy(codes, from[to] * codeBytes, codes, to * codeBytes, codeBytes);
                done.set(to);
            }
            System.arraycopy(aside, 0, codes, to * codeBytes, codeBytes);
            done.set(to);
        }
    }

    private Layer merge(int level, MergeOptions options, EdgeRule rule, int cellCount, Path dir, Disk disk, Workers workers, Workers sorters, MemoryBudget budget) throws IOException {
        int[] nodes = idsOf(level);
        int n = nodes.length, degree = 0;
        for (var g : sources.graphs) if (level <= g.getMaxLevel()) degree = Math.max(degree, g.getDegree(level));
        int[] sizes = new int[selection.outputs];
        for (int id : nodes) sizes[selection.output(id)]++;
        // A small layer is one cell for each output, so that each node is compared with all of the other sources'.
        boolean whole = Arrays.stream(sizes).max().getAsInt() <= options.wholeLayerNodes;
        var order = new ParallelSort(n, sorters);
        for (int i = 0; i < n; i++) {
            order.keys[i] = whole ? Clusters.key(Cells.group(selection.output(nodes[i]), sources.source(selection.place(nodes[i])), sources.count)) | i : keys[Arrays.binarySearch(ids, nodes[i])];
        }
        var cells = new Cells(order.keys, n, selection.outputs * (whole ? 1 : cellCount), sources.count);
        int[] nodeAt = new int[n], positionOf = new int[n]; // of indexes into nodes
        order.sort(n);
        order.forEach((position, i) -> {
            nodeAt[position] = i;
            positionOf[i] = position;
        });

        var layout = new MergeLayout(n, degree, codeBytes, n, 0, probes);
        boolean last = level == 1; // whose nodes are all that are kept, in the same order
        if (last) {
            permute(codes, codeBytes, nodeAt);
            firstNodeAt = nodeAt;
            firstPositionOf = positionOf;
        }
        var interval = new Interval(layout, last ? codes : new byte[Math.multiplyExact(n, codeBytes)]);
        workers.forEachBlock(0, n, 1024, w -> new Views(), (views, from, to) -> {
            for (int position = from; position < to; position++) {
                int id = nodes[nodeAt[position]], output = selection.output(id), place = selection.place(id), s = sources.source(place), base = sources.base(s), kept = Arrays.binarySearch(ids, id);
                int count = 0, left = 0;
                for (var it = views.of[s].getNeighborsIterator(level, place - base); it.hasNext(); ) {
                    int target = selection.id(it.nextInt() + base, output), neighbor = target < 0 ? -1 : Arrays.binarySearch(nodes, target);
                    if (neighbor < 0) left++;
                    else interval.adjacency[position * layout.degree + count++] = positionOf[neighbor];
                }
                interval.meta[position] = Interval.meta(s, selection.isThinned(output, s, left, count), count);
                if (!last) System.arraycopy(codes, kept * codeBytes, interval.codes, position * codeBytes, codeBytes);
                if (whole) Arrays.fill(interval.near, position * (probes - 1), (position + 1) * (probes - 1), -1);
                else System.arraycopy(near, kept * (probes - 1), interval.near, position * (probes - 1), probes - 1);
            }
        });

        var merged = new Layer(nodes, degree);
        var provisional = new ProvisionalInterval(layout);
        try (var links = new ExternalSorter(dir, "layer" + level + "-link", MergeLayout.LINK_BYTES, SORT_BYTES, sorters, disk, budget);
             var offers = links.new Segments()) {
            var pruners = new TilePruner[options.threads];
            workers.forEachBlock(0, n, options.tileNodes, w -> pruners[w] = new TilePruner(layout, options, cells, whole ? 1 : cellCount, probesOf, rule, links, null),
                    (pruner, from, to) -> pruner.prune(interval, from, to, provisional));
            for (var p : pruners) if (p != null) p.flush();
            links.finish();
            offers.load(0, (long) n << 32);
            workers.forEachBlock(0, n, 256, w -> new Reconciler(layout, options, rule), (r, from, to) -> {
                var inside = offers.cursor((long) from << 32, (long) to << 32);
                for (int position = from; position < to; position++) {
                    int i = nodeAt[position], count = r.reconcile(interval, provisional, position, inside);
                    merged.counts[i] = count;
                    for (int e = 0; e < count; e++) merged.edges[i * layout.degree + e] = nodes[nodeAt[r.edges[e]]];
                }
            });
        }
        return merged;
    }

    /** One worker's views of the sources. Upper layers are in memory, so there is nothing to close. */
    private final class Views {
        final OnDiskGraphIndex.View[] of = new OnDiskGraphIndex.View[sources.count];

        Views() {
            for (int s = 0; s < of.length; s++) of[s] = sources.graphs[s].getView();
        }
    }
}
