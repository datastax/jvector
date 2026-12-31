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

import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/**
 * Phase 0, second step: streams the graphs' base layers once, coding the vector of every node that is merged. Each worker reads a
 * block of consecutive nodes, converts them, finds their nearest cells, and writes vectors, edges and cells as one block
 * of the scan file, which is in id order. The nodes' cells then give every node its position, by a
 * counting sort that needs no memory but the two maps it fills. The merge does not look at
 * a full-precision vector again until it writes the output.
 */
final class SourceScan {
    /** Nodes per block; a power of two times a page's worth, so blocks of 4-byte-aligned records are page-aligned. */
    static final int BLOCK = 1024;

    /** By id the node's position, or -1 if it is not merged; by position the node's ordinal in its output plus the output's start. */
    final int[] positionOf;
    int[] ordinalAt;
    Cells cells;
    /** By id, the nodes that are merged; null if all are. */
    final FixedBitSet merged;
    /** The first position of each output's nodes, which are together; then the number of nodes. */
    int[] outputStarts;
    /** By output, the node nearest to the mean of all vectors: where searches of the merged graph start. */
    private final int[] central;
    private final float[] centralDistance;
    /** The largest {@link WorkingCodes#extent} of any vector. */
    float extent;

    int central(int output) {
        return central[output];
    }

    private synchronized void central(int[] ids, float[] distances, float extent) {
        this.extent = Math.max(this.extent, extent);
        for (int o = 0; o < ids.length; o++) {
            if (distances[o] < centralDistance[o] || (distances[o] == centralDistance[o] && ids[o] < central[o])) {
                central[o] = ids[o];
                centralDistance[o] = distances[o];
            }
        }
    }

    private SourceScan(Selection selection) {
        positionOf = new int[selection.ids];
        merged = selection.all ? null : new FixedBitSet(selection.ids);
        central = new int[selection.outputs];
        centralDistance = new float[selection.outputs];
        Arrays.fill(centralDistance, Float.MAX_VALUE);
    }

    static SourceScan run(MergeSources sources, Selection selection, Training training, MergeLayout layout, UpperLayers upper, Path file, Disk disk, Workers workers) throws IOException {
        var scan = new SourceScan(selection);
        int[] keys = scan.positionOf; // the output, then the group, until every node has one
        int clusters = training.clusters.count;
        var codes = training.codes;
        var placing = codes.placing();
        boolean placedAsCoded = placing == codes;
        try (FileChannel ch = Disk.create(file)) {
            workers.forEachBlock(0, layout.ids, BLOCK, w -> new Scratch(sources, selection.outputs, training, layout), (s, from, to) -> {
                float extent = 0;
                Arrays.fill(s.nearestDistances, Float.MAX_VALUE);
                boolean partial = false;
                for (int id = from; id < to; id++) {
                    int at = (id - from) * layout.scanBytes;
                    int place = selection.place(id), output = selection.output(id);
                    if (output < 0 || !selection.all && !s.reader.exists(place)) {
                        keys[id] = -1;
                        partial = true;
                        continue;
                    }
                    keys[id] = output;
                    s.reader.vector(place, s.vector);
                    codes.encode(s.vector, s.records, at);
                    extent = Math.max(extent, codes.extent(s.vector));
                    if (!placedAsCoded) placing.encode(s.vector, s.placed, (id - from) * layout.codeBytes);
                    int degree = s.reader.neighbors(place, s.neighbors);
                    MergeLayout.putInt(s.records, at + layout.scanDegree, degree);
                    MergeLayout.putInts(s.records, at + layout.scanDegree + Integer.BYTES, s.neighbors, 0, degree);
                    float distance = codes.distanceToMean(s.records, at);
                    if (distance < s.nearestDistances[output]) {
                        s.nearestDistances[output] = distance;
                        s.nearest[output] = id;
                    }
                }
                for (int first = from; first < to; first += Clusters.BATCH) {
                    int n = Math.min(Clusters.BATCH, to - first);
                    if (partial && none(keys, first, first + n)) continue;
                    // A node left out is looked up with the others, by whatever its record held before, and ignored.
                    if (placedAsCoded) training.clusters.nearest(s.records, layout.scanBytes, first - from, n, s.cells);
                    else training.clusters.nearest(s.placed, layout.codeBytes, first - from, n, s.cells);
                    for (int i = 0; i < n; i++) {
                        int id = first + i, mine = i * layout.probes;
                        if (keys[id] < 0) continue;
                        int firstCell = keys[id] * clusters; // of the output's own
                        for (int p = mine; p < mine + layout.probes; p++) if (s.cells.cells[p] >= 0) s.cells.cells[p] += firstCell;
                        keys[id] = Cells.group(s.cells.cells[mine], sources.source(selection.place(id)), sources.count);
                        MergeLayout.putInts(s.records, (id - from) * layout.scanBytes + layout.scanNear, s.cells.cells, mine + 1, layout.probes - 1);
                    }
                }
                for (int id = from; id < to; id++) {
                    int at = (id - from) * layout.scanBytes;
                    if (keys[id] >= 0 && upper.contains(id)) upper.keep(id, Clusters.key(keys[id]), s.records, at, at + layout.scanNear);
                }
                scan.central(s.nearest, s.nearestDistances, extent);
                disk.write(ch, (long) from * layout.scanBytes, s.records, 0, (to - from) * layout.scanBytes);
            });
        }
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
            ch.truncate((long) layout.ids * layout.scanBytes);
        }
        scan.order(clusters, sources.count, selection.outputs, workers);
        return scan;
    }

    private static boolean none(int[] keys, int from, int to) {
        for (int id = from; id < to; id++) if (keys[id] >= 0) return false;
        return true;
    }

    /** The number of nodes that are merged. */
    int nodes() {
        return ordinalAt.length;
    }

    /**
     * Replaces the keys in {@link #positionOf} by the nodes' ranks: by key, and by id among equal keys. A key's cell is of
     * one output, so each output's nodes are together; and in {@link #ordinalAt} they have the same range, by id.
     */
    private void order(int clusters, int sources, int outputs, Workers workers) throws IOException {
        int ids = positionOf.length, slices = workers.threads, perOutput = Math.multiplyExact(clusters, sources), groups = Math.multiplyExact(perOutput, outputs);
        int[][] at = new int[slices][groups]; // first how many nodes of a slice have a key, then where its next one goes
        int[][] ordinals = new int[slices][outputs]; // the same, for the ordinals
        workers.forEachBlock(0, slices, 1, w -> null, (none, slice, end) -> {
            int[] counts = at[slice];
            for (int id = sliceStart(ids, slice, slices), to = sliceStart(ids, end, slices); id < to; id++) {
                if (positionOf[id] >= 0) counts[positionOf[id]]++;
            }
        });
        int[] starts = new int[groups + 1];
        outputStarts = new int[outputs + 1];
        int position = 0;
        for (int output = 0; output < outputs; output++) {
            outputStarts[output] = position;
            for (int key = output * perOutput; key < (output + 1) * perOutput; key++) {
                starts[key] = position;
                for (int slice = 0; slice < slices; slice++) {
                    int count = at[slice][key];
                    at[slice][key] = position;
                    ordinals[slice][output] += count;
                    position += count;
                }
            }
            int next = outputStarts[output];
            for (int[] o : ordinals) {
                int count = o[output];
                o[output] = next;
                next += count;
            }
        }
        outputStarts[outputs] = starts[groups] = position;
        ordinalAt = new int[position];
        cells = new Cells(starts, sources);
        workers.forEachBlock(0, slices, 1, w -> null, (none, slice, end) -> {
            int[] next = at[slice], ordinal = ordinals[slice];
            for (int id = sliceStart(ids, slice, slices), to = sliceStart(ids, end, slices); id < to; id++) {
                int key = positionOf[id];
                if (key < 0) continue;
                int rank = next[key]++;
                positionOf[id] = rank;
                ordinalAt[rank] = ordinal[key / perOutput]++;
            }
        });
        if (merged != null) for (int id = 0; id < ids; id++) if (positionOf[id] >= 0) merged.set(id);
    }

    private static int sliceStart(int nodes, int slice, int slices) {
        return (int) ((long) nodes * slice / slices);
    }

    /** What the scan holds, besides the maps by position and by id. */
    static long bytes(MemoryPlan.Graphs g, MergeLayout layout, MergeOptions o) {
        long perThread = BLOCK * (layout.scanBytes + layout.codeBytes + g.windowBytes) + Clusters.BATCH * 64L * 8;
        return (perThread + (long) g.sources * g.outputs * o.cells(g.typicalNodes) * Integer.BYTES) * o.scanThreads;
    }

    private static final class Scratch {
        final MergeSources.Reader reader;
        final VectorFloat<?> vector;
        final Clusters.Scratch cells;
        final byte[] records;
        final byte[] placed; // the codes the vectors are clustered by, if they are others
        final int[] neighbors, nearest; // the latter by output
        final float[] nearestDistances;

        Scratch(MergeSources sources, int outputs, Training training, MergeLayout layout) {
            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            reader = sources.reader();
            reader.window(BLOCK);
            vector = vts.createFloatVector(sources.dimension);
            records = new byte[BLOCK * layout.scanBytes];
            placed = training.codes.placing() == training.codes ? null : new byte[BLOCK * layout.codeBytes];
            cells = new Clusters.Scratch(training.codes.placing(), layout.probes);
            neighbors = new int[layout.degree];
            nearest = new int[outputs];
            nearestDistances = new float[outputs];
        }
    }
}
