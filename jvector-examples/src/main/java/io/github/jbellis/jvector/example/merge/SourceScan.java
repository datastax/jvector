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

import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Phase 0, second step: streams both graphs' base layers once, coding every vector. Each worker reads a
 * block of consecutive nodes, converts them, finds their nearest cells, and writes vectors, edges and cells as one block
 * of the scan file, which is in id order. The nodes' cells then give every node its position, by a
 * counting sort that needs no memory but the two maps it fills. The merge does not look at
 * a full-precision vector again until it writes the output.
 */
final class SourceScan {
    /** Nodes per block; a power of two times a page's worth, so blocks of 4-byte-aligned records are page-aligned. */
    static final int BLOCK = 1024;

    /** By position, and by id. */
    final int[] idAt, positionOf;
    Cells cells;
    /** The node nearest to the mean of the vectors: where searches of the merged graph start. */
    private int central;
    private float centralDistance = Float.MAX_VALUE;
    /** The largest {@link WorkingCodes#extent} of any vector. */
    float extent;

    int central() {
        return central;
    }

    private synchronized void central(int id, float distance, float extent) {
        this.extent = Math.max(this.extent, extent);
        if (distance < centralDistance || (distance == centralDistance && id < central)) {
            central = id;
            centralDistance = distance;
        }
    }

    private SourceScan(int nodes) {
        idAt = new int[nodes];
        positionOf = new int[nodes];
    }

    static SourceScan run(MergeSources sources, Training training, MergeLayout layout, UpperLayers upper, Path file, Disk disk, Workers workers) throws IOException {
        var scan = new SourceScan(layout.nodes);
        int[] keys = scan.positionOf; // twice the cell, plus the graph, until every node has one
        var codes = training.codes;
        var placing = codes.placing();
        boolean placedAsCoded = placing == codes;
        try (FileChannel ch = Disk.create(file)) {
            workers.forEachBlock(0, layout.nodes, BLOCK, w -> new Scratch(sources, training, layout), (s, from, to) -> {
                int nearest = from;
                float nearestDistance = Float.MAX_VALUE, extent = 0;
                for (int id = from; id < to; id++) {
                    int at = (id - from) * layout.scanBytes;
                    s.reader.vector(id, s.vector);
                    codes.encode(s.vector, s.records, at);
                    extent = Math.max(extent, codes.extent(s.vector));
                    if (!placedAsCoded) placing.encode(s.vector, s.placed, (id - from) * layout.codeBytes);
                    int degree = s.reader.neighbors(id, s.neighbors);
                    MergeLayout.putInt(s.records, at + layout.scanDegree, degree);
                    MergeLayout.putInts(s.records, at + layout.scanDegree + Integer.BYTES, s.neighbors, 0, degree);
                    float distance = codes.distanceToMean(s.records, at);
                    if (distance < nearestDistance) {
                        nearestDistance = distance;
                        nearest = id;
                    }
                }
                for (int first = from; first < to; first += Clusters.BATCH) {
                    int n = Math.min(Clusters.BATCH, to - first);
                    if (placedAsCoded) training.clusters.nearest(s.records, layout.scanBytes, first - from, n, s.cells);
                    else training.clusters.nearest(s.placed, layout.codeBytes, first - from, n, s.cells);
                    for (int i = 0; i < n; i++) {
                        int id = first + i, mine = i * layout.probes;
                        keys[id] = 2 * s.cells.cells[mine] + sources.source(id);
                        MergeLayout.putInts(s.records, (id - from) * layout.scanBytes + layout.scanNear, s.cells.cells, mine + 1, layout.probes - 1);
                    }
                }
                for (int id = from; id < to; id++) {
                    int at = (id - from) * layout.scanBytes;
                    if (upper.contains(id)) upper.keep(id, Clusters.key(keys[id] >>> 1, keys[id] & 1), s.records, at, at + layout.scanNear);
                }
                scan.central(nearest, nearestDistance, extent);
                disk.write(ch, (long) from * layout.scanBytes, s.records, 0, (to - from) * layout.scanBytes);
            });
        }
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
            ch.truncate((long) layout.nodes * layout.scanBytes);
        }
        scan.order(training.clusters.count, workers);
        return scan;
    }

    /** Replaces the keys in {@link #positionOf} by the nodes' ranks: by key, and by id among equal keys. */
    private void order(int cellCount, Workers workers) throws IOException {
        int nodes = idAt.length, slices = workers.threads;
        int[][] at = new int[slices][2 * cellCount]; // first how many nodes of a slice have a key, then where its next one goes
        workers.forEachBlock(0, slices, 1, w -> null, (none, slice, end) -> {
            int[] counts = at[slice];
            for (int id = sliceStart(nodes, slice, slices), to = sliceStart(nodes, end, slices); id < to; id++) counts[positionOf[id]]++;
        });
        int[] starts = new int[2 * cellCount + 1];
        int position = 0;
        for (int key = 0; key < 2 * cellCount; key++) {
            starts[key] = position;
            for (int[] counts : at) {
                int count = counts[key];
                counts[key] = position;
                position += count;
            }
        }
        starts[2 * cellCount] = position;
        cells = new Cells(starts);
        workers.forEachBlock(0, slices, 1, w -> null, (none, slice, end) -> {
            int[] next = at[slice];
            for (int id = sliceStart(nodes, slice, slices), to = sliceStart(nodes, end, slices); id < to; id++) {
                int rank = next[positionOf[id]]++;
                positionOf[id] = rank;
                idAt[rank] = id;
            }
        });
    }

    private static int sliceStart(int nodes, int slice, int slices) {
        return (int) ((long) nodes * slice / slices);
    }

    /** What the scan holds, besides the maps by position and by id. */
    static long bytes(MemoryPlan.Graphs g, MergeLayout layout, MergeOptions o) {
        long perThread = BLOCK * (layout.scanBytes + layout.codeBytes + g.windowBytes) + Clusters.BATCH * 64L * 8;
        return (perThread + 2L * o.cells(g.nodes) * Integer.BYTES) * o.scanThreads;
    }

    private static final class Scratch {
        final MergeSources.Reader reader;
        final VectorFloat<?> vector;
        final Clusters.Scratch cells;
        final byte[] records;
        final byte[] placed; // the codes the vectors are clustered by, if they are others
        final int[] neighbors;

        Scratch(MergeSources sources, Training training, MergeLayout layout) {
            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            reader = sources.reader();
            reader.window(BLOCK);
            vector = vts.createFloatVector(sources.dimension);
            records = new byte[BLOCK * layout.scanBytes];
            placed = training.codes.placing() == training.codes ? null : new byte[BLOCK * layout.codeBytes];
            cells = new Clusters.Scratch(training.codes.placing(), layout.probes);
            neighbors = new int[layout.degree];
        }
    }
}
