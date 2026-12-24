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
 * Phase 0, second step: streams both graphs' base layers once, converting every vector to AINT8. Each worker reads a
 * block of consecutive nodes, converts them, finds their nearest cells, and writes vectors, edges and cells as one block
 * of the scan file, which is in id order. The nodes' cells then give every node its position. The merge does not look at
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

    int central() {
        return central;
    }

    private synchronized void central(int id, float distance) {
        if (distance < centralDistance || (distance == centralDistance && id < central)) {
            central = id;
            centralDistance = distance;
        }
    }

    private SourceScan(int nodes) {
        idAt = new int[nodes];
        positionOf = new int[nodes];
    }

    static SourceScan run(MergeSources sources, Training training, MergeLayout layout, UpperLayers upper, Path file, Disk disk, Workers workers, int slices) throws IOException {
        var order = new ParallelSort(layout.nodes, slices);
        var scan = new SourceScan(layout.nodes);
        try (FileChannel ch = Disk.create(file)) {
            workers.forEachBlock(0, layout.nodes, BLOCK, w -> new Scratch(sources, training, layout), (s, from, to) -> {
                int nearest = from;
                float nearestDistance = Float.MAX_VALUE;
                for (int id = from; id < to; id++) {
                    int at = (id - from) * layout.scanBytes;
                    s.reader.vector(id, s.vector);
                    System.arraycopy(training.quantization.encode(s.vector).row, 0, s.records, at, layout.codeBytes);
                    int degree = s.reader.neighbors(id, s.neighbors);
                    MergeLayout.putInt(s.records, at + layout.scanDegree, degree);
                    MergeLayout.putInts(s.records, at + layout.scanDegree + Integer.BYTES, s.neighbors, 0, degree);
                    float distance = Int8Rows.distanceToMean(s.records, at, sources.dimension);
                    if (distance < nearestDistance) {
                        nearestDistance = distance;
                        nearest = id;
                    }
                }
                for (int first = from; first < to; first += Clusters.BATCH) {
                    int n = Math.min(Clusters.BATCH, to - first);
                    for (int i = 0; i < n; i++) s.rows.set(i, s.records, (first + i - from) * layout.scanBytes);
                    training.clusters.nearest(s.rows, n, s.cells);
                    for (int i = 0; i < n; i++) {
                        int id = first + i, mine = i * layout.probes;
                        order.keys[id] = Clusters.key(s.cells.cells[mine], sources.source(id));
                        MergeLayout.putInts(s.records, (id - from) * layout.scanBytes + layout.scanNear, s.cells.cells, mine + 1, layout.probes - 1);
                    }
                }
                for (int id = from; id < to; id++) {
                    int at = (id - from) * layout.scanBytes;
                    if (upper.contains(id)) upper.keep(id, order.keys[id], s.records, at, at + layout.scanNear);
                }
                scan.central(nearest, nearestDistance);
                disk.write(ch, (long) from * layout.scanBytes, s.records, 0, (to - from) * layout.scanBytes);
            });
        }
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
            ch.truncate((long) layout.nodes * layout.scanBytes);
        }
        scan.cells = new Cells(order.keys, layout.nodes, training.clusters.count);
        order.sort(layout.nodes);
        order.forEach((position, id) -> {
            scan.idAt[position] = id;
            scan.positionOf[id] = position;
        });
        return scan;
    }

    private static final class Scratch {
        final MergeSources.Reader reader;
        final VectorFloat<?> vector;
        final Int8Rows rows;
        final Clusters.Scratch cells;
        final byte[] records;
        final int[] neighbors;

        Scratch(MergeSources sources, Training training, MergeLayout layout) {
            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            reader = sources.reader();
            reader.window(BLOCK);
            vector = vts.createFloatVector(sources.dimension);
            records = new byte[BLOCK * layout.scanBytes];
            rows = new Int8Rows(Clusters.BATCH, sources.dimension);
            cells = new Clusters.Scratch(layout.probes);
            neighbors = new int[layout.degree];
        }
    }
}
