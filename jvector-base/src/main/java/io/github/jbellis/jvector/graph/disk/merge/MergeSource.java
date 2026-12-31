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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;

import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.Objects;

/**
 * One input of a {@link GraphMerger}: a loaded graph, which the caller keeps open until the merger is closed, and how to
 * read it. Immutable.
 */
@Experimental
public final class MergeSource {
    final OnDiskGraphIndex graph;
    /** The file the graph is in, or null to read it as it was loaded. */
    final Path file;
    /** The nodes' full-precision vectors, or null for those in the graph. */
    final RandomAccessVectorValues vectors;
    private int ordinals = -1; // see ordinals()

    private MergeSource(OnDiskGraphIndex graph, Path file, RandomAccessVectorValues vectors) {
        this.graph = Objects.requireNonNull(graph, "graph");
        this.file = file;
        this.vectors = vectors;
    }

    /** A view that reads the base layer from the file if there is one, and then through {@code supplier}. */
    OnDiskGraphIndex.View view(DirectReaderSupplier supplier) {
        return supplier == null ? graph.getView() : graph.new View(supplier.get());
    }

    /**
     * One more than the largest ordinal. Format versions before 4 do not record it, and the graph then takes it to be the
     * number of nodes, which hides nodes if there are gaps. Every record holds its ordinal, or -1 if it is a gap: so it
     * is found by counting nodes until all are there. That reads the whole base layer, once, but only if the record
     * after the last that is known of looks like one of the same graph.
     *
     * @throws IllegalArgumentException if the records are not those of so many nodes
     */
    synchronized int ordinals() throws IOException {
        if (ordinals >= 0) return ordinals;
        int nodes = graph.size(0), bound = graph.getIdUpperBound();
        if (bound == nodes) {
            try (var disk = new Disk(1); var supplier = file == null ? null : new DirectReaderSupplier(disk, file); var view = view(supplier)) {
                int next = stored(view, nodes);
                if (next == nodes || next == GAP) {
                    bound = 0;
                    for (int found = 0; found < nodes; bound++) {
                        int stored = stored(view, bound);
                        if (stored == bound) found++;
                        else if (stored != GAP) throw new IllegalArgumentException("the graph is damaged: it holds " + found + " of its " + nodes + " nodes");
                    }
                }
            }
        }
        return ordinals = bound;
    }

    private static final int GAP = -1, END = -2;

    /** The ordinal in a record, {@link #GAP}, or END if there is nothing to read there. */
    private static int stored(OnDiskGraphIndex.View view, int ordinal) {
        try {
            return view.storedOrdinal(ordinal);
        } catch (RuntimeException e) { // readers differ in what they throw past the end, but a failure to read is not that
            if (e instanceof UncheckedIOException && !(e.getCause() instanceof EOFException)) throw e;
            return END;
        }
    }

    /** All of a graph's nodes, read as the graph was loaded. */
    public static MergeSource of(OnDiskGraphIndex graph) {
        return new MergeSource(graph, null, null);
    }

    /**
     * Reads the graph from the local file it was loaded from, in long pieces that bypass the page cache where the file
     * system allows. This is the fastest way, and the only one that leaves the page cache alone.
     *
     * @param file the whole file, wherever in it the graph is
     */
    public MergeSource withFile(Path file) {
        return new MergeSource(graph, Objects.requireNonNull(file, "file"), vectors);
    }

    /**
     * Full-precision vectors by the graph's ordinals, for a graph that does not hold them. They are asked for in long
     * runs of consecutive ordinals, by many threads, so a {@link io.github.jbellis.jvector.graph.BatchedVectorValues}
     * serves best.
     */
    public MergeSource withVectors(RandomAccessVectorValues vectors) {
        return new MergeSource(graph, file, Objects.requireNonNull(vectors, "vectors"));
    }
}
