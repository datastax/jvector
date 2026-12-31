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

import io.github.jbellis.jvector.graph.BatchedVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.VectorCursor;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.List;

/**
 * The graphs being merged, and their nodes' full-precision vectors: those in the graphs' own base-layer records, or
 * those the caller gave with a source. A node's place is its ordinal plus the ordinals of the sources before its own,
 * gaps included.
 */
final class MergeSources implements Closeable {
    final OnDiskGraphIndex[] graphs;
    private final DirectReaderSupplier[] files; // null for a graph read as it was loaded
    private final RandomAccessVectorValues[] vectors; // null for the graph's own
    private final int[] bases; // per source its first place; then the number of places
    /** How many sources there are, and places. */
    final int count, places;
    final int dimension, degree;
    /** The largest base-layer record of a graph, which is read whole for its edges. */
    final int recordBytes;

    /** @param sources that {@link GraphMerger.Builder} found it can merge */
    MergeSources(Disk disk, List<MergeSource> sources) throws IOException {
        count = sources.size();
        graphs = new OnDiskGraphIndex[count];
        files = new DirectReaderSupplier[count];
        vectors = new RandomAccessVectorValues[count];
        bases = new int[count + 1];
        int largest = 0, widest = 0;
        try {
            for (int s = 0; s < count; s++) {
                var source = sources.get(s);
                var g = graphs[s] = source.graph;
                vectors[s] = source.vectors;
                if (source.file != null) files[s] = new DirectReaderSupplier(disk, source.file);
                int bytes = Integer.BYTES * (2 + g.getDegree(0));
                for (var f : g.getFeatures().values()) if (!(f instanceof SeparatedFeature)) bytes += f.featureSize();
                largest = Math.max(largest, bytes);
                widest = Math.max(widest, g.getDegree(0));
                bases[s + 1] = Math.addExact(bases[s], source.ordinals());
            }
        } catch (IOException | RuntimeException e) {
            close();
            throw e;
        }
        recordBytes = largest;
        dimension = graphs[0].getDimension();
        degree = widest;
        places = bases[count];
    }

    /** Whether some of source {@code s}'s ordinals are of no node. */
    boolean hasGaps(int s) {
        return bases[s + 1] - bases[s] != graphs[s].size(0);
    }

    /** The first place of source {@code s}. */
    int base(int s) {
        return bases[s];
    }

    /** One more than the largest ordinal of source {@code s}. */
    int ordinals(int s) {
        return bases[s + 1] - bases[s];
    }

    int source(int place) {
        int s = 0;
        while (place >= bases[s + 1]) s++;
        return s;
    }

    Reader reader() {
        return new Reader();
    }

    /** What a {@link Reader} holds per node of its window. */
    long windowBytes() {
        return recordBytes;
    }

    /**
     * Reads base-layer nodes by place. For one thread. It has one source open at a time, for which places that ascend cost
     * little: nothing of the others is held.
     */
    final class Reader implements Closeable {
        private int window, source = -1, base;
        private OnDiskGraphIndex.View view;
        private Given given;

        /** Announces that this thread reads {@code nodes} consecutive nodes at a time from here on. */
        void window(int nodes) {
            window = nodes;
            announce();
        }

        private void announce() {
            if (source < 0 || window == 0) return;
            if (files[source] != null) files[source].window(Math.multiplyExact(window, recordBytes));
            if (given != null) given.window = window;
        }

        /** Makes the node's source the open one; returns its ordinal there. */
        private int open(int place) {
            if (source < 0 || place < base || place >= bases[source + 1]) {
                try {
                    close();
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
                source = source(place);
                base = bases[source];
                view = files[source] == null ? graphs[source].getView() : graphs[source].new View(files[source].get());
                if (vectors[source] != null) given = new Given(vectors[source]);
                announce();
            }
            return place - base;
        }

        /** Whether there is a node, or else a gap. */
        boolean exists(int place) {
            int ordinal = open(place);
            return !hasGaps(source) || view.storedOrdinal(ordinal) == ordinal;
        }

        void vector(int place, VectorFloat<?> out) {
            int ordinal = open(place);
            if (given != null) given.vector(ordinal, out);
            else view.getVectorInto(ordinal, out, 0);
        }

        /** The node's neighbours' places; returns how many. */
        int neighbors(int place, int[] out) {
            int ordinal = open(place), n = 0;
            for (var it = view.getNeighborsIterator(0, ordinal); it.hasNext(); ) out[n++] = base + it.nextInt();
            return n;
        }

        @Override
        public void close() throws IOException {
            if (given != null) given.close();
            if (view != null) view.close();
            given = null;
            view = null;
            source = -1;
        }
    }

    /** Vectors that the caller gave with a source, for one thread. */
    private static final class Given {
        private final RandomAccessVectorValues vectors;
        private int window = 1;
        private VectorCursor cursor; // over the window, if the source can read ahead
        private int next, end;

        Given(RandomAccessVectorValues vectors) {
            this.vectors = vectors.isValueShared() ? vectors.copy() : vectors;
        }

        void vector(int ordinal, VectorFloat<?> out) {
            if (!(vectors instanceof BatchedVectorValues)) {
                vectors.getVectorInto(ordinal, out, 0);
                return;
            }
            if (cursor == null || ordinal != next || ordinal == end) {
                close();
                end = (int) Math.min(vectors.size(), (long) ordinal + window);
                cursor = ((BatchedVectorValues) vectors).openRange(ordinal, end);
            }
            cursor.next();
            next = ordinal + 1;
            out.copyFrom(cursor.vector(), 0, 0, out.length());
        }

        void close() {
            if (cursor != null) cursor.close();
            cursor = null;
        }
    }

    /** Closes the files opened here; the graphs are the caller's. */
    @Override
    public void close() throws IOException {
        for (var f : files) if (f != null) f.close();
    }
}
