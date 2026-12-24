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

import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/**
 * The two graphs being merged: indexes with full-precision vectors in their base-layer records. A node's id is its
 * ordinal, plus the first graph's size if it is the second's.
 */
final class MergeSources implements Closeable {
    final OnDiskGraphIndex[] graphs = new OnDiskGraphIndex[2];
    private final DirectReaderSupplier[] suppliers = new DirectReaderSupplier[2];
    final int dimension, degree, nodes;
    /** The id of the second graph's first node. */
    final int second;
    final int recordBytes;

    MergeSources(Disk disk, List<Path> paths) throws IOException {
        if (paths.size() != 2) throw new IllegalArgumentException("merges exactly two graphs");
        try {
            for (int s = 0; s < 2; s++) {
                suppliers[s] = new DirectReaderSupplier(disk, paths.get(s));
                var g = graphs[s] = OnDiskGraphIndex.load(suppliers[s]);
                if (g.getIdUpperBound() != g.size(0)) throw new IllegalArgumentException("graphs with gaps are not supported");
                if (!g.getFeatureSet().contains(FeatureId.INLINE_VECTORS)) throw new IllegalArgumentException("needs inline vectors");
            }
            if (graphs[0].getDimension() != graphs[1].getDimension()) throw new IllegalArgumentException("the graphs' dimensions differ");
        } catch (IOException | RuntimeException e) {
            close();
            throw e;
        }
        dimension = graphs[0].getDimension();
        degree = Math.max(graphs[0].getDegree(0), graphs[1].getDegree(0));
        second = graphs[0].size(0);
        nodes = Math.addExact(second, graphs[1].size(0));
        recordBytes = Integer.BYTES * (2 + dimension + degree);
    }

    /** The id of graph {@code s}'s first node. */
    int base(int s) {
        return s == 0 ? 0 : second;
    }

    int source(int id) {
        return id < second ? 0 : 1;
    }

    Reader reader() {
        return new Reader();
    }

    /** Reads base-layer nodes by id. For one thread. */
    final class Reader implements Closeable {
        private final OnDiskGraphIndex.View[] views = {graphs[0].getView(), graphs[1].getView()};

        /** Announces that this thread reads {@code nodes} consecutive nodes at a time from here on. */
        void window(int nodes) {
            for (var s : suppliers) s.window(Math.multiplyExact(nodes, recordBytes));
        }

        void vector(int id, VectorFloat<?> out) {
            int s = source(id);
            views[s].getVectorInto(s == 0 ? id : id - second, out, 0);
        }

        /** The node's neighbours as ids; returns how many. */
        int neighbors(int id, int[] out) {
            int s = source(id), base = s == 0 ? 0 : second, n = 0;
            for (var it = views[s].getNeighborsIterator(0, id - base); it.hasNext(); ) out[n++] = base + it.nextInt();
            return n;
        }

        @Override
        public void close() throws IOException {
            for (var v : views) v.close();
        }
    }

    @Override
    public void close() throws IOException {
        for (var g : graphs) if (g != null) g.close();
        for (var s : suppliers) if (s != null) s.close();
    }
}
