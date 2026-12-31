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

/**
 * Where the sort order put each cell of the {@link Clusters}: a cell's nodes are consecutive, those of the first source
 * before those of the second, and so on. A <em>group</em> is one source's nodes in one cell.
 */
final class Cells {
    private final int sources;
    private final int[] starts; // of every group, then the number of nodes

    /** @param keys every node's key, by {@link Clusters#key}, in any order */
    Cells(long[] keys, int nodes, int cells, int sources) {
        this(new int[Math.multiplyExact(cells, sources) + 1], sources);
        for (int i = 0; i < nodes; i++) starts[Clusters.group(keys[i]) + 1]++;
        for (int i = 1; i < starts.length; i++) starts[i] += starts[i - 1];
    }

    /** @param starts of every group, then the number of nodes */
    Cells(int[] starts, int sources) {
        this.starts = starts;
        this.sources = sources;
    }

    static int group(int cell, int source, int sources) {
        return cell * sources + source;
    }

    int count() {
        return (starts.length - 1) / sources;
    }

    int start(int cell) {
        return starts[cell * sources];
    }

    int end(int cell) {
        return starts[(cell + 1) * sources];
    }

    int start(int cell, int source) {
        return starts[cell * sources + source];
    }

    int end(int cell, int source) {
        return starts[cell * sources + source + 1];
    }

    int cellOf(int position) {
        int lo = 0, hi = starts.length - 1; // the last start at or before the position
        while (hi - lo > 1) {
            int mid = (lo + hi) >>> 1;
            if (starts[mid] <= position) lo = mid;
            else hi = mid;
        }
        return lo / sources;
    }
}
