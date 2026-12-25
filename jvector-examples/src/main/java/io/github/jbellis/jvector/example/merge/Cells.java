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

/**
 * Where the sort order put each cell of the {@link Clusters}: a cell's nodes are consecutive, the first graph's
 * before the second's.
 */
final class Cells {
    private final int[] starts; // of (cell, graph), then the number of nodes

    /** @param keys every node's key, in any order */
    Cells(long[] keys, int nodes, int cells) {
        starts = new int[2 * cells + 1];
        for (int i = 0; i < nodes; i++) starts[Clusters.cellAndGraph(keys[i]) + 1]++;
        for (int i = 1; i < starts.length; i++) starts[i] += starts[i - 1];
    }

    /** @param starts of every (cell, graph), then the number of nodes */
    Cells(int[] starts) {
        this.starts = starts;
    }

    int start(int cell, int graph) {
        return starts[2 * cell + graph];
    }

    int end(int cell, int graph) {
        return starts[2 * cell + graph + 1];
    }

    int cellOf(int position) {
        int lo = 0, hi = starts.length - 1; // the last start at or before the position
        while (hi - lo > 1) {
            int mid = (lo + hi) >>> 1;
            if (starts[mid] <= position) lo = mid;
            else hi = mid;
        }
        return lo / 2;
    }
}
