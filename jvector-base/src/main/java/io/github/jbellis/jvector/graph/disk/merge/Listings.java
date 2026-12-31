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

import java.io.IOException;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.Arrays;

/**
 * The edges of an interval's own nodes the other way around: for each vector that is in memory with the interval, by
 * {@link Interval#indexOf}, the interval's nodes that have it as a source neighbour.
 */
final class Listings {
    private static final VarHandle AT = MethodHandles.arrayElementVarHandle(int[].class);

    private final MergeLayout layout;
    /** The nodes that list vector i are at {@code [starts[i], starts[i + 1])} of {@link #nodes}, as positions in ascending order once {@link #sort sorted}. */
    final int[] starts;
    final int[] nodes;

    /** @param vectors the most that an interval has in memory: {@link Interval#mostVectors} */
    Listings(MergeLayout layout, int vectors) {
        this.layout = layout;
        starts = new int[Math.addExact(vectors, 2)];
        nodes = new int[Math.multiplyExact(layout.intervalNodes, layout.degree)];
    }

    static long bytes(MergeLayout layout, long vectors) {
        return Integer.BYTES * (vectors + 2 + (long) layout.intervalNodes * layout.degree);
    }

    void build(Interval interval, Workers workers) throws IOException {
        int vectors = interval.vectorCount();
        Arrays.fill(starts, 0, vectors + 2, 0);
        // Counts two places up; their sums, one place up, are then where each list's next node goes, which ends as its end.
        eachEdge(interval, workers, (index, node) -> AT.getAndAdd(starts, index + 2, 1));
        for (int i = 2; i < vectors + 2; i++) starts[i] += starts[i - 1];
        eachEdge(interval, workers, (index, node) -> nodes[(int) AT.getAndAdd(starts, index + 1, 1)] = node);
    }

    /** Orders a list, which several threads filled, so that what is made of it does not depend on their timing. */
    void sort(int i) {
        Arrays.sort(nodes, starts[i], starts[i + 1]);
    }

    private interface Edge {
        void at(int index, int node);
    }

    private void eachEdge(Interval interval, Workers workers, Edge edge) throws IOException {
        workers.forEachBlock(interval.start, interval.end, 1024, w -> null, (none, from, to) -> {
            for (int u = from; u < to; u++) {
                int slot = u - interval.lo, first = slot * layout.degree;
                for (int e = first; e < first + Interval.degree(interval.meta[slot]); e++) edge.at(interval.indexOf(interval.locationOfNeighbour(e)), u);
            }
        });
    }
}
