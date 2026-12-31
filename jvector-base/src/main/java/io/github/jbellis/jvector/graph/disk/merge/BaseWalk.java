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

import io.github.jbellis.jvector.util.AtomicFixedBitSet;

import java.io.IOException;

/**
 * The walk from the entry node over the merged base layer that {@code TreeSafeOrphanReconnect} starts with: it marks the
 * nodes reached and records the node each was first reached from. Following edges one frontier after another would read
 * lists all over the disk. This goes over the intervals in order instead, as GraphChi does, and expands in each the marked
 * nodes that it has not expanded yet, until a pass finds none. The nodes marked in the end are the same, and every
 * parent is a node with an edge to its child. The first pass is made as Phase 3 produces the lists.
 */
final class BaseWalk {
    /** Nodes expanded by one thread at a time. */
    private static final int BLOCK = 2048;

    private final MergeLayout layout;
    private final Workers workers;
    /** By position. */
    final AtomicFixedBitSet visited;
    final int[] parent;
    private final AtomicFixedBitSet expanded;

    BaseWalk(MergeLayout layout, int[] entries, Workers workers) {
        this.layout = layout;
        this.workers = workers;
        visited = new AtomicFixedBitSet(layout.nodes);
        expanded = new AtomicFixedBitSet(layout.nodes);
        parent = new int[layout.nodes];
        for (int entry : entries) {
            parent[entry] = -1;
            visited.set(entry);
        }
    }

    static long bytes(int nodes) {
        return nodes * 4L + nodes / 4;
    }

    private boolean pending(int from, int to) {
        for (int u = from; u < to; u++) if (visited.get(u) && !expanded.get(u)) return true;
        return false;
    }

    boolean pending(int p) {
        return pending(layout.start(p), layout.end(p));
    }

    /** Expands interval {@code p}, whose lists are in {@code lists}, until all of its nodes that are marked are expanded. */
    void expand(int p, ProvisionalInterval lists) throws IOException {
        int start = layout.start(p);
        while (pending(p)) {
            workers.forEachBlock(start, layout.end(p), BLOCK, w -> null, (none, from, to) -> {
                for (boolean again = true; again; ) {
                    again = false;
                    for (int u = from; u < to; u++) {
                        if (!visited.get(u) || expanded.get(u)) continue;
                        expanded.set(u);
                        for (int e = 0, n = lists.count(u - start); e < n; e++) {
                            int v = lists.edge(u - start, e);
                            if (visited.get(v) || visited.getAndSet(v)) continue;
                            parent[v] = u;
                            again |= v >= from && v < u;
                        }
                    }
                }
            });
        }
    }
}
