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
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;

import java.util.Arrays;

/** What a {@link GraphMerger} wrote for one {@link MergeOutput}. */
@Experimental
public final class MergeResult {
    private final int[] bases; // per source its first id, then the number of ids: a node's id is its ordinal plus its source's
    private final int[] idOf;  // by ordinal in the output, ascending unless they were chosen; -1 at gaps; null if they are the same
    private final int[] ordinalOf; // by id, or OMITTED; null if idOf ascends
    private final int nodes;
    private final long graphBytes;

    MergeResult(int[] bases, int[] idOf, long graphBytes) {
        this.bases = bases;
        this.idOf = idOf;
        boolean ascends = true;
        int count = idOf == null ? bases[bases.length - 1] : 0;
        for (int i = 0; idOf != null && i < idOf.length; i++) {
            ascends &= i == 0 || idOf[i - 1] < idOf[i];
            if (idOf[i] >= 0) count++;
        }
        nodes = count;
        ordinalOf = ascends ? null : new int[bases[bases.length - 1]];
        if (!ascends) {
            Arrays.fill(ordinalOf, OrdinalMapper.OMITTED);
            for (int i = 0; i < idOf.length; i++) if (idOf[i] >= 0) ordinalOf[idOf[i]] = i;
        }
        this.graphBytes = graphBytes;
    }

    /** The number of nodes in the output. */
    public int nodes() {
        return nodes;
    }

    /** The length of the graph on disk. */
    public long graphBytes() {
        return graphBytes;
    }

    /**
     * The output's ordinals for the nodes of source number {@code source}, counting from 0 in the order the sources were
     * added. {@link OrdinalMapper#oldToNew} gives {@link OrdinalMapper#OMITTED} for a node that was left out, and
     * {@link OrdinalMapper#newToOld} for another source's, or a gap.
     */
    public OrdinalMapper ordinals(int source) {
        int base = bases[source], end = bases[source + 1], last = idOf == null ? nodes - 1 : idOf.length - 1;
        return new OrdinalMapper() {
            @Override
            public int maxOrdinal() {
                return last;
            }

            @Override
            public int oldToNew(int ordinal) {
                int id = base + ordinal;
                if (idOf == null) return id;
                if (ordinalOf != null) return ordinalOf[id];
                int found = Arrays.binarySearch(idOf, id);
                return found < 0 ? OMITTED : found;
            }

            @Override
            public int newToOld(int ordinal) {
                int id = idOf == null ? ordinal : idOf[ordinal];
                return id < base || id >= end ? OMITTED : id - base;
            }
        };
    }
}
