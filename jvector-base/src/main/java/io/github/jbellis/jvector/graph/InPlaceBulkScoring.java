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

package io.github.jbellis.jvector.graph;

import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

/**
 * {@link BulkScoring} for an {@link InPlaceVectorValues}: all the nodes in one {@link VectorSimilarityFunction} bulk
 * call on their stored addresses, which overlaps their memory loads. Nodes without an address are then read and scored
 * as {@link BulkScoring} reads them: a shared source's vectors are copied into a per-thread vector first.
 */
final class InPlaceBulkScoring {
    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private static final class Scratch {
        long[] addresses = new long[64];
        VectorFloat<?> copy;
    }

    private InPlaceBulkScoring() {}

    static void score(InPlaceVectorValues values, VectorFloat<?> query, VectorSimilarityFunction vsf,
                      int[] nodes, int count, float[] results) {
        Scratch s = SCRATCH.get();
        if (s.addresses.length < count) {
            s.addresses = new long[count];
        }
        long[] addresses = s.addresses;
        boolean copies = false;
        for (int i = 0; i < count; i++) {
            long address = values.storedAddress(nodes[i]);
            addresses[i] = address;
            copies |= address <= 0;
        }
        vsf.compare(query, addresses, values.storedByteOrder(), count, results);
        if (copies) {
            scoreCopies(values, query, vsf, nodes, count, results, s);
        }
    }

    /** Scores the nodes the bulk call skipped, which have no address. */
    private static void scoreCopies(InPlaceVectorValues values, VectorFloat<?> query, VectorSimilarityFunction vsf,
                                    int[] nodes, int count, float[] results, Scratch s) {
        boolean shared = values.isValueShared();
        for (int i = 0; i < count; i++) {
            if (s.addresses[i] > 0) continue;
            if (shared) {
                if (s.copy == null || s.copy.length() != values.dimension()) {
                    s.copy = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(values.dimension());
                }
                values.getVectorInto(nodes[i], s.copy, 0);
                results[i] = vsf.compare(query, s.copy);
            } else {
                results[i] = vsf.compare(query, values.getVector(nodes[i]));
            }
        }
    }
}
