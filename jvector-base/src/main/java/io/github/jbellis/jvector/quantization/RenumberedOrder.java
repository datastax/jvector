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

package io.github.jbellis.jvector.quantization;

import io.github.jbellis.jvector.graph.disk.OrdinalMapper;

/** The order a renumbered write follows: see {@link CompressedVectors#write(io.github.jbellis.jvector.disk.IndexWriter, int, int[])}. */
final class RenumberedOrder {
    private RenumberedOrder() {}

    /**
     * Checks every entry of {@code newToOld} before anything is written, so a bad order leaves no partial output:
     * each must be {@link OrdinalMapper#OMITTED} or an ordinal in {@code [0, count)}.
     *
     * @throws IndexOutOfBoundsException naming the first entry that is neither
     */
    static void check(int[] newToOld, int count) {
        for (int i = 0; i < newToOld.length; i++) {
            int old = newToOld[i];
            if (old != OrdinalMapper.OMITTED && (old < 0 || old >= count)) {
                throw new IndexOutOfBoundsException("newToOld[" + i + "] = " + old + " is not an ordinal of " + count + " vectors");
            }
        }
    }
}
