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

package io.github.jbellis.jvector.graph.disk;

import io.github.jbellis.jvector.annotations.Experimental;
import org.agrona.collections.Int2IntHashMap;

import java.util.Map;

/**
 * Allows mapping the ordinals that an index was built with to different ordinals while writing to disk.
 * This is necessary for two use cases:
 *  - Filling in "holes" left by deleted nodes in the ordinal range
 *  - Numbering nodes by the caller's own ids, such as row ids, which saves a lookup at read time when those ids
 *    are only known when the index is written
 * <p>
 * <b>Gaps.</b> An ordinal in {@code [0, maxOrdinal()]} that {@link #newToOld} maps to {@link #OMITTED} is a gap:
 * it is written as a placeholder record with no node. Every writer, every on-disk format from version 4, every
 * vector feature and the compactor support gaps; at versions 2 and 3, which record no id upper bound, writers
 * reject them. A gap costs searches nothing: no edge points to it and it is
 * never an entry point, so a search never reaches it. It is not a node ({@code containsNode} and
 * {@code View.contains} are false for it), it is never a result, and the compactor drops it even if the caller's
 * live-node bits include it. What a gap's vector slot holds is unspecified.
 */
public interface OrdinalMapper {
    /**
     * Used by newToOld to indicate that the new ordinal is a "hole" that has no corresponding old ordinal.
     */
    int OMITTED = Integer.MIN_VALUE;

    /**
     * OnDiskGraphIndexWriter will iterate from 0..maxOrdinal(), inclusive.
     */
    int maxOrdinal();

    /**
     * Map old ordinals (in the graph as constructed) to new ordinals (written to disk).
     * Should always return a valid ordinal (between 0 and maxOrdinal).
     */
    int oldToNew(int oldOrdinal);

    /**
     * Map new ordinals (written to disk) to old ordinals (in the graph as constructed).
     * May return OMITTED if there is a "hole" at the new ordinal.
     */
    int newToOld(int newOrdinal);

    /**
     * A mapper that leaves the original ordinals unchanged.
     */
    class IdentityMapper implements OrdinalMapper {
        private final int maxOrdinal;

        public IdentityMapper(int maxOrdinal) {
            this.maxOrdinal = maxOrdinal;
        }

        @Override
        public int maxOrdinal() {
            return maxOrdinal;
        }

        @Override
        public int oldToNew(int oldOrdinal) {
            return oldOrdinal;
        }

        @Override
        public int newToOld(int newOrdinal) {
            return newOrdinal;
        }
    }

    /**
     * Converts a Map of old to new ordinals into an OrdinalMapper.
     */
    class MapMapper implements OrdinalMapper {
        private final int maxOrdinal;
        private final Map<Integer, Integer> oldToNew;
        private final Int2IntHashMap newToOld;

        public MapMapper(Map<Integer, Integer> oldToNew) {
            this.oldToNew = oldToNew;
            this.newToOld = new Int2IntHashMap(oldToNew.size(), 0.65f, OMITTED);
            oldToNew.forEach((old, newOrdinal) -> newToOld.put(newOrdinal, old));
            this.maxOrdinal = oldToNew.values().stream().mapToInt(i -> i).max().orElse(-1);
        }

        @Override
        public int maxOrdinal() {
            return maxOrdinal;
        }

        @Override
        public int oldToNew(int oldOrdinal) {
            return oldToNew.get(oldOrdinal);
        }

        @Override
        public int newToOld(int newOrdinal) {
            return newToOld.get(newOrdinal);
        }
    }

    /**
     * A mapper that applies a fixed offset to ordinals.
     * Used for sequential mapping where local ordinal i maps to globalOffset + i.
     */
    class OffsetMapper implements OrdinalMapper {
        private final int offset;
        private final int size;

        public OffsetMapper(int offset, int size) {
            this.offset = offset;
            this.size = size;
        }

        @Override
        public int maxOrdinal() {
            return offset + size - 1;
        }

        @Override
        public int oldToNew(int oldOrdinal) {
            return oldOrdinal + offset;
        }

        @Override
        public int newToOld(int newOrdinal) {
            int oldOrdinal = newOrdinal - offset;
            if (oldOrdinal < 0 || oldOrdinal >= size) {
                return OMITTED;
            }
            return oldOrdinal;
        }
    }

    /**
     * Array-backed mapper for one of several sources whose new ordinals share one space: {@code oldToNew} is this
     * source's table by old ordinal; {@code newToOld} and {@code newToSource} are the shared tables by new ordinal.
     * A new ordinal that belongs to another source, or to none, maps back to {@link #OMITTED}.
     */
    @Experimental
    class ArrayMapper implements OrdinalMapper {
        private final int source;
        private final int[] oldToNew;
        private final int[] newToOld;
        private final int[] newToSource;
        private final int maxOrdinal;

        public ArrayMapper(int source, int[] oldToNew, int[] newToOld, int[] newToSource, int maxOrdinal) {
            this.source = source;
            this.oldToNew = oldToNew;
            this.newToOld = newToOld;
            this.newToSource = newToSource;
            this.maxOrdinal = maxOrdinal;
        }

        @Override
        public int maxOrdinal() {
            return maxOrdinal;
        }

        @Override
        public int oldToNew(int oldOrdinal) {
            return oldOrdinal < 0 || oldOrdinal >= oldToNew.length ? OMITTED : oldToNew[oldOrdinal];
        }

        @Override
        public int newToOld(int newOrdinal) {
            if (newOrdinal < 0 || newOrdinal >= newToSource.length || newToSource[newOrdinal] != source) {
                return OMITTED;
            }
            return newToOld[newOrdinal];
        }
    }
}
