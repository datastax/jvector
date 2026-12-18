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

import org.agrona.collections.Int2IntHashMap;

import java.util.Arrays;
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
     * An OrdinalMapper that is filled in one mapping at a time, as by
     * {@link AbstractGraphIndexWriter#sequentialMapper}.
     */
    interface MutableOrdinalMapper extends OrdinalMapper {
        /**
         * Adds a mapping between oldOrdinal and newOrdinal.
         * Neither oldOrdinal nor newOrdinal may be {@link OrdinalMapper#OMITTED}.
         */
        void set(int oldOrdinal, int newOrdinal);
    }

    /**
     * An OrdinalMapper for few mappings over a wide ordinal range, backed by hash maps.
     * Not thread safe for concurrent reads and writes.
     */
    class SparseOrdinalMapper implements MutableOrdinalMapper {
        private final Int2IntHashMap oldToNew;
        private final Int2IntHashMap newToOld;
        private int maxOrdinal;

        /**
         * Creates an empty mapper. An Int2IntHashMap holds at most about 349M entries, so use
         * {@link DenseOrdinalMapper} for more mappings than that.
         */
        SparseOrdinalMapper() {
            oldToNew = new Int2IntHashMap(OMITTED);
            newToOld = new Int2IntHashMap(OMITTED);
            maxOrdinal = -1;
        }

        @Override
        public void set(int oldOrdinal, int newOrdinal) {
            oldToNew.put(oldOrdinal, newOrdinal);
            newToOld.put(newOrdinal, oldOrdinal);
            if (newOrdinal > maxOrdinal) {
                maxOrdinal = newOrdinal;
            }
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
     * An OrdinalMapper for mappings that cover most of their ordinal range, backed by arrays.
     * Not thread safe for concurrent reads and writes.
     */
    class DenseOrdinalMapper implements MutableOrdinalMapper {
        private final int[] oldToNew;
        private final int[] newToOld;
        private int maxOrdinal;

        /**
         * Preallocates space for old ordinals below {@code oldOrdinalUpperBound} and new ordinals below
         * {@code newOrdinalUpperBound}. The bounds do not affect {@link #maxOrdinal()}. This mapper cannot be resized.
         */
        DenseOrdinalMapper(int oldOrdinalUpperBound, int newOrdinalUpperBound) {
            oldToNew = new int[oldOrdinalUpperBound];
            newToOld = new int[newOrdinalUpperBound];
            Arrays.fill(oldToNew, OMITTED);
            Arrays.fill(newToOld, OMITTED);
            maxOrdinal = -1;
        }

        @Override
        public void set(int oldOrdinal, int newOrdinal) {
            oldToNew[oldOrdinal] = newOrdinal;
            newToOld[newOrdinal] = oldOrdinal;
            if (newOrdinal > maxOrdinal) {
                maxOrdinal = newOrdinal;
            }
        }

        @Override
        public int maxOrdinal() {
            return maxOrdinal;
        }

        @Override
        public int oldToNew(int oldOrdinal) {
            return oldToNew[oldOrdinal];
        }

        @Override
        public int newToOld(int newOrdinal) {
            return newToOld[newOrdinal];
        }
    }
}
