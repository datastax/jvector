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

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.Arrays;

/**
 * Finds records by position: an open-addressed hash table over records that stay where they were read, each starting
 * with its position. Many threads may insert at once, then many may look up.
 */
final class CodeTable {
    private static final VarHandle SLOT = MethodHandles.arrayElementVarHandle(int[].class);

    private final int recordBytes;
    private byte[] data;
    private int[] slots = new int[0]; // record + 1, 0 when empty
    private int size, shift;

    CodeTable(int recordBytes) {
        this.recordBytes = recordBytes;
    }

    private static int size(int records) {
        return Integer.highestOneBit(Math.max(4, records)) * 4;
    }

    /** What a table of {@code records} records takes, without the records. */
    static long bytes(int records) {
        return (long) size(records) * Integer.BYTES;
    }

    /** Empties the table, to index at most {@code records} records of {@code data}. */
    void reset(byte[] data, int records) {
        this.data = data;
        size = size(records);
        shift = Integer.numberOfLeadingZeros(size) + 1;
        if (slots.length < size) slots = new int[size];
        else Arrays.fill(slots, 0, size, 0);
    }

    /** Adds a record whose position is not in the table. */
    void insert(int record) {
        int s = hash(MergeLayout.getInt(data, record * recordBytes));
        while (!SLOT.compareAndSet(slots, s, 0, record + 1)) s = (s + 1) & (size - 1);
    }

    /** The record of {@code position}, or -1. */
    int find(int position) {
        for (int s = hash(position); ; s = (s + 1) & (size - 1)) {
            if (slots[s] == 0) return -1;
            int record = slots[s] - 1;
            if (MergeLayout.getInt(data, record * recordBytes) == position) return record;
        }
    }

    private int hash(int position) {
        return position * 0x9E3779B9 >>> shift;
    }
}
