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

import java.util.concurrent.atomic.AtomicInteger;

/**
 * The vectors that the most intervals want for their nodes' neighbours, kept in memory for the whole merge, so that they
 * are not copied to disk for each of those intervals. Filled by several threads, then {@link #index indexed}, then read.
 */
final class PopularVectors {
    private static final int CODE = Integer.BYTES; // a record is a position, then the vector

    final int capacity;
    private final int codeBytes, recordBytes;
    private final byte[] data;
    private final AtomicInteger claimed = new AtomicInteger();
    private final CodeTable table;

    private static int capacity(long ramBytes, int codeBytes, int nodes) {
        return (int) Math.min(nodes, Math.min(ramBytes, Integer.MAX_VALUE - 16) / (CODE + codeBytes));
    }

    /** What the vectors that {@code ramBytes} have room for take, with the table that finds them. */
    static long bytes(long ramBytes, int codeBytes, int nodes) {
        int capacity = capacity(ramBytes, codeBytes, nodes);
        return (long) capacity * (CODE + codeBytes) + CodeTable.bytes(capacity);
    }

    PopularVectors(long ramBytes, int codeBytes, int nodes) {
        this.codeBytes = codeBytes;
        recordBytes = CODE + codeBytes;
        capacity = capacity(ramBytes, codeBytes, nodes);
        data = new byte[capacity * recordBytes];
        table = new CodeTable(recordBytes);
        table.reset(data, 0);
    }

    /** Keeps the vector of {@code position}, which must not be kept already; false if there is no room. */
    boolean add(int position, byte[] from, int at) {
        int record = claimed.getAndIncrement();
        if (record >= capacity) return false;
        MergeLayout.putInt(data, record * recordBytes, position);
        System.arraycopy(from, at, data, record * recordBytes + CODE, codeBytes);
        return true;
    }

    /** Makes what was added findable. */
    void index() {
        table.reset(data, count());
        for (int r = 0; r < count(); r++) table.insert(r);
    }

    int count() {
        return Math.min(claimed.get(), capacity);
    }

    /** The record of {@code position}, or -1. */
    int find(int position) {
        return table.find(position);
    }

    int position(int record) {
        return MergeLayout.getInt(data, record * recordBytes);
    }

    byte[] data() {
        return data;
    }

    int offset(int record) {
        return record * recordBytes + CODE;
    }
}
