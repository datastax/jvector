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
import java.nio.ByteOrder;

/**
 * Record layouts and interval arithmetic. All working files hold fixed-width little-endian records.
 * <p>
 * A node has a global <em>id</em>, its source's base plus its ordinal there, and a <em>position</em>, its rank by
 * {@link Clusters}. A node that is left out has an id but no position. Every working file after the first refers to nodes by position, so an interval is a contiguous
 * range of the numbers its edges use.
 */
final class MergeLayout {
    private static final VarHandle INT = MethodHandles.byteArrayViewVarHandle(int[].class, ByteOrder.LITTLE_ENDIAN);
    private static final VarHandle FLOAT = MethodHandles.byteArrayViewVarHandle(float[].class, ByteOrder.LITTLE_ENDIAN);

    /** The nodes merged, which are the positions there are; and the ids there are, those of nodes left out and gaps included. */
    final int nodes, ids;
    final int degree, codeBytes, intervalNodes, halo, intervals;
    /** Cells a node is compared with at most: its own, which its position tells, and the {@code probes - 1} next nearest. */
    final int probes;

    // Scan record, in id order: code | degree | neighbour ids | next nearest cells
    final int scanDegree, scanNear, scanBytes;
    // Working record, sorted by position: position (8) | id | meta (see Interval) | code | neighbour positions
    // | next nearest cells
    static final int WORK_ID = 8, WORK_META = 12, WORK_CODE = 16;
    final int workAdjacency, workNear, workBytes;
    // Records that are a key and a vector: the vector follows the key
    static final int KEYED_CODE = 8;
    // A vector for an interval that lies outside it, sorted by (interval, position): interval << 32 | position | code
    final int remoteBytes;
    // A node that visits an interval, sorted by the first cell it is to be compared with there: cell << 32 | position | meta |
    // the other cells there, or -1 | code
    static final int GUEST_META = 8, GUEST_CELLS = 12;
    final int guestCode, guestBytes;
    // A new edge, sorted by (target, source): target << 32 | source
    static final int LINK_BYTES = 8;
    // Final adjacency, sorted by id: id (8) | degree | neighbour ids
    static final int FINAL_DEGREE = 8, FINAL_ADJACENCY = 12;
    final int finalBytes;

    MergeLayout(int nodes, int degree, int codeBytes, int intervalNodes, int halo, int probes) {
        this(nodes, nodes, degree, codeBytes, intervalNodes, halo, probes);
    }

    MergeLayout(int nodes, int ids, int degree, int codeBytes, int intervalNodes, int halo, int probes) {
        if (halo > intervalNodes) throw new IllegalArgumentException("the halo must fit in one interval");
        this.nodes = nodes;
        this.ids = ids;
        this.degree = degree;
        this.codeBytes = codeBytes;
        this.intervalNodes = Math.min(nodes, intervalNodes);
        this.halo = halo;
        this.probes = probes;
        this.intervals = (nodes + this.intervalNodes - 1) / this.intervalNodes;
        scanDegree = align(codeBytes, Integer.BYTES);
        scanNear = scanDegree + Integer.BYTES + degree * Integer.BYTES;
        scanBytes = scanNear + (probes - 1) * Integer.BYTES;
        workAdjacency = align(WORK_CODE + codeBytes, Integer.BYTES);
        workNear = workAdjacency + degree * Integer.BYTES;
        workBytes = align(workNear + (probes - 1) * Integer.BYTES, 64);
        remoteBytes = Long.BYTES + codeBytes;
        guestCode = GUEST_CELLS + Math.max(0, probes - 2) * Integer.BYTES;
        guestBytes = guestCode + codeBytes;
        finalBytes = FINAL_ADJACENCY + degree * Integer.BYTES;
    }

    /** This layout once it is known that fewer nodes are merged. */
    MergeLayout withNodes(int nodes) {
        return nodes == this.nodes ? this : new MergeLayout(nodes, ids, degree, codeBytes, Math.min(intervalNodes, nodes), Math.min(halo, Math.min(intervalNodes, nodes)), probes);
    }

    static int align(int bytes, int to) {
        return (bytes + to - 1) / to * to;
    }

    int intervalOf(int position) {
        return position / intervalNodes;
    }

    int start(int p) {
        return p * intervalNodes;
    }

    int end(int p) {
        return (int) Math.min(nodes, (long) (p + 1) * intervalNodes);
    }

    int haloStart(int p) {
        return Math.max(0, start(p) - halo);
    }

    int haloEnd(int p) {
        return Math.min(nodes, end(p) + halo);
    }

    static int getInt(byte[] b, int at) {
        return (int) INT.get(b, at);
    }

    static void putInt(byte[] b, int at, int v) {
        INT.set(b, at, v);
    }

    static void getInts(byte[] b, int at, int[] out, int off, int n) {
        for (int i = 0; i < n; i++) out[off + i] = (int) INT.get(b, at + i * Integer.BYTES);
    }

    static void putInts(byte[] b, int at, int[] in, int off, int n) {
        for (int i = 0; i < n; i++) INT.set(b, at + i * Integer.BYTES, in[off + i]);
    }

    static float getFloat(byte[] b, int at) {
        return (float) FLOAT.get(b, at);
    }

    static void putFloat(byte[] b, int at, float v) {
        FLOAT.set(b, at, v);
    }
}
