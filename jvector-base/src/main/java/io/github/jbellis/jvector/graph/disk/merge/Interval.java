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

/**
 * A vertex interval with its halo: the vectors and edges of the nodes at positions {@code [lo, hi)}, and the vectors
 * of every source neighbour of the interval's own nodes {@code [start, end)} that lies outside that range, either read
 * for the interval or among the {@link PopularVectors}. In Phase 3 also the vectors of its visitors, the nodes elsewhere
 * that chose one of its nodes as a new neighbour.
 */
final class Interval {
    private final MergeLayout layout;
    private final PopularVectors popular;
    private final Keyed remote, visitors;
    private final ExternalSorter.Segments work;
    int number, start, end, lo, hi;
    private int reading = -1; // the interval whose own nodes are being read ahead
    /** By slot, position minus {@link #lo}: see {@link #meta(int, boolean, int)}. */
    final int[] meta;
    final int[] adjacency;
    /**
     * Where the vector of each neighbour in {@link #adjacency} is. Finding one that is not here means reading several
     * places in large tables, and nodes near each other want many of the same: so all are found once, by {@link #load}.
     * Null where they are not needed as often, after pruning, or are all here.
     */
    private final int[] locations;
    /** By slot, the next nearest cells after the node's own, nearest first; -1 where there is none. */
    final int[] near;
    final byte[] codes;

    /**
     * @param work        for the layout's work records, only used during {@link #load}, so intervals that are not loaded
     *                    at the same time can share it
     * @param remoteCodes a finished sorter of the remote records
     * @param visitors    one of the visitors' vectors, or null before Phase 3
     */
    Interval(MergeLayout layout, ExternalSorter.Segments work, ExternalSorter remoteCodes, ExternalSorter visitors, PopularVectors popular) {
        this(layout, work, remoteCodes, visitors, popular, new byte[Math.multiplyExact(slots(layout), layout.codeBytes)]);
    }

    private Interval(MergeLayout layout, ExternalSorter.Segments work, ExternalSorter remoteCodes, ExternalSorter visitors, PopularVectors popular, byte[] codes) {
        this.layout = layout;
        this.popular = popular;
        this.work = work;
        remote = remoteCodes == null ? null : new Keyed(remoteCodes);
        this.visitors = visitors == null ? null : new Keyed(visitors);
        int slots = slots(layout);
        meta = new int[slots];
        adjacency = new int[Math.multiplyExact(slots, layout.degree)];
        locations = remoteCodes == null || visitors != null ? null : new int[adjacency.length];
        near = new int[Math.multiplyExact(slots, layout.probes - 1)];
        this.codes = codes;
    }

    private static int slots(MergeLayout layout) {
        return (int) Math.min(layout.nodes, layout.intervalNodes + 2L * layout.halo);
    }

    /** What an interval takes for its own nodes and halo, its vectors included. */
    static long ownBytes(MergeLayout layout) {
        return (long) slots(layout) * (Integer.BYTES * (layout.degree + layout.probes) + layout.codeBytes);
    }

    /** What an interval loaded without visitors takes besides, to know where its nodes' neighbours are. */
    static long locationBytes(MergeLayout layout) {
        return (long) slots(layout) * Integer.BYTES * layout.degree;
    }

    /** What {@code records} vectors from elsewhere take, with the table that finds them. */
    static long keyedBytes(MergeLayout layout, long records) {
        return records * layout.remoteBytes + CodeTable.bytes((int) Math.min(records, Integer.MAX_VALUE / 8));
    }

    /** An interval of all the layout's nodes, whose vectors are in {@code codes} by position; the rest is for the caller to fill in. */
    Interval(MergeLayout layout, byte[] codes) {
        this(layout, null, null, null, null, codes);
        end = hi = layout.nodes;
    }

    /** The largest number of source graphs, and the largest degree. */
    static final int MOST_SOURCES = 1 << 15, MOST_DEGREE = (1 << 15) - 1;
    private static final int THINNED = 1 << 15;

    /** @param thinned whether the node lost most of its edges, to nodes that are left out */
    static int meta(int source, boolean thinned, int degree) {
        return source << 16 | (thinned ? THINNED : 0) | degree;
    }

    static int origin(int meta) {
        return meta >>> 16;
    }

    static boolean thinned(int meta) {
        return (meta & THINNED) != 0;
    }

    static int degree(int meta) {
        return meta & MOST_DEGREE;
    }

    /**
     * Starts reading the nodes of interval {@code p}, to be loaded next without a previous one, while this interval is
     * still in use: where they are read to is only needed during a load. What {@code p} wants from elsewhere has to wait.
     */
    void readAhead(int p) {
        work.start(layout.haloStart(p), layout.haloEnd(p));
        reading = p;
    }

    /**
     * Loads interval {@code p}. The nodes it shares with {@code previous}, interval p-1 or null, are copied from it;
     * that interval is only read, so it may still be in use.
     */
    void load(int p, Interval previous, Workers workers) throws IOException {
        boolean started = reading == p && previous == null;
        reading = -1;
        number = p;
        start = layout.start(p);
        end = layout.end(p);
        lo = layout.haloStart(p);
        hi = layout.haloEnd(p);
        int have = previous == null ? lo : previous.hi;
        if (!started) work.start(have, hi);
        remote.start(p);
        if (visitors != null) visitors.start(p);
        if (previous != null) {
            int from = lo - previous.lo, n = have - lo;
            System.arraycopy(previous.meta, from, meta, 0, n);
            System.arraycopy(previous.adjacency, from * layout.degree, adjacency, 0, n * layout.degree);
            System.arraycopy(previous.near, from * (layout.probes - 1), near, 0, n * (layout.probes - 1));
            System.arraycopy(previous.codes, from * layout.codeBytes, codes, 0, n * layout.codeBytes);
        }
        work.finish();
        workers.forEachBlock(have, hi, 1024, w -> null, (none, from, to) -> {
            int position = from;
            for (var c = work.cursor(from, to); c.hasNext(); c.advance(), position++) {
                if (c.key() != position) throw new IOException("the sorted runs miss position " + position);
                byte[] data = work.data();
                int slot = position - lo, at = c.offset();
                meta[slot] = MergeLayout.getInt(data, at + MergeLayout.WORK_META);
                System.arraycopy(data, at + MergeLayout.WORK_CODE, codes, slot * layout.codeBytes, layout.codeBytes);
                MergeLayout.getInts(data, at + layout.workAdjacency, adjacency, slot * layout.degree, degree(meta[slot]));
                MergeLayout.getInts(data, at + layout.workNear, near, slot * (layout.probes - 1), layout.probes - 1);
            }
            if (position != to) throw new IOException("the sorted runs miss position " + position);
        });
        remote.finish(workers);
        if (visitors != null) visitors.finish(workers);
        if (locations == null) return;
        workers.forEachBlock(lo, hi, 1024, w -> null, (none, from, to) -> {
            for (int slot = from - lo; slot < to - lo; slot++) {
                int first = slot * layout.degree;
                for (int e = first; e < first + degree(meta[slot]); e++) locations[e] = locate(adjacency[e]);
            }
        });
    }

    /** Allocates what loads need for vectors from elsewhere, once, from the most any interval has. */
    void makeRoom(long remoteRecords, long visitorRecords) {
        remote.segments.makeRoom(remoteRecords);
        if (visitors != null) visitors.segments.makeRoom(visitorRecords);
    }

    /** Gives the memory of the vectors from elsewhere back. */
    void close() {
        remote.segments.close();
        if (visitors != null) visitors.segments.close();
    }

    /** The vectors of one interval from a sorter of (interval, position) records, findable by position. */
    private final class Keyed {
        final ExternalSorter.Segments segments;
        final CodeTable table = new CodeTable(layout.remoteBytes);

        Keyed(ExternalSorter sorter) {
            segments = sorter.new Segments();
        }

        void start(int p) {
            segments.start((long) p << 32, (long) (p + 1) << 32);
        }

        void finish(Workers workers) throws IOException {
            segments.finish();
            table.reset(segments.data(), segments.loaded());
            workers.forEachBlock(0, segments.loaded(), 4096, w -> null, (none, from, to) -> {
                for (int r = from; r < to; r++) if (segments.contains(segments.key(r))) table.insert(r);
            });
        }
    }

    int remoteCount() {
        return remote.segments.count();
    }

    static final int ABSENT = -1;
    private static final byte[] NONE = new byte[0];
    // A location is a record's index in one of these, times four, plus which
    private static final int HERE = 0, REMOTE = 1, POPULAR = 2, VISITOR = 3;

    /** Where the vector at {@code position} is, for {@link #vectors} and {@link #offset}, or {@link #ABSENT}. */
    int locate(int position) {
        if (position >= lo && position < hi) return (position - lo) << 2 | HERE;
        int record = popular == null ? -1 : popular.find(position);
        if (record >= 0) return record << 2 | POPULAR;
        record = remote == null ? -1 : remote.table.find(position);
        if (record >= 0) return record << 2 | REMOTE;
        record = visitors == null ? -1 : visitors.table.find(position);
        return record >= 0 ? record << 2 | VISITOR : ABSENT;
    }

    /** What {@link #locate} finds for the neighbour at {@code adjacency[e]}. */
    int locationOfNeighbour(int e) {
        return locations == null ? locate(adjacency[e]) : locations[e];
    }

    /** The slot of the node whose vector is at {@code location}, or -1 if it is not one of this interval's or its halo's. */
    static int slot(int location) {
        return (location & 3) == HERE ? location >>> 2 : -1;
    }

    static int locationOfSlot(int slot) {
        return slot << 2 | HERE;
    }

    /** The inverse of {@link #locate}. */
    int position(int location) {
        int record = location >>> 2;
        switch (location & 3) {
            case HERE: return lo + record;
            case POPULAR: return popular.position(record);
            default: return MergeLayout.getInt(vectors(location), record * layout.remoteBytes);
        }
    }

    /** The array that holds the vector {@link #locate} found. */
    byte[] vectors(int location) {
        switch (location & 3) {
            case HERE: return codes;
            case REMOTE: return remote.segments.data();
            case POPULAR: return popular.data();
            default: return visitors.segments.data();
        }
    }

    /** The vector's offset in that array. */
    int offset(int location) {
        int record = location >>> 2;
        switch (location & 3) {
            case HERE: return record * layout.codeBytes;
            case POPULAR: return popular.offset(record);
            default: return record * layout.remoteBytes + MergeLayout.KEYED_CODE;
        }
    }

    /** The arrays {@link #vectors} returns until the next load, by the lowest bits of a location. */
    byte[][] arrays() {
        return new byte[][] {codes, remote == null ? NONE : remote.segments.data(), popular == null ? NONE : popular.data(),
                             visitors == null ? NONE : visitors.segments.data()};
    }

    /** The vector's {@link #offset} times four, plus the index of its array in {@link #arrays}. */
    long where(int location) {
        return (long) offset(location) << 2 | location & 3;
    }

    /** Whether interval {@code p} finds the vector at {@code position}, one of this interval's, without being sent it. */
    boolean finds(int p, int position) {
        return position >= layout.haloStart(p) && position < layout.haloEnd(p) || popular != null && popular.find(position) >= 0;
    }

    // The vectors in memory, numbered: the interval's and its halo's by slot, those read for it, and the popular ones

    /** How many numbers {@link #indexOf} may give. */
    int vectorCount() {
        return hi - lo + remote.segments.loaded() + (popular == null ? 0 : popular.count());
    }

    /** The most {@link #vectorCount} can be for any interval, once there is {@link #makeRoom room}. */
    int mostVectors() {
        return Math.addExact(slots(layout), Math.addExact(remote.segments.data().length / layout.remoteBytes, popular == null ? 0 : popular.count()));
    }

    int indexOf(int location) {
        int record = location >>> 2;
        switch (location & 3) {
            case HERE: return record;
            case REMOTE: return hi - lo + record;
            case POPULAR: return hi - lo + remote.segments.loaded() + record;
            default: throw new IllegalArgumentException("a visitor's location");
        }
    }

    /** The inverse of {@link #indexOf}. */
    int locationAt(int index) {
        int read = index - (hi - lo), record = read - remote.segments.loaded();
        return read < 0 ? index << 2 | HERE : record < 0 ? read << 2 | REMOTE : record << 2 | POPULAR;
    }

    /** Copies the vector at {@code position} into a row; false if it is not in memory. */
    boolean vector(int position, WorkingCodes.Rows rows, int row) {
        int location = locate(position);
        if (location == ABSENT) return false;
        rows.set(row, vectors(location), offset(location));
        return true;
    }
}
