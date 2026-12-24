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

package io.github.jbellis.jvector.example.merge;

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
    /** By slot, position minus {@link #lo}: bit 0 the source graph, then the degree. */
    final int[] meta;
    final int[] adjacency;
    /** By slot, the next nearest cells after the node's own, nearest first; -1 where there is none. */
    final int[] near;
    final byte[] codes;

    /**
     * @param runs, remoteCodes finished sorters of the layout's work and remote records
     * @param visitors          one of the visitors' vectors, or null before Phase 3
     */
    Interval(MergeLayout layout, ExternalSorter runs, ExternalSorter remoteCodes, ExternalSorter visitors, PopularVectors popular) {
        this.layout = layout;
        this.popular = popular;
        work = runs == null ? null : runs.new Segments();
        remote = remoteCodes == null ? null : new Keyed(remoteCodes);
        this.visitors = visitors == null ? null : new Keyed(visitors);
        int slots = Math.min(layout.nodes, layout.intervalNodes + 2 * layout.halo);
        meta = new int[slots];
        adjacency = new int[Math.multiplyExact(slots, layout.degree)];
        near = new int[Math.multiplyExact(slots, layout.probes - 1)];
        codes = new byte[Math.multiplyExact(slots, layout.codeBytes)];
    }

    /** An interval of all the layout's nodes, for the caller to fill in. */
    Interval(MergeLayout layout) {
        this(layout, null, null, null, null);
        end = hi = layout.nodes;
    }

    static int origin(int meta) {
        return meta & 1;
    }

    static int degree(int meta) {
        return meta >>> 1;
    }

    /**
     * Loads interval {@code p}. The nodes it shares with {@code previous}, interval p-1 or null, are copied from it;
     * that interval is only read, so it may still be in use.
     */
    void load(int p, Interval previous, Workers workers) throws IOException {
        number = p;
        start = layout.start(p);
        end = layout.end(p);
        lo = layout.haloStart(p);
        hi = layout.haloEnd(p);
        int have = previous == null ? lo : previous.hi;
        work.start(have, hi);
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

    /** Whether interval {@code p} finds the vector at {@code position}, one of this interval's, without being sent it. */
    boolean finds(int p, int position) {
        return position >= layout.haloStart(p) && position < layout.haloEnd(p) || popular != null && popular.find(position) >= 0;
    }

    /** Copies the vector at {@code position} into a row; false if it is not in memory. */
    boolean vector(int position, Int8Rows rows, int row) {
        int location = locate(position);
        if (location == ABSENT) return false;
        rows.set(row, vectors(location), offset(location));
        return true;
    }
}
