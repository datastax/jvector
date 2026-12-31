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

import java.util.Arrays;

/**
 * Phase 1's compute: chooses the provisional out-edges of a tile of consecutive nodes.
 * <p>
 * A node's candidates are
 * <ol>
 * <li>its existing neighbours, always;
 * <li>the nearest of the other sources' nodes in its {@link MergeOptions#probes} nearest cells, by comparing it with all
 *     of them that are in memory with its interval;
 * <li>the neighbours of the closest of those, for a number of rounds: a walk along the other source's own edges, which
 *     only follows nodes whose edges and vectors are in memory.
 * </ol>
 * The tile's nodes mostly share their cells, so each cell is read through once for the whole tile, a few vectors at a
 * time against every node that wants it. The other vectors a node needs are scattered over memory: which they are is
 * worked out one node ahead, so that they are fetched while the node before is compared with its own.
 * The closest candidates go to {@link DiversitySelector}. Every edge into the
 * other graph is also staged, to be offered to its target in Phase 3, and the node's vector is sent along, once, to each
 * other interval it has such an edge into.
 * <p>
 * One instance per thread.
 */
final class TilePruner implements DiversitySelector.Pool {
    private final MergeLayout layout;
    private final MergeOptions options;
    private final WorkingCodes codes;
    private final int poolLimit; // candidates an edge is chosen from
    private final int cellBlock; // vectors of a cell compared at a time
    private final Cells cells;
    private final Probes probes;
    private final int cellsPerOutput;
    private final DiversitySelector selector;
    private final EdgeRule rule;
    private final Outbox links, visitors;
    private byte[] queryCodes; // of the nodes compared with cells: the interval's, or a tile's of guests
    private Guests guests; // made when the first arrive
    private final int[] visited; // the intervals the current node's vector was sent to

    private Interval interval;
    private byte[][] arrays; // the interval's
    // Per node of the tile, its nearest candidates so far as (distance bits, position), and what enters them
    private final long[][] nearest;
    private final int[] nearestCount;
    private final int[] room; // for other candidates than the node's edges in its pool
    private final float[] nearestBar;
    // (whether it is another cell than the node's own, cell, node of the tile) for every cell a node wants
    private final long[] wanted;
    // Per node of the tile, the positions of each of its cells
    private final int[] cellStarts, cellEnds;
    // The nodes compared with a cell, as rows of the interval and of the tile, and what one call finds for them
    private final int[] queryRows, queryNodes, hitCounts, hitRows;
    private static final int DONE = -2;
    private final int[] groups; // the sources of the nodes compared with one cell, or -1 for one compared with all
    private final float[] bars, hitD2;

    private Node node, next; // the current node and the one after it
    private final long[] order;
    private final float[] distances; // one call's

    // The selector's pool, and the vectors of the edges it has chosen
    private final WorkingCodes.Rows pool, chosen;
    private final float[] chosenD2;
    private final int[] poolPosition;
    private final boolean[] poolNew;
    private final float[] poolD2;
    private int poolSize;

    long visitsMade, visitCompared, visitEdges, visitVectors;
    long prunedNodes, copiedNodes, newEdges, crossIntervalEdges, candidates, compared, wantedNodes;

    /** What is found for one node. */
    private static final class Node {
        int position, inTile;
        // The candidates: the vector's location, and as Interval.where tells it, and squared distance. A location stands
        // for a node: its position, if it is elsewhere, is with its vector, which is not read before it is fetched.
        final int[] locations;
        final long[] where;
        final float[] d2;
        final boolean[] expanded;
        /** The first {@code existing} are the node's edges, those up to {@code compared} were found in its cells. */
        int found, existing, compared;
        /** The vectors to compare the node with, then those that are only going to be copied. */
        final long[] wanted;
        int wantedCount;
        // The locations seen: an epoch-stamped hash set
        private final int[] seen, seenEpoch;
        private int epoch;

        Node(int maxFound) {
            locations = new int[maxFound];
            where = new long[maxFound];
            d2 = new float[maxFound];
            expanded = new boolean[maxFound];
            wanted = new long[maxFound];
            int capacity = seenCapacity(maxFound);
            seen = new int[capacity];
            seenEpoch = new int[capacity];
        }

        static int seenCapacity(long maxFound) {
            return Integer.highestOneBit((int) maxFound) * 4;
        }

        static long bytes(long maxFound) {
            return maxFound * (2 * Integer.BYTES + 2 * Long.BYTES + 1) + 2L * Integer.BYTES * seenCapacity(maxFound);
        }

        void start(int position, int inTile) {
            this.position = position;
            this.inTile = inTile;
            found = existing = compared = wantedCount = 0;
            if (++epoch == 0) {
                Arrays.fill(seenEpoch, 0);
                epoch = 1;
            }
        }

        /** Marks a location seen; false if it already was. */
        boolean see(int v) {
            int mask = seen.length - 1, s = (v * 0x9E3779B9 >>> 12) & mask;
            while (seenEpoch[s] == epoch) {
                if (seen[s] == v) return false;
                s = (s + 1) & mask;
            }
            seen[s] = v;
            seenEpoch[s] = epoch;
            return true;
        }

        void add(int location, long at, float distance) {
            locations[found] = location;
            where[found] = at;
            d2[found] = distance;
            expanded[found] = false;
            found++;
        }
    }

    /**
     * @param cells          {@code cellsPerOutput} for each output, in turn
     * @param links, visitors sorters of the new edges, and of the vectors sent to other intervals, null if there are none
     */
    TilePruner(MergeLayout layout, MergeOptions options, Cells cells, int cellsPerOutput, Probes probes, EdgeRule rule, ExternalSorter links, ExternalSorter visitors) {
        this.layout = layout;
        codes = rule.codes;
        this.rule = rule;
        cellBlock = codes.maxRows();
        this.options = options;
        this.cells = cells;
        this.cellsPerOutput = cellsPerOutput;
        this.probes = probes;
        poolLimit = options.poolSize(layout.degree);
        selector = new DiversitySelector(layout.degree, poolLimit, rule);
        this.links = new Outbox(links);
        this.visitors = visitors == null ? null : new Outbox(visitors);
        visited = new int[layout.degree];
        int nodes = options.tileNodes;
        nearest = new long[nodes][2 * poolLimit];
        nearestCount = new int[nodes];
        room = new int[nodes];
        nearestBar = new float[nodes];
        wanted = new long[nodes * layout.probes];
        cellStarts = new int[nodes * layout.probes];
        cellEnds = new int[nodes * layout.probes];
        queryRows = new int[nodes];
        queryNodes = new int[nodes];
        groups = new int[nodes];
        hitCounts = new int[nodes];
        hitRows = new int[nodes * cellBlock];
        hitD2 = new float[nodes * cellBlock];
        bars = new float[nodes];
        int maxFound = (int) maxFound(layout, options);
        node = new Node(maxFound);
        next = new Node(maxFound);
        distances = new float[maxFound];
        order = new long[maxFound];
        pool = codes.rows(poolLimit);
        chosen = codes.rows(layout.degree);
        chosenD2 = new float[layout.degree];
        poolPosition = new int[poolLimit];
        poolNew = new boolean[poolLimit];
        poolD2 = new float[poolLimit];
    }

    private static long maxFound(MergeLayout layout, MergeOptions options) {
        return layout.degree * (1L + (long) options.seeds * options.rounds) + options.poolSize(layout.degree);
    }

    /** What one pruner takes. */
    static long bytes(MergeLayout layout, MergeOptions options) {
        long poolSize = options.poolSize(layout.degree), nodes = options.tileNodes, stored = layout.codeBytes;
        long maxFound = maxFound(layout, options);
        return nodes * (2L * poolSize * Long.BYTES + 16L * layout.probes + 8L * 64 + 32)
               + 2 * Node.bytes(maxFound) + maxFound * (Long.BYTES + Float.BYTES)
               + (poolSize + layout.degree) * (stored + 32) + 2 * (64L << 10) + (options.visits ? nodes * (stored + 8 + 128L * options.visitEdges) : 0);
    }

    /** Prunes positions {@code [from, to)} of {@code interval}, at most a tile's worth, into {@code out}. */
    void prune(Interval interval, int from, int to, ProvisionalInterval out) {
        this.interval = interval;
        arrays = interval.arrays();
        queryCodes = interval.codes;
        compareWithCells(from, to - from);
        gather(next, from, 0);
        for (int u = from; u < to; u++) {
            Node current = next;
            next = node;
            node = current;
            if (u + 1 < to) gather(next, u + 1, u + 1 - from);
            else next.wantedCount = 0;
            prune(out);
        }
    }

    /** A tile of nodes that visit the interval. */
    private final class Guests {
        final int[] positions = new int[options.tileNodes], meta = new int[options.tileNodes];
        final byte[] codes = new byte[options.tileNodes * layout.codeBytes];
        final DiversitySelector selector = new DiversitySelector(Math.min(options.visitEdges, layout.degree), poolLimit, rule);
        // The (interval, position) pairs whose vector was sent for this tile: an epoch-stamped hash set
        final long[] sent = new long[4 * Integer.highestOneBit(2 * options.tileNodes * options.visitEdges)];
        final int[] sentEpoch = new int[sent.length];
        int count, epoch;

        /** Sends a vector to the interval of {@code to}, unless it is there. */
        void send(int to, int position, byte[] from, int at) {
            int p = layout.intervalOf(to);
            if (p == interval.number && position >= interval.lo && position < interval.hi || interval.finds(p, position)) return;
            long key = (long) p << 32 | position;
            int s = (int) (key * 0x9E3779B97F4A7C15L >>> 40) & sent.length - 1;
            for (; sentEpoch[s] == epoch; s = s + 1 & sent.length - 1) if (sent[s] == key) return;
            sent[s] = key;
            sentEpoch[s] = epoch;
            visitVectors++;
            visitors.add(p, position, from, at, layout.codeBytes);
        }
    }

    /** Compares nodes that visit {@code interval}, those at {@code guests}, with the cells they came for, and offers the best as new edges. */
    void pruneGuests(Interval interval, ExternalSorter.Segments segments, ExternalSorter.Cursor from) { // which the threads share
        this.interval = interval;
        if (guests == null) guests = new Guests();
        var g = guests;
        queryCodes = g.codes;
        while (true) {
            int pairs = 0;
            synchronized (from) {
                byte[] data = segments.data();
                for (g.count = 0; g.count < g.positions.length && from.hasNext(); from.advance(), g.count++) {
                    int at = from.offset(), t = g.count;
                    g.positions[t] = (int) from.key();
                    g.meta[t] = MergeLayout.getInt(data, at + MergeLayout.GUEST_META);
                    System.arraycopy(data, at + layout.guestCode, g.codes, t * layout.codeBytes, layout.codeBytes);
                    wanted[pairs++] = from.key() & ~0xffffffffL | t;
                    for (int p = 0; p < layout.probes - 2; p++) {
                        int cell = MergeLayout.getInt(data, at + MergeLayout.GUEST_CELLS + p * Integer.BYTES);
                        if (cell >= 0) wanted[pairs++] = (long) cell << 32 | t;
                    }
                }
            }
            if (g.count == 0) return;
            for (int t = 0; t < g.count; t++) {
                nearestCount[t] = 0;
                room[t] = options.visitPool;
                nearestBar[t] = Float.POSITIVE_INFINITY;
            }
            Arrays.sort(wanted, 0, pairs);
            long before = compared;
            for (int first = 0, end; first < pairs; first = end) {
                int cell = (int) (wanted[first] >>> 32);
                for (end = first + 1; end < pairs && wanted[end] >>> 32 == cell; end++) { }
                for (int w = first; w < end; w++) {
                    int meta = g.meta[(int) wanted[w]];
                    groups[w - first] = Interval.thinned(meta) ? -1 : Interval.origin(meta);
                }
                compareWithCell(cell, 0, first, end);
            }
            visitCompared += compared - before;
            compared = before;
            visitsMade += g.count;
            if (++g.epoch == 0) {
                Arrays.fill(g.sentEpoch, 0);
                g.epoch = 1;
            }
            for (int t = 0; t < g.count; t++) offerFound(g, t);
        }
    }

    private void offerFound(Guests g, int t) {
        keepNearest(t);
        poolSize = 0;
        int guest = g.positions[t];
        for (int c = 0; c < nearestCount[t]; c++) {
            int v = (int) nearest[t][c];
            if (v == guest) continue;
            poolPosition[poolSize] = v;
            poolD2[poolSize] = Float.intBitsToFloat((int) (nearest[t][c] >>> 32));
            pool.set(poolSize++, interval.codes, (v - interval.lo) * layout.codeBytes);
        }
        int m = g.selector.select(poolD2, poolSize, this);
        visitEdges += m;
        for (int e = 0; e < m; e++) {
            int v = poolPosition[g.selector.edges[e]];
            if ((options.visitOffers & 1) != 0) {
                links.add(guest, v, null, 0, 0);
                g.send(guest, v, interval.codes, (v - interval.lo) * layout.codeBytes);
            }
            if ((options.visitOffers & 2) != 0) {
                links.add(v, guest, null, 0, 0);
                g.send(v, guest, g.codes, t * layout.codeBytes);
            }
        }
    }

    /** Hands the staged edges to the sorters; call once the thread has no more tiles. */
    void flush() {
        links.flush();
        if (visitors != null) visitors.flush();
    }

    // ---- The nearest nodes of the other graphs ----

    private void compareWithCells(int from, int nodes) {
        int pairs = 0;
        for (int t = 0; t < nodes; t++) {
            nearestCount[t] = 0;
            int meta = interval.meta[from + t - interval.lo];
            room[t] = Interval.thinned(meta) ? poolLimit : poolLimit - Interval.degree(meta); // where its own source is compared, its edges are among the nearest
            nearestBar[t] = Float.POSITIVE_INFINITY;
            int slot = from + t - interval.lo, own = cells.cellOf(from + t), count = probes.of(own / cellsPerOutput);
            for (int p = 0; p < layout.probes; p++) {
                int cell = p == 0 ? own : p < count ? interval.near[slot * (layout.probes - 1) + p - 1] : -1;
                cellStarts[t * layout.probes + p] = cell < 0 ? 0 : cells.start(cell);
                cellEnds[t * layout.probes + p] = cell < 0 ? 0 : cells.end(cell);
                if (cell >= 0) wanted[pairs++] = (p == 0 ? 0 : 1L << 62) | (long) cell << 32 | t;
            }
        }
        // Own cells first: they hold the nearest nodes, which then keep most of the others out.
        Arrays.sort(wanted, 0, pairs);
        for (int first = 0, end; first < pairs; first = end) {
            long group = wanted[first] >>> 32;
            int cell = (int) group & 0x3fffffff;
            for (end = first + 1; end < pairs && wanted[end] >>> 32 == group; end++) { }
            for (int w = first; w < end; w++) {
                int meta = interval.meta[from + (int) wanted[w] - interval.lo];
                groups[w - first] = Interval.thinned(meta) ? -1 : Interval.origin(meta);
            }
            compareWithCell(cell, from - interval.lo, first, end);
        }
    }

    /**
     * Compares a cell's nodes with those among the pairs [first, end): each with the nodes of the other sources, which
     * its own source's edges cannot have found, and one that lost most of its edges with its own source's too.
     */
    private void compareWithCell(int cell, int firstRow, int first, int end) {
        // Consecutive nodes are mostly of one source, so there are few groups.
        for (int w = first; w < end; w++) {
            int source = groups[w - first], queries = 0;
            if (source == DONE) continue;
            for (int v = w; v < end; v++) {
                if (groups[v - first] != source) continue;
                groups[v - first] = DONE;
                int t = (int) wanted[v];
                queryNodes[queries] = t;
                queryRows[queries++] = firstRow + t;
            }
            if (source < 0) {
                compare(queries, cells.start(cell), cells.end(cell));
            } else {
                compare(queries, cells.start(cell), cells.start(cell, source));
                compare(queries, cells.end(cell, source), cells.end(cell));
            }
        }
    }

    /** Compares the first {@code queries} of {@link #queryNodes} with the nodes at [start, stop) that are in memory. */
    private void compare(int queries, int start, int stop) {
        wantedNodes += (long) queries * (stop - start);
        start = Math.max(start, interval.lo);
        stop = Math.min(stop, interval.hi);
        if (start >= stop) return;
        compared += (long) queries * (stop - start);
        for (int b = start; b < stop; b += cellBlock) {
            int n = Math.min(cellBlock, stop - b);
            for (int q = 0; q < queries; q++) bars[q] = nearestBar[queryNodes[q]];
            codes.nearest(queryCodes, layout.codeBytes, queryRows, queries, interval.codes, layout.codeBytes,
                          b - interval.lo, n, bars, hitCounts, hitRows, hitD2);
            for (int q = 0; q < queries; q++) {
                int t = queryNodes[q];
                for (int h = q * n; h < q * n + hitCounts[q]; h++) {
                    if (hitD2[h] < nearestBar[t]) offer(t, hitD2[h], hitRows[h] + interval.lo);
                }
            }
        }
    }

    private void offer(int t, float d2, int position) {
        long[] list = nearest[t];
        // Non-negative floats order as their bits do.
        list[nearestCount[t]++] = (long) Float.floatToRawIntBits(d2) << 32 | position;
        if (nearestCount[t] == list.length) keepNearest(t);
    }

    private void keepNearest(int t) {
        long[] list = nearest[t];
        if (nearestCount[t] <= room[t]) return;
        DiversitySelector.smallestFirst(list, nearestCount[t], room[t]);
        nearestCount[t] = room[t];
        nearestBar[t] = Float.intBitsToFloat((int) (list[room[t] - 1] >>> 32));
    }

    // ---- One node ----

    /** Lists the candidates of position {@code u}, and the vectors it has to be compared with. */
    private void gather(Node n, int u, int t) {
        int slot = u - interval.lo, degree = Interval.degree(interval.meta[slot]);
        n.start(u, t);
        n.see(Interval.locationOfSlot(slot));
        keepNearest(t);
        if (nearestCount[t] == 0) return;
        for (int e = slot * layout.degree; e < slot * layout.degree + degree; e++) {
            int location = interval.locationOfNeighbour(e);
            if (location == Interval.ABSENT) throw new IllegalStateException("no vector for neighbour " + interval.adjacency[e] + " of " + u);
            if (n.see(location)) n.add(location, interval.where(location), 0);
        }
        n.existing = n.found;
        for (int c = 0; c < nearestCount[t]; c++) {
            int location = Interval.locationOfSlot((int) nearest[t][c] - interval.lo);
            if (!n.see(location)) continue; // itself or an edge of it, which only a node compared with its own source finds
            n.add(location, interval.where(location), Float.intBitsToFloat((int) (nearest[t][c] >>> 32)));
        }
        n.compared = n.found;
        if (options.rounds > 0) follow(n);
        int own = n.found - n.compared;
        System.arraycopy(n.where, 0, n.wanted, 0, n.existing);
        System.arraycopy(n.where, n.compared, n.wanted, n.existing, own);
        System.arraycopy(n.where, n.existing, n.wanted, n.existing + own, n.compared - n.existing);
        n.wantedCount = n.found;
    }

    /** Compares the current node with what was gathered, while the next one's vectors are fetched, and chooses its edges. */
    private void prune(ProvisionalInterval out) {
        int u = node.position, t = node.inTile;
        int slot = u - interval.lo, i = u - interval.start, degree = Interval.degree(interval.meta[slot]);
        if (nearestCount[t] == 0) { // nothing of the other graphs nearby: its edges may still reach this node in Phase 3
            copiedNodes++;
            out.setCount(i, degree);
            for (int e = 0; e < degree; e++) out.setEdge(i, e, interval.adjacency[slot * layout.degree + e]);
            return;
        }
        int existing = node.existing, followed = node.found - node.compared;
        codes.distances(interval.codes, slot * layout.codeBytes, arrays, node.wanted, existing + followed, next.wanted, next.wantedCount, distances);
        System.arraycopy(distances, 0, node.d2, 0, existing);
        System.arraycopy(distances, existing, node.d2, node.compared, followed);
        for (int round = 1; round < options.rounds; round++) {
            int first = node.found;
            follow(node);
            System.arraycopy(node.where, first, node.wanted, 0, node.found - first);
            codes.distances(interval.codes, slot * layout.codeBytes, arrays, node.wanted, node.found - first, next.wanted, 0, distances);
            System.arraycopy(distances, 0, node.d2, first, node.found - first);
        }
        candidates += node.found - existing;

        fillPool(existing);
        int m = selector.select(poolD2, poolSize, this);
        prunedNodes++;
        out.setCount(i, m);
        int sentTo = 0;
        for (int e = 0; e < m; e++) {
            int c = selector.edges[e], v = poolPosition[c];
            out.setEdge(i, e, v);
            if (!poolNew[c]) continue;
            newEdges++;
            links.add(v, u, null, 0, 0);
            int p = layout.intervalOf(v);
            if (p == interval.number) continue;
            crossIntervalEdges++;
            boolean sent = interval.finds(p, u);
            for (int k = 0; k < sentTo && !sent; k++) sent = visited[k] == p;
            if (sent) continue;
            visited[sentTo++] = p;
            visitors.add(p, u, interval.codes, slot * layout.codeBytes, layout.codeBytes);
        }
    }

    /** Adds the nodes that the closest other-graph nodes not followed yet have edges to, without their distances. */
    private void follow(Node n) {
        int limit = n.found, meta = interval.meta[n.position - interval.lo], source = Interval.origin(meta);
        boolean thinned = Interval.thinned(meta);
        for (int s = 0; s < options.seeds; s++) {
            int seed = -1;
            for (int f = n.existing; f < limit; f++) {
                if (!n.expanded[f] && (seed < 0 || n.d2[f] < n.d2[seed])) seed = f;
            }
            if (seed < 0) break;
            n.expanded[seed] = true;
            int slot = Interval.slot(n.locations[seed]);
            if (slot < 0) continue; // its edges are not in memory
            int from = slot * layout.degree;
            for (int e = from; e < from + Interval.degree(interval.meta[slot]); e++) {
                int location = interval.locationOfNeighbour(e);
                if (location == Interval.ABSENT || !n.see(location) || wasCompared(location, n.inTile, source, thinned)) continue;
                n.add(location, interval.where(location), 0);
            }
        }
    }

    /** Whether a node was in memory in one of the cells of the tile's node t: then it is among the nearest already, or too far. */
    private boolean wasCompared(int location, int t, int source, boolean thinned) {
        int slot = Interval.slot(location), v = interval.lo + slot;
        if (slot < 0) return false;
        for (int p = 0; p < layout.probes; p++) {
            int from = cellStarts[t * layout.probes + p];
            if (v >= from && v < cellEnds[t * layout.probes + p]) return thinned || Interval.origin(interval.meta[slot]) != source;
        }
        return false;
    }

    /** The existing neighbours, then the closest others. */
    private void fillPool(int existing) {
        int others = node.found - existing, space = poolLimit - existing;
        for (int f = 0; f < others; f++) {
            order[f] = (long) Float.floatToRawIntBits(node.d2[existing + f]) << 32 | (existing + f);
        }
        if (others > space) {
            DiversitySelector.smallestFirst(order, others, space);
            others = space;
        }
        poolSize = 0;
        for (int f = 0; f < existing; f++) pool(f, false);
        for (int o = 0; o < others; o++) pool((int) order[o], true);
    }

    private void pool(int f, boolean isNew) {
        int c = poolSize++;
        poolPosition[c] = interval.position(node.locations[f]);
        poolD2[c] = node.d2[f];
        poolNew[c] = isNew;
        pool.set(c, arrays[(int) node.where[f] & 3], (int) (node.where[f] >> 2));
    }

    @Override
    public void choose(int candidate, int nth) {
        chosen.set(nth, pool, candidate);
    }

    @Override
    public float nearestChosen(int candidate, int count) {
        return chosen.nearest(pool, candidate, count, chosenD2);
    }

    /** Stages one thread's new edges, so the shared sorter is locked once per 64 KB. */
    static final class Outbox {
        private final ExternalSorter sorter;
        private final byte[] buf;
        private int used;

        Outbox(ExternalSorter sorter) {
            this.sorter = sorter;
            this.buf = new byte[(64 << 10) / sorter.recordBytes * sorter.recordBytes];
        }

        /** A record with the key {@code high << 32 | low}, and a vector if {@code codeBytes} is not 0. */
        void add(int high, int low, byte[] codes, int at, int codeBytes) {
            ExternalSorter.putLong(buf, used, (long) high << 32 | low);
            if (codeBytes > 0) System.arraycopy(codes, at, buf, used + MergeLayout.KEYED_CODE, codeBytes);
            used += sorter.recordBytes;
            if (used == buf.length) flush();
        }

        void flush() {
            sorter.append(buf, 0, used / sorter.recordBytes);
            used = 0;
        }
    }
}
