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

import java.util.Arrays;

/**
 * Phase 1's compute: chooses the provisional out-edges of a tile of consecutive nodes.
 * <p>
 * A node's candidates are
 * <ol>
 * <li>its existing neighbours, always;
 * <li>the nearest of the other graph's nodes in its {@link MergeOptions#probes} nearest cells, by comparing it with all
 *     of them that are in memory with its interval;
 * <li>the neighbours of the closest of those, for a number of rounds: a walk along the other graph's own edges, which
 *     only follows nodes whose edges and vectors are in memory.
 * </ol>
 * The tile's nodes mostly share their cells, so each cell is read through once for the whole tile, a few vectors at a
 * time against every node that wants it. The closest candidates go to {@link DiversitySelector}. Every edge into the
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
    private final DiversitySelector selector;
    private final Outbox links, visitors;
    private final int[] visited; // the intervals the current node's vector was sent to

    private Interval interval;
    // The tile's nodes; per node, its nearest candidates so far as (distance bits, position), and what enters them
    private final WorkingCodes.Rows tile;
    private final long[][] nearest;
    private final int[] nearestCount;
    private final int[] room; // for other candidates than the node's edges in its pool
    private final float[] nearestBar;
    // (whether it is another cell than the node's own, cell, node of the tile) for every cell a node wants
    private final long[] wanted;
    // Per node of the tile, the positions of the other graph's nodes in each of its cells
    private final int[] cellStarts, cellEnds;
    // The nodes compared with a cell, as rows of the interval and of the tile, and what one call finds for them
    private final int[] queryRows, queryNodes, hitCounts, hitRows;
    private final float[] bars, hitD2;

    // Everything found for the current node: position, where the interval has its vector, and squared distance
    private final int[] foundPosition, foundAt;
    private final float[] foundD2;
    private final boolean[] expanded;
    private int found;
    // One round's candidates before they are compared: position and location
    private final int[] followedPosition, followedAt;
    private final long[] order;

    // The selector's pool, and the vectors of the edges it has chosen
    private final WorkingCodes.Rows pool, chosen;
    private final float[] chosenD2;
    private final int[] poolPosition;
    private final boolean[] poolNew;
    private final float[] poolD2;
    private int poolSize;

    // The positions seen for the current node: an epoch-stamped hash set
    private final int[] seen, seenEpoch;
    private int epoch;

    long prunedNodes, copiedNodes, newEdges, crossIntervalEdges, candidates, compared, wantedNodes;

    /** @param links, visitors sorters of the new edges, and of the vectors sent to other intervals */
    TilePruner(MergeLayout layout, MergeOptions options, Cells cells, EdgeRule rule, ExternalSorter links, ExternalSorter visitors) {
        this.layout = layout;
        codes = rule.codes;
        cellBlock = codes.maxRows();
        this.options = options;
        this.cells = cells;
        poolLimit = options.poolSize(layout.degree);
        selector = new DiversitySelector(layout.degree, poolLimit, rule);
        this.links = new Outbox(links);
        this.visitors = new Outbox(visitors);
        visited = new int[layout.degree];
        int nodes = options.tileNodes;
        tile = codes.rows(nodes);
        nearest = new long[nodes][2 * poolLimit];
        nearestCount = new int[nodes];
        room = new int[nodes];
        nearestBar = new float[nodes];
        wanted = new long[nodes * layout.probes];
        cellStarts = new int[nodes * layout.probes];
        cellEnds = new int[nodes * layout.probes];
        queryRows = new int[nodes];
        queryNodes = new int[nodes];
        hitCounts = new int[nodes];
        hitRows = new int[nodes * cellBlock];
        hitD2 = new float[nodes * cellBlock];
        bars = new float[nodes];
        int maxFound = layout.degree * (1 + options.seeds * options.rounds) + poolLimit;
        foundPosition = new int[maxFound];
        followedPosition = new int[layout.degree * options.seeds];
        followedAt = new int[layout.degree * options.seeds];
        foundAt = new int[maxFound];
        foundD2 = new float[maxFound];
        expanded = new boolean[maxFound];
        order = new long[maxFound];
        pool = codes.rows(poolLimit);
        chosen = codes.rows(layout.degree);
        chosenD2 = new float[layout.degree];
        poolPosition = new int[poolLimit];
        poolNew = new boolean[poolLimit];
        poolD2 = new float[poolLimit];
        int capacity = Integer.highestOneBit(maxFound) * 4;
        seen = new int[capacity];
        seenEpoch = new int[capacity];
    }

    /** What one pruner takes. */
    static long bytes(MergeLayout layout, MergeOptions options) {
        long poolSize = options.poolSize(layout.degree), nodes = options.tileNodes, stored = layout.codeBytes;
        long maxFound = layout.degree * (1L + (long) options.seeds * options.rounds) + poolSize;
        return nodes * (stored + 2L * poolSize * Long.BYTES + 16L * layout.probes + 8L * 64 + 32)
               + maxFound * (8 * Integer.BYTES + 1 + 2 * Long.BYTES + 4 * 2 * Integer.BYTES) + 8L * layout.degree * options.seeds
               + (poolSize + layout.degree) * (stored + 32) + 2 * (64L << 10);
    }

    /** Prunes positions {@code [from, to)} of {@code interval}, at most a tile's worth, into {@code out}. */
    void prune(Interval interval, int from, int to, ProvisionalInterval out) {
        this.interval = interval;
        for (int u = from; u < to; u++) interval.vector(u, tile, u - from);
        compareWithCells(from, to - from);
        for (int u = from; u < to; u++) prune(u, u - from, out);
    }

    /** Hands the staged edges to the sorters; call once the thread has no more tiles. */
    void flush() {
        links.flush();
        visitors.flush();
    }

    // ---- The nearest nodes of the other graph ----

    private void compareWithCells(int from, int nodes) {
        int pairs = 0;
        for (int t = 0; t < nodes; t++) {
            nearestCount[t] = 0;
            room[t] = poolLimit - Interval.degree(interval.meta[from + t - interval.lo]);
            nearestBar[t] = Float.POSITIVE_INFINITY;
            int slot = from + t - interval.lo, other = 1 - Interval.origin(interval.meta[slot]);
            for (int p = 0; p < layout.probes; p++) {
                int cell = p == 0 ? cells.cellOf(from + t) : interval.near[slot * (layout.probes - 1) + p - 1];
                cellStarts[t * layout.probes + p] = cell < 0 ? 0 : cells.start(cell, other);
                cellEnds[t * layout.probes + p] = cell < 0 ? 0 : cells.end(cell, other);
                if (cell >= 0) wanted[pairs++] = (p == 0 ? 0 : 1L << 62) | (long) cell << 32 | t;
            }
        }
        // Own cells first: they hold the nearest nodes, which then keep most of the others out.
        Arrays.sort(wanted, 0, pairs);
        for (int first = 0, end; first < pairs; first = end) {
            long group = wanted[first] >>> 32;
            int cell = (int) group & 0x3fffffff;
            for (end = first + 1; end < pairs && wanted[end] >>> 32 == group; end++) { }
            compareWithCell(cell, 0, from, first, end);
            compareWithCell(cell, 1, from, first, end);
        }
    }

    /** Compares graph {@code graph}'s nodes of a cell with the other graph's nodes among the pairs [first, end). */
    private void compareWithCell(int cell, int graph, int from, int first, int end) {
        int queries = 0;
        for (int w = first; w < end; w++) {
            int t = (int) wanted[w];
            if (graphOf(from + t) == graph) continue;
            queryNodes[queries] = t;
            queryRows[queries++] = from + t - interval.lo;
        }
        int start = cells.start(cell, graph), stop = cells.end(cell, graph);
        wantedNodes += (long) queries * (stop - start);
        start = Math.max(start, interval.lo);
        stop = Math.min(stop, interval.hi);
        if (queries == 0 || start >= stop) return;
        compared += (long) queries * (stop - start);
        for (int b = start; b < stop; b += cellBlock) {
            int n = Math.min(cellBlock, stop - b);
            for (int q = 0; q < queries; q++) bars[q] = nearestBar[queryNodes[q]];
            codes.nearest(interval.codes, layout.codeBytes, queryRows, queries, interval.codes, layout.codeBytes,
                          b - interval.lo, n, bars, hitCounts, hitRows, hitD2);
            for (int q = 0; q < queries; q++) {
                int t = queryNodes[q];
                for (int h = q * n; h < q * n + hitCounts[q]; h++) {
                    if (hitD2[h] < nearestBar[t]) offer(t, hitD2[h], hitRows[h] + interval.lo);
                }
            }
        }
    }

    private int graphOf(int position) {
        return Interval.origin(interval.meta[position - interval.lo]);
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

    private void prune(int u, int t, ProvisionalInterval out) {
        int slot = u - interval.lo, i = u - interval.start, degree = Interval.degree(interval.meta[slot]);
        keepNearest(t);
        if (nearestCount[t] == 0) { // nothing of the other graph nearby: its edges may still reach this node in Phase 3
            copiedNodes++;
            out.setCount(i, degree);
            for (int e = 0; e < degree; e++) out.setEdge(i, e, interval.adjacency[slot * layout.degree + e]);
            return;
        }
        nextEpoch();
        see(u);
        found = 0;
        for (int e = slot * layout.degree; e < slot * layout.degree + degree; e++) {
            int v = interval.adjacency[e];
            if (see(v) && !find(v, t)) throw new IllegalStateException("no vector for neighbour " + v + " of " + u);
        }
        int existing = found;
        for (int c = 0; c < nearestCount[t]; c++) {
            int v = (int) nearest[t][c];
            see(v);
            add(v, interval.locate(v), Float.intBitsToFloat((int) (nearest[t][c] >>> 32)));
        }
        for (int round = 0; round < options.rounds; round++) expand(existing, t);
        candidates += found - existing;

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

    /** Follows the edges of the closest other-graph nodes not followed yet. */
    private void expand(int existing, int t) {
        int limit = found, followed = 0;
        for (int s = 0; s < options.seeds; s++) {
            int seed = -1;
            for (int f = existing; f < limit; f++) {
                if (!expanded[f] && (seed < 0 || foundD2[f] < foundD2[seed])) seed = f;
            }
            if (seed < 0) break;
            expanded[seed] = true;
            int slot = foundPosition[seed] - interval.lo;
            if (slot < 0 || foundPosition[seed] >= interval.hi) continue; // its edges are not in memory
            int from = slot * layout.degree;
            for (int e = from; e < from + Interval.degree(interval.meta[slot]); e++) {
                int v = interval.adjacency[e];
                if (!see(v) || wasCompared(v, t)) continue;
                int location = interval.locate(v);
                if (location == Interval.ABSENT) continue;
                followedPosition[followed] = v;
                followedAt[followed++] = location;
            }
        }
        // These vectors are scattered over memory. Reading a little of all of them first lets the processor wait for
        // many at once, rather than for each in turn as it is compared.
        int touched = 0;
        for (int f = 0; f < followed; f++) {
            byte[] vectors = interval.vectors(followedAt[f]);
            int at = interval.offset(followedAt[f]);
            for (int line = 0; line < layout.codeBytes; line += 64) touched += vectors[at + line];
        }
        sink = touched;
        for (int f = 0; f < followed; f++) {
            add(followedPosition[f], followedAt[f], tile.distance(t, interval.vectors(followedAt[f]), interval.offset(followedAt[f])));
        }
    }

    private int sink; // keeps the reads above from being optimized away

    /** Whether {@code v} was in memory in one of the node's cells: then it is among the nearest already, or too far. */
    private boolean wasCompared(int v, int t) {
        if (v < interval.lo || v >= interval.hi) return false;
        for (int p = 0; p < layout.probes; p++) {
            int from = cellStarts[t * layout.probes + p];
            if (v >= from && v < cellEnds[t * layout.probes + p]) return true;
        }
        return false;
    }

    /** Adds {@code v} to the candidates found, if its vector is in memory. */
    private boolean find(int v, int t) {
        int location = interval.locate(v);
        if (location == Interval.ABSENT) return false;
        add(v, location, tile.distance(t, interval.vectors(location), interval.offset(location)));
        return true;
    }

    private void add(int v, int at, float d2) {
        foundPosition[found] = v;
        foundAt[found] = at;
        foundD2[found] = d2;
        expanded[found] = false;
        found++;
    }

    /** The existing neighbours, then the closest others. */
    private void fillPool(int existing) {
        int others = found - existing, space = poolLimit - existing;
        for (int f = 0; f < others; f++) {
            order[f] = (long) Float.floatToRawIntBits(foundD2[existing + f]) << 32 | (existing + f);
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
        poolPosition[c] = foundPosition[f];
        poolD2[c] = foundD2[f];
        poolNew[c] = isNew;
        pool.set(c, interval.vectors(foundAt[f]), interval.offset(foundAt[f]));
    }

    @Override
    public void choose(int candidate, int nth) {
        chosen.set(nth, pool, candidate);
    }

    @Override
    public float nearestChosen(int candidate, int count) {
        return chosen.nearest(pool, candidate, count, chosenD2);
    }

    private void nextEpoch() {
        if (++epoch == 0) {
            Arrays.fill(seenEpoch, 0);
            epoch = 1;
        }
    }

    /** Marks {@code v} seen; false if it already was. */
    private boolean see(int v) {
        int mask = seen.length - 1, s = (v * 0x9E3779B9 >>> 12) & mask;
        while (seenEpoch[s] == epoch) {
            if (seen[s] == v) return false;
            s = (s + 1) & mask;
        }
        seen[s] = v;
        seenEpoch[s] = epoch;
        return true;
    }

    /** Stages one thread's new edges, so the shared sorter is locked once per 64 KB. */
    private static final class Outbox {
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
