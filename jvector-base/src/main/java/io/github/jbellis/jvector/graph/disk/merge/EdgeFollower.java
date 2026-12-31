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
 * Searches the other graphs for a node wherever it has neighbours, by what those found: a neighbour's new neighbours are
 * probably near the node too. A node's vector is in memory with every interval that has a source neighbour listing it, as
 * pruning needs it there, so this reads nothing. After an interval's nodes are pruned, each vector in memory is
 * compared with the new edges of the interval's nodes that list it, and the best are offered as reverse edges are.
 * So a node is looked for in as many cells as its neighbours are in, however many those are, and only among a few nodes of each.
 * <p>
 * One instance per thread.
 */
final class EdgeFollower implements DiversitySelector.Pool {
    private static final long[] NOTHING = new long[0];

    private final MergeLayout layout;
    private final MergeOptions options;
    private final WorkingCodes codes;
    private final DiversitySelector selector;
    private final TilePruner.Outbox links, visitors;
    private final WorkingCodes.Rows pool, chosen;
    private final float[] chosenD2, poolD2;
    private final int[] poolSlots;
    // What is found for one node: slots, where their vectors are, and distances
    private final int[] found;
    private final long[] where, order;
    private final float[] d2, distances;
    private int count;
    private final int[] seen, seenEpoch; // slots: an epoch-stamped hash set
    private int epoch;
    private final long[] sent; // (interval, position) of the vectors sent for one node
    private int sentCount;

    long followed, compared, edges, vectors;

    EdgeFollower(MergeLayout layout, MergeOptions options, EdgeRule rule, ExternalSorter links, ExternalSorter visitors) {
        this.layout = layout;
        this.options = options;
        codes = rule.codes;
        int poolLimit = options.followPool, most = Math.min(options.followEdges, layout.degree), mostFound = mostFound(layout, options);
        selector = new DiversitySelector(most, poolLimit, rule);
        this.links = new TilePruner.Outbox(links);
        this.visitors = new TilePruner.Outbox(visitors);
        pool = codes.rows(poolLimit);
        chosen = codes.rows(most);
        chosenD2 = new float[most];
        poolD2 = new float[poolLimit];
        poolSlots = new int[poolLimit];
        found = new int[mostFound];
        where = new long[mostFound];
        order = new long[mostFound];
        d2 = new float[mostFound];
        distances = new float[mostFound];
        seen = new int[seenCapacity(mostFound)];
        seenEpoch = new int[seen.length];
        sent = new long[2 * most];
    }

    private static int mostFound(MergeLayout layout, MergeOptions options) {
        return Math.multiplyExact(layout.degree, layout.degree + options.followSeeds);
    }

    private static int seenCapacity(int mostFound) {
        return Integer.highestOneBit(mostFound) * 4; // the node and its own new edges are marked seen besides
    }

    static long bytes(MergeLayout layout, MergeOptions options) {
        int mostFound = mostFound(layout, options);
        return mostFound * (2L * Integer.BYTES + 2L * Long.BYTES + Float.BYTES) + 2L * Integer.BYTES * seenCapacity(mostFound)
               + (options.followPool + layout.degree) * (layout.codeBytes + 64L) + 2 * (64L << 10);
    }

    /** Follows the edges to the vectors {@code [from, to)} of {@code interval}, whose own nodes' new edges are in {@code pruned}. */
    void follow(Interval interval, ProvisionalInterval pruned, Listings listings, int from, int to) {
        byte[][] arrays = interval.arrays();
        for (int i = from; i < to; i++) {
            int first = listings.starts[i], listing = listings.starts[i + 1] - first;
            if (listing == 0) continue;
            int location = interval.locationAt(i), node = interval.position(location);
            boolean own = node >= interval.start && node < interval.end;
            if (own && !options.followHere) continue;
            listings.sort(i);
            begin();
            int slot = Interval.slot(location);
            if (slot >= 0) see(slot);
            if (own) {
                int n = node - interval.start;
                for (int e = 0; e < pruned.count(n); e++) {
                    int v = pruned.edge(n, e);
                    if (v >= interval.lo && v < interval.hi) see(v - interval.lo);
                }
            }
            // A source's edges stay in it, so this is the node's too.
            int source = Interval.origin(interval.meta[listings.nodes[first] - interval.lo]);
            int asked = Math.min(listing, layout.degree); // as many as a node has edges, spread over all
            for (int a = 0; a < asked; a++) {
                int n = listings.nodes[first + (int) ((long) a * listing / asked)] - interval.start;
                for (int e = 0; e < pruned.count(n); e++) find(interval, pruned.edge(n, e), source);
            }
            if (count == 0) continue;
            followed++;
            byte[] vectors = interval.vectors(location);
            int at = interval.offset(location);
            measure(vectors, at, arrays, 0);
            if (options.followSeeds > 0) {
                int before = count, seeds = Math.min(options.followSeeds, count);
                nearest(count, seeds);
                for (int s = 0; s < seeds; s++) {
                    int seed = found[(int) order[s]], e = seed * layout.degree;
                    for (int end = e + Interval.degree(interval.meta[seed]); e < end; e++) find(interval, interval.adjacency[e], source);
                }
                measure(vectors, at, arrays, before);
            }
            compared += count;
            offer(interval, node, vectors, at);
        }
    }

    private void begin() {
        count = sentCount = 0;
        if (++epoch == 0) {
            Arrays.fill(seenEpoch, 0);
            epoch = 1;
        }
    }

    private boolean see(int slot) {
        int mask = seen.length - 1, s = (slot * 0x9E3779B9 >>> 8) & mask;
        for (; seenEpoch[s] == epoch; s = s + 1 & mask) if (seen[s] == slot) return false;
        seen[s] = slot;
        seenEpoch[s] = epoch;
        return true;
    }

    /** Adds the node at {@code position} if it is another graph's, in memory, and new. */
    private void find(Interval interval, int position, int source) {
        if (position < interval.lo || position >= interval.hi) return;
        int slot = position - interval.lo;
        if (Interval.origin(interval.meta[slot]) == source || !see(slot)) return;
        found[count] = slot;
        where[count++] = interval.where(Interval.locationOfSlot(slot));
    }

    /** Sets the distances of what was found from {@code first} on. */
    private void measure(byte[] vectors, int at, byte[][] arrays, int first) {
        int n = count - first;
        if (n == 0) return;
        if (first > 0) System.arraycopy(where, first, where, 0, n); // those before are measured
        codes.distances(vectors, at, arrays, where, n, NOTHING, 0, distances);
        System.arraycopy(distances, 0, d2, first, n);
    }

    /** Puts the {@code k} nearest of the first {@code n} found first in {@link #order}. */
    private void nearest(int n, int k) {
        for (int f = 0; f < n; f++) order[f] = (long) Float.floatToRawIntBits(d2[f]) << 32 | f;
        if (k < n) DiversitySelector.smallestFirst(order, n, k);
    }

    private void offer(Interval interval, int node, byte[] vectors, int at) {
        int n = Math.min(count, options.followPool);
        nearest(count, n);
        for (int c = 0; c < n; c++) {
            int f = (int) order[c];
            poolSlots[c] = found[f];
            poolD2[c] = d2[f];
            pool.set(c, interval.codes, found[f] * layout.codeBytes);
        }
        int m = selector.select(poolD2, n, this);
        edges += m;
        for (int e = 0; e < m; e++) {
            int slot = poolSlots[selector.edges[e]], v = interval.lo + slot;
            if ((options.followOffers & 2) != 0) {
                links.add(v, node, null, 0, 0);
                send(interval, v, node, vectors, at);
            }
            if ((options.followOffers & 1) != 0) {
                links.add(node, v, null, 0, 0);
                send(interval, node, v, interval.codes, slot * layout.codeBytes);
            }
        }
    }

    /** Sends a vector that is in memory here to the interval of {@code to}. This one has it again in Phase 3. */
    private void send(Interval interval, int to, int position, byte[] from, int at) {
        int p = layout.intervalOf(to);
        if (p == interval.number || interval.finds(p, position)) return;
        long key = (long) p << 32 | position;
        for (int s = 0; s < sentCount; s++) if (sent[s] == key) return;
        sent[sentCount++] = key;
        vectors++;
        visitors.add(p, position, from, at, layout.codeBytes);
    }

    void flush() {
        links.flush();
        visitors.flush();
    }

    @Override
    public void choose(int candidate, int nth) {
        chosen.set(nth, pool, candidate);
    }

    @Override
    public float nearestChosen(int candidate, int count) {
        return chosen.nearest(pool, candidate, count, chosenD2);
    }
}
