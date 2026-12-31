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

/**
 * Phase 3's compute: offers a node the reverse of the new edges that chose it, and chooses its edges again from its
 * current ones and the offers.
 * <p>
 * One instance per thread.
 */
final class Reconciler implements DiversitySelector.Pool {
    private final MergeLayout layout;
    private final MergeOptions options;
    private final DiversitySelector selector;
    private final int poolLimit;

    private final WorkingCodes.Rows node, pool, all, chosenRows;
    private final float[] chosenD2;
    private final int[] positions, chosen;
    private final float[] d2;
    private final long[] order;

    /** The edges after {@link #reconcile}, as positions. */
    final int[] edges;

    long offered, dropped, untouched;

    Reconciler(MergeLayout layout, MergeOptions options, EdgeRule rule) {
        this.layout = layout;
        this.options = options;
        poolLimit = options.poolSize(layout.degree);
        selector = new DiversitySelector(layout.degree, poolLimit, rule);
        node = rule.codes.rows(1);
        pool = rule.codes.rows(poolLimit);
        all = rule.codes.rows(options.maxOffers);
        chosenRows = rule.codes.rows(layout.degree);
        chosenD2 = new float[layout.degree];
        positions = new int[Math.max(poolLimit, options.maxOffers)];
        d2 = new float[positions.length];
        order = new long[options.maxOffers];
        edges = new int[layout.degree];
        chosen = new int[layout.degree];
    }

    /** What one reconciler takes. */
    static long bytes(MergeLayout layout, MergeOptions options) {
        return (1L + 2 * options.poolSize(layout.degree) + options.maxOffers + 2 * layout.degree) * (layout.codeBytes + 48L);
    }

    /**
     * Reconciles the interval's node {@code i} with the offers the cursor is at, new edges to it as (target, source)
     * keys, and consumes them. The interval has the vectors of all their sources.
     *
     * @return the node's degree; its edges are in {@link #edges}
     */
    int reconcile(Interval interval, ProvisionalInterval provisional, int i, ExternalSorter.Cursor links) {
        int position = interval.start + i, m = provisional.count(i);
        for (int e = 0; e < m; e++) edges[e] = provisional.edge(i, e);

        int offers = 0;
        for (; links.hasNext() && (int) (links.key() >>> 32) == position; links.advance()) {
            int source = (int) links.key();
            if (isEdge(source, m) || offers > 0 && positions[offers - 1] == source) continue; // or offered twice
            if (offers == options.maxOffers) {
                dropped++;
                continue;
            }
            positions[offers] = source;
            if (!interval.vector(source, all, offers++)) throw new IllegalStateException("no vector for the source " + source);
        }
        offered += offers;
        if (offers == 0) {
            untouched++;
            return m;
        }

        node.set(0, interval.codes, (position - interval.lo) * layout.codeBytes);
        all.distances(node, 0, offers, d2);
        int kept = Math.min(offers, poolLimit - m);
        for (int o = 0; o < offers; o++) order[o] = (long) Float.floatToRawIntBits(d2[o]) << 32 | o;
        if (kept < offers) DiversitySelector.smallestFirst(order, offers, kept); // the nearest that fit

        for (int e = 0; e < m; e++) {
            if (!interval.vector(edges[e], pool, e)) throw new IllegalStateException("no vector for edge target " + edges[e]);
        }
        for (int k = 0; k < kept; k++) pool.set(m + k, all, (int) order[k]);
        int n = m + kept;
        pool.distances(node, 0, n, d2);
        int size = selector.select(d2, n, this);
        for (int e = 0; e < size; e++) {
            int c = selector.edges[e];
            chosen[e] = c < m ? edges[c] : positions[(int) order[c - m]];
        }
        System.arraycopy(chosen, 0, edges, 0, size);
        return size;
    }

    private boolean isEdge(int position, int m) {
        for (int e = 0; e < m; e++) if (edges[e] == position) return true;
        return false;
    }

    @Override
    public void choose(int candidate, int nth) {
        chosenRows.set(nth, pool, candidate);
    }

    @Override
    public float nearestChosen(int candidate, int count) {
        return chosenRows.nearest(pool, candidate, count, chosenD2);
    }
}
