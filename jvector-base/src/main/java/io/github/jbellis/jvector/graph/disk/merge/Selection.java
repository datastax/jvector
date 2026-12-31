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

import io.github.jbellis.jvector.util.Bits;

import java.util.Arrays;
import java.util.List;
import java.util.function.IntUnaryOperator;

/**
 * Which nodes of the sources a merge takes, and into which of its outputs.
 * <p>
 * The merge names a node by its <em>id</em>, and the sources by its <em>place</em>: see {@link MergeSources}. They are the
 * same, unless a node goes into several outputs: then it has as many ids, next to each other, one for each. So an id is of
 * one output, and ids ascend with places. A place that goes into no output has an id too.
 */
final class Selection {
    private final MergeSources sources;
    private final Bits[][] live; // per output and source, or null for all of a source's nodes
    private final IntUnaryOperator[][] ordinals; // per output and source, or null for an output whose ordinals are not chosen
    private final int[] bounds; // by output, one more than the largest ordinal chosen
    /** By output and source, and by output, the most nodes that are merged: bits may be set at gaps. */
    private final int[][] nodesOf;
    private final int[] nodesIn;
    private final int[] repeated; // ascending: the ids that are of the same place as the id before
    private final float[][] othersShare; // see share()

    final int outputs, ids;
    /** The most nodes that are merged, one that goes into several outputs counted for each; how many are is known after the scan. */
    final int nodes;
    /** Whether every node there is goes into the one output, every place is a node, and places are the output's ordinals. */
    final boolean all;

    Selection(MergeSources sources, List<MergeOutput> of) {
        this.sources = sources;
        live = of.stream().map(o -> o.live(sources.count)).toArray(Bits[][]::new);
        ordinals = of.stream().map(o -> o.ordinals(sources.count)).toArray(IntUnaryOperator[][]::new);
        outputs = live.length;
        bounds = new int[outputs];
        nodesOf = new int[outputs][sources.count];
        nodesIn = new int[outputs];
        boolean everything = outputs == 1;
        int[] again = new int[16];
        int repeats = 0;
        for (int s = 0; s < sources.count; s++) {
            everything &= live[0][s] == null && !sources.hasGaps(s) && ordinals[0] == null;
            if (outputs == 1 && live[0][s] == null && ordinals[0] == null) {
                nodesOf[0][s] = sources.graphs[s].size(0);
                continue;
            }
            for (int ordinal = 0, n = sources.ordinals(s); ordinal < n; ordinal++) {
                int times = 0;
                for (int o = 0; o < outputs; o++) {
                    if (!isLive(o, s, ordinal)) continue;
                    nodesOf[o][s]++;
                    if (ordinals[o] != null) bounds[o] = Math.max(bounds[o], Math.addExact(ordinals[o][s].applyAsInt(ordinal), 1));
                    if (times++ == 0) continue;
                    if (repeats == again.length) again = Arrays.copyOf(again, 2 * repeats);
                    again[repeats] = Math.addExact(sources.base(s) + ordinal + 1, repeats);
                    repeats++;
                }
            }
            for (int o = 0; o < outputs; o++) nodesOf[o][s] = Math.min(nodesOf[o][s], sources.graphs[s].size(0));
        }
        repeated = Arrays.copyOf(again, repeats);
        ids = Math.addExact(sources.places, repeats);
        int most = 0;
        for (int o = 0; o < outputs; o++) {
            for (int n : nodesOf[o]) nodesIn[o] = Math.addExact(nodesIn[o], n);
            most = Math.addExact(most, nodesIn[o]);
        }
        nodes = most;
        all = everything;
        othersShare = new float[outputs][sources.count];
        for (int o = 0; o < outputs; o++) {
            for (int s = 0; s < sources.count; s++) othersShare[o][s] = 1 - nodesOf[o][s] / (float) Math.max(1, nodesIn[o]);
        }
    }

    private boolean isLive(int output, int source, int ordinal) {
        return live[output][source] == null || live[output][source].get(ordinal);
    }

    /** The most nodes that go into {@code output}. */
    int nodes(int output) {
        return nodesIn[output];
    }

    /** One more than the largest ordinal of {@code output} if they were chosen, or else at most as many as it has nodes. */
    int ordinals(int output) {
        return ordinals[output] == null ? nodesIn[output] : bounds[output];
    }

    boolean choosesOrdinals(int output) {
        return ordinals[output] != null;
    }

    /** The ordinal chosen for a place in {@code output}. */
    int chosenOrdinal(int place, int output) {
        int s = sources.source(place);
        return ordinals[output][s].applyAsInt(place - sources.base(s));
    }

    /** The size of the output that a node is in, on average over the nodes. */
    int typicalNodes() {
        double squares = 0;
        for (int n : nodesIn) squares += (double) n * n;
        return (int) Math.max(1, Math.round(squares / Math.max(1, nodes)));
    }

    int place(int id) {
        if (repeated.length == 0) return id;
        int i = Arrays.binarySearch(repeated, id);
        return id - (i < 0 ? -i - 1 : i + 1); // how many of the repeated are up to this id
    }

    /** The first id of a place. */
    private int first(int place) {
        int lo = 0, hi = repeated.length; // of the repeated, how many are of places before this one: those with repeated[i] - i <= place
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (repeated[mid] - mid <= place) lo = mid + 1;
            else hi = mid;
        }
        return place + lo;
    }

    /** The output that an id is of, or -1 if its place goes into none. The place may be a gap: see {@link MergeSources.Reader#exists}. */
    int output(int id) {
        if (all) return 0;
        int place = place(id), s = sources.source(place), ordinal = place - sources.base(s);
        int before = repeated.length == 0 ? 0 : id - first(place);
        for (int o = 0; o < outputs; o++) if (isLive(o, s, ordinal) && before-- == 0) return o;
        return -1;
    }

    /** The id that a place has in {@code output}, or -1 if it does not go there. */
    int id(int place, int output) {
        if (all) return place;
        int s = sources.source(place), ordinal = place - sources.base(s);
        if (!isLive(output, s, ordinal)) return -1;
        if (repeated.length == 0) return place;
        int id = first(place);
        for (int o = 0; o < output; o++) if (isLive(o, s, ordinal)) id++;
        return id;
    }

    /**
     * Whether a node of source {@code s} that lost {@code lost} of its edges, to nodes that do not go into {@code output},
     * and kept {@code kept}, is to be compared with its own source as well as with the others. It is if it lost more than
     * half; and the smaller the others' share of the output, the fewer edges they give it, so the fewer it can do without.
     */
    boolean isThinned(int output, int s, int lost, int kept) {
        return lost > Math.min(0.5f, share(output, s)) * (lost + kept);
    }

    /** The share of an output's nodes that are of other sources than {@code s}. */
    float share(int output, int s) {
        return othersShare[output][s];
    }
}
