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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.util.Bits;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.IntUnaryOperator;

/** One graph for a {@link GraphMerger} to make. Immutable. */
@Experimental
public final class MergeOutput {
    /** The oldest format version, and the oldest that hold more than one layer, and gaps. */
    private static final int OLDEST = 2, OLDEST_WITH_LAYERS = 4, OLDEST_WITH_GAPS = 4;

    final Path file;
    final int formatVersion;
    private final Map<Integer, Bits> live;
    private final Map<Integer, IntUnaryOperator> ordinals;

    private MergeOutput(Path file, int formatVersion, Map<Integer, Bits> live, Map<Integer, IntUnaryOperator> ordinals) {
        this.file = Objects.requireNonNull(file, "file");
        this.formatVersion = formatVersion;
        this.live = live;
        this.ordinals = ordinals;
    }

    /** A file of its own, which is replaced if it exists. It holds every node of every source, unless told otherwise. */
    public static MergeOutput to(Path file) {
        return new MergeOutput(file, OnDiskGraphIndex.CURRENT_VERSION, Map.of(), Map.of());
    }

    /**
     * Leaves out the nodes of a source whose bits are not set. A bit at a gap in the source's ordinals does not matter.
     *
     * @param source counting from 0, in the order the sources were added
     * @param live   by the source's ordinals; must not change until the merge is done, which reads it from many threads
     */
    public MergeOutput withLiveNodes(int source, Bits live) {
        if (source < 0) throw new IllegalArgumentException("there is no source " + source);
        var all = new HashMap<>(this.live);
        all.put(source, Objects.requireNonNull(live, "live"));
        return new MergeOutput(file, formatVersion, all, ordinals);
    }

    /**
     * Chooses the output's ordinals, which otherwise are the first source's nodes in their order, then the second's, and
     * so on. Give them for every source or for none. An ordinal that no node gets is a gap, which costs the space of a
     * node and needs format version 4 or later.
     *
     * @param source   counting from 0, in the order the sources were added
     * @param ordinals the output's ordinal for the source's, not negative, and no other node's; asked for live nodes, and
     *                 for gaps in the source's ordinals, where the answer does not matter. It is asked from many threads,
     *                 more than once, and must not change until the merge is done
     */
    public MergeOutput withOrdinals(int source, IntUnaryOperator ordinals) {
        if (source < 0) throw new IllegalArgumentException("there is no source " + source);
        var all = new HashMap<>(this.ordinals);
        all.put(source, Objects.requireNonNull(ordinals, "ordinals"));
        return new MergeOutput(file, formatVersion, live, all);
    }

    /**
     * The on-disk format version to write, whatever the sources': by default {@link OnDiskGraphIndex#CURRENT_VERSION}.
     * Versions before 4 hold a single layer, so they are refused when a source has more.
     */
    public MergeOutput withFormatVersion(int version) {
        if (version < OLDEST || version > OnDiskGraphIndex.CURRENT_VERSION) {
            throw new IllegalArgumentException("format version " + version + " is not one of " + OLDEST + " to " + OnDiskGraphIndex.CURRENT_VERSION);
        }
        return new MergeOutput(file, version, live, ordinals);
    }

    /** @throws IllegalArgumentException if this cannot be made of the sources */
    void check(List<MergeSource> sources) {
        live(sources.size());
        ordinals(sources.size());
        for (int s = 0; formatVersion < OLDEST_WITH_LAYERS && s < sources.size(); s++) {
            if (sources.get(s).graph.getMaxLevel() == 0) continue;
            throw new IllegalArgumentException("format version " + formatVersion + " holds a single layer, and source " + s + " has more");
        }
    }

    /** Per source the ordinals of its nodes here, or null if they are not chosen. */
    IntUnaryOperator[] ordinals(int sources) {
        if (ordinals.isEmpty()) return null;
        var of = new IntUnaryOperator[sources];
        ordinals.forEach((source, f) -> {
            if (source >= sources) throw new IllegalArgumentException("there is no source " + source + ", only " + sources);
            of[source] = f;
        });
        for (int s = 0; s < sources; s++) if (of[s] == null) throw new IllegalArgumentException("ordinals were given for some sources, but not for source " + s);
        return of;
    }

    /** @throws IllegalArgumentException if this many ordinals leave gaps that the format does not hold */
    void checkGaps(int nodes, int ordinals) {
        if (nodes < ordinals && formatVersion < OLDEST_WITH_GAPS) {
            throw new IllegalArgumentException("format version " + formatVersion + " holds no gaps, and " + nodes + " nodes have ordinals up to " + (ordinals - 1));
        }
    }

    /** Per source its live nodes, or null for all. */
    Bits[] live(int sources) {
        var bits = new Bits[sources];
        live.forEach((source, b) -> {
            if (source >= sources) throw new IllegalArgumentException("there is no source " + source + ", only " + sources);
            bits[source] = b;
        });
        return bits;
    }
}
