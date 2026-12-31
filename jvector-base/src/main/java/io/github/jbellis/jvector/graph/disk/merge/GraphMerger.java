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
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Merges on-disk graphs into new ones, within a memory limit and with sequential I/O:
 * <pre>{@code
 * var builder = GraphMerger.builder(similarity).source(graphA).source(graphB).workDirectory(directory);
 * try (var merger = builder.memoryLimit(Math.max(limit, builder.minimumMemory())).build()) {
 *     merger.merge(MergeOutput.to(file));
 * }
 * }</pre>
 * An output's nodes are the first source's in their order, then the second's, and so on, without those that are left out,
 * unless the caller chooses their ordinals; see {@link MergeResult#ordinals}. It holds full-precision vectors, and as many layers as the source with the most.
 * Sources may differ in size, degree and layers and may have gaps in their ordinals, but not codes fused into their edges.
 * <p>
 * Safe for use by many threads; merges run one at a time, each on all processors.
 */
@Experimental
public final class GraphMerger implements AutoCloseable {
    private final List<MergeSource> sources;
    private final VectorSimilarityFunction similarity;
    private final long memoryLimit;
    private final Path workDirectory;
    private final MergeOptions options;
    private final MergeMonitor monitor;
    private boolean closed;

    private GraphMerger(Builder b) {
        sources = List.copyOf(b.sources);
        similarity = b.similarity;
        memoryLimit = b.memoryLimit;
        workDirectory = b.workDirectory;
        options = b.options();
        monitor = b.monitor;
    }

    /** @param similarity the one the sources were built with */
    public static Builder builder(VectorSimilarityFunction similarity) {
        return new Builder(similarity);
    }

    /**
     * Makes the outputs, and returns what was written for each, in order. They share one pass over the sources and every
     * stage of the merge, so that their total size determines the time, not their number; a node may go into several of
     * them. If the memory limit has no room for all at once, they take more passes. If it throws, its temporary files are gone,
     * and the outputs it did not finish are to be deleted by the caller.
     *
     * @throws IllegalArgumentException before any work, if one of the outputs cannot be made of the sources
     */
    public synchronized List<MergeResult> merge(MergeOutput... outputs) throws IOException {
        if (closed) throw new IllegalStateException("the merger is closed");
        for (var output : outputs) output.check(sources);
        int[] bases = new int[sources.size() + 1];
        for (int s = 0; s < sources.size(); s++) bases[s + 1] = Math.addExact(bases[s], sources.get(s).ordinals());
        var results = new ArrayList<MergeResult>();
        for (var left = List.of(outputs); !left.isEmpty(); ) {
            var together = left.subList(0, together(left));
            try (var merge = new OutOfCoreGraphMerger(sources, together, similarity, memoryLimit, options, workDirectory)) {
                merge.merge(monitor);
                int[] placeOf = merge.placesByOrdinal();
                for (int o = 0; o < together.size(); o++) {
                    int[] places = placeOf == null ? null : Arrays.copyOfRange(placeOf, merge.ordinalStarts[o], merge.ordinalStarts[o + 1]);
                    results.add(new MergeResult(bases, places, Files.size(together.get(o).file)));
                }
            }
            left = left.subList(together.size(), left.size());
        }
        return results;
    }

    /** How many of the outputs, from the first, to make in one pass: as many as the memory limit has room for, which it has for any one. */
    private int together(List<MergeOutput> outputs) throws IOException {
        int n = outputs.size();
        while (n > 1 && OutOfCoreGraphMerger.minimumMemory(sources, outputs.subList(0, n), options) > memoryLimit) n = (n + 1) / 2;
        return n;
    }

    /** Waits for a merge that is running; none can start after. The sources stay open. */
    @Override
    public synchronized void close() {
        closed = true;
    }

    /** Settings of a {@link GraphMerger}. The sources, the working directory and the memory limit are required. */
    @Experimental
    public static final class Builder {
        private final VectorSimilarityFunction similarity;
        private final List<MergeSource> sources = new ArrayList<>();
        private Path workDirectory;
        private long memoryLimit = -1;
        private float alpha = 1.2f;
        private boolean reconnectOrphans = true;
        private MergeMonitor monitor = new MergeMonitor() { };

        private Builder(VectorSimilarityFunction similarity) {
            this.similarity = Objects.requireNonNull(similarity, "similarity");
        }

        /** Adds a graph, read as it was loaded. {@link MergeSource#withFile} is faster. */
        public Builder source(OnDiskGraphIndex graph) {
            return source(MergeSource.of(graph));
        }

        public Builder source(MergeSource source) {
            sources.add(Objects.requireNonNull(source, "source"));
            return this;
        }

        /** An existing directory for temporary files, best on a fast local disk. They take a few times the sources' size at most. */
        public Builder workDirectory(Path directory) {
            this.workDirectory = Objects.requireNonNull(directory, "directory");
            return this;
        }

        /**
         * The bytes a merge may hold, on and off the heap and in the page cache as output not yet on disk; at least
         * {@link #minimumMemory}. The sources, and the JVM's own memory, are not counted.
         */
        public Builder memoryLimit(long bytes) {
            this.memoryLimit = bytes;
            return this;
        }

        /** The diversity rule's largest alpha, by default 1.2. Graphs do not record the one they were built with. */
        public Builder alpha(float alpha) {
            this.alpha = alpha;
            return this;
        }

        /** Whether nodes that the merge leaves unreachable from the entry node are linked again. The default is true. */
        public Builder reconnectOrphans(boolean reconnect) {
            this.reconnectOrphans = reconnect;
            return this;
        }

        public Builder monitor(MergeMonitor monitor) {
            this.monitor = Objects.requireNonNull(monitor, "monitor");
            return this;
        }

        /**
         * The least memory limit these sources can be merged with. More makes a merge faster. It is partly an
         * estimate: a merge of graphs that need far more vectors of each other than most fails, and says so.
         *
         * @param outputs to make in one pass; if there are none, any single output. With less than several outputs need,
         *                but enough for each, the merger takes more passes, and longer.
         * @throws IllegalArgumentException if the sources cannot be merged
         */
        public long minimumMemory(MergeOutput... outputs) throws IOException {
            checkSources();
            long any = OutOfCoreGraphMerger.minimumMemory(sources, List.of(MergeOutput.to(Path.of(""))), options());
            return outputs.length == 0 ? any : Math.max(any, OutOfCoreGraphMerger.minimumMemory(sources, List.of(outputs), options()));
        }

        /** @throws IllegalArgumentException if a setting is missing or wrong, or the sources cannot be merged */
        public GraphMerger build() throws IOException {
            if (workDirectory == null) throw new IllegalArgumentException("no working directory was given");
            if (!Files.isDirectory(workDirectory)) throw new IllegalArgumentException(workDirectory + " is not a directory");
            if (memoryLimit < 0) throw new IllegalArgumentException("no memory limit was given");
            long least = minimumMemory();
            if (memoryLimit < least) {
                throw new IllegalArgumentException("the memory limit of " + memoryLimit + " bytes is below the " + least + " that merging these graphs needs");
            }
            return new GraphMerger(this);
        }

        private MergeOptions options() {
            var o = new MergeOptions();
            o.alpha = alpha;
            o.reconnect = reconnectOrphans;
            return o;
        }

        private void checkSources() throws IOException {
            if (!(alpha >= 1)) throw new IllegalArgumentException("alpha is " + alpha + ", and must be at least 1");
            if (sources.isEmpty()) throw new IllegalArgumentException("no sources were given");
            int dimension = sources.get(0).graph.getDimension();
            for (int s = 0; s < sources.size(); s++) {
                try {
                    check(sources.get(s), dimension);
                } catch (IllegalArgumentException e) {
                    throw new IllegalArgumentException("source " + s + ": " + e.getMessage(), e);
                }
            }
        }

        private void check(MergeSource source, int dimension) throws IOException {
            var graph = source.graph;
            int nodes = graph.size(0);
            var features = graph.getFeatureSet();
            if (nodes == 0) throw new IllegalArgumentException("the graph is empty");
            if (graph.getDimension() != dimension) throw new IllegalArgumentException("the dimension is " + graph.getDimension() + ", and source 0's is " + dimension);
            if (graph.similarityFunction() != null && graph.similarityFunction() != similarity) {
                throw new IllegalArgumentException("the graph was built for " + graph.similarityFunction() + ", not " + similarity);
            }
            for (var f : graph.getFeatures().values()) {
                if (f.isFused()) throw new IllegalArgumentException("codes fused into the edges are not supported: " + f.id());
            }
            for (var id : List.of(FeatureId.INLINE_BYTE_VECTORS, FeatureId.SEPARATED_BYTE_VECTORS, FeatureId.PAGE_ALIGNMENT)) {
                if (features.contains(id)) throw new IllegalArgumentException(id + " is not supported");
            }
            if (source.file != null) checkFile(source, graph.getIdUpperBound());
            source.ordinals();
            if (source.vectors != null) {
                if (source.vectors.dimension() != dimension) throw new IllegalArgumentException("the vectors given have dimension " + source.vectors.dimension() + ", not " + dimension);
                if (source.vectors.size() < source.ordinals()) throw new IllegalArgumentException(source.vectors.size() + " vectors were given for " + source.ordinals() + " ordinals");
            } else if (!features.contains(FeatureId.INLINE_VECTORS)) {
                throw new IllegalArgumentException("the graph holds " + features + ", not full-precision vectors, and no other source of them was given");
            }
        }

        /** That the file holds this graph where the graph says it is: at its first and last ordinals are the same edges. */
        private static void checkFile(MergeSource source, int ordinals) throws IOException {
            boolean same = true;
            try (var disk = new Disk(1); var supplier = new DirectReaderSupplier(disk, source.file);
                 var there = source.graph.new View(supplier.get()); var here = source.graph.getView()) {
                for (int node : new int[] {0, ordinals - 1}) {
                    var a = here.getNeighborsIterator(0, node);
                    var b = there.getNeighborsIterator(0, node);
                    same &= a.size() == b.size();
                    while (same && a.hasNext()) same = a.nextInt() == b.nextInt();
                }
            } catch (RuntimeException e) { // whatever a view makes of other bytes, or of too few
                throw new IllegalArgumentException(source.file + " does not hold this graph", e);
            }
            if (!same) throw new IllegalArgumentException(source.file + " does not hold this graph");
        }
    }
}
