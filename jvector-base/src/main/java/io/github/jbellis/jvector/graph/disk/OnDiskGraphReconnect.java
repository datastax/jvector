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


package io.github.jbellis.jvector.graph.disk;

import io.github.jbellis.jvector.disk.ReaderSupplier;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphReconnector;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedFeature;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;
import java.util.concurrent.atomic.LongAdder;
import java.util.Arrays;

/**
 * Reachability of the base layer of a graph the compactor has written: the merge chooses each node's edges on its own,
 * so a node whose every in-edge lost out to diversity is left unreachable from the entry node, and no search can return
 * it. {@link #linkChain} proves and repairs reachability from the chain edges the write counted, touching only the
 * records involved; {@link #reconnect} is the builder's search-based repair ({@link GraphReconnector}) over the finished
 * file, which walks it, kept as a check and a last resort. Both replace edges in place: the neighbour slot of the
 * level-0 record and, for a fused output, the slot's code, encoded from the new neighbour's vector with the output's
 * compressor.
 */
final class OnDiskGraphReconnect {
    private static final org.slf4j.Logger log = org.slf4j.LoggerFactory.getLogger(OnDiskGraphReconnect.class);
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private OnDiskGraphReconnect() {
    }

    /**
     * Repairs the base layer of the graph at {@code graphPath}; returns how many nodes were reinserted. The views the
     * repair searches with are open while it rewrites neighbour lists, which {@code View.neighborsAreFixed} would deny:
     * its searches run one layer at a time and never resume, so no search keeps state across an edit, and nothing else
     * reads the file while it runs.
     */
    static int reconnect(Path graphPath, VectorSimilarityFunction similarityFunction, float alpha, int beamWidth, ForkJoinPool pool)
            throws IOException {
        try (ReaderSupplier readers = ReaderSupplierFactory.open(graphPath);
             FileChannel channel = FileChannel.open(graphPath, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
            OnDiskGraphIndex graph = OnDiskGraphIndex.load(readers);
            ExplicitThreadLocal<GraphSearcher> searchers = ExplicitThreadLocal.withInitial(() -> {
                var searcher = new GraphSearcher(graph);
                searcher.usePruning(false);
                return searcher;
            });
            try (var edges = new Level0Edges(graph, channel)) {
                var scores = BuildScoreProvider.randomAccessScoreProvider(new ViewVectors(graph), similarityFunction);
                int reinserted = new GraphReconnector(graph, edges, scores, alpha, beamWidth, pool, searchers).reconnect(0);
                channel.force(false);
                return reinserted;
            } catch (UncheckedIOException e) {
                throw e.getCause();
            } finally {
                try {
                    searchers.close();
                } catch (Exception e) {
                    log.debug("Closing the repair's searchers failed; the file and its mappings are released with the reader supplier", e);
                }
                graph.close();
            }
        }
    }

    /** Ordinal predecessors tried for a node none of whose own neighbours can take its chain edge. */
    private static final int PREDECESSOR_TRIES = 64;
    /** Lock stripes over the records being edited: two threads never rewrite one donor's list at once. */
    private static final int LOCK_STRIPES = 1 << 12;

    /**
     * Gives every node of the base layer a chain edge, an in-edge from a node of smaller ordinal, and the first node an
     * edge from the entry node. Level 0 is written in ordinal order, so a node with a chain edge is reachable once its
     * source is; by induction from the first node, every node is then reachable from the entry node, and no walk of the
     * file is needed to prove it. {@code once} and {@code twice} record which nodes the write gave one or two chain
     * edges. A node without one is linked from its own neighbour of smaller ordinal, best first, into a free slot or over
     * that neighbour's last edge that no node's chain depends on (its target is the smaller ordinal, or has a spare:
     * {@code twice}, taken atomically so two threads never spend the same spare); failing every neighbour, from its
     * ordinal predecessors under the same rule. The nodes are linked in parallel on {@code pool}, a donor's record under
     * a lock, since the edits are independent: each adds one edge whose source is already written. Only the records of
     * the nodes without a chain edge, and of the nodes that take them in, are read and rewritten; the base layer's
     * ordinals are the compactor's, {@code 0..maxOrdinal} without holes, so no record is read to find the nodes.
     * Returns {@code {nodes without a chain edge, linked from a neighbour, linked from a predecessor, left without, the
     * entry node links to node 0 (1) or could not (0)}}.
     */
    static long[] linkChain(Path graphPath, AtomicFixedBitSet once, AtomicFixedBitSet twice, int entryOrdinal, ForkJoinPool pool) throws IOException {
        final LongAdder fromNeighbour = new LongAdder(), fromPredecessor = new LongAdder(), left = new LongAdder();
        boolean entryLinked;
        long missing;
        try (ReaderSupplier readers = ReaderSupplierFactory.open(graphPath);
             FileChannel channel = FileChannel.open(graphPath, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
            OnDiskGraphIndex graph = OnDiskGraphIndex.load(readers);
            try {
                // the compactor numbers the live nodes 0..maxOrdinal without holes, so the ordinals are iterated, not
                // the records: only the nodes without a chain edge, and the nodes that take them in, are read
                final int upper = graph.getIdUpperBound();
                int[] nodes = new int[64];
                int count = 0;
                for (int node = 1; node < upper; node++) {   // node 0 is the chain's root, reached from the entry node
                    if (once.get(node)) continue;
                    if (count == nodes.length) nodes = Arrays.copyOf(nodes, 2 * count);
                    nodes[count++] = node;
                }
                missing = count;
                final int[] missingNodes = nodes;
                final Object[] locks = new Object[LOCK_STRIPES];
                for (int i = 0; i < LOCK_STRIPES; i++) locks[i] = new Object();
                final int tasks = count == 0 ? 0 : Math.max(1, Math.min(4 * pool.getParallelism(), count / 1024));
                final int n = count;
                pool.submit(() -> IntStream.range(0, tasks).parallel().forEach(t -> {
                    int from = (int) ((long) n * t / tasks), to = (int) ((long) n * (t + 1) / tasks);
                    try (var edges = new Level0Edges(graph, channel)) {
                        int degree = graph.getDegree(0);
                        int[] own = new int[degree], theirs = new int[degree];
                        for (int i = from; i < to; i++) {
                            int node = missingNodes[i];
                            boolean done = false;
                            int m = edges.neighbours(node, own);
                            for (int k = 0; k < m && !done; k++) {
                                if (own[k] < node) done = linkLocked(edges, locks, own[k], node, theirs, twice);
                            }
                            if (done) {
                                fromNeighbour.increment();
                            } else {
                                for (int donor = node - 1, tries = 0; donor >= 0 && tries < PREDECESSOR_TRIES && !done; donor--, tries++) {
                                    done = linkLocked(edges, locks, donor, node, theirs, twice);
                                }
                                if (done) fromPredecessor.increment(); else left.increment();
                            }
                            if (done) once.set(node);
                        }
                    } catch (IOException e) {
                        throw new UncheckedIOException(e);
                    }
                })).join();
                try (var edges = new Level0Edges(graph, channel)) {
                    entryLinked = upper == 0 || entryOrdinal == 0 || edges.linkInto(entryOrdinal, 0, new int[graph.getDegree(0)], twice);
                }
                long t0 = System.nanoTime();
                channel.force(false);
                log.debug("Chain edges: the file forced in {} ms", (System.nanoTime() - t0) / 1_000_000);
            } catch (UncheckedIOException e) {
                throw e.getCause();
            } finally {
                graph.close();
            }
        }
        return new long[] {missing, fromNeighbour.sum(), fromPredecessor.sum(), left.sum(), entryLinked ? 1 : 0};
    }

    /** {@link Level0Edges#linkInto} under the donor's lock stripe. */
    private static boolean linkLocked(Level0Edges edges, Object[] locks, int from, int to, int[] scratch, AtomicFixedBitSet twice) throws IOException {
        synchronized (locks[from & (LOCK_STRIPES - 1)]) {
            return edges.linkInto(from, to, scratch, twice);
        }
    }

    /**
     * The graph's inline vectors as value-shared vector values: every copy reads through its own view. The copies the
     * score provider makes per thread are not closed; the views' readers belong to the reader supplier, which is.
     */
    private static final class ViewVectors implements RandomAccessVectorValues {
        private final OnDiskGraphIndex graph;
        private final OnDiskGraphIndex.View view;
        private final VectorFloat<?> buffer;

        ViewVectors(OnDiskGraphIndex graph) {
            this.graph = graph;
            this.view = graph.getView();
            this.buffer = vectorTypeSupport.createFloatVector(graph.getDimension());
        }

        @Override
        public int size() {
            return graph.getIdUpperBound();
        }

        @Override
        public int dimension() {
            return graph.getDimension();
        }

        @Override
        public VectorFloat<?> getVector(int node) {
            view.getVectorInto(node, buffer, 0);
            return buffer;
        }

        @Override
        public void getVectorInto(int node, VectorFloat<?> destination, int offset) {
            view.getVectorInto(node, destination, offset);
        }

        @Override
        public boolean isValueShared() {
            return true;
        }

        @Override
        public RandomAccessVectorValues copy() {
            return new ViewVectors(graph);
        }
    }

    /**
     * Replaces one edge of a level-0 record in place. The repair adds edges on one thread, so one read buffer serves;
     * the parallel searches read through their own memory-mapped views, which see the channel's writes through the
     * shared page cache (Linux and macOS guarantee this for a shared mapping of the file being written; Windows does
     * not, where a search may read a list as it was, and a link it then asks for is refused rather than wrong, since
     * every replacement re-reads the list through the channel). A list is written whole, so a search that reads it
     * mid-write sees valid ordinals in every slot, at worst one stale.
     */
    // The fused code block is slot-major, one code per neighbour slot in slot order (FusedPQ.writeInline); a feature
    // laid out otherwise could not be edited one slot at a time and is not an inline feature of a compacted graph.
    private static final class Level0Edges implements GraphReconnector.EdgeReplacer, AutoCloseable {
        private final OnDiskGraphIndex graph;
        private final OnDiskGraphIndex.View view;
        private final FileChannel channel;
        private final int degree;
        private final ByteBuffer list;          // the record's neighbour count and slots
        // the output's inline fused features, each with a code per neighbour slot: the slot's code follows the edge
        private final FusedFeature[] fused;
        private final VectorFloat<?> vector;
        private final ByteSequence<?>[] code;
        private final ByteBuffer[] codeBytes;

        Level0Edges(OnDiskGraphIndex graph, FileChannel channel) {
            this.graph = graph;
            this.view = graph.getView();
            this.channel = channel;
            this.degree = graph.getDegree(0);
            this.list = ByteBuffer.allocate(Integer.BYTES * (1 + degree)).order(ByteOrder.BIG_ENDIAN);
            var features = new java.util.ArrayList<FusedFeature>();
            for (var feature : graph.getFeatures().values()) {
                if (feature instanceof FusedFeature && graph.inlineOffsets.containsKey(feature.id())) features.add((FusedFeature) feature);
            }
            fused = features.toArray(new FusedFeature[0]);
            code = new ByteSequence<?>[fused.length];
            codeBytes = new ByteBuffer[fused.length];
            for (int f = 0; f < fused.length; f++) {
                code[f] = vectorTypeSupport.createByteSequence(fused[f].codeSize());
                codeBytes[f] = ByteBuffer.allocate(fused[f].codeSize());
            }
            vector = fused.length == 0 ? null : vectorTypeSupport.createFloatVector(graph.getDimension());
        }

        @Override
        public void close() throws IOException {
            view.close();
        }

        /** The neighbours of {@code node}'s level-0 record into {@code dst}; returns how many. */
        int neighbours(int node, int[] dst) throws IOException {
            list.clear();
            readFully(channel, list, view.neighborsOffsetFor(0, node));
            int count = list.getInt(0);
            for (int i = 0; i < count; i++) dst[i] = list.getInt(Integer.BYTES * (1 + i));
            return count;
        }

        /**
         * Adds {@code from -> to} unless present: into a free slot, else over the last slot (lists are in score order)
         * whose edge no node's chain depends on: its target is the smaller ordinal, or has a second chain edge
         * ({@code twice}, taken atomically so the remaining one is never taken). {@code scratch} holds {@code degree}
         * ints. Callers editing records concurrently hold a lock on {@code from}.
         */
        boolean linkInto(int from, int to, int[] scratch, AtomicFixedBitSet twice) throws IOException {
            if (from == to) return false;
            int m = neighbours(from, scratch);
            for (int j = 0; j < m; j++) if (scratch[j] == to) return true;
            if (m < degree) return replaceEdge(0, from, -1, to, 0f);
            for (int j = m - 1; j >= 0; j--) {
                int evict = scratch[j];
                boolean chain = evict > from;                  // the edge is one of evict's chain edges
                if (chain && !twice.getAndClear(evict)) continue;   // its spare, taken before the edit so no other thread takes it too
                if (replaceEdge(0, from, evict, to, 0f)) return true;
                // the edge was gone already (a concurrent edit): the spare counted as spent, which only protects evict more
            }
            return false;
        }

        @Override
        public boolean replaceEdge(int level, int from, int evict, int to, float score) {
            if (level != 0 || from == to) return false;
            try {
                long listAt = view.neighborsOffsetFor(0, from);
                list.clear();
                readFully(channel, list, listAt);
                int count = list.getInt(0);
                int slot = -1;
                for (int i = 0; i < count; i++) {
                    int neighbor = list.getInt(Integer.BYTES * (1 + i));
                    if (neighbor == to) return false;       // the edge exists
                    if (neighbor == evict) slot = i;
                }
                if (evict < 0) {
                    if (count >= degree) return false;       // no free slot
                    slot = count++;
                    list.putInt(0, count);
                } else if (slot < 0) {
                    return false;                            // the edge to evict is gone
                }
                list.putInt(Integer.BYTES * (1 + slot), to);
                list.clear();
                writeFully(channel, list, listAt);
                if (fused.length > 0) {
                    view.getVectorInto(to, vector, 0);
                    for (int f = 0; f < fused.length; f++) {
                        int codeSize = fused[f].codeSize();
                        code[f].zero();
                        fused[f].getCompressor().encodeTo(vector, code[f]);
                        codeBytes[f].clear();
                        for (int i = 0; i < codeSize; i++) codeBytes[f].put(code[f].get(i));
                        codeBytes[f].flip();
                        writeFully(channel, codeBytes[f], view.offsetFor(from, fused[f].id()) + (long) slot * codeSize);   // the slot's code within the feature's block
                    }
                }
                return true;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        private static void readFully(FileChannel channel, ByteBuffer buffer, long at) throws IOException {
            while (buffer.hasRemaining()) {
                int n = channel.read(buffer, at);
                if (n < 0) throw new IOException("record ends before its neighbour list at " + at);
                at += n;
            }
            buffer.flip();
        }

        private static void writeFully(FileChannel channel, ByteBuffer buffer, long at) throws IOException {
            while (buffer.hasRemaining()) {
                at += channel.write(buffer, at);
            }
        }
    }
}
