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
import io.github.jbellis.jvector.graph.disk.feature.FusedFeature;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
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
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Reachability of the base layer of a graph the compactor has written: the merge chooses each node's edges on its own,
 * so a node whose every in-edge lost out to diversity is left unreachable from the entry node, and no search that
 * descends from it can return the node. {@link #linkChain} proves and repairs that reachability from the chain edges the
 * write counted, touching only the records involved; {@link #countUnreachable} walks the finished file and counts what
 * the entry node does not reach, the check that the certificate held. Reachability from the entry node is what the
 * builder's own repair gives a graph it builds; neither says anything about reaching a node from an arbitrary other one. The repair replaces edges in place: the neighbour slot of the level-0 record and,
 * for a fused output, the slot's code, encoded from the new neighbour's vector with the output's compressor.
 */
final class OnDiskGraphReconnect {
    private static final org.slf4j.Logger log = org.slf4j.LoggerFactory.getLogger(OnDiskGraphReconnect.class);
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private OnDiskGraphReconnect() {
    }

    /**
     * Walks the base layer from {@code entryOrdinal} and returns how many nodes it does not reach: zero when the chain
     * certificate held. Reads every record once, which the certificate exists to avoid; a check for a debugging session,
     * behind {@code -Djvector.compaction.verifyReconnect=true}, not a step of the merge.
     */
    static long countUnreachable(Path graphPath, int entryOrdinal) throws IOException {
        try (ReaderSupplier readers = ReaderSupplierFactory.open(graphPath)) {
            OnDiskGraphIndex graph = OnDiskGraphIndex.load(readers);
            try (var view = graph.getView()) {
                final int upper = graph.getIdUpperBound();   // the compactor's ordinals are 0..upper-1 without holes
                if (upper == 0) return 0;
                if (entryOrdinal < 0 || entryOrdinal >= upper) {
                    throw new IllegalArgumentException("entry ordinal " + entryOrdinal + " is not a level-0 node of " + upper);
                }
                var seen = new java.util.BitSet(upper);
                int[] queue = new int[upper];   // every ordinal is enqueued at most once
                int head = 0, tail = 0;
                seen.set(entryOrdinal);
                queue[tail++] = entryOrdinal;
                while (head < tail) {
                    int node = queue[head++];
                    for (var it = view.getNeighborsIterator(0, node); it.hasNext(); ) {
                        int next = it.nextInt();
                        if (next < 0 || next >= upper) {
                            throw new IllegalStateException("node " + node + " lists neighbour " + next + ", outside the graph's " + upper + " ordinals: the record is corrupt");
                        }
                        if (!seen.get(next)) {
                            seen.set(next);
                            queue[tail++] = next;
                        }
                    }
                }
                return (long) upper - seen.cardinality();
            } finally {
                graph.close();
            }
        }
    }

    /** Ordinal predecessors tried for a node none of whose own neighbours can take its chain edge. */
    private static final int PREDECESSOR_TRIES = 64;
    /** Fewest tasks the parallel pass is split into; one unless a test raises it to exercise the pass's concurrency on a small graph. */
    static int minTasks = 1;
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
     * ordinal predecessors under the same rule, the nearest in parallel and the rest one at a time. A node every
     * predecessor refuses takes over a predecessor's edge to a node past it, which it then links itself. The nodes are linked in parallel on {@code pool}, a donor's record under
     * a lock, since the edits are independent: each adds one edge whose source is already written. Only the records of
     * the nodes without a chain edge, and of the nodes that take them in, are read and rewritten; the base layer's
     * ordinals are the compactor's, {@code 0..maxOrdinal} without holes, so no record is read to find the nodes.
     * Returns {@code {nodes without a chain edge, linked from a neighbour, linked from a predecessor, left without, the
     * node 0 is linked from the entry node or from a node it reaches (1) or could not be (0)}}. The edits reach the
     * page cache like the rest of the output and are not forced to disk: as with the writers, durability is the
     * caller's, and a force here would flush the whole output the merge just wrote.
     */
    static long[] linkChain(Path graphPath, AtomicFixedBitSet once, AtomicFixedBitSet twice, int entryOrdinal, ForkJoinPool pool) throws IOException {
        final LongAdder fromNeighbour = new LongAdder(), fromPredecessor = new LongAdder();
        long left;
        boolean entryLinked;
        long missing;
        try (ReaderSupplier readers = ReaderSupplierFactory.open(graphPath);
             FileChannel channel = FileChannel.open(graphPath, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
            OnDiskGraphIndex graph = OnDiskGraphIndex.load(readers);
            try {
                // the compactor numbers the live nodes 0..maxOrdinal without holes, so the ordinals are iterated, not
                // the records: only the nodes without a chain edge, and the nodes that take them in, are read
                final int upper = graph.getIdUpperBound();
                if (graph.size(0) != upper) {   // the induction iterates ordinals, not records: every ordinal must be a node
                    throw new IllegalStateException("the written graph has " + graph.size(0) + " level-0 nodes in an ordinal space of " + upper
                            + ": the chain pass needs ordinals without holes");
                }
                int[] nodes = new int[64];
                int count = 0;
                for (int node = 1; node < upper; node++) {   // node 0 is the chain's root, reached from the entry node
                    if (once.get(node)) continue;
                    if (count == nodes.length) nodes = Arrays.copyOf(nodes, 2 * count);
                    nodes[count++] = node;
                }
                missing = count;
                final int[] missingNodes = nodes;
                final int[] leftNodes = new int[count];   // nodes no neighbour and no nearby predecessor could take
                final AtomicInteger leftCount = new AtomicInteger();
                final Object[] locks = new Object[LOCK_STRIPES];
                for (int i = 0; i < LOCK_STRIPES; i++) locks[i] = new Object();
                final int tasks = count == 0 ? 0 : Math.max(minTasks, Math.min(4 * pool.getParallelism(), count / 1024));
                final int n = count;
                pool.submit(() -> IntStream.range(0, tasks).parallel().forEach(t -> {
                    int from = (int) ((long) n * t / tasks), to = (int) ((long) n * (t + 1) / tasks);
                    try (var edges = new Level0Edges(graph, channel)) {
                        int degree = graph.getDegree(0);
                        int[] own = new int[degree], theirs = new int[degree];
                        for (int i = from; i < to; i++) {
                            int node = missingNodes[i];
                            boolean done = false;
                            // under the node's own stripe: it is a donor for larger nodes of this batch, whose threads
                            // rewrite its record under that lock, and a half-written record could show its -1 padding
                            int m;
                            synchronized (locks[node & (LOCK_STRIPES - 1)]) {
                                m = edges.neighbours(node, own);
                            }
                            for (int k = 0; k < m && !done; k++) {
                                if (own[k] >= 0 && own[k] < node) done = linkLocked(edges, locks, own[k], node, theirs, twice);
                            }
                            if (done) {
                                fromNeighbour.increment();
                            } else {
                                for (int donor = node - 1, tries = 0; donor >= 0 && tries < PREDECESSOR_TRIES && !done; donor--, tries++) {
                                    done = linkLocked(edges, locks, donor, node, theirs, twice);
                                }
                                if (done) fromPredecessor.increment(); else leftNodes[leftCount.getAndIncrement()] = node;
                            }
                            if (done) once.set(node);
                        }
                    } catch (IOException e) {
                        throw new UncheckedIOException(e);
                    }
                })).join();
                // Whatever the parallel pass could not place within a few predecessors gets every predecessor, down to
                // node 0, one node at a time: a predecessor can refuse only while all of its edges are other nodes' sole
                // chain edges. When every predecessor refuses (a small graph, where a low node has few predecessors and
                // the repairs have spent the spares around them), one such edge is taken over: a predecessor's edge to
                // a node past this one is pointed at this node, and that node gets its chain edge back from this one,
                // which is smaller, so both certificates hold. A node this too leaves voids the certificate, and the
                // caller fails the merge rather than write an unreachable node.
                left = 0;
                long swapped = 0;
                try (var edges = new Level0Edges(graph, channel)) {
                    int degree = graph.getDegree(0);
                    int[] theirs = new int[degree], own = new int[degree];
                    for (int i = 0, n2 = leftCount.get(); i < n2; i++) {
                        int node = leftNodes[i];
                        boolean done = false;
                        // the nearest PREDECESSOR_TRIES refused in the parallel pass, and a list only loses spare
                        // slots as the pass goes on, so start past them
                        for (int donor = node - 1 - PREDECESSOR_TRIES; donor >= 0 && !done; donor--) {
                            done = linkLocked(edges, locks, donor, node, theirs, twice);
                        }
                        if (!done) {
                            for (int donor = node - 1; donor >= 0 && !done; donor--) {
                                done = edges.linkBySwap(donor, node, theirs, own, twice);
                            }
                            if (done) swapped++;
                        }
                        if ((i & 0xFFFF) == 0xFFFF) {
                            log.info("Chain edges: {} of {} nodes the parallel pass left have been tried against every predecessor", i + 1, n2);
                        }
                        if (done) {
                            fromPredecessor.increment();
                            once.set(node);
                        } else {
                            left++;
                        }
                    }
                    if (swapped > 0) {
                        log.info("Chain edges: {} nodes took over a predecessor's edge, its target linked from them instead", swapped);
                    }
                    int hops = upper == 0 || entryOrdinal == 0 ? 0 : edges.linkToZero(entryOrdinal, twice);
                    if (hops > 0) {
                        log.info("Chain edges: the entry node {} has only chain edges to give up, so node 0 is linked from a node {} hops from it", entryOrdinal, hops);
                    }
                    entryLinked = hops >= 0;
                }
            } catch (UncheckedIOException e) {
                throw e.getCause();
            } finally {
                graph.close();
            }
        }
        return new long[] {missing, fromNeighbour.sum(), fromPredecessor.sum(), left, entryLinked ? 1 : 0};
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
    private static final class Level0Edges implements AutoCloseable {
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
         * Links {@code from -> to} when {@link #linkInto} cannot, by taking over one of {@code from}'s edges to a node
         * past {@code to}: {@code to} takes that target under the usual rule (or already has it), then the edge is
         * pointed at {@code to}. The target keeps a chain edge, now from {@code to}, which is the smaller ordinal, and
         * {@code to} gains one from {@code from}. When {@code to} already had the target, the target loses one of its
         * chain edges, so the spare it may have been credited for having two is cleared with it. {@code scratch} and
         * {@code scratch2} hold {@code degree} ints. Single-threaded: it edits two records with no lock. Returns false
         * when no edge of {@code from} can be taken.
         */
        boolean linkBySwap(int from, int to, int[] scratch, int[] scratch2, AtomicFixedBitSet twice) throws IOException {
            if (from >= to) return false;
            int m = neighbours(from, scratch);
            for (int j = m - 1; j >= 0; j--) {
                int target = scratch[j];
                if (target <= to) continue;                         // only a target the new node can carry as a chain edge
                int k = neighbours(to, scratch2);
                boolean had = false;
                for (int i = 0; i < k && !had; i++) had = scratch2[i] == target;
                if (!had && !linkInto(to, target, scratch2, twice)) continue;
                // a failed repoint leaves to -> target in place where it was just added: one edge more, nothing stranded
                if (!replaceEdge(0, from, target, to, 0f)) continue;
                if (had) twice.getAndClear(target);
                return true;
            }
            return false;
        }

        /**
         * Makes node 0 reachable from {@code from}: links it from {@code from}, or failing that from the nearest node
         * {@code from} reaches whose list can take it, breadth first. A node whose every edge is some other node's only
         * chain edge takes nothing, as the entry node of a small graph can be once the repairs have spent the spares
         * around it, and the edge one hop on serves the same purpose. Returns the hops from {@code from} to the node that
         * links node 0, or -1 when no node {@code from} reaches could take the edge. Single-threaded.
         */
        int linkToZero(int from, AtomicFixedBitSet twice) throws IOException {
            int[] scratch = new int[degree], probe = new int[degree];
            if (linkInto(from, 0, scratch, twice)) return 0;
            var seen = new java.util.BitSet();
            seen.set(0);
            seen.set(from);
            int[] queue = new int[1024];
            int head = 0, tail = 0, depth = 0, levelEnd = 1;
            queue[tail++] = from;
            while (head < tail) {
                if (head == levelEnd) {
                    depth++;
                    levelEnd = tail;
                }
                int m = neighbours(queue[head++], scratch);
                for (int j = 0; j < m; j++) {
                    int next = scratch[j];
                    if (seen.get(next)) continue;
                    seen.set(next);
                    if (linkInto(next, 0, probe, twice)) return depth + 1;
                    if (tail == queue.length) queue = Arrays.copyOf(queue, 2 * queue.length);
                    queue[tail++] = next;
                }
            }
            return -1;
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
                // not reached: the list was read under the same lock replaceEdge re-reads it under, so the edge is there;
                // kept as a guard, and a spare spent here would only protect evict more
            }
            return false;
        }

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
