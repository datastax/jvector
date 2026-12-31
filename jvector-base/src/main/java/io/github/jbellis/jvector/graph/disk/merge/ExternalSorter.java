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

import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.IntToLongFunction;

/**
 * External parallel merge sort of fixed-width records, ordered by the non-negative little-endian long at the start of
 * each record.
 * <p>
 * <b>Runs.</b> Filling a chunk, sorting it and writing it as a sorted run overlap, handing buffers on through bounded
 * queues: producers fill one chunk while another is sorted, on all processors, and a third is written, many pieces at
 * a time. The number of buffers is fixed, so memory is too, whatever the input size.
 * <p>
 * <b>Merge.</b> The merge is split by key range instead of being one stream. Each run keeps the key that starts each of
 * its pages in memory, so {@link Segments} can read just the pages of every run that hold a key range. Any number of
 * threads then merge disjoint parts of the range, each knowing the rank its part starts at. Loading consecutive ranges
 * reads every run once, front to back. Nothing merged is written.
 */
final class ExternalSorter implements Closeable {
    private static final VarHandle LONG = MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
    private static final int BUFFERS = 2; // of each kind
    static final long SORT_BYTES = 2L * Long.BYTES + 2L * Integer.BYTES;

    static long getLong(byte[] b, int off) {
        return (long) LONG.get(b, off);
    }

    static void putLong(byte[] b, int off, long v) {
        LONG.set(b, off, v);
    }

    /** Input being filled or sorted. */
    private static final class Chunk {
        byte[] data;
        ParallelSort sort;
        int count;
    }

    /** Sorted records on their way to disk. */
    private static final class Output {
        byte[] data;
        int count;
    }

    private static final class Run {
        final FileChannel ch;
        final int count;
        final long[] pageKeys; // the key of the first record that starts in each page

        Run(FileChannel ch, int count, long[] pageKeys) {
            this.ch = ch;
            this.count = count;
            this.pageKeys = pageKeys;
        }
    }

    final int recordBytes;
    private final Path dir;
    private final String name;
    private final int chunkRecords;
    private final Workers workers;
    private final Disk disk;
    private final MemoryBudget budget;
    private MemoryBudget.Lease buffers;
    private final List<MemoryBudget.Lease> keys = new ArrayList<>();
    private final BlockingQueue<Chunk> free = new ArrayBlockingQueue<>(BUFFERS);
    private final BlockingQueue<Chunk> toSort = new ArrayBlockingQueue<>(BUFFERS + 1);
    private final BlockingQueue<Output> freeOutput = new ArrayBlockingQueue<>(BUFFERS);
    private final BlockingQueue<Output> toWrite = new ArrayBlockingQueue<>(BUFFERS + 1);
    private final Chunk lastChunk = new Chunk();
    private final Output lastOutput = new Output();
    private final List<Path> files = new ArrayList<>();
    private final List<Run> runs = new ArrayList<>();
    private Thread sorter, writer;
    private volatile Throwable failure;
    private Chunk filling;
    private long total;
    private boolean finished;

    /**
     * @param ramBytes memory the sorter may hold, from the first {@link #append} until {@link #finish}
     * @param workers  sort the chunks. No thread of theirs may append to a sorter: an append waits for them when they fall
     *                 behind, so they would wait for themselves
     */
    ExternalSorter(Path dir, String name, int recordBytes, long ramBytes, Workers workers, Disk disk, MemoryBudget budget) {
        if (recordBytes < Long.BYTES) throw new IllegalArgumentException("records start with a long key");
        this.dir = dir;
        this.name = name;
        this.recordBytes = recordBytes;
        this.workers = workers;
        this.disk = disk;
        this.budget = budget;
        long records = ramBytes / (BUFFERS * (2L * recordBytes + SORT_BYTES));
        chunkRecords = (int) Math.max(1024, Math.min(records, (Integer.MAX_VALUE - 2 * Disk.PAGE) / recordBytes));
    }

    /** What the first keys of the pages of {@code fileBytes} of runs take. */
    static long keyBytes(long fileBytes) {
        return fileBytes / Disk.PAGE * Long.BYTES;
    }

    /** Allocates the buffers, which the first {@link #append} otherwise does. */
    synchronized void open() {
        if (filling == null && !finished) begin();
    }

    private void begin() {
        buffers = budget.reserve("the buffers to sort " + name + " records", BUFFERS * (2L * recordBytes + SORT_BYTES) * chunkRecords);
        for (int i = 0; i < BUFFERS; i++) {
            Chunk c = new Chunk();
            c.data = new byte[chunkRecords * recordBytes];
            c.sort = new ParallelSort(chunkRecords, workers);
            free.add(c);
            Output o = new Output();
            o.data = new byte[chunkRecords * recordBytes];
            freeOutput.add(o);
        }
        filling = free.remove();
        sorter = start(name + "-sorter", this::sortLoop);
        writer = start(name + "-writer", this::writeLoop);
    }

    private Thread start(String threadName, Runnable body) {
        Thread t = Workers.daemon(() -> {
            try {
                body.run();
            } catch (Throwable e) {
                failure = e;
            }
        }, threadName);
        t.start();
        return t;
    }

    /** Appends {@code count} records; safe to call from several threads. */
    void append(byte[] src, int off, int count) {
        while (count > 0) {
            Chunk c;
            int at, n;
            // Reserve the place under the lock and copy outside it, so producers copy in parallel.
            synchronized (this) {
                if (finished) throw new IllegalStateException(name + " is finished");
                if (filling == null) begin();
                while (reserved == chunkRecords) {
                    awaitCopies();
                    if (reserved < chunkRecords) break; // another producer replaced the chunk meanwhile
                    submit();
                    filling = take(free);
                }
                c = filling;
                at = reserved;
                n = Math.min(count, chunkRecords - at);
                reserved += n;
                copying++;
                total += n;
            }
            System.arraycopy(src, off, c.data, at * recordBytes, n * recordBytes);
            synchronized (this) {
                if (--copying == 0) notifyAll();
            }
            off += n * recordBytes;
            count -= n;
        }
    }

    // Records of the filling chunk handed out to producers, and how many producers are still copying into it.
    private int reserved, copying;

    // With the lock held. Waiting releases it, and others may then have replaced the chunk: the caller rechecks.
    private void awaitCopies() {
        boolean interrupted = false;
        while (copying > 0) {
            try {
                wait();
            } catch (InterruptedException e) {
                interrupted = true;
            }
        }
        if (interrupted) Thread.currentThread().interrupt();
    }

    private void submit() {
        filling.count = reserved;
        reserved = 0;
        put(toSort, filling);
    }

    /** Sorts and writes what is left and gives the buffers back. Returns the number of records appended. */
    synchronized long finish() throws IOException {
        if (finished) return total;
        awaitCopies();
        finished = true;
        if (filling != null) {
            if (reserved > 0) submit();
            filling = null;
            put(toSort, lastChunk);
            join(sorter);
            join(writer);
            check();
            free.clear();
            freeOutput.clear();
            buffers.close();
        }
        return total;
    }

    // The queues hold every buffer there is, so a put never waits; a take waits for the stage before it, and gives up
    // when a stage has failed.
    private <T> void put(BlockingQueue<T> q, T t) {
        check();
        q.add(t);
    }

    private <T> T take(BlockingQueue<T> q) {
        try {
            while (true) {
                T t = q.poll(100, TimeUnit.MILLISECONDS);
                if (t != null) return t;
                check();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        }
    }

    private void join(Thread t) {
        try {
            while (t.isAlive()) {
                t.join(100);
                check();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        }
    }

    private void check() {
        if (failure != null) throw new IllegalStateException(name + " sort failed", failure);
    }

    private void sortLoop() {
        for (Chunk next = take(toSort); next != lastChunk; next = take(toSort)) {
            Chunk c = next;
            int slices = workers.threads;
            workers.forEach(slices, s -> {
                int to = (int) ((long) c.count * (s + 1) / slices);
                for (int i = (int) ((long) c.count * s / slices); i < to; i++) c.sort.keys[i] = getLong(c.data, i * recordBytes);
            });
            c.sort.sort(c.count);
            Output out = take(freeOutput);
            c.sort.forEach((rank, index) -> System.arraycopy(c.data, index * recordBytes, out.data, rank * recordBytes, recordBytes));
            out.count = c.count;
            put(toWrite, out);
            put(free, c);
        }
        put(toWrite, lastOutput);
    }

    private void writeLoop() {
        try {
            for (Output out = take(toWrite); out != lastOutput; out = take(toWrite)) {
                Path file = dir.resolve(name + "-run" + files.size());
                files.add(file);
                int bytes = out.count * recordBytes;
                try (FileChannel ch = Disk.create(file)) {
                    var batch = disk.new Batch();
                    batch.write(ch, 0, out.data, 0, bytes);
                    batch.await();
                }
                try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
                    ch.truncate(bytes);
                }
                int pages = (int) (Disk.pageUp(bytes) / Disk.PAGE);
                keys.add(budget.reserve("the page keys of sorted " + name + " records", (long) pages * Long.BYTES));
                long[] pageKeys = new long[pages];
                for (int page = 0; page < pageKeys.length; page++) {
                    int record = firstRecordIn(page);
                    pageKeys[page] = record < out.count ? getLong(out.data, record * recordBytes) : Long.MAX_VALUE;
                }
                runs.add(new Run(Disk.openForRead(file), out.count, pageKeys));
                put(freeOutput, out);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The first record that starts in {@code page} of a run or after it. */
    private int firstRecordIn(int page) {
        return (int) (((long) page * Disk.PAGE + recordBytes - 1) / recordBytes);
    }

    // The records of a run that may hold a key in [lo, hi): exact to a page.
    private int firstCandidate(Run run, long lo) {
        int page = ParallelSort.lowerBound(run.pageKeys, 0, run.pageKeys.length, lo);
        return page == 0 ? 0 : Math.min(run.count, firstRecordIn(page - 1));
    }

    private int endCandidate(Run run, long hi) {
        int page = ParallelSort.lowerBound(run.pageKeys, 0, run.pageKeys.length, hi);
        return page == run.pageKeys.length ? run.count : Math.min(run.count, firstRecordIn(page));
    }

    /** At least as many records as have a key in {@code [lo, hi)}, over by up to two pages a run. */
    long estimate(long lo, long hi) {
        long n = 0;
        for (Run r : runs) n += Math.max(0, endCandidate(r, hi) - firstCandidate(r, lo));
        return n;
    }

    /** The most records {@link Segments} hold for any of {@code parts} ranges. */
    long largest(int parts, IntToLongFunction lo, IntToLongFunction hi) {
        long most = 0;
        for (int p = 0; p < parts; p++) most = Math.max(most, estimate(lo.applyAsLong(p), hi.applyAsLong(p)));
        return most;
    }

    int runCount() {
        return runs.size();
    }

    /**
     * The records of one key range, in memory: a sorted segment of each run. Reused from range to range. One thread
     * loads it; then any number may take cursors.
     */
    final class Segments implements AutoCloseable {
        private byte[] data = new byte[0];
        private MemoryBudget.Lease lease;
        // Per run: where its segment starts in data, in records, and the segment's records that are in the range.
        private int[] from, to;
        private int loaded;
        private long lo, hi;
        private final Disk.Batch batch = disk.new Batch();

        /** Makes room for {@code records} records; {@link #start} does so for those it reads. */
        void makeRoom(long records) {
            long bytes = Math.multiplyExact(records, (long) recordBytes);
            if (bytes <= data.length) return;
            if (bytes > Integer.MAX_VALUE - 16) throw new IllegalStateException("a range of " + name + " records takes " + bytes + " bytes, more than an array holds");
            close(); // the old array goes first, so the two are never held together
            lease = budget.reserve("the " + name + " records of one range", bytes);
            data = new byte[(int) bytes];
        }

        /** Drops the records and gives their memory back. */
        @Override
        public void close() {
            data = new byte[0];
            if (lease != null) lease.close();
            lease = null;
        }

        /** Starts reading the records with keys in {@code [lo, hi)}. */
        void start(long lo, long hi) {
            if (!finished) throw new IllegalStateException("finish() first");
            this.lo = lo;
            this.hi = hi;
            int k = runs.size();
            from = new int[k];
            to = new int[k];
            long records = 0;
            for (int r = 0; r < k; r++) {
                from[r] = Math.toIntExact(records);
                records += Math.max(0, endCandidate(runs.get(r), hi) - firstCandidate(runs.get(r), lo));
                to[r] = Math.toIntExact(records);
            }
            loaded = (int) records;
            makeRoom(records);
            for (int r = 0; r < k; r++) {
                batch.read(runs.get(r).ch, (long) firstCandidate(runs.get(r), lo) * recordBytes, data, from[r] * recordBytes, (to[r] - from[r]) * recordBytes);
            }
        }

        /** Waits for the read. */
        void finish() throws IOException {
            batch.await();
            for (int r = 0; r < from.length; r++) {
                int end = to[r];
                from[r] = lowerBound(from[r], end, lo);
                to[r] = lowerBound(from[r], end, hi);
            }
        }

        void load(long lo, long hi) throws IOException {
            start(lo, hi);
            finish();
        }

        private int lowerBound(int f, int t, long key) {
            while (f < t) {
                int mid = (f + t) >>> 1;
                if (key(mid) < key) f = mid + 1;
                else t = mid;
            }
            return f;
        }

        private int recordBytes() {
            return recordBytes;
        }

        byte[] data() {
            return data;
        }

        /** Records in {@link #data}, some at the segments' ends outside the range. */
        int loaded() {
            return loaded;
        }

        long key(int record) {
            return getLong(data, record * recordBytes);
        }

        boolean contains(long key) {
            return key >= lo && key < hi;
        }

        /** Records in the range. */
        int count() {
            int n = 0;
            for (int r = 0; r < from.length; r++) n += to[r] - from[r];
            return n;
        }

        /** The records with keys in {@code [lo, hi)}, a part of the range loaded, in key order. */
        Cursor cursor(long lo, long hi) {
            return new Cursor(this, lo, hi);
        }
    }

    /** A k-way merge of part of the loaded segments. For one thread. */
    static final class Cursor {
        private final Segments segments;
        private final int recordBytes;
        private final int[] at, end;
        private final MinHeap heap;

        private Cursor(Segments segments, long lo, long hi) {
            this.segments = segments;
            this.recordBytes = segments.recordBytes();
            int k = segments.from.length;
            at = new int[k];
            end = new int[k];
            heap = new MinHeap(Math.max(1, k));
            for (int r = 0; r < k; r++) {
                at[r] = segments.lowerBound(segments.from[r], segments.to[r], lo);
                end[r] = segments.lowerBound(at[r], segments.to[r], hi);
                if (at[r] < end[r]) heap.add(segments.key(at[r]), r);
            }
        }

        boolean hasNext() {
            return heap.size > 0;
        }

        /** The next record's key; only while {@link #hasNext}. */
        long key() {
            return heap.topKey();
        }

        /** Where the next record starts in the segments' {@link Segments#data}. */
        int offset() {
            return at[heap.topSource()] * recordBytes;
        }

        void advance() {
            int r = heap.topSource();
            if (++at[r] < end[r]) heap.replaceTop(segments.key(at[r]));
            else heap.removeTop();
        }
    }

    /** Deletes the runs; a sorter abandoned before {@link #finish} also stops its threads. */
    @Override
    public void close() throws IOException {
        synchronized (this) {
            if (!finished && filling != null) {
                finished = true;
                if (failure == null) failure = new IllegalStateException("abandoned");
                try {
                    sorter.join(10_000);
                    writer.join(10_000);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
            finished = true;
        }
        if (buffers != null) buffers.close();
        for (var k : keys) k.close();
        keys.clear();
        for (Run r : runs) r.ch.close();
        runs.clear();
        for (Path p : files) Files.deleteIfExists(p);
        files.clear();
    }
}
