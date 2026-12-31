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

import com.sun.nio.file.ExtendedOpenOption;

import java.io.Closeable;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.LongAdder;

/**
 * Direct (page-cache-free) file I/O in large pieces, many at a time. Bypassing the cache keeps the merge's memory what
 * it allocates, and makes the time it spends on I/O the device's. Falls back to cached I/O where the file system has
 * no direct mode.
 * <p>
 * Direct transfers need aligned memory, so every thread that does I/O owns one aligned buffer the data passes through.
 */
final class Disk implements Closeable {
    static final int PAGE = 4096;
    private static final int PIECE = 512 << 10;

    /** What the aligned buffers of {@code threads} threads take. */
    static long bufferBytes(int threads) {
        return (long) threads * (PIECE + 3 * PAGE);
    }

    /** Bytes asked for by the merge, without alignment padding. */
    final LongAdder read = new LongAdder(), written = new LongAdder();
    private final ExecutorService threads;
    private final ThreadLocal<ByteBuffer> aligned =
            ThreadLocal.withInitial(() -> ByteBuffer.allocateDirect(PIECE + 3 * PAGE).alignedSlice(PAGE));

    Disk(int queueDepth) {
        threads = Executors.newFixedThreadPool(queueDepth, r -> {
            Thread t = new Thread(r, "merge-disk");
            t.setDaemon(true);
            return t;
        });
    }

    static FileChannel openForRead(Path path) throws IOException {
        try {
            return FileChannel.open(path, StandardOpenOption.READ, ExtendedOpenOption.DIRECT);
        } catch (UnsupportedOperationException | IOException e) {
            return FileChannel.open(path, StandardOpenOption.READ);
        }
    }

    /** Creates {@code path}, which must not exist. */
    static FileChannel create(Path path) throws IOException {
        FileChannel plain = FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        try {
            FileChannel direct = FileChannel.open(path, StandardOpenOption.WRITE, ExtendedOpenOption.DIRECT);
            plain.close();
            return direct;
        } catch (UnsupportedOperationException | IOException e) {
            return plain;
        }
    }

    static long pageUp(long bytes) {
        return (bytes + PAGE - 1) & -PAGE;
    }

    /** Reads {@code len} bytes from any offset on the calling thread. */
    void read(FileChannel ch, long at, byte[] dst, int off, int len) throws IOException {
        ByteBuffer buf = aligned.get();
        while (len > 0) {
            int n = Math.min(len, PIECE), skip = (int) (at & (PAGE - 1));
            long from = at - skip;
            buf.clear().limit((int) pageUp(skip + n));
            while (buf.position() < skip + n) {
                // A direct read stops off a page boundary only at the end of the file.
                if (ch.read(buf, from + buf.position()) <= 0) throw new EOFException("at " + (from + buf.position()));
            }
            buf.position(skip);
            buf.get(dst, off, n);
            read.add(n);
            at += n;
            off += n;
            len -= n;
        }
    }

    /**
     * Writes on the calling thread. {@code at} is page-aligned; so is {@code len}, except in the piece that ends the
     * file, which is padded with zeros to a page for the caller to truncate.
     */
    void write(FileChannel ch, long at, byte[] src, int off, int len) throws IOException {
        if ((at & (PAGE - 1)) != 0) throw new IllegalArgumentException("unaligned write at " + at);
        ByteBuffer buf = aligned.get();
        while (len > 0) {
            int n = Math.min(len, PIECE);
            buf.clear();
            buf.put(src, off, n);
            while ((buf.position() & (PAGE - 1)) != 0) buf.put((byte) 0);
            buf.flip();
            while (buf.hasRemaining()) ch.write(buf, at + buf.position());
            written.add(n);
            at += n;
            off += n;
            len -= n;
        }
    }

    /** Transfers in progress on the disk's own threads. */
    final class Batch {
        private final List<Future<?>> pieces = new ArrayList<>();

        void read(FileChannel ch, long at, byte[] dst, int off, int len) {
            // Cut at piece-sized file offsets, so only the ends of a transfer read a partial page.
            while (len > 0) {
                int n = (int) Math.min(len, PIECE - at % PIECE), o = off;
                long a = at;
                pieces.add(threads.submit(() -> {
                    Disk.this.read(ch, a, dst, o, n);
                    return null;
                }));
                at += n;
                off += n;
                len -= n;
            }
        }

        void write(FileChannel ch, long at, byte[] src, int off, int len) {
            while (len > 0) {
                int n = Math.min(len, PIECE), o = off;
                long a = at;
                pieces.add(threads.submit(() -> {
                    Disk.this.write(ch, a, src, o, n);
                    return null;
                }));
                at += n;
                off += n;
                len -= n;
            }
        }

        /** Waits for every piece, also when one fails, so the caller may reuse the arrays afterwards. */
        void await() throws IOException {
            IOException failure = null;
            for (Future<?> f : pieces) {
                try {
                    f.get();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IOException(e);
                } catch (ExecutionException e) {
                    if (failure == null) failure = new IOException(e.getCause());
                    else failure.addSuppressed(e.getCause());
                }
            }
            pieces.clear();
            if (failure != null) throw failure;
        }
    }

    @Override
    public void close() {
        threads.shutdownNow();
    }
}
