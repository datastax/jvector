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

import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import sun.misc.Unsafe;

import java.io.IOException;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import java.nio.file.Path;

/**
 * A memory-mapped array of pre-encoded fused codes, indexed by new ordinal.
 *
 * <p>Compaction pre-encodes every live node's code once, in parallel, so the write pass can
 * memcpy a neighbor's code instead of re-encoding it. Because a fused graph stores
 * each node's <em>neighbors'</em> codes inline, a code is needed once per edge rather than once
 * per node — so without this cache the encode cost is multiplied by the graph degree.
 *
 * <p>The backing region is a section appended past the projected end of the output graph file,
 * truncated away once compaction completes.
 *
 * <h2>Why chunked</h2>
 * {@link MappedByteBuffer} extends {@link java.nio.Buffer}, whose index is an {@code int}, so a
 * single mapping cannot exceed 2 GiB. That capped the cache at
 * {@code floor(Integer.MAX_VALUE / codeSize)} nodes. Since {@code codeSize} grows with dimension,
 * the cap falls as dimension rises; it also applies to the total node count across all partitions
 * being compacted rather than to any single index. Beyond the cap the pre-encode pass was skipped
 * entirely and compaction fell back to re-encoding per edge, which does not merely cost a constant
 * factor more: it changes the growth rate, because each of a node's {@code degree} neighbors is
 * re-encoded from its full float vector.
 *
 * <p>Splitting the region into several mappings removes the ceiling. Each chunk holds a whole
 * number of codes ({@link #MAX_CHUNK_BYTES} rounded <em>down</em> to a multiple of
 * {@code codeSize}), so no code straddles a mapping boundary — that invariant is what lets every
 * accessor resolve a code with one division and stay within a single chunk.
 *
 * <p>Instances are shared across worker threads. {@link #get} and {@link #put} are safe to call
 * concurrently: reads use per-thread duplicate views so absolute-position seeks cannot race, and
 * writes from the pre-encode pass target disjoint ordinals.
 */
public final class PreEncodedCodeCache implements AutoCloseable {
    private static final Logger log = LoggerFactory.getLogger(PreEncodedCodeCache.class);

    /**
     * Target bytes per mapping. Rounded down to a whole number of codes, so the effective chunk
     * is at most this and always under the 2 GiB single-mapping limit.
     */
    static final int MAX_CHUNK_BYTES = 1 << 30;

    private static final Unsafe UNSAFE = getUnsafe();

    private static Unsafe getUnsafe() {
        try {
            Field f = Unsafe.class.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            return (Unsafe) f.get(null);
        } catch (Exception e) {
            log.warn("PreEncodedCodeCache can't acquire needed Unsafe access; "
                    + "the code cache will not be explicitly unmapped");
            return null;
        }
    }

    private final MappedByteBuffer[] chunks;
    private final int codeSize;
    private final int codesPerChunk;
    private final FileChannel channel;
    private final long baseOffset;
    private final ThreadLocal<ByteBuffer[]> viewsPerThread;
    private final ThreadLocal<FloatBuffer[]> floatViewsPerThread;   // one per chunk, filled on first float read (see getFloats)
    private final ThreadLocal<ByteBuffer> warmByte = ThreadLocal.withInitial(() -> ByteBuffer.allocateDirect(1));

    /**
     * The least alignment direct I/O needs for offsets, lengths and buffer addresses; the file's
     * store may need more (see {@link #directAlign()}).
     */
    public static final int DIRECT_ALIGN = 4096;
    /** The largest file-store block size direct reads are attempted with. */
    private static final long MAX_DIRECT_ALIGN = 1 << 20;
    private final Path path;                  // null when the cache was mapped without one: no direct reads
    private volatile FileChannel direct;      // opened on first use with the direct-I/O option
    private volatile int directAlign = DIRECT_ALIGN;   // the alignment of direct reads of this file, once opened
    private volatile boolean directUnavailable;

    private PreEncodedCodeCache(MappedByteBuffer[] chunks, int codeSize, int codesPerChunk,
                                FileChannel channel, long baseOffset, Path path) {
        this.chunks = chunks;
        this.codeSize = codeSize;
        this.codesPerChunk = codesPerChunk;
        this.channel = channel;
        this.baseOffset = baseOffset;
        this.path = path;
        this.viewsPerThread = ThreadLocal.withInitial(() -> {
            ByteBuffer[] views = new ByteBuffer[chunks.length];
            for (int i = 0; i < chunks.length; i++) {
                views[i] = chunks[i].duplicate();
            }
            return views;
        });
        this.floatViewsPerThread = ThreadLocal.withInitial(() -> new FloatBuffer[chunks.length]);
    }

    /**
     * Maps a cache for {@code count} codes of {@code codeSize} bytes each, starting at
     * {@code offset} in {@code fc}. The file must already be at least
     * {@code offset + sectionBytes(count, codeSize)} bytes long.
     *
     * @param fc       channel opened for read and write
     * @param offset   byte offset of the cache section within the file
     * @param count    number of codes (== maxOrdinal + 1)
     * @param codeSize bytes per code; must be positive
     */
    public static PreEncodedCodeCache map(FileChannel fc, long offset, int count, int codeSize)
            throws IOException {
        return map(fc, null, offset, count, codeSize, MAX_CHUNK_BYTES);
    }

    /**
     * As {@link #map(FileChannel, long, int, int)}, also recording the file's path so the cache can
     * open it a second time for {@link #readRowsDirect direct reads}.
     */
    public static PreEncodedCodeCache map(FileChannel fc, Path path, long offset, int count, int codeSize)
            throws IOException {
        return map(fc, path, offset, count, codeSize, MAX_CHUNK_BYTES);
    }

    /** As {@link #map(FileChannel, long, int, int)} with an explicit chunk target, so tests can exercise the multi-chunk path. */
    static PreEncodedCodeCache map(FileChannel fc, long offset, int count, int codeSize, int maxChunkBytes)
            throws IOException {
        return map(fc, null, offset, count, codeSize, maxChunkBytes);
    }

    static PreEncodedCodeCache map(FileChannel fc, Path path, long offset, int count, int codeSize, int maxChunkBytes)
            throws IOException {
        if (codeSize <= 0) {
            throw new IllegalArgumentException("codeSize must be positive, got " + codeSize);
        }
        if (count <= 0) {
            throw new IllegalArgumentException("count must be positive, got " + count);
        }
        if (maxChunkBytes <= 0) {
            throw new IllegalArgumentException("maxChunkBytes must be positive, got " + maxChunkBytes);
        }

        int codesPerChunk = maxChunkBytes / codeSize;
        if (codesPerChunk == 0) {
            // A single code larger than the chunk target; give it a chunk of its own.
            codesPerChunk = 1;
        }
        int numChunks = (int) (((long) count + codesPerChunk - 1) / codesPerChunk);

        MappedByteBuffer[] chunks = new MappedByteBuffer[numChunks];
        for (int i = 0; i < numChunks; i++) {
            long firstCode = (long) i * codesPerChunk;
            long codesHere = Math.min(codesPerChunk, count - firstCode);
            chunks[i] = fc.map(FileChannel.MapMode.READ_WRITE,
                               offset + firstCode * codeSize,
                               codesHere * codeSize);
        }
        return new PreEncodedCodeCache(chunks, codeSize, codesPerChunk, fc, offset, path);
    }

    /** Bytes of the whole section: every row of every chunk. */
    public long sectionBytes() {
        long bytes = 0;
        for (MappedByteBuffer c : chunks) {
            bytes += c.capacity();
        }
        return bytes;
    }

    /**
     * Whether {@link #readRowsDirect} can be used: the cache knows its file, the file system
     * accepts the direct-I/O open option (tmpfs, for one, does not) and an aligned read through
     * it succeeds.
     */
    public boolean supportsDirect() {
        return directChannel() != null;
    }

    /**
     * The alignment of this file's direct reads: offsets, lengths and buffer addresses must be
     * multiples of it. It is the file store's block size, at least {@link #DIRECT_ALIGN}, once the
     * direct channel is open; a file store with 64 KB blocks (some XFS and btrfs volumes on 64 KB
     * page kernels, HFS+, NFS) rejects 4 KB alignment.
     */
    public int directAlign() {
        directChannel();
        return directAlign;
    }

    private FileChannel directChannel() {
        FileChannel d = direct;
        if (d != null || directUnavailable || path == null) {
            return d;
        }
        synchronized (this) {
            if (direct == null && !directUnavailable) {
                FileChannel opened = null;
                try {
                    long block = Files.getFileStore(path).getBlockSize();
                    if (block <= 0 || block > MAX_DIRECT_ALIGN || Long.bitCount(block) != 1) {
                        throw new IOException("file store block size " + block + " is not a power of two up to " + MAX_DIRECT_ALIGN);
                    }
                    int align = (int) Math.max(DIRECT_ALIGN, block);
                    opened = FileChannel.open(path, StandardOpenOption.READ, com.sun.nio.file.ExtendedOpenOption.DIRECT);
                    // an open that succeeds does not guarantee that reads do: probe one aligned read
                    ByteBuffer probe = ByteBuffer.allocateDirect(2 * align).alignedSlice(align);
                    probe.limit(align);
                    opened.read(probe, 0);
                    directAlign = align;
                    direct = opened;
                } catch (IOException | UnsupportedOperationException | IllegalArgumentException e) {
                    log.info("Direct reads of {} unavailable ({}); the cache is read through its mapping", path, e.toString());
                    directUnavailable = true;
                    if (opened != null) {
                        try {
                            opened.close();
                        } catch (IOException ignored) {
                            // the mapping remains the way to read the cache
                        }
                    }
                }
            }
            return direct;
        }
    }

    /** A direct buffer aligned for {@link #readRowsDirect} of this cache, holding at least {@code bytes}. */
    public ByteBuffer allocateAligned(int bytes) {
        int align = directAlign();
        return ByteBuffer.allocateDirect(bytes + align).alignedSlice(align);
    }

    /** Buffer capacity {@link #readRowsDirect} needs for {@code count} rows at once. */
    public int directBufferBytes(int count) {
        int align = directAlign();
        return (int) Math.min(Integer.MAX_VALUE - align, (long) count * codeSize + 2L * align);
    }

    /**
     * Reads the rows {@code [firstOrdinal, firstOrdinal + count)} straight from the file into
     * {@code dst}, bypassing the page cache: the bytes land in the caller's buffer and nothing is
     * cached, mapped or evicted on their account. For a pass that reads a store larger than RAM
     * once from end to end, this keeps the kernel's memory reclaim out of the walk, where a mapping
     * read of the same rows must evict a resident page for every page it brings in. Offsets and
     * lengths are widened to {@link #directAlign()} as direct I/O requires, so {@code dst} needs
     * {@link #directBufferBytes} capacity, allocated by {@link #allocateAligned}, and the rows
     * start at the returned offset.
     *
     * @return the offset in {@code dst} at which row {@code firstOrdinal} begins
     */
    public int readRowsDirect(int firstOrdinal, int count, ByteBuffer dst) throws IOException {
        FileChannel d = directChannel();
        if (d == null) {
            throw new IOException("direct reads unavailable for " + path);
        }
        final int align = directAlign;
        long start = baseOffset + (long) firstOrdinal * codeSize;
        long end = start + (long) count * codeSize;
        long alignedStart = start & -(long) align;
        long alignedEnd = (end + align - 1) & -(long) align;
        int bytes = (int) (alignedEnd - alignedStart);
        if (bytes > dst.capacity()) {
            throw new IllegalArgumentException("buffer of " + dst.capacity() + " bytes cannot hold " + count + " rows (" + bytes + " aligned bytes)");
        }
        dst.clear();
        dst.limit(bytes);
        long pos = alignedStart;
        while (dst.hasRemaining()) {
            int n = d.read(dst, pos);
            if (n < 0) {
                break;
            }
            pos += n;
            if (pos % align != 0) {
                // a short read is the end of the file: the aligned tail ran past it, and nothing beyond is a row
                break;
            }
        }
        return (int) (start - alignedStart);
    }

    /** Bytes of the mapped region for {@code count} codes. */
    public static long sectionBytes(int count, int codeSize) {
        return (long) count * codeSize;
    }

    /** Bytes per code. */
    public int codeSize() {
        return codeSize;
    }

    /** Number of mappings backing this cache; exposed for logging and tests. */
    int chunkCount() {
        return chunks.length;
    }

    /** Writes {@code code} at {@code ordinal}. Callers must not write the same ordinal twice concurrently. */
    public void put(int ordinal, ByteSequence<?> code) {
        int chunk = ordinal / codesPerChunk;
        int inChunk = ordinal - chunk * codesPerChunk;
        ByteBuffer buf = viewsPerThread.get()[chunk];
        int offset = inChunk * codeSize;
        Object raw = code.get();
        if (raw instanceof byte[] && code.offset() == 0) {
            buf.position(offset);
            buf.put((byte[]) raw, 0, codeSize);
            return;
        }
        for (int i = 0; i < codeSize; i++) {
            buf.put(offset + i, code.get(i));
        }
    }

    /**
     * Reads the code at {@code ordinal} as little-endian floats straight from the mapping. The walk calls this once
     * per store row of every range, so the float view over each chunk is taken once per thread and kept: building one
     * per read allocated a buffer for every row of a 60-million-node merge.
     */
    public void getFloats(int ordinal, float[] dst, int count) {
        int chunk = ordinal / codesPerChunk;
        int inChunk = ordinal - chunk * codesPerChunk;
        int offset = inChunk * codeSize;
        if ((offset & 3) != 0) {   // a code whose rows are not float-aligned: through the bytes
            ByteBuffer view = viewsPerThread.get()[chunk];
            view.position(offset);
            view.order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(dst, 0, count);
            return;
        }
        FloatBuffer[] floats = floatViewsPerThread.get();
        FloatBuffer view = floats[chunk];
        if (view == null) {
            // over the whole chunk, so the byte views' position and limit stay the callers' read state
            ByteBuffer whole = chunks[chunk].duplicate();
            whole.clear();
            view = whole.order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            floats[chunk] = view;
        }
        view.position(offset >> 2);
        view.get(dst, 0, count);
    }

    /**
     * Faults in every page the row at {@code ordinal} spans using small positional reads rather
     * than touches on the mapping. A fault on a mapping drags the kernel's mmap readahead window
     * in with it (measured at 60-63 KB on the compaction scratch), which is nearly all waste for
     * a row of a few KB whose neighbours in ordinal order are not wanted; a small positional read
     * of the same pages is served as a standalone random read and pulls only what it asks for.
     * Pages land in the shared page cache either way, so the mapping read that follows hits.
     *
     * <p>The same technique as the native reader's {@code ReaderSupplier.prefetch}. Kept separate
     * because that one hangs off a source-file reader, this cache maps the output file, and the
     * default provider's {@code prefetch} is a no-op, which would silently disable warming.
     */
    public void warm(int ordinal) {
        long base = baseOffset + (long) ordinal * codeSize;
        ByteBuffer b = warmByte.get();
        try {
            for (int off = 0; off < codeSize; off += 4096) {
                b.clear();
                channel.read(b, base + off);
            }
            b.clear();
            channel.read(b, base + codeSize - 1);
        } catch (IOException e) {
            // warming is best effort: the mapping read that follows will fault the row in anyway
        }
    }

    /** Copies the code at {@code ordinal} into {@code dst}, which must hold at least {@link #codeSize()} bytes. */
    public void get(int ordinal, byte[] dst) {
        int chunk = ordinal / codesPerChunk;
        int inChunk = ordinal - chunk * codesPerChunk;
        ByteBuffer view = viewsPerThread.get()[chunk];
        view.position(inChunk * codeSize);
        view.get(dst, 0, codeSize);
    }

    @Override
    public void close() {
        FileChannel d = direct;
        if (d != null) {
            try {
                d.close();
            } catch (IOException ignored) {
                // nothing further to release
            }
            direct = null;
        }
        if (UNSAFE == null) {
            return;
        }
        for (int i = 0; i < chunks.length; i++) {
            if (chunks[i] == null) {
                continue;
            }
            try {
                UNSAFE.invokeCleaner(chunks[i]);
            } catch (IllegalArgumentException ignored) {
                // duplicated/indirect buffer; not cleanable
            } catch (RuntimeException | LinkageError e) {
                // A JDK that refuses Unsafe memory access (JEP 498 and later) throws here. The
                // graph is already written at this point, so degrade instead of failing the merge.
                log.warn("Could not unmap a code-cache chunk; the scratch section will stay on disk", e);
            }
            chunks[i] = null;
        }
    }


    /** On-heap part of the cache: its handles. The codes themselves are memory-mapped, not heap. */
    long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOf(this) + RamUsageEstimator.shallowSizeOf(chunks);
    }
}
