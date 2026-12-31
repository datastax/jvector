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

import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.disk.ReaderSupplier;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;

/**
 * Reads an index through {@link Disk} in windows as large as the calling thread asks for, so a scan of consecutive
 * nodes costs one large read rather than a page fault per page, and nothing stays in the page cache.
 */
final class DirectReaderSupplier implements ReaderSupplier {
    private static final int DEFAULT_WINDOW = 256 << 10;

    private final Disk disk;
    private final FileChannel ch;
    private final long length;
    private final ThreadLocal<Integer> window = ThreadLocal.withInitial(() -> DEFAULT_WINDOW);

    DirectReaderSupplier(Disk disk, Path path) throws IOException {
        this.disk = disk;
        this.ch = Disk.openForRead(path);
        this.length = ch.size();
    }

    /** How much the calling thread's next reads outside a reader's window fetch, from where they start. */
    void window(int bytes) {
        window.set(bytes);
    }

    @Override
    public RandomAccessReader get() {
        return new Reader();
    }

    @Override
    public void close() throws IOException {
        ch.close();
    }

    private final class Reader implements RandomAccessReader {
        private ByteBuffer buf = ByteBuffer.allocate(0); // big-endian, as indexes are
        private long start, position;

        /** Positions the buffer at the next {@code n} bytes, fetching a window if it does not hold them. */
        private ByteBuffer next(int n) throws IOException {
            if (position < start || position + n > start + buf.limit()) {
                if (position + n > length) throw new EOFException();
                int bytes = (int) Math.min(Math.max(n, window.get()), length - position);
                if (buf.capacity() < bytes) buf = ByteBuffer.allocate(bytes);
                buf.clear().limit(0); // holds nothing if the read fails
                disk.read(ch, position, buf.array(), 0, bytes);
                buf.limit(bytes);
                start = position;
            }
            buf.position((int) (position - start));
            position += n;
            return buf;
        }

        @Override public void seek(long offset) { position = offset; }
        @Override public long getPosition() { return position; }
        @Override public int readInt() throws IOException { return next(Integer.BYTES).getInt(); }
        @Override public float readFloat() throws IOException { return next(Float.BYTES).getFloat(); }
        @Override public long readLong() throws IOException { return next(Long.BYTES).getLong(); }
        @Override public void readFully(byte[] b) throws IOException { next(b.length).get(b); }
        @Override public void readFully(long[] v) throws IOException { next(v.length * Long.BYTES).asLongBuffer().get(v); }
        @Override public void read(int[] v, int off, int n) throws IOException { next(n * Integer.BYTES).asIntBuffer().get(v, off, n); }
        @Override public void read(float[] v, int off, int n) throws IOException { next(n * Float.BYTES).asFloatBuffer().get(v, off, n); }
        @Override public long length() { return length; }
        @Override public void close() { }

        @Override
        public void readFully(ByteBuffer dst) throws IOException {
            int n = dst.remaining();
            ByteBuffer from = next(n);
            dst.put(from.array(), from.position(), n);
        }
    }
}
