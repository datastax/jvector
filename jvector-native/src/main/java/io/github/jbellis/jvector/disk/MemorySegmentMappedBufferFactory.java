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

package io.github.jbellis.jvector.disk;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;

/**
 * Java 22+ {@link SimpleMappedReader.MappedBufferFactory} backed by a shared FFM {@link Arena}.
 * Uses only standard non-restricted FFM APIs so deterministic unmapping works on JDK 22+ without
 * {@code sun.misc.Unsafe} or {@code --enable-native-access}.
 */
class MemorySegmentMappedBufferFactory implements SimpleMappedReader.MappedBufferFactory {
    MemorySegmentMappedBufferFactory() {
    }

    @Override
    public SimpleMappedReader.MappedBuffer map(Path path) throws IOException {
        Arena arena = Arena.ofShared();
        boolean success = false;
        try {
            ByteBuffer buffer;
            try (var raf = new RandomAccessFile(path.toString(), "r")) {
                long length = raf.length();
                if (length > Integer.MAX_VALUE) {
                    throw new RuntimeException("SimpleMappedReader doesn't support files above 2GB");
                }
                MemorySegment segment = raf.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, length, arena);
                segment.load();
                buffer = segment.asByteBuffer();
                buffer.order(ByteOrder.BIG_ENDIAN);
            }
            var mapped = new ArenaMappedBuffer(arena, buffer);
            success = true;
            return mapped;
        } finally {
            if (!success) {
                arena.close();
            }
        }
    }

    private static final class ArenaMappedBuffer implements SimpleMappedReader.MappedBuffer {
        private final Arena arena;
        private final ByteBuffer buffer;
        private boolean closed;

        ArenaMappedBuffer(Arena arena, ByteBuffer buffer) {
            this.arena = arena;
            this.buffer = buffer;
        }

        @Override
        public ByteBuffer buffer() {
            return buffer;
        }

        /**
         * Closes the arena and unmaps the file. The closed flag is set only after
         * {@link Arena#close()} succeeds, so if it throws (for example because the
         * segment is still in use) a later call can retry the release.
         */
        @Override
        public synchronized void close() {
            if (closed) {
                return;
            }
            arena.close();
            closed = true;
        }
    }
}
