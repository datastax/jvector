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

import sun.misc.Unsafe;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Simple sample implementation of RandomAccessReader.
 * It provides a bare minimum to run against disk in reasonable time.
 * Does not handle files above 2 GB.
 */
public class SimpleMappedReader extends ByteBufferReader {
    private static final Logger LOG = Logger.getLogger(SimpleMappedReader.class.getName());
    static final String MEMORY_SEGMENT_FACTORY_CLASSNAME =
            "io.github.jbellis.jvector.disk.MemorySegmentMappedBufferFactory";

    interface MappedBuffer {
        ByteBuffer buffer();

        void close();
    }

    interface MappedBufferFactory {
        MappedBuffer map(Path path) throws IOException;
    }

    private static MappedBufferFactory createBufferFactory() {
        if (Runtime.version().feature() >= 22) {
            try {
                var factoryClass = Class.forName(MEMORY_SEGMENT_FACTORY_CLASSNAME);
                return (MappedBufferFactory) factoryClass.getDeclaredConstructor().newInstance();
            } catch (ClassNotFoundException e) {
                // jvector-base without jvector-native is a valid setup
                LOG.log(Level.FINE, "MemorySegmentMappedBufferFactory not on the classpath, using MappedByteBuffer");
            } catch (Exception | LinkageError e) {
                LOG.log(Level.WARNING, "MemorySegmentMappedBufferFactory not available, falling back to MappedByteBuffer. Reason: {0}: {1}",
                        new Object[]{e.getClass().getName(), e.getMessage()});
            }
        }
        return LegacyMappedBuffer::map;
    }

    SimpleMappedReader(ByteBuffer bb) {
        super(bb);
    }

    @Override
    public void close() {
        // Individual readers don't close anything
    }

    /**
     * Supplier for SimpleMappedReader instances.
     */
    public static class Supplier implements ReaderSupplier {
        private static final MappedBufferFactory FACTORY = createBufferFactory();

        static Class<? extends MappedBufferFactory> bufferFactoryClass() {
            return FACTORY.getClass();
        }

        private final MappedBuffer mapping;
        private final ByteBuffer buffer;

        /**
         * Creates a Supplier for the given path.
         * @param path the path to read from
         * @throws IOException if an I/O error occurs
         */
        public Supplier(Path path) throws IOException {
            this.mapping = FACTORY.map(path);
            this.buffer = mapping.buffer();
        }

        @Override
        public SimpleMappedReader get() {
            return new SimpleMappedReader(buffer.duplicate());
        }

        @Override
        public void close() {
            mapping.close();
        }
    }

    private static final class LegacyMappedBuffer implements MappedBuffer {
        private static final Unsafe UNSAFE = getUnsafe();

        private final MappedByteBuffer buffer;
        private final AtomicBoolean closed = new AtomicBoolean(false);

        private LegacyMappedBuffer(MappedByteBuffer buffer) {
            this.buffer = buffer;
        }

        private static Unsafe getUnsafe() {
            try {
                Field f = Unsafe.class.getDeclaredField("theUnsafe");
                f.setAccessible(true);
                return (Unsafe) f.get(null);
            } catch (Exception | LinkageError e) {
                LOG.warning("SimpleMappedReader can't acquire needed Unsafe access");
                return null;
            }
        }

        static MappedBuffer map(Path path) throws IOException {
            try (var raf = new RandomAccessFile(path.toString(), "r")) {
                if (raf.length() > Integer.MAX_VALUE) {
                    throw new RuntimeException("SimpleMappedReader doesn't support files above 2GB");
                }
                MappedByteBuffer buffer = raf.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, raf.length());
                buffer.order(ByteOrder.BIG_ENDIAN);
                buffer.load();
                return new LegacyMappedBuffer(buffer);
            }
        }

        @Override
        public ByteBuffer buffer() {
            return buffer;
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true) && UNSAFE != null) {
                try {
                    UNSAFE.invokeCleaner(buffer);
                } catch (IllegalArgumentException e) {
                    // empty catch, this was a duplicated/indirect buffer or
                    // otherwise not cleanable
                } catch (RuntimeException | LinkageError e) {
                    LOG.log(Level.WARNING, "SimpleMappedReader could not unmap buffer using Unsafe.invokeCleaner", e);
                }
            }
        }
    }
}
