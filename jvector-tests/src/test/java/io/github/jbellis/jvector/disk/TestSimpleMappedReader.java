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

import org.junit.Assume;
import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

public class TestSimpleMappedReader {

    @Test
    public void testReadAndSeek() throws Exception {
        byte expectedByte = (byte) 0x5A;
        byte[] rawBigEndianIntBytes = new byte[]{0x12, 0x34, 0x56, 0x78};
        int expectedInt = 0x12345678;
        byte[] rawBigEndianLongBytes = new byte[]{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
        long expectedLong = 0x0102030405060708L;
        float expectedFloat = -123.75f;
        byte[] expectedBytes = new byte[]{10, 20, 30, 40, 50, 60, 70};
        byte[] expectedBufBytes = new byte[]{(byte) 0xAA, (byte) 0xBB, (byte) 0xCC, (byte) 0xDD, (byte) 0xEE};
        long[] expectedLongs = new long[]{111L, -222L, Long.MAX_VALUE};
        float[] expectedFloats = new float[]{1.25f, -2.5f, 3.75f, 4.0f};
        int[] expectedInts = new int[]{1001, -2002, 3003};
        float[] expectedPartialFloats = new float[]{9.5f, -8.25f, 7.125f};

        int totalSize = 1
                + Integer.BYTES
                + Long.BYTES
                + Float.BYTES
                + expectedBytes.length
                + expectedBufBytes.length
                + expectedLongs.length * Long.BYTES
                + expectedFloats.length * Float.BYTES
                + expectedInts.length * Integer.BYTES
                + expectedPartialFloats.length * Float.BYTES;

        ByteBuffer out = ByteBuffer.allocate(totalSize).order(ByteOrder.BIG_ENDIAN);
        out.put(expectedByte);
        int intOffset = out.position();
        out.put(rawBigEndianIntBytes);
        int longOffset = out.position();
        out.put(rawBigEndianLongBytes);
        int floatOffset = out.position();
        out.putFloat(expectedFloat);
        int bytesOffset = out.position();
        out.put(expectedBytes);
        out.put(expectedBufBytes);
        for (long v : expectedLongs) {
            out.putLong(v);
        }
        for (float v : expectedFloats) {
            out.putFloat(v);
        }
        int intsOffset = out.position();
        for (int v : expectedInts) {
            out.putInt(v);
        }
        for (float v : expectedPartialFloats) {
            out.putFloat(v);
        }
        assertEquals(totalSize, out.position());

        Path file = Files.createTempFile("simple-mapped-read-seek", ".bin");
        try {
            Files.write(file, out.array());

            try (SimpleMappedReader.Supplier supplier = new SimpleMappedReader.Supplier(file)) {
                try (SimpleMappedReader reader = supplier.get()) {
                    assertEquals(totalSize, reader.length());
                    assertEquals(0L, reader.getPosition());

                    assertEquals(expectedByte, reader.readByte());
                    assertEquals(intOffset, reader.getPosition());

                    // Verify big-endian byte order for int and long
                    assertEquals(expectedInt, reader.readInt());
                    assertEquals(longOffset, reader.getPosition());

                    assertEquals(expectedLong, reader.readLong());
                    assertEquals(floatOffset, reader.getPosition());

                    assertEquals(expectedFloat, reader.readFloat(), 0.0f);
                    assertEquals(bytesOffset, reader.getPosition());

                    byte[] actualBytes = new byte[expectedBytes.length];
                    reader.readFully(actualBytes);
                    assertArrayEquals(expectedBytes, actualBytes);

                    ByteBuffer actualBuf = ByteBuffer.allocate(expectedBufBytes.length);
                    reader.readFully(actualBuf);
                    assertEquals(0, actualBuf.remaining());
                    assertArrayEquals(expectedBufBytes, actualBuf.array());

                    long[] actualLongs = new long[expectedLongs.length];
                    reader.readFully(actualLongs);
                    assertArrayEquals(expectedLongs, actualLongs);

                    float[] actualFloats = new float[expectedFloats.length];
                    reader.readFully(actualFloats);
                    assertArrayEquals(expectedFloats, actualFloats, 0.0f);

                    int[] paddedInts = new int[]{-1, 0, 0, 0, -2};
                    reader.read(paddedInts, 1, expectedInts.length);
                    assertEquals(-1, paddedInts[0]);
                    assertEquals(expectedInts[0], paddedInts[1]);
                    assertEquals(expectedInts[1], paddedInts[2]);
                    assertEquals(expectedInts[2], paddedInts[3]);
                    assertEquals(-2, paddedInts[4]);

                    float[] paddedFloats = new float[]{-1.0f, 0.0f, 0.0f, 0.0f, -2.0f};
                    reader.read(paddedFloats, 1, expectedPartialFloats.length);
                    assertEquals(-1.0f, paddedFloats[0], 0.0f);
                    assertEquals(expectedPartialFloats[0], paddedFloats[1], 0.0f);
                    assertEquals(expectedPartialFloats[1], paddedFloats[2], 0.0f);
                    assertEquals(expectedPartialFloats[2], paddedFloats[3], 0.0f);
                    assertEquals(-2.0f, paddedFloats[4], 0.0f);

                    assertEquals(totalSize, reader.getPosition());

                    // Verify backward and forward seek
                    reader.seek(longOffset);
                    assertEquals(longOffset, reader.getPosition());
                    assertEquals(expectedLong, reader.readLong());

                    reader.seek(0L);
                    assertEquals(0L, reader.getPosition());
                    assertEquals(expectedByte, reader.readByte());

                    reader.seek(intsOffset);
                    assertEquals(expectedInts[0], reader.readInt());
                }

                // Concurrent reads across threads using separate supplier.get() instances
                int threads = 8;
                int iterations = 200;
                ExecutorService executor = Executors.newFixedThreadPool(threads);
                CountDownLatch startLatch = new CountDownLatch(1);
                List<Future<?>> futures = new ArrayList<>();
                try {
                    for (int t = 0; t < threads; t++) {
                        final int threadId = t;
                        futures.add(executor.submit(() -> {
                            startLatch.await();
                            for (int i = 0; i < iterations; i++) {
                                try (SimpleMappedReader r = supplier.get()) {
                                    assertEquals(totalSize, r.length());
                                    if ((i + threadId) % 2 == 0) {
                                        r.seek(intOffset);
                                        assertEquals(expectedInt, r.readInt());
                                        assertEquals(expectedLong, r.readLong());
                                        assertEquals(expectedFloat, r.readFloat(), 0.0f);
                                    } else {
                                        r.seek(intsOffset);
                                        int[] ints = new int[expectedInts.length];
                                        r.read(ints, 0, ints.length);
                                        assertArrayEquals(expectedInts, ints);
                                        float[] floats = new float[expectedPartialFloats.length];
                                        r.read(floats, 0, floats.length);
                                        assertArrayEquals(expectedPartialFloats, floats, 0.0f);
                                    }
                                }
                            }
                            return null;
                        }));
                    }
                    startLatch.countDown();
                    for (Future<?> f : futures) {
                        f.get(30, TimeUnit.SECONDS);
                    }
                } finally {
                    executor.shutdownNow();
                    executor.awaitTermination(10, TimeUnit.SECONDS);
                }
            }
        } finally {
            Files.deleteIfExists(file);
        }
    }

    @Test
    public void testEmptyFile() throws IOException {
        Path file = Files.createTempFile("simple-mapped-empty", ".bin");
        try {
            assertEquals(0L, Files.size(file));
            try (SimpleMappedReader.Supplier supplier = new SimpleMappedReader.Supplier(file)) {
                try (SimpleMappedReader reader = supplier.get()) {
                    assertEquals(0L, reader.length());
                    assertEquals(0L, reader.getPosition());
                }
            }
            Files.delete(file);
            assertFalse(Files.exists(file));
        } finally {
            Files.deleteIfExists(file);
        }
    }

    @Test
    public void testCloseUnmapsAndIsIdempotent() throws IOException {
        Path file = Files.createTempFile("simple-mapped-close", ".bin");
        try {
            ByteBuffer data = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN);
            data.putInt(0xCAFEBABE);
            data.putInt(0x01020304);
            Files.write(file, data.array());

            SimpleMappedReader.Supplier supplier = new SimpleMappedReader.Supplier(file);
            SimpleMappedReader reader;
            try {
                reader = supplier.get();
                assertEquals(0xCAFEBABE, reader.readInt());
                reader.seek(0L);
            } finally {
                supplier.close();
            }
            // Repeated close must be idempotent
            supplier.close();

            // Immediate delete proves deterministic unmapping (especially on Windows)
            Files.delete(file);
            assertFalse(Files.exists(file));
        } finally {
            Files.deleteIfExists(file);
        }
    }

    @Test
    public void testArenaBackedReadAfterCloseThrows() throws IOException {
        Assume.assumeTrue("Requires JDK 22+", Runtime.version().feature() >= 22);
        Assume.assumeTrue("Requires jvector-native on classpath", isMemorySegmentFactoryOnClasspath());

        assertEquals("Expected MemorySegmentMappedBufferFactory on JDK 22+ when jvector-native is present",
                SimpleMappedReader.MEMORY_SEGMENT_FACTORY_CLASSNAME,
                SimpleMappedReader.Supplier.bufferFactoryClass().getName());

        Path file = Files.createTempFile("simple-mapped-arena-close", ".bin");
        try {
            ByteBuffer data = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN);
            data.putInt(0xCAFEBABE);
            data.putInt(0x01020304);
            Files.write(file, data.array());

            SimpleMappedReader.Supplier supplier = new SimpleMappedReader.Supplier(file);
            SimpleMappedReader reader;
            try {
                reader = supplier.get();
                assertEquals(0xCAFEBABE, reader.readInt());
                reader.seek(0L);
            } finally {
                supplier.close();
            }

            try {
                reader.readInt();
                fail("Expected IllegalStateException when reading from a closed Arena-backed SimpleMappedReader");
            } catch (IllegalStateException expected) {
                // expected when FFM Arena has been closed
            }
        } finally {
            Files.deleteIfExists(file);
        }
    }

    @Test
    public void testNoUnsafeWarningOnJdk24Plus() throws Exception {
        Assume.assumeTrue("Requires JDK 24+", Runtime.version().feature() >= 24);
        Assume.assumeTrue("Requires jvector-native on classpath", isMemorySegmentFactoryOnClasspath());

        runChildProbe();
        runChildProbe("--sun-misc-unsafe-memory-access=deny");
    }

    private static boolean isMemorySegmentFactoryOnClasspath() {
        String resource = "/" + SimpleMappedReader.MEMORY_SEGMENT_FACTORY_CLASSNAME.replace('.', '/') + ".class";
        return SimpleMappedReader.class.getResource(resource) != null;
    }

    private static void runChildProbe(String... extraJvmArgs) throws Exception {
        String javaExec = Path.of(
                System.getProperty("java.home"),
                "bin",
                System.getProperty("os.name").toLowerCase(Locale.ROOT).contains("win") ? "java.exe" : "java"
        ).toString();

        List<String> command = new ArrayList<>();
        command.add(javaExec);
        for (String arg : extraJvmArgs) {
            command.add(arg);
        }
        command.add("-Djava.io.tmpdir=" + System.getProperty("java.io.tmpdir"));
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        command.add(ChildProbe.class.getName());

        ProcessBuilder pb = new ProcessBuilder(command);
        pb.environment().remove("JAVA_TOOL_OPTIONS");
        pb.environment().remove("_JAVA_OPTIONS");
        pb.environment().remove("JDK_JAVA_OPTIONS");
        pb.redirectOutput(ProcessBuilder.Redirect.DISCARD);

        // Send stderr to a file so a hung child cannot block a pipe read and waitFor can bound the run.
        Path errFile = Files.createTempFile("child-probe", ".err");
        try {
            pb.redirectError(errFile.toFile());
            Process process = pb.start();
            if (!process.waitFor(60, TimeUnit.SECONDS)) {
                process.destroyForcibly();
                fail("Child JVM timed out; stderr:\n" + Files.readString(errFile, StandardCharsets.UTF_8));
            }
            String stderr = Files.readString(errFile, StandardCharsets.UTF_8);
            int exitCode = process.exitValue();

            assertEquals("Child JVM failed (exit " + exitCode + ") with stderr:\n" + stderr, 0, exitCode);
            assertFalse("Unexpected sun.misc.Unsafe warning in stderr:\n" + stderr,
                    stderr.contains("sun.misc.Unsafe"));
            assertFalse("Unexpected invokeCleaner warning in stderr:\n" + stderr,
                    stderr.contains("invokeCleaner"));
            assertFalse("Unexpected restricted method warning in stderr:\n" + stderr,
                    stderr.contains("restricted method"));
        } finally {
            Files.deleteIfExists(errFile);
        }
    }

    public static final class ChildProbe {
        public static void main(String[] args) throws Exception {
            Path file = Files.createTempFile("simple-mapped-child-probe", ".bin");
            try {
                ByteBuffer data = ByteBuffer.allocate(16).order(ByteOrder.BIG_ENDIAN);
                data.putInt(0x12345678);
                data.putLong(0x0102030405060708L);
                data.putFloat(3.5f);
                Files.write(file, data.array());

                try (SimpleMappedReader.Supplier supplier = new SimpleMappedReader.Supplier(file)) {
                    try (SimpleMappedReader reader = supplier.get()) {
                        if (reader.length() != 16L) {
                            throw new AssertionError("Unexpected length: " + reader.length());
                        }
                        if (reader.readInt() != 0x12345678) {
                            throw new AssertionError("Unexpected int");
                        }
                        if (reader.readLong() != 0x0102030405060708L) {
                            throw new AssertionError("Unexpected long");
                        }
                        if (Float.compare(reader.readFloat(), 3.5f) != 0) {
                            throw new AssertionError("Unexpected float");
                        }
                    }
                    supplier.close();
                }

                Files.delete(file);
            } finally {
                Files.deleteIfExists(file);
            }
        }
    }
}
