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
import java.nio.ByteBuffer;

/**
 * This is a subset of DataInput, plus seek and readFully methods, which allows implementations
 * to use more efficient options like FloatBuffer for bulk reads.
 * <p>
 * JVector includes production-ready implementations; the recommended way to use these are via
 * `ReaderSupplierFactory.open`.  For custom implementations, e.g. reading from network storage,
 * you should also implement a corresponding `ReaderSupplier`.
 * <p>
 * The general usage pattern is expected to be "seek to a position, then read sequentially from there."
 * Thus, RandomAccessReader implementations are expected to be stateful and NOT threadsafe; JVector
 * uses the ReaderSupplier API to create a RandomAccessReader per thread, as needed.
 */
public interface RandomAccessReader extends AutoCloseable {
    /**
     * Seeks to the specified offset.
     * @param offset the offset to seek to
     * @throws IOException if an I/O error occurs
     */
    void seek(long offset) throws IOException;

    /**
     * Returns the current position.
     * @return the current position
     * @throws IOException if an I/O error occurs
     */
    long getPosition() throws IOException;

    /**
     * Reads a single byte.
     *
     * <p>The default implementation preserves compatibility for custom
     * RandomAccessReader implementations. Production readers should override this
     * with a zero-allocation implementation.</p>
     */
    default byte readByte() throws IOException {
        byte[] one = new byte[1];
        readFully(one);
        return one[0];
    }

    /**
     * Reads an integer.
     * @return the integer value
     * @throws IOException if an I/O error occurs
     */
    int readInt() throws IOException;

    /**
     * Reads a float.
     * @return the float value
     * @throws IOException if an I/O error occurs
     */
    float readFloat() throws IOException;

    /**
     * Reads a long.
     * @return the long value
     * @throws IOException if an I/O error occurs
     */
    long readLong() throws IOException;

    /**
     * Reads bytes into the array.
     * @param bytes the byte array to read into
     * @throws IOException if an I/O error occurs
     */
    void readFully(byte[] bytes) throws IOException;

    /**
     * Reads bytes into the buffer.
     * @param buffer the ByteBuffer to read into
     * @throws IOException if an I/O error occurs
     */
    void readFully(ByteBuffer buffer) throws IOException;

    /**
     * Reads floats into the array.
     * @param floats the float array to read into
     * @throws IOException if an I/O error occurs
     */
    default void readFully(float[] floats) throws IOException {
        read(floats, 0, floats.length);
    }

    /**
     * Reads longs into the array.
     * @param vector the long array to read into
     * @throws IOException if an I/O error occurs
     */
    void readFully(long[] vector) throws IOException;

    /**
     * Reads integers into the array.
     * @param ints the int array to read into
     * @param offset the offset in the array
     * @param count the number of integers to read
     * @throws IOException if an I/O error occurs
     */
    void read(int[] ints, int offset, int count) throws IOException;

    /**
     * Reads floats into the array.
     * @param floats the float array to read into
     * @param offset the offset in the array
     * @param count the number of floats to read
     * @throws IOException if an I/O error occurs
     */
    void read(float[] floats, int offset, int count) throws IOException;

    /**
     * Closes this reader.
     * @throws IOException if an I/O error occurs
     */
    void close() throws IOException;

    /**
     * Returns the length of the reader slice.
     * @return the length
     * @throws IOException if an I/O error occurs
     */
    long length() throws IOException;

    /**
     * The native address of the {@code length} bytes at {@code offset} of this reader's source, so they can be read
     * where they are, without copying them out; or 0 when this reader does not expose its storage that way (the
     * default) or the range is not inside it. Does not move the position.
     * <p>
     * The address stays valid, with the same contents, until the {@link ReaderSupplier} that made this reader is
     * closed. Reading through it after that is undefined: it can crash the JVM instead of throwing.
     *
     * @param offset the first byte, as for {@link #seek}
     * @param length how many bytes, from {@code offset}
     * @return the address of the byte at {@code offset}, or 0
     */
    default long address(long offset, long length) {
        return 0;
    }
}
