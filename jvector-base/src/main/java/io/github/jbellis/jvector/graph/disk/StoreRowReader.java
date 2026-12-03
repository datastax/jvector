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

import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * Reads the rows of the merge's raw-vector store ({@link RawVectorCode}: little-endian floats by new ordinal) into
 * vectors, either from the mapped cache or from a buffer the caller filled with direct reads
 * ({@link PreEncodedCodeCache#readRowsDirect}). One per thread.
 */
final class StoreRowReader {
    private final PreEncodedCodeCache cache;
    private final int dimension;
    private final byte[] rowBytes;
    private ByteBuffer bufSrc;        // the buffer the views below were taken from
    private ByteBuffer bufBytes;
    private FloatBuffer bufFloats;

    StoreRowReader(PreEncodedCodeCache cache, int dimension) {
        this.cache = cache;
        this.dimension = dimension;
        this.rowBytes = new byte[Float.BYTES * dimension];
    }

    void read(int newOrdinal, VectorFloat<?> dst) {
        if (dst instanceof FloatArray) {
            cache.getFloats(newOrdinal, ((FloatArray) dst).array(), dimension);
        } else {
            cache.get(newOrdinal, rowBytes);
            RawVectorCode.decodeInto(rowBytes, dst, dimension);
        }
    }

    /** Reads the row that starts at byte {@code offset} of {@code src}; the per-row cost is a bulk copy through one float view per buffer. */
    void read(ByteBuffer src, int offset, VectorFloat<?> dst) {
        if (src != bufSrc) {
            // views over the whole capacity: the buffer's position and limit are the caller's read state
            bufSrc = src;
            ByteBuffer whole = src.duplicate();
            whole.clear();
            bufFloats = whole.order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            bufBytes = whole;
        }
        if (dst instanceof FloatArray && (offset & 3) == 0) {
            bufFloats.position(offset >> 2);
            bufFloats.get(((FloatArray) dst).array(), 0, dimension);
        } else {
            bufBytes.position(offset);
            bufBytes.get(rowBytes, 0, rowBytes.length);
            RawVectorCode.decodeInto(rowBytes, dst, dimension);
        }
    }
}
