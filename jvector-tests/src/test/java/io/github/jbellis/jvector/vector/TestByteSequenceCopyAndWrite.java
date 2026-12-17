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
package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.disk.ByteBufferIndexWriter;
import io.github.jbellis.jvector.disk.ByteBufferReader;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.ByteBuffer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Partial copies, slice writes and slice reads through {@link ByteSequence#copyFrom},
 * {@link VectorTypeSupport#writeByteSequence} and {@link VectorTypeSupport#readByteSequence}, for the array types
 * and for the active provider's types (native ones when the native provider is enabled).
 */
class TestByteSequenceCopyAndWrite {
    private static final VectorTypeSupport ARRAY = new DefaultVectorizationProvider().getVectorTypeSupport();
    private static final VectorTypeSupport ACTIVE = VectorizationProvider.getInstance().getVectorTypeSupport();

    private static ByteSequence<?> sequence(VectorTypeSupport vts, int... values) {
        byte[] bytes = new byte[values.length];
        for (int i = 0; i < values.length; i++) bytes[i] = (byte) values[i];
        return vts.createByteSequence(bytes);
    }

    private static byte[] bytes(ByteSequence<?> sequence) {
        byte[] out = new byte[sequence.length()];
        for (int i = 0; i < out.length; i++) out[i] = sequence.get(i);
        return out;
    }

    private static byte[] written(VectorTypeSupport vts, ByteSequence<?> sequence) throws IOException {
        var writer = new ByteBufferIndexWriter(ByteBuffer.allocate(64));
        vts.writeByteSequence(writer, sequence);
        ByteBuffer data = writer.getWrittenData();
        byte[] out = new byte[data.remaining()];
        data.get(out);
        return out;
    }

    @Test
    void partialCopyFromLargerSequence() {
        for (VectorTypeSupport vts : new VectorTypeSupport[] {ARRAY, ACTIVE}) {
            ByteSequence<?> src = sequence(vts, 1, 2, 3, 4, 5, 6, 7, 8);
            ByteSequence<?> dest = vts.createByteSequence(4);
            dest.copyFrom(src, 2, 1, 3);
            assertArrayEquals(new byte[] {0, 3, 4, 5}, bytes(dest));
        }
    }

    @Test
    void copyFromSlice() {
        for (VectorTypeSupport vts : new VectorTypeSupport[] {ARRAY, ACTIVE}) {
            ByteSequence<?> slice = sequence(vts, 1, 2, 3, 4, 5, 6, 7, 8).slice(3, 4);
            ByteSequence<?> dest = vts.createByteSequence(3);
            dest.copyFrom(slice, 1, 0, 3);
            assertArrayEquals(new byte[] {5, 6, 7}, bytes(dest));
        }
    }

    @Test
    void copyPastEndOfSliceThrows() {
        for (VectorTypeSupport vts : new VectorTypeSupport[] {ARRAY, ACTIVE}) {
            // the parent has bytes past the slice, so only the slice's own bounds can catch this
            ByteSequence<?> slice = sequence(vts, 1, 2, 3, 4, 5, 6, 7, 8).slice(2, 3);
            ByteSequence<?> dest = vts.createByteSequence(4);
            assertThrows(IndexOutOfBoundsException.class, () -> dest.copyFrom(slice, 1, 0, 3));
        }
    }

    @Test
    void copyIntoSliceStaysWithinIt() {
        byte[] parent = {1, 2, 3, 4, 5, 6};
        ByteSequence<?> destSlice = new ArrayByteSequence(parent).slice(1, 3);
        ByteSequence<?> src = sequence(ARRAY, 9, 9, 9, 9);
        assertThrows(IndexOutOfBoundsException.class, () -> destSlice.copyFrom(src, 0, 1, 3));
        assertArrayEquals(new byte[] {1, 2, 3, 4, 5, 6}, parent);

        destSlice.copyFrom(src, 0, 1, 2);
        assertArrayEquals(new byte[] {1, 2, 9, 9, 5, 6}, parent);
    }

    @Test
    void writeWritesOnlyTheSlice() throws IOException {
        for (VectorTypeSupport vts : new VectorTypeSupport[] {ARRAY, ACTIVE}) {
            ByteSequence<?> whole = sequence(vts, 1, 2, 3, 4, 5, 6, 7, 8);
            assertArrayEquals(new byte[] {1, 2, 3, 4, 5, 6, 7, 8}, written(vts, whole));
            assertArrayEquals(new byte[] {3, 4, 5}, written(vts, whole.slice(2, 3)));
        }
    }

    @Test
    void readFillsOnlyTheSlice() throws IOException {
        for (VectorTypeSupport vts : new VectorTypeSupport[] {ARRAY, ACTIVE}) {
            ByteSequence<?> whole = vts.createByteSequence(4);
            vts.readByteSequence(new ByteBufferReader(ByteBuffer.wrap(new byte[] {1, 2, 3, 4})), whole);
            assertArrayEquals(new byte[] {1, 2, 3, 4}, bytes(whole));

            // the parent has bytes on both sides of the slice, which the read must leave alone
            ByteSequence<?> parent = sequence(vts, 9, 9, 9, 9, 9, 9, 9, 9);
            vts.readByteSequence(new ByteBufferReader(ByteBuffer.wrap(new byte[] {5, 6, 7})), parent.slice(2, 3));
            assertArrayEquals(new byte[] {9, 9, 5, 6, 7, 9, 9, 9}, bytes(parent));
        }
    }
}
