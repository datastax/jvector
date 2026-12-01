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


package io.github.jbellis.jvector.quantization;

import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.AsymmetricHashing.QuantizedVector;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.concurrent.ForkJoinPool;

/**
 * ASH codes as fixed-size byte rows, for stores that keep codes outside the provider's memory (a memory-mapped
 * section, say): one row per vector, the header (fp16 scale, fp16 offset, landmark) then the sign words and the
 * body, as {@link QuantizedVector#write} lays them out. {@link #compressor} encodes vectors straight into rows,
 * for the writers of such stores; a {@link Run} reads rows back into a store the kernels score, so a run of rows
 * is scored with the block kernel and its codes compared with the symmetric scorer like any {@link ASHVectors}.
 */
public final class ASHCodeRows {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private ASHCodeRows() {
    }

    /** Bytes of one row of {@code ash}'s codes. */
    public static int rowBytes(AsymmetricHashing ash) {
        return QuantizedVector.serializedSizeBytes(ash.quantizedDim, ash.bitsPerDimension);
    }

    /** Writes {@code code} as a row at {@code dst[off]}. */
    public static void write(AsymmetricHashing ash, QuantizedVector code, byte[] dst, int off) {
        int scale = AsymmetricHashing.floatToHalfBits(code.scale), offset = AsymmetricHashing.floatToHalfBits(code.offset);
        dst[off] = (byte) (scale >>> 8); dst[off + 1] = (byte) scale;
        dst[off + 2] = (byte) (offset >>> 8); dst[off + 3] = (byte) offset;
        dst[off + 4] = code.landmark;
        int at = off + AsymmetricHashing.HEADER_BYTES;
        int words = QuantizedVector.signWordsForDims(ash.quantizedDim, ash.bitsPerDimension);
        for (int i = 0; i < words; i++) {
            long w = code.binaryVector[i];
            for (int b = 7; b >= 0; b--) dst[at++] = (byte) (w >>> (8 * b));
        }
        int body = QuantizedVector.bodyBytesForDims(ash.quantizedDim, ash.bitsPerDimension);
        System.arraycopy(code.extraBits, 0, dst, at, body);
    }

    /** Reads the row at {@code src[off]} into {@code dst}, sizing its arrays to the model's code shape if needed. */
    public static void read(AsymmetricHashing ash, byte[] src, int off, QuantizedVector dst) {
        dst.scale = AsymmetricHashing.halfBitsToFloat(((src[off] & 0xFF) << 8) | (src[off + 1] & 0xFF));
        dst.offset = AsymmetricHashing.halfBitsToFloat(((src[off + 2] & 0xFF) << 8) | (src[off + 3] & 0xFF));
        dst.landmark = src[off + 4];
        int at = off + AsymmetricHashing.HEADER_BYTES;
        int words = QuantizedVector.signWordsForDims(ash.quantizedDim, ash.bitsPerDimension);
        if (dst.binaryVector == null || dst.binaryVector.length < words) dst.binaryVector = new long[words];
        for (int i = 0; i < words; i++) {
            long w = 0;
            for (int b = 0; b < 8; b++) w = (w << 8) | (src[at++] & 0xFF);
            dst.binaryVector[i] = w;
        }
        int body = QuantizedVector.bodyBytesForDims(ash.quantizedDim, ash.bitsPerDimension);
        if (dst.extraBits == null || dst.extraBits.length < body) dst.extraBits = new byte[body];
        System.arraycopy(src, at, dst.extraBits, 0, body);
    }

    /** A compressor whose codes are rows: {@link #encodeTo(VectorFloat, ByteSequence)} writes a vector's row into a sequence of {@link #rowBytes}. */
    public static Compressor compressor(AsymmetricHashing ash) {
        return new Compressor(ash);
    }

    public static final class Compressor implements VectorCompressor<ByteSequence<?>> {
        private final AsymmetricHashing ash;
        private final int rowBytes;
        private final ThreadLocal<QuantizedVector> code;
        private final ThreadLocal<byte[]> row;

        private Compressor(AsymmetricHashing ash) {
            this.ash = ash;
            this.rowBytes = rowBytes(ash);
            this.code = ThreadLocal.withInitial(() -> QuantizedVector.createEmpty(ash.quantizedDim, ash.bitsPerDimension));
            this.row = ThreadLocal.withInitial(() -> new byte[rowBytes]);
        }

        public AsymmetricHashing model() {
            return ash;
        }

        @Override
        public void encodeTo(VectorFloat<?> v, ByteSequence<?> dest) {
            QuantizedVector q = code.get();
            ash.encodeTo(v, q);
            Object raw = dest.get();
            if (raw instanceof byte[] && dest.offset() == 0) {
                ASHCodeRows.write(ash, q, (byte[]) raw, 0);
                return;
            }
            byte[] bytes = row.get();
            ASHCodeRows.write(ash, q, bytes, 0);
            for (int i = 0; i < rowBytes; i++) dest.set(i, bytes[i]);
        }

        @Override
        public ByteSequence<?> encode(VectorFloat<?> v) {
            ByteSequence<?> dest = vectorTypeSupport.createByteSequence(rowBytes);
            encodeTo(v, dest);
            return dest;
        }

        @Override
        public CompressedVectors encodeAll(RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
            return ash.encodeAll(ravv, simdExecutor);
        }

        @Override
        public CompressedVectors createCompressedVectors(Object[] compressedVectors) {
            throw new UnsupportedOperationException("rows are a store's representation; score them through a Run");
        }

        @Override
        public int compressorSize() {
            return ash.compressorSize();
        }

        @Override
        public int compressedVectorSize() {
            return rowBytes;
        }

        @Override
        public void write(IndexWriter out, int version) throws IOException {
            ash.write(out, version);
        }

        @Override
        public double reconstructionError(VectorFloat<?> vector) {
            return ash.reconstructionError(vector);
        }
    }

    /**
     * A reusable store for a run of rows: {@link #add} rows in order, then {@link #vectors()} is an {@link ASHVectors}
     * over the rows added so far, indexed in that order, for the block kernel, the asymmetric score functions and the
     * symmetric scorer. The rows' pages are reused by the next {@link #clear()}, so a {@code vectors()} is for use
     * until then. One per thread.
     */
    public static final class Run {
        private final AsymmetricHashing ash;
        private final ASHCodes codes;
        private final QuantizedVector scratch;
        private final byte[] row;
        private int size;

        public Run(AsymmetricHashing ash, int capacity) {
            this.ash = ash;
            this.codes = ASHCodes.allocate(Math.max(1, capacity), ash.quantizedDim, ash.bitsPerDimension);
            this.scratch = QuantizedVector.createEmpty(ash.quantizedDim, ash.bitsPerDimension);
            this.row = new byte[rowBytes(ash)];
        }

        public int capacity() {
            return codes.size;
        }

        public int size() {
            return size;
        }

        public void clear() {
            size = 0;
        }

        /** Adds the row at {@code src[off]}. */
        public void add(byte[] src, int off) {
            read(ash, src, off, scratch);
            codes.set(size++, scratch);
        }

        /** Adds the row at absolute position {@code off} of {@code src}. */
        public void add(ByteBuffer src, int off) {
            for (int i = 0; i < row.length; i++) row[i] = src.get(off + i);
            add(row, 0);
        }

        /** The rows added so far, as vectors the kernels score. */
        public ASHVectors vectors() {
            return new ASHVectors(ash, codes.prefix(size), null);
        }

        public long ramBytesUsed() {
            return codes.ramBytesUsed() + scratch.ramBytesUsed() + row.length;
        }
    }
}
