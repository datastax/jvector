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
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.ForkJoinPool;

/**
 * ASH codes as fixed-size byte rows, for stores that keep codes outside the provider's memory (a memory-mapped
 * section, say): one row per vector, the header (fp16 scale, fp16 offset, landmark) then the sign words and the
 * body, as {@link QuantizedVector#write} lays them out, then the code's centered offset (fp32), the per-code term
 * symmetric scoring needs, computed once at encode time. {@link #compressor} encodes vectors straight into rows,
 * for the writers of such stores, and {@link #rotatedVectors} writes the vectors themselves rotated by the model, the
 * exact side the codes meet; a {@link Run} reads rows back into a store the kernels score, as {@link ASHVectors} for
 * the library's scorers and packed for the block kernel ({@link CellScorer}), where the rows stand for queries and
 * one rotated vector is scored against them all.
 */
public final class ASHCodeRows {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private ASHCodeRows() {
    }

    /** Bytes of one row of {@code ash}'s codes: the serialized code and its centered offset. */
    public static int rowBytes(AsymmetricHashing ash) {
        return QuantizedVector.serializedSizeBytes(ash.quantizedDim, ash.bitsPerDimension) + Float.BYTES;
    }

    /**
     * A full-precision store of the vectors rotated by {@code ash}: a row is {@code A x}, {@code x} in the model's input
     * form (COSINE: normalized), as {@code quantizedDim} little-endian floats, so it reads like a row of the vectors
     * themselves. Rows so stored are the exact side of {@link CellScorer#scoreCodesAsQueries} and of
     * {@link ASHQueryPreparer#prepareProjected} with no rotation at scoring time, and since the rotation is
     * orthonormal their dot products with each other are the vectors' own.
     */
    public static VectorCompressor<ByteSequence<?>> rotatedVectors(AsymmetricHashing ash) {
        if (ash.quantizedDim != ash.originalDimension) {
            throw new IllegalArgumentException("a rotated store keeps dot products only for a square rotation: " + ash.quantizedDim + " of " + ash.originalDimension + " dimensions");
        }
        return new RotatedVectors(ash);
    }

    private static final class RotatedVectors implements VectorCompressor<ByteSequence<?>> {
        private final AsymmetricHashing ash;
        private final int rowBytes;
        private final ThreadLocal<float[][]> inputs = ThreadLocal.withInitial(() -> new float[0][]);
        private final ThreadLocal<VectorFloat<?>[]> views = ThreadLocal.withInitial(() -> new VectorFloat<?>[0]);   // over inputs, for the model's input form
        private final ThreadLocal<float[][]> outputs = ThreadLocal.withInitial(() -> new float[0][]);

        RotatedVectors(AsymmetricHashing ash) {
            this.ash = ash;
            this.rowBytes = Float.BYTES * ash.quantizedDim;
        }

        private float[][] grown(ThreadLocal<float[][]> local, int count, int length) {
            float[][] arrays = local.get();
            if (arrays.length < count) {
                arrays = Arrays.copyOf(arrays, count);
                for (int i = 0; i < count; i++) if (arrays[i] == null) arrays[i] = new float[length];
                local.set(arrays);
            }
            return arrays;
        }

        /** The thread's input arrays and vectors viewing them, at least {@code count} of each. */
        private VectorFloat<?>[] inputViews(float[][] in, int count) {
            VectorFloat<?>[] v = views.get();
            if (v.length < count) {
                v = Arrays.copyOf(v, count);
                for (int i = 0; i < count; i++) if (v[i] == null) v[i] = vectorTypeSupport.createFloatVector(in[i]);
                views.set(v);
            }
            return v;
        }

        @Override
        public void encodeTo(VectorFloat<?> v, ByteSequence<?> dest) {
            float[][] in = grown(inputs, 1, ash.originalDimension), out = grown(outputs, 1, ash.quantizedDim);
            ash.loadQuery(v, in[0], inputViews(in, 1)[0]);
            ash.stiefelTransform.project(in[0], out[0]);
            writeRow(out[0], dest);
        }

        @Override
        public void encodeTo(VectorFloat<?>[] vectors, int count, ByteSequence<?>[] codes) {
            float[][] in = grown(inputs, count, ash.originalDimension), out = grown(outputs, count, ash.quantizedDim);
            VectorFloat<?>[] view = inputViews(in, count);
            int n = 0;
            for (int i = 0; i < count; i++) {
                if (vectors[i] == null) continue;
                ash.loadQuery(vectors[i], in[n], view[n]);
                n++;
            }
            ash.stiefelTransform.projectBatch(in, out, n);
            n = 0;
            for (int i = 0; i < count; i++) {
                if (vectors[i] == null) continue;
                writeRow(out[n++], codes[i]);
            }
        }

        private void writeRow(float[] row, ByteSequence<?> dest) {
            Object raw = dest.get();
            if (raw instanceof byte[] && dest.offset() == 0) {
                ByteBuffer.wrap((byte[]) raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().put(row, 0, row.length);
                return;
            }
            for (int i = 0; i < row.length; i++) {
                int bits = Float.floatToRawIntBits(row[i]);
                dest.set(4 * i, (byte) bits);
                dest.set(4 * i + 1, (byte) (bits >>> 8));
                dest.set(4 * i + 2, (byte) (bits >>> 16));
                dest.set(4 * i + 3, (byte) (bits >>> 24));
            }
        }

        @Override
        public int compressedVectorSize() {
            return rowBytes;
        }

        @Override
        public ByteSequence<?> encode(VectorFloat<?> v) {
            ByteSequence<?> out = vectorTypeSupport.createByteSequence(rowBytes);
            encodeTo(v, out);
            return out;
        }

        @Override
        public CompressedVectors encodeAll(RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
            throw new UnsupportedOperationException("a scratch store, not compressed vectors");
        }

        @Override
        public CompressedVectors createCompressedVectors(Object[] compressedVectors) {
            throw new UnsupportedOperationException("a scratch store, not compressed vectors");
        }

        @Override
        public double reconstructionError(VectorFloat<?> vector) {
            return 0;   // a rotation loses nothing
        }

        @Override
        public int compressorSize() {
            return 0;   // a scratch store: never written
        }

        @Override
        public void write(IndexWriter out, int version) {
            throw new UnsupportedOperationException("a scratch store, not compressed vectors");
        }
    }

    /** A lookup table of one exact vector for {@link CellScorer#scoreCodesAsQueries}, in the block kernel's layout. */
    public static float[] newVectorTable(AsymmetricHashing ash) {
        return new float[FusedASHLayout.codeGroups(ash.quantizedDim, ash.bitsPerDimension) * 16];
    }

    /** Fills {@code table} for {@code projected}, a vector rotated by the model (see {@link AsymmetricHashing#landmarkTermsOfProjected}). */
    public static void buildVectorTable(AsymmetricHashing ash, float[] projected, float[] table) {
        FusedASHLayout.buildQueryLut(projected, ash.quantizedDim, ash.bitsPerDimension, table);
    }

    /** Writes {@code code} as a row at {@code dst[off]}, its centered offset last. */
    private static void write(AsymmetricHashing ash, QuantizedVector code, byte[] dst, int off, float centeredOffset) {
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
        at += body;
        int bits = Float.floatToRawIntBits(centeredOffset);
        dst[at] = (byte) (bits >>> 24); dst[at + 1] = (byte) (bits >>> 16); dst[at + 2] = (byte) (bits >>> 8); dst[at + 3] = (byte) bits;
    }

    /** The centered offset stored in the row at {@code src[off]}. */
    public static float centeredOffset(AsymmetricHashing ash, byte[] src, int off) {
        int at = off + rowBytes(ash) - Float.BYTES;
        return Float.intBitsToFloat(((src[at] & 0xFF) << 24) | ((src[at + 1] & 0xFF) << 16) | ((src[at + 2] & 0xFF) << 8) | (src[at + 3] & 0xFF));
    }

    /** Reads the code of the row at {@code src[off]} into {@code dst}, sizing its arrays to the model's code shape if needed. */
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
        private final ThreadLocal<AsymmetricHashing.EncodingBatch> batch;

        private Compressor(AsymmetricHashing ash) {
            this.ash = ash;
            this.rowBytes = rowBytes(ash);
            this.code = ThreadLocal.withInitial(() -> QuantizedVector.createEmpty(ash.quantizedDim, ash.bitsPerDimension));
            this.row = ThreadLocal.withInitial(() -> new byte[rowBytes]);
            this.batch = ThreadLocal.withInitial(ash::newEncodingBatch);
        }


        @Override
        public void encodeTo(VectorFloat<?> v, ByteSequence<?> dest) {
            QuantizedVector q = code.get();
            ash.encodeTo(v, q);
            float centered = ash.centeredOffset(q);
            Object raw = dest.get();
            if (raw instanceof byte[] && dest.offset() == 0) {
                ASHCodeRows.write(ash, q, (byte[]) raw, 0, centered);
                return;
            }
            byte[] bytes = row.get();
            ASHCodeRows.write(ash, q, bytes, 0, centered);
            for (int i = 0; i < rowBytes; i++) dest.set(i, bytes[i]);
        }

        @Override
        public ByteSequence<?> encode(VectorFloat<?> v) {
            ByteSequence<?> dest = vectorTypeSupport.createByteSequence(rowBytes);
            encodeTo(v, dest);
            return dest;
        }

        /** Encodes a block through the model's batched projection, as {@link AsymmetricHashing#encodeAll} does. */
        @Override
        public void encodeTo(VectorFloat<?>[] vectors, int count, ByteSequence<?>[] codes) {
            AsymmetricHashing.EncodingBatch batch = this.batch.get();
            int first = 0;
            for (int i = 0; i < count; i++) {
                if (vectors[i] == null) {
                    flush(batch, first, i, codes);
                    first = i + 1;
                    continue;
                }
                ash.addToBatch(batch, vectors[i]);
                if (batch.isFull()) {
                    flush(batch, first, i + 1, codes);
                    first = i + 1;
                }
            }
            flush(batch, first, count, codes);
        }

        /** Encodes the batch, whose vectors are {@code vectors[first, end)}, into their rows. */
        private void flush(AsymmetricHashing.EncodingBatch batch, int first, int end, ByteSequence<?>[] codes) {
            if (batch.size() == 0) return;
            ash.encodeBatch(batch);
            byte[] bytes = row.get();
            for (int k = 0; k < batch.size(); k++) {
                ByteSequence<?> dest = codes[first + k];
                Object raw = dest.get();
                if (raw instanceof byte[] && dest.offset() == 0) {
                    ASHCodeRows.write(ash, batch.code(k), (byte[]) raw, 0, batch.centeredOffset(k));
                } else {
                    ASHCodeRows.write(ash, batch.code(k), bytes, 0, batch.centeredOffset(k));
                    for (int b = 0; b < rowBytes; b++) dest.set(b, bytes[b]);
                }
            }
            batch.clear();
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
        private final float[] centered;     // each row's centered offset, read from the row
        private final QuantizedVector scratch;
        private int size;
        private ASHVectors vectors;         // over the rows added so far; rebuilt when the size changes
        private int vectorsSize = -1;
        private CellScorer scorer;

        public Run(AsymmetricHashing ash, int capacity) {
            this.ash = ash;
            this.codes = ASHCodes.allocate(Math.max(1, capacity), ash.quantizedDim, ash.bitsPerDimension);
            this.centered = new float[Math.max(1, capacity)];
            this.scratch = QuantizedVector.createEmpty(ash.quantizedDim, ash.bitsPerDimension);
        }

        public int capacity() {
            return codes.size;
        }

        public int size() {
            return size;
        }

        public void clear() {
            size = 0;
            vectors = null;
            vectorsSize = -1;
        }

        /** Adds the row at {@code src[off]}. */
        public void add(byte[] src, int off) {
            Objects.checkIndex(size, codes.size);
            read(ash, src, off, scratch);
            centered[size] = centeredOffset(ash, src, off);
            codes.set(size++, scratch);
        }

        /**
         * The rows added so far, as vectors the kernels score, with their centered offsets so a symmetric scorer over
         * them does no per-code work. Valid until the next {@link #clear()}.
         */
        public ASHVectors vectors() {
            if (vectors == null || vectorsSize != size) {
                vectors = new ASHVectors(ash, codes.prefix(size), size == centered.length ? centered : Arrays.copyOf(centered, size));
                vectorsSize = size;
            }
            return vectors;
        }

        /** The rows added so far packed for the block kernel; one scorer per run, its blocks sized to the capacity, repacked per call. */
        public CellScorer scorer() {
            if (scorer == null) scorer = new CellScorer(this);
            scorer.pack(size);
            return scorer;
        }
    }

    /**
     * A run's rows packed for the block kernel, 32 codes per block in the kernel's lane-interleaved layout, where the
     * rows stand for the queries: {@link #scoreCodesAsQueries} scores one exact vector, given as its lookup table,
     * against every row in one pass. Blocks are sized to the run's capacity once and repacked by {@link Run#scorer}.
     */
    public static final class CellScorer {
        private static final int BLOCK = 32;
        private final ASHCodes codes;
        private final int groups, bytes;
        private final byte[][] blocks;
        private final ASHLutKernel kernel;
        private int size;

        CellScorer(Run run) {
            AsymmetricHashing ash = run.ash;
            this.codes = run.codes;
            this.groups = FusedASHLayout.codeGroups(ash.quantizedDim, ash.bitsPerDimension);
            this.bytes = FusedASHLayout.canonicalCodeBytes(ash.quantizedDim, ash.bitsPerDimension);
            if (ash.bitsPerDimension == 1 || bytes > codes.bodyBytes) {
                throw new IllegalArgumentException("the block kernel packs 2- and 4-bit projection codes, not " + ash.bitsPerDimension + "-bit codes");
            }
            this.blocks = new byte[(codes.size + BLOCK - 1) / BLOCK][bytes * BLOCK];
            this.kernel = new ASHLutKernel();
        }

        /** Lays rows {@code [0, size)} into the blocks' lanes. */
        void pack(int size) {
            this.size = size;
            for (int base = 0; base < size; base += BLOCK) {
                byte[] body = blocks[base / BLOCK];
                int lanes = Math.min(BLOCK, size - base);
                for (int lane = 0; lane < lanes; lane++) {
                    byte[] page = codes.bodyPage(base + lane);
                    int at = codes.bodyOffset(base + lane);
                    for (int i = 0; i < bytes; i++) body[i * BLOCK + lane] = page[at + i];
                }
            }
        }

        /**
         * The rows as queries against one exact vector: {@code table} is the vector's lookup table
         * ({@link #buildVectorTable}) and {@code landmarkDots[c]} its {@code <mu_c, vector>} (see
         * {@link AsymmetricHashing#landmarkTermsOfProjected}); {@code out[i]} becomes the dot product of row {@code i}'s
         * decoded vector with the exact vector, {@code landmarkDots[landmark_i] + scale_i * <c_i, A vector>}. One table
         * thus serves every row in one kernel pass, where each row as a query would need a table of its own.
         */
        public void scoreCodesAsQueries(float[] table, float[] landmarkDots, float[] out) {
            for (int done = 0; done < size;) {
                int lanes = Math.min(size - done, BLOCK);
                kernel.score(blocks[done / BLOCK], 0, groups, BLOCK, 0, lanes, table, out, done);
                for (int i = 0; i < lanes; i++) {
                    int node = done + i;
                    out[node] = landmarkDots[codes.landmarks[node] & 255] + codes.scales[node] * out[node];
                }
                done += lanes;
            }
        }
    }
}
