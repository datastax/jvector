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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.util.ExceptionUtils;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.ForkJoinPool;

/**
 * Affine INT8 (AINT8): scalar quantization of float vectors to 8-bit integers, centered on a fixed mean, with an offset
 * and a scale per vector.
 * <p>
 * Each vector {@code x} is centered on the quantization's mean {@code m}, and {@code y = x - m} is stored as integers
 * {@code q} in [-127, 127] around the vector's own midpoint: {@code y_i} is about {@code o + t * q_i}, with the
 * offset {@code o} (the midpoint of {@code y}'s range) and the scale {@code t} (half that range over 127) chosen per
 * vector, so every vector uses the full range of codes. Centering removes the part the vectors share, which a code per
 * vector would otherwise spend its range on.
 * <p>
 * The dot product of two such vectors expands into one integer dot product of their codes plus terms precomputed per
 * vector, as in affine quantization: B. Jacob et al., "Quantization and Training of Neural Networks for Efficient
 * Integer-Arithmetic-Only Inference", CVPR 2018 (arXiv:1712.05877). This scheme adapts it to vector search:
 * <ul>
 *   <li>the offset and scale belong to each vector (stored or query), from its own range, rather than to a tensor;</li>
 *   <li>vectors are first centered on one mean per quantization, fixed when it is created; the mean's share of a dot
 *       product is folded into a term per vector and a constant, so scores estimate the original vectors'
 *       similarity;</li>
 *   <li>the offset is a real number (the vector's midpoint), not an integer zero point, and the codes are symmetric
 *       and stored as signed bytes, so the plain signed int8 dot-product kernel scores them;</li>
 *   <li>the per-vector terms are stored as four floats right after the vector's codes (see {@link #rowBytes}), so a
 *       score reads one contiguous row;</li>
 *   <li>a score is a float estimate of the similarity, which searches rerank with exact scores, not a requantized
 *       integer.</li>
 * </ul>
 * For vectors {@code a} and {@code b}, with {@code S} the sum of a vector's codes and {@code D} the dimension,
 * {@code y_a . y_b = D o_a o_b + o_a t_b S_b + o_b t_a S_a + t_a t_b (q_a . q_b)}. DOT_PRODUCT adds the mean's share,
 * {@code x_a . x_b = m . m + m . y_a + m . y_b + y_a . y_b}, with {@code m . y} stored per vector; EUCLIDEAN uses
 * {@code |x_a - x_b|^2 = |y_a|^2 + |y_b|^2 - 2 y_a . y_b}, in which the mean cancels, with {@code |y|^2} stored per
 * vector. COSINE scales each vector to unit length first, then proceeds as DOT_PRODUCT, so its mean must be the mean of
 * unit-length vectors.
 * <p>
 * Scores estimate the same similarity as {@link VectorSimilarityFunction#compare}, so an AINT8 graph is built and
 * searched with these approximate scores, and its searches rerank their best candidates with exact scores from the
 * full-precision vectors, as for any compressed vectors.
 */
@Experimental
public final class AffineInt8Quantization implements VectorCompressor<AffineInt8Quantization.Encoded> {
    private static final int MAGIC = 0x41493851; // "AI8Q"
    private static final int SERIALIZATION_VERSION = 1;

    /** Floats stored after each vector's codes: scale t, offset o, t times the code sum, and the mean or length term. */
    static final int TERMS = 4;
    private static final VarHandle FLOATS = MethodHandles.byteArrayViewVarHandle(float[].class, ByteOrder.LITTLE_ENDIAN);

    private final int dimension;
    private final VectorSimilarityFunction similarity;
    private final float[] mean;
    private final float meanSum;
    private final float meanSquared;

    /**
     * One vector's row: its codes followed by its terms ({@link #rowBytes} bytes), the form {@link AffineInt8Vectors}
     * stores.
     */
    public static final class Encoded {
        public final byte[] row;

        public Encoded(byte[] row) {
            this.row = Objects.requireNonNull(row);
        }
    }

    /**
     * @param dimension  the vectors' dimension
     * @param similarity the similarity every score estimates
     * @param mean       the mean the vectors are centered on, typically of a sample of them (of the unit-length vectors
     *                   for COSINE); copied
     */
    public AffineInt8Quantization(int dimension, VectorSimilarityFunction similarity, VectorFloat<?> mean) {
        if (dimension <= 0) throw new IllegalArgumentException("dimension must be positive: " + dimension);
        this.dimension = dimension;
        this.similarity = Objects.requireNonNull(similarity, "similarity");
        Objects.requireNonNull(mean, "mean");
        if (mean.length() != dimension) {
            throw new IllegalArgumentException("mean dimension " + mean.length() + " != " + dimension);
        }
        this.mean = new float[dimension];
        double sum = 0, squares = 0;
        for (int i = 0; i < dimension; i++) {
            float m = mean.get(i);
            if (!Float.isFinite(m)) throw new IllegalArgumentException("mean has a non-finite value");
            this.mean[i] = m;
            sum += m;
            squares += (double) m * m;
        }
        this.meanSum = (float) sum;
        this.meanSquared = (float) squares;
    }

    /**
     * The mean of a sample of {@code vectors} (each scaled to unit length for COSINE), for a new quantization; null
     * vectors are skipped. Zero when no sampled vector has a value.
     */
    public static VectorFloat<?> meanOf(RandomAccessVectorValues vectors, int[] ordinals, VectorSimilarityFunction similarity) {
        int dimension = vectors.dimension();
        double[] sum = new double[dimension];
        int n = 0;
        for (int ordinal : ordinals) {
            VectorFloat<?> v = vectors.getVector(ordinal);
            if (v == null) continue;
            double unit = 1;
            if (similarity == VectorSimilarityFunction.COSINE) {
                double norm = Math.sqrt(io.github.jbellis.jvector.vector.VectorUtil.dotProduct(v, v));
                if (!(norm > 0)) continue;
                unit = 1 / norm;
            }
            for (int i = 0; i < dimension; i++) sum[i] += v.get(i) * unit;
            n++;
        }
        var mean = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(dimension);
        if (n > 0) for (int i = 0; i < dimension; i++) mean.set(i, (float) (sum[i] / n));
        return mean;
    }

    public int dimension() {
        return dimension;
    }

    public VectorSimilarityFunction similarityFunction() {
        return similarity;
    }

    /** The mean the vectors are centered on, as a new vector. */
    public VectorFloat<?> mean() {
        return VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(mean.clone());
    }

    /** Bytes per vector: its codes and its {@link #TERMS} floats. */
    public int rowBytes() {
        return dimension + TERMS * Float.BYTES;
    }

    /**
     * Quantizes {@code v} into the row at {@code row[offset, offset + rowBytes())}.
     *
     * @throws IllegalArgumentException for a vector of the wrong dimension, with a non-finite value or values whose range
     *                                  overflows a float, or (COSINE) zero
     */
    void quantize(VectorFloat<?> v, byte[] row, int offset) {
        if (v.length() != dimension) {
            throw new IllegalArgumentException("vector dimension " + v.length() + " != " + dimension);
        }
        float unit = 1;
        if (similarity == VectorSimilarityFunction.COSINE) {
            double squares = 0;
            for (int i = 0; i < dimension; i++) squares += (double) v.get(i) * v.get(i);
            if (!(squares > 0)) {
                if (!Double.isFinite(squares)) throw new IllegalArgumentException("vector has a non-finite value");
                throw new IllegalArgumentException("COSINE similarity is undefined for a zero vector");
            }
            unit = (float) (1 / Math.sqrt(squares));
        }
        float min = Float.POSITIVE_INFINITY, max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < dimension; i++) {
            float y = v.get(i) * unit - mean[i];
            min = Math.min(min, y);
            max = Math.max(max, y);
        }
        if (!Float.isFinite(min) || !Float.isFinite(max)) throw new IllegalArgumentException("vector has a non-finite value");
        float o = (min + max) / 2;
        float t = (max - min) / 254;
        // Finite values can still overflow here, when they are near the float limit.
        if (!Float.isFinite(o) || !Float.isFinite(t)) {
            throw new IllegalArgumentException("vector values span more than a float can hold");
        }
        long sum = 0, squares = 0;
        double meanDot = 0;
        if (t > 0) {
            float inverse = 1 / t;
            for (int i = 0; i < dimension; i++) {
                int q = Math.max(-127, Math.min(127, Math.round((v.get(i) * unit - mean[i] - o) * inverse)));
                row[offset + i] = (byte) q;
                sum += q;
                squares += (long) q * q;
                meanDot += (double) mean[i] * q;
            }
        } else {
            Arrays.fill(row, offset, offset + dimension, (byte) 0);
        }
        int at = offset + dimension;
        FLOATS.set(row, at, t);
        FLOATS.set(row, at + 4, o);
        FLOATS.set(row, at + 8, t * sum);
        // EUCLIDEAN: |y|^2 of the dequantized values, so a vector's distance to itself is zero; otherwise m . y
        float term = similarity == VectorSimilarityFunction.EUCLIDEAN
                     ? (float) ((double) dimension * o * o + 2.0 * o * t * sum + (double) t * t * squares)
                     : (float) (o * (double) meanSum + t * meanDot);
        FLOATS.set(row, at + 12, term);
    }

    /** Writes the row of a vector without a value: all codes and terms zero (the mean, or for EUCLIDEAN, itself). */
    void quantizeZero(byte[] row, int offset) {
        Arrays.fill(row, offset, offset + rowBytes(), (byte) 0);
    }

    /**
     * The similarity, as {@link VectorSimilarityFunction#compare} defines it, estimated from the integer dot product of
     * two rows' codes and their terms.
     */
    float score(int dot, byte[] a, int aOffset, byte[] b, int bOffset) {
        int fa = aOffset + dimension, fb = bOffset + dimension;
        float ta = (float) FLOATS.get(a, fa), oa = (float) FLOATS.get(a, fa + 4);
        float wa = (float) FLOATS.get(a, fa + 8), ea = (float) FLOATS.get(a, fa + 12);
        float tb = (float) FLOATS.get(b, fb), ob = (float) FLOATS.get(b, fb + 4);
        float wb = (float) FLOATS.get(b, fb + 8), eb = (float) FLOATS.get(b, fb + 12);
        float yy = dimension * oa * ob + oa * wb + ob * wa + ta * tb * dot;
        switch (similarity) {
            case DOT_PRODUCT:
            case COSINE:
                return (1 + meanSquared + ea + eb + yy) / 2;
            case EUCLIDEAN:
                return 1 / (1 + Math.max(0f, ea + eb - 2 * yy));
            default:
                throw new AssertionError(similarity);
        }
    }

    /**
     * The similarity of the rows at {@code a[aOffset, ...)} and {@code b[bOffset, ...)} (a stored vector's or a
     * query's, as {@link #encode} makes them), as {@link VectorSimilarityFunction#compare} defines it, estimated.
     */
    public float similarity(byte[] a, int aOffset, byte[] b, int bOffset) {
        return score(io.github.jbellis.jvector.vector.VectorUtil.int8DotProduct(a, aOffset, b, bOffset, dimension),
                     a, aOffset, b, bOffset);
    }

    /** The dequantized value of dimension {@code i} of the row at {@code offset}: the mean plus offset plus scaled code. */
    float dequantize(byte[] row, int offset, int i) {
        int at = offset + dimension;
        return mean[i] + (float) FLOATS.get(row, at + 4) + (float) FLOATS.get(row, at) * row[offset + i];
    }

    @Override
    public AffineInt8Vectors encodeAll(RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
        var vectors = new AffineInt8Vectors(this);
        int n = ravv.size();
        var supplier = ravv.threadLocalSupplier();
        Throwable failure = null;
        try {
            simdExecutor.submit(() -> java.util.stream.IntStream.range(0, n).parallel().forEach(i -> {
                var v = supplier.get().getVector(i);
                if (v == null) vectors.setZero(i);
                else vectors.encodeAndSet(i, v);
            })).join();
        } catch (Throwable t) {
            failure = t;
            throw t;
        } finally {
            // a failure to close the copies is added to the encoding's own failure rather than replacing it
            ExceptionUtils.closeAll(failure, supplier);
        }
        return vectors;
    }

    @Override
    public Encoded encode(VectorFloat<?> v) {
        byte[] row = new byte[rowBytes()];
        quantize(v, row, 0);
        return new Encoded(row);
    }

    /** Not supported: {@link Encoded} is immutable; encode into an {@link AffineInt8Vectors} instead. */
    @Override
    public void encodeTo(VectorFloat<?> v, Encoded dest) {
        throw new UnsupportedOperationException("AffineInt8Quantization.Encoded is immutable; use encode()");
    }

    @Override
    public void write(IndexWriter out, int version) throws IOException {
        out.writeInt(MAGIC);
        out.writeInt(SERIALIZATION_VERSION);
        out.writeInt(dimension);
        out.writeInt(similarity.ordinal());
        for (float m : mean) out.writeFloat(m);
    }

    public static AffineInt8Quantization load(RandomAccessReader in) throws IOException {
        int magic = in.readInt();
        if (magic != MAGIC) throw new IOException("not an AffineInt8Quantization: magic " + Integer.toHexString(magic));
        int version = in.readInt();
        if (version != SERIALIZATION_VERSION) throw new IOException("unsupported AffineInt8Quantization version " + version);
        int dimension = in.readInt();
        if (dimension <= 0) throw new IOException("invalid dimension " + dimension);
        int similarity = in.readInt();
        if (similarity < 0 || similarity >= VectorSimilarityFunction.values().length) {
            throw new IOException("invalid similarity " + similarity);
        }
        var mean = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(dimension);
        for (int i = 0; i < dimension; i++) mean.set(i, in.readFloat());
        return new AffineInt8Quantization(dimension, VectorSimilarityFunction.values()[similarity], mean);
    }

    @Override
    @Deprecated
    public CompressedVectors createCompressedVectors(Object[] compressedVectors) {
        var vectors = new AffineInt8Vectors(this);
        for (int i = 0; i < compressedVectors.length; i++) {
            vectors.set(i, (Encoded) compressedVectors[i]);
        }
        return vectors;
    }

    @Override
    public int compressorSize() {
        return 4 * Integer.BYTES + dimension * Float.BYTES;
    }

    @Override
    public int compressedVectorSize() {
        return rowBytes();
    }

    @Override
    public double reconstructionError(VectorFloat<?> vector) {
        byte[] row = encode(vector).row;
        // COSINE quantizes the unit vector; compare with the vector the values approximate.
        double unit = similarity == VectorSimilarityFunction.COSINE
                ? Math.sqrt(io.github.jbellis.jvector.vector.VectorUtil.dotProduct(vector, vector)) : 1;
        double sum = 0;
        for (int i = 0; i < dimension; i++) {
            double d = dequantize(row, 0, i) * unit - vector.get(i);
            sum += d * d;
        }
        return sum / dimension;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof AffineInt8Quantization)) return false;
        var that = (AffineInt8Quantization) o;
        return dimension == that.dimension && similarity == that.similarity && Arrays.equals(mean, that.mean);
    }

    @Override
    public int hashCode() {
        return Objects.hash(dimension, similarity, Arrays.hashCode(mean));
    }

    @Override
    public String toString() {
        return "AffineInt8Quantization(" + dimension + ", " + similarity + ")";
    }

    /** The heap this quantization takes: its mean. */
    public long ramBytesUsed() {
        return shallowBytes(dimension);
    }

    static long shallowBytes(int dimension) {
        return RamUsageEstimator.shallowSizeOfInstance(AffineInt8Quantization.class)
               + RamUsageEstimator.sizeOfArray(dimension, Float.BYTES);
    }
}
