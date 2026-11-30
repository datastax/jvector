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
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.VectorAccess;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.io.IOException;
import java.util.Objects;
import java.util.concurrent.ForkJoinPool;

/**
 * Binary Quantization of float vectors: each float is compressed to a single bit,
 * and similarity is computed with a simple Hamming distance.
 */
public class BinaryQuantization implements VectorCompressor<long[]> {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    private final int dimension;

    public BinaryQuantization(int dimension) {
        this.dimension = dimension;
    }

    /**
     * Use BQ constructor instead
     */
    @Deprecated
    public static BinaryQuantization compute(RandomAccessVectorValues ravv) {
        return compute(ravv, ForkJoinPool.commonPool());
    }

    /**
     * Use BQ constructor instead
     */
    @Deprecated
    public static BinaryQuantization compute(RandomAccessVectorValues ravv, ForkJoinPool parallelExecutor) {
        return new BinaryQuantization(ravv.dimension());
    }

    @Override
    public CompressedVectors createCompressedVectors(Object[] compressedVectors) {
        return new ImmutableBQVectors(this, (long[][]) compressedVectors);
    }

    @Override
    public CompressedVectors encodeAll(RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
        var cv = new long[ravv.size()][];
        VectorAccess.forEach(ravv, simdExecutor, (ordinal, vector) ->
                cv[ordinal] = vector == null
                        ? new long[compressedVectorSize() / Long.BYTES]
                        : encode(vector));
        return new ImmutableBQVectors(this, cv);
    }

    /**
     * Encodes the input vector
     *
     * @return one bit per original f32
     */
    @Override
    public long[] encode(VectorFloat<?> v) {
        int M = (int) Math.ceil(v.length() / 64.0);
        long[] encoded = new long[M];
        encodeTo(v, encoded);
        return encoded;
    }

    @Override
    public void encodeTo(VectorFloat<?> v, long[] dest) {
        for (int i = 0; i < dest.length; i++) {
            long bits = 0;
            for (int j = 0; j < 64; j++) {
                int idx = i * 64 + j;
                if (idx >= v.length()) {
                    break;
                }
                if (v.get(idx) > 0) {
                    bits |= 1L << j;
                }
            }
            dest[i] = bits;
        }
    }

    @Override
    public int compressorSize() {
        return Integer.BYTES + dimension * Float.BYTES;
    }

    @Override
    public int compressedVectorSize() {
        int M = (int) Math.ceil(dimension / 64.0);
        return Long.BYTES * M;
    }

    @Override
    public void write(IndexWriter out, int version) throws IOException {
        out.writeInt(dimension);
        // We used to record the center of the dataset but this actually degrades performance.
        // Write a zero vector to maintain compatibility.
        vts.writeFloatVector(out, vts.createFloatVector(dimension));
    }

    public int getOriginalDimension() {
        return dimension;
    }

    public static BinaryQuantization load(RandomAccessReader in) throws IOException {
        int dimension = in.readInt();
        // We used to record the center of the dataset but this actually degrades performance.
        // Read it and discard it.
        vts.readFloatVector(in, dimension);
        return new BinaryQuantization(dimension);
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        BinaryQuantization that = (BinaryQuantization) o;
        return Objects.equals(dimension, that.dimension);
    }

    @Override
    public int hashCode() {
        return Objects.hashCode(dimension);
    }

    @Override
    public String toString() {
        return "BinaryQuantization";
    }

    /**
     * BQ stores only signs. This reports the error at the best scale for the stored signs: the
     * mean squared error after applying the least-squares scale, which is the mean absolute
     * component of the vector, so the result is mean(x^2) - mean(|x|)^2. It grows with the
     * vector's squared length. The scale isn't stored, because Hamming scoring ignores magnitude,
     * so this is a best case. It is not the error of a decoded vector, since BQ has no decoder,
     * and it isn't comparable with the decoded error PQ or NVQ report.
     */
    @Override
    public double reconstructionError(VectorFloat<?> vector) {
        double scale = 0;
        for (int i = 0; i < vector.length(); i++) {
            scale += Math.abs(vector.get(i));
        }
        scale /= vector.length();

        double sum = 0;
        for (int i = 0; i < vector.length(); i++) {
            float value = vector.get(i);
            double diff = (value > 0 ? scale : -scale) - value;
            sum += diff * diff;
        }
        return sum / vector.length();
    }
}
