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

package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.vector.VectorUtil;

/**
 * AINT8 vectors ({@link io.github.jbellis.jvector.quantization.AffineInt8Quantization}, made for EUCLIDEAN) gathered
 * next to each other, so that one native call compares a vector with all of them. A distance is the squared
 * distance of the two dequantized vectors.
 */
final class Int8Rows {
    /** Floats after a stored vector's codes: scale, offset, scale times the code sum, squared length. */
    private static final int TERMS = 4;

    /** The squared distance of the vector stored at {@code from[at]} to the quantization's mean. */
    static float distanceToMean(byte[] from, int at, int dimension) {
        return MergeLayout.getFloat(from, at + dimension + 12);
    }

    final int dimension;
    private final byte[] codes;
    private final float[] scale, offset, scaledSum, length;

    Int8Rows(int capacity, int dimension) {
        this.dimension = dimension;
        codes = new byte[capacity * dimension];
        scale = new float[capacity];
        offset = new float[capacity];
        scaledSum = new float[capacity];
        length = new float[capacity];
    }

    static int storedBytes(int dimension) {
        return dimension + TERMS * Float.BYTES;
    }

    /** Copies the vector stored at {@code from[at]} into row {@code row}. */
    void set(int row, byte[] from, int at) {
        System.arraycopy(from, at, codes, row * dimension, dimension);
        int terms = at + dimension;
        scale[row] = MergeLayout.getFloat(from, terms);
        offset[row] = MergeLayout.getFloat(from, terms + 4);
        scaledSum[row] = MergeLayout.getFloat(from, terms + 8);
        length[row] = MergeLayout.getFloat(from, terms + 12);
    }

    void set(int row, Int8Rows from, int r) {
        System.arraycopy(from.codes, r * dimension, codes, row * dimension, dimension);
        scale[row] = from.scale[r];
        offset[row] = from.offset[r];
        scaledSum[row] = from.scaledSum[r];
        length[row] = from.length[r];
    }

    /** Adds the dequantized values, which are relative to the quantization's mean, of the vector stored at {@code from[at]} to {@code sum}. */
    static void addTo(byte[] from, int at, int dimension, float[] sum) {
        float t = MergeLayout.getFloat(from, at + dimension), o = MergeLayout.getFloat(from, at + dimension + 4);
        for (int d = 0; d < dimension; d++) sum[d] += o + t * from[at + d];
    }

    /** The smallest of {@link #distances}, for n &gt; 0. */
    float nearest(Int8Rows from, int q, int n, int[] dots, float[] scratch) {
        distances(from, q, n, dots, scratch);
        float best = scratch[0];
        for (int i = 1; i < n; i++) best = Math.min(best, scratch[i]);
        return best;
    }

    /** The squared distance of row {@code row} to the vector stored at {@code other[at]}, compared where it is. */
    float distance(int row, byte[] other, int at) {
        int dot = VectorUtil.int8DotProduct(codes, row * dimension, other, at, dimension), terms = at + dimension;
        float t = MergeLayout.getFloat(other, terms), o = MergeLayout.getFloat(other, terms + 4);
        float product = o * (dimension * offset[row] + scaledSum[row]) + offset[row] * MergeLayout.getFloat(other, terms + 8) + scale[row] * t * dot;
        return Math.max(0f, length[row] + MergeLayout.getFloat(other, terms + 12) - 2 * product);
    }

    /** Sets {@code out[i]} to the squared distance of row {@code q} of {@code from} to row i, for i &lt; n. */
    void distances(Int8Rows from, int q, int n, int[] dots, float[] out) {
        if (n == 0) return;
        VectorUtil.int8DotProducts(from.codes, q * dimension, codes, dimension, n, dimension, dots);
        float t = from.scale[q], o = from.offset[q], l = from.length[q], base = dimension * o + from.scaledSum[q];
        for (int i = 0; i < n; i++) {
            float product = offset[i] * base + o * scaledSum[i] + t * scale[i] * dots[i];
            out[i] = Math.max(0f, l + length[i] - 2 * product);
        }
    }
}
