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

package io.github.jbellis.jvector.graph.disk.merge;

import io.github.jbellis.jvector.vector.VectorUtil;

/**
 * AINT8 vectors ({@link io.github.jbellis.jvector.quantization.AffineInt8Quantization}, made for EUCLIDEAN) gathered
 * next to each other, so that one native call compares a vector with all of them. A distance is the squared
 * distance of the two dequantized vectors.
 */
final class Int8Rows implements WorkingCodes.Rows {
    /** Floats after a stored vector's codes: scale, offset, scale times the code sum, squared length. */
    private static final int TERMS = 4;

    final int dimension;
    private final byte[] codes;
    private final float[] scale, offset, scaledSum, length;
    private final int[] dots;

    Int8Rows(int capacity, int dimension) {
        this.dimension = dimension;
        codes = new byte[capacity * dimension];
        scale = new float[capacity];
        offset = new float[capacity];
        scaledSum = new float[capacity];
        length = new float[capacity];
        dots = new int[capacity];
    }

    static int storedBytes(int dimension) {
        return dimension + TERMS * Float.BYTES;
    }

    /** Copies the vector stored at {@code from[at]} into row {@code row}. */
    @Override
    public void set(int row, byte[] from, int at) {
        System.arraycopy(from, at, codes, row * dimension, dimension);
        int terms = at + dimension;
        scale[row] = MergeLayout.getFloat(from, terms);
        offset[row] = MergeLayout.getFloat(from, terms + 4);
        scaledSum[row] = MergeLayout.getFloat(from, terms + 8);
        length[row] = MergeLayout.getFloat(from, terms + 12);
    }

    @Override
    public void set(int row, WorkingCodes.Rows other, int r) {
        var from = (Int8Rows) other;
        System.arraycopy(from.codes, r * dimension, codes, row * dimension, dimension);
        scale[row] = from.scale[r];
        offset[row] = from.offset[r];
        scaledSum[row] = from.scaledSum[r];
        length[row] = from.length[r];
    }

    /** The squared distance of row {@code row} to the vector stored at {@code other[at]}, compared where it is. */
    @Override
    public float distance(int row, byte[] other, int at) {
        int dot = VectorUtil.int8DotProduct(codes, row * dimension, other, at, dimension), terms = at + dimension;
        float t = MergeLayout.getFloat(other, terms), o = MergeLayout.getFloat(other, terms + 4);
        float product = o * (dimension * offset[row] + scaledSum[row]) + offset[row] * MergeLayout.getFloat(other, terms + 8) + scale[row] * t * dot;
        return Math.max(0f, length[row] + MergeLayout.getFloat(other, terms + 12) - 2 * product);
    }

    /** Sets {@code out[i]} to the squared distance of row {@code q} of {@code from} to row i, for i &lt; n. */
    @Override
    public void distances(WorkingCodes.Rows other, int q, int n, float[] out) {
        var from = (Int8Rows) other;
        if (n == 0) return;
        VectorUtil.int8DotProducts(from.codes, q * dimension, codes, dimension, n, dimension, dots);
        float t = from.scale[q], o = from.offset[q], l = from.length[q], base = dimension * o + from.scaledSum[q];
        for (int i = 0; i < n; i++) {
            float product = offset[i] * base + o * scaledSum[i] + t * scale[i] * dots[i];
            out[i] = Math.max(0f, l + length[i] - 2 * product);
        }
    }
}
