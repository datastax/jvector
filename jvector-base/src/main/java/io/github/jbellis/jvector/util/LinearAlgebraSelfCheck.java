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
package io.github.jbellis.jvector.util;

import java.util.Random;

/**
 * Checks a native BLAS once, before ASH training relies on it. Some library builds return wrong products when
 * they split a matrix product across threads: OpenBLAS 0.3.8, as Ubuntu 20.04 ships it, has been seen to return
 * non-finite or finite but wrong {@code sgemm} results, and a wrong result that is finite passes every check training makes, so
 * the model is silently wrong. The check multiplies matrices large enough to be split, with one thread per
 * physical core (the most training uses, even if this training will use fewer), in both layouts training uses,
 * and compares every element with a product computed in Java.
 */
final class LinearAlgebraSelfCheck {
    // m = n = k. Above OpenBLAS's threshold for splitting a product (about 64^3 multiply-adds), and small enough
    // that the Java reference products take a few tens of milliseconds.
    static final int SIZE = 192;
    // Some failures are intermittent: each product is checked this many times.
    private static final int REPEATS = 3;
    // Inputs are in [-1, 1), so each element sums SIZE products of magnitude at most 1.
    private static final double DOUBLE_TOLERANCE = 1e-9;
    private static final double FLOAT_TOLERANCE = 1e-3;

    private LinearAlgebraSelfCheck() {
    }

    /** Null when every product matches; otherwise which product went wrong, and how. */
    static String failure(LinearAlgebra linearAlgebra) {
        int n = SIZE;
        var random = new Random(42);
        double[] a = new double[n * n], b = new double[n * n];
        for (int i = 0; i < a.length; i++) a[i] = 2 * random.nextDouble() - 1;
        for (int i = 0; i < b.length; i++) b[i] = 2 * random.nextDouble() - 1;
        float[] af = new float[a.length], bf = new float[b.length];
        for (int i = 0; i < a.length; i++) af[i] = (float) a[i];
        for (int i = 0; i < b.length; i++) bf[i] = (float) b[i];
        try (var threads = BlasThreads.limit(PhysicalCoreExecutor.getPhysicalCoreCount());
             var buffers = linearAlgebra.buffers()) {
            LinearAlgebra.Doubles da = buffers.doubles(a), db = buffers.doubles(b), dc = buffers.doubles(n * n);
            LinearAlgebra.Floats fa = floats(buffers, af), fb = floats(buffers, bf), fc = buffers.floats(n * n);
            for (String trans : new String[] {"N", "T"}) {
                double[] expected = product(trans, a, b, n);
                double[] expectedFloat = product(trans, widen(af), widen(bf), n);
                for (int repeat = 0; repeat < REPEATS; repeat++) {
                    linearAlgebra.dgemm(trans, trans, n, n, n, 1.0, da, n, db, n, 0.0, dc, n);
                    String wrong = compare("dgemm", trans, expected, dc.toArray(), DOUBLE_TOLERANCE);
                    if (wrong != null) return wrong;
                    linearAlgebra.sgemm(trans, trans, n, n, n, 1f, fa, n, fb, n, 0f, fc, n);
                    wrong = compare("sgemm", trans, expectedFloat, widen(fc.toArray()), FLOAT_TOLERANCE);
                    if (wrong != null) return wrong;
                }
            }
        } catch (RuntimeException e) {
            return e.toString();
        }
        return null;
    }

    /** {@code op(A) * op(B)} for column-major n x n matrices, op being the identity or the transpose. */
    private static double[] product(String trans, double[] a, double[] b, int n) {
        boolean transpose = trans.equals("T");
        double[] c = new double[n * n];
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                double sum = 0;
                for (int l = 0; l < n; l++) {
                    double left = transpose ? a[l + i * n] : a[i + l * n];
                    double right = transpose ? b[j + l * n] : b[l + j * n];
                    sum += left * right;
                }
                c[i + j * n] = sum;
            }
        }
        return c;
    }

    private static String compare(String routine, String trans, double[] expected, double[] actual, double tolerance) {
        for (int i = 0; i < expected.length; i++) {
            // Negated, so NaN fails too.
            if (!(Math.abs(actual[i] - expected[i]) <= tolerance)) {
                return String.format(java.util.Locale.ROOT, "%s (%s, %s) element %d is %s, expected %s",
                        routine, trans, trans, i, actual[i], expected[i]);
            }
        }
        return null;
    }

    private static LinearAlgebra.Floats floats(LinearAlgebra.Buffers buffers, float[] values) {
        LinearAlgebra.Floats floats = buffers.floats(values.length);
        for (int i = 0; i < values.length; i++) floats.set(i, values[i]);
        return floats;
    }

    private static double[] widen(float[] values) {
        double[] wide = new double[values.length];
        for (int i = 0; i < values.length; i++) wide[i] = values[i];
        return wide;
    }
}
