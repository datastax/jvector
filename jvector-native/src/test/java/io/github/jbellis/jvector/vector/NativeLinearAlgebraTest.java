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

import dev.ludovic.netlib.blas.JavaBLAS;
import dev.ludovic.netlib.blas.NativeBLAS;
import dev.ludovic.netlib.lapack.JavaLAPACK;
import dev.ludovic.netlib.lapack.NativeLAPACK;
import io.github.jbellis.jvector.util.LinearAlgebra;
import org.junit.jupiter.api.Test;
import org.netlib.util.intW;

import java.lang.management.ManagementFactory;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The routines, called through FFM, match netlib's pure-Java implementation, and fall back to it, never netlib's
 * JNI connector, when the system libraries are missing. JVector uses them only where the connector does not load.
 * Results are compared with Java with a tolerance, since native BLAS and LAPACK block and order their sums
 * differently, and with the connector bit for bit.
 */
class NativeLinearAlgebraTest {
    private static final LinearAlgebra JAVA = LinearAlgebra.netlib(JavaBLAS.getInstance(), JavaLAPACK.getInstance());

    private static LinearAlgebra nativeOrSkip() {
        var linearAlgebra = NativeLinearAlgebra.create(NativeLinearAlgebra.blasLibrary(), NativeLinearAlgebra.lapackLibrary());
        assumeTrue(linearAlgebra instanceof NativeLinearAlgebra,
                "No system BLAS and LAPACK (" + NativeLinearAlgebra.blasLibrary() + ", "
                        + NativeLinearAlgebra.lapackLibrary() + "); set dev.ludovic.netlib.{blas,lapack}.nativeLib");
        return linearAlgebra;
    }

    /** JVector prefers netlib's connector, and uses FFM only where the connector does not load. */
    @Test
    void jvectorPrefersTheConnectorAndOtherwiseUsesTheSystemLibraries() {
        nativeOrSkip();
        var chosen = LinearAlgebra.getInstance();
        if (connectorLoads()) {
            assertFalse(chosen instanceof NativeLinearAlgebra, chosen.description());
            assertTrue(chosen.description().contains("JNIBLAS"), chosen.description());
        } else {
            assertInstanceOf(NativeLinearAlgebra.class, chosen, chosen.description());
        }
    }

    private static boolean connectorLoads() {
        try {
            NativeBLAS.getInstance();
            NativeLAPACK.getInstance();
            return true;
        } catch (RuntimeException e) {
            return false;
        }
    }

    @Test
    void missingLibrariesFallBackToJavaNotTheConnector() {
        var linearAlgebra = NativeLinearAlgebra.create("/nonexistent/libblas.so.3", "/nonexistent/liblapack.so.3");
        assertFalse(linearAlgebra instanceof NativeLinearAlgebra);
        assertFalse(linearAlgebra.description().contains("JNI"), linearAlgebra.description());
        // The fallback still computes: 2x2 identity times B is B.
        double[] c = new double[4];
        dgemm(linearAlgebra, "N", "N", 2, 2, 2, 1.0, new double[] {1, 0, 0, 1}, 2, new double[] {1, 2, 3, 4}, 2, 0.0, c, 2);
        assertEquals(3.0, c[2]);
    }

    /**
     * Where netlib's connector loads, it calls the same routines in the same libraries, so the results
     * must agree bit for bit; the comparison with Java above allows for rounding.
     */
    @Test
    void matchesNetlibsConnectorBitForBit() {
        LinearAlgebra connector;
        try {
            connector = LinearAlgebra.netlib(NativeBLAS.getInstance(), NativeLAPACK.getInstance());
        } catch (Throwable e) {
            assumeTrue(false, "netlib's connector does not load here: " + e);
            return;
        }
        double[] expected = routines(connector);
        var linearAlgebra = nativeOrSkip();
        assertArrayEquals(expected, routines(linearAlgebra), linearAlgebra.description());
    }

    /** Runs every routine on fixed inputs and returns all outputs, as doubles. */
    private static double[] routines(LinearAlgebra linearAlgebra) {
        var random = new Random(8);
        int m = 12, n = 9, k = 10, rank = 9;
        var out = new java.util.ArrayList<Double>();
        double[] a = doubles(random, m * k), b = doubles(random, k * n), c = doubles(random, m * n);
        dgemm(linearAlgebra, "N", "T", m, n, k, 1.0, a, m, doubles(random, n * k), n, 0.5, c, m);
        dgemm(linearAlgebra, "T", "N", m, n, k, 1.0, doubles(random, k * m), k, b, k, 1.0, c, m);
        for (double v : c) out.add(v);
        float[] fc = new float[m * n];
        sgemm(linearAlgebra, "N", "N", m, n, k, 1f, floats(random, m * k), m, floats(random, k * n), k, 0f, fc, m);
        for (float v : fc) out.add((double) v);
        double[] sym = new double[n * n];
        dsyrk(linearAlgebra, "U", "T", n, m, 1.0, doubles(random, m * n), m, 0.0, sym, n);
        double[] y = new double[n];
        dsymv(linearAlgebra, "U", n, 1.0, sym, n, doubles(random, n), 1, 0.0, y, 1);
        for (double v : sym) out.add(v);
        for (double v : y) out.add(v);
        double[] s = new double[rank], u = new double[m * rank], vt = new double[rank * n], query = new double[1];
        int[] iwork = new int[8 * rank];
        var info = new intW(0);
        double[] input = doubles(random, m * n);
        dgesdd(linearAlgebra, "S", m, n, input.clone(), m, s, u, m, vt, rank, query, -1, iwork, info);
        dgesdd(linearAlgebra, "S", m, n, input, m, s, u, m, vt, rank, new double[(int) query[0]], (int) query[0], iwork, info);
        out.add((double) info.val);
        for (double[] values : new double[][] {s, u, vt}) for (double v : values) out.add(v);
        float[] fs = new float[rank], fu = new float[m * rank], fvt = new float[rank * n], fquery = new float[1];
        float[] finput = floats(random, m * n);
        sgesdd(linearAlgebra, "S", m, n, finput.clone(), m, fs, fu, m, fvt, rank, fquery, -1, iwork, info);
        sgesdd(linearAlgebra, "S", m, n, finput, m, fs, fu, m, fvt, rank, new float[(int) fquery[0]], (int) fquery[0], iwork, info);
        out.add((double) info.val);
        for (float[] values : new float[][] {fs, fu, fvt}) for (float v : values) out.add((double) v);
        double[] w = new double[n];
        int[] iquery = new int[1];
        dsyevd(linearAlgebra, "V", "U", n, sym.clone(), n, w, query, -1, iquery, -1, info);
        double[] work = new double[(int) query[0]];
        int[] iw = new int[iquery[0]];
        dsyevd(linearAlgebra, "V", "U", n, sym, n, w, work, work.length, iw, iw.length, info);
        out.add((double) info.val);
        for (double v : w) out.add(v);
        for (double v : sym) out.add(v);
        return out.stream().mapToDouble(Double::doubleValue).toArray();
    }

    @Test
    void dgemmMatchesJava() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(1);
        int m = 7, n = 5, k = 3;
        for (String ta : new String[] {"N", "T"}) {
            for (String tb : new String[] {"N", "T"}) {
                int lda = ta.equals("N") ? m : k, ldb = tb.equals("N") ? k : n;
                double[] a = doubles(random, lda * (ta.equals("N") ? k : m));
                double[] b = doubles(random, ldb * (tb.equals("N") ? n : k));
                double[] expected = doubles(random, m * n), actual = expected.clone();
                dgemm(JAVA, ta, tb, m, n, k, 1.5, a, lda, b, ldb, 0.5, expected, m);
                dgemm(linearAlgebra, ta, tb, m, n, k, 1.5, a, lda, b, ldb, 0.5, actual, m);
                assertClose(expected, actual, 1e-12, "dgemm " + ta + tb);
            }
        }
    }

    /** Native buffers start zero-filled, read back what was written, and are passed to the library in place. */
    @Test
    void buffersAreNativeMemoryPassedInPlace() {
        var linearAlgebra = nativeOrSkip();
        try (var buffers = linearAlgebra.buffers()) {
            var c = buffers.doubles(4);
            for (int i = 0; i < c.length(); i++) assertEquals(0.0, c.get(i));
            var floats = buffers.floats(3);
            floats.set(2, 1.5f);
            assertEquals(1.5f, floats.get(2));
            var ints = buffers.ints(2);
            ints.set(1, 7);
            assertEquals(7, ints.get(1));
            // C = I * B, written by the library into the caller's buffer.
            linearAlgebra.dgemm("N", "N", 2, 2, 2, 1.0, buffers.doubles(new double[] {1, 0, 0, 1}), 2,
                    buffers.doubles(new double[] {1, 2, 3, 4}), 2, 0.0, c, 2);
            assertArrayEquals(new double[] {1, 2, 3, 4}, c.toArray());
            double[] part = new double[2];
            c.get(1, part, 0, 2);
            assertArrayEquals(new double[] {2, 3}, part);
        }
    }

    /** Closing a set twice is harmless; its buffers are unusable afterwards. */
    @Test
    void closingBuffersFreesThem() {
        var linearAlgebra = nativeOrSkip();
        var buffers = linearAlgebra.buffers();
        var values = buffers.doubles(8);
        buffers.close();
        buffers.close();
        assertThrows(IllegalStateException.class, () -> values.get(0));
    }

    /** A routine takes only buffers of its own implementation. */
    @Test
    void foreignBuffersAreRejected() {
        var linearAlgebra = nativeOrSkip();
        try (var mine = linearAlgebra.buffers(); var java = JAVA.buffers()) {
            var a = mine.doubles(4);
            assertThrows(IllegalArgumentException.class, () -> linearAlgebra.dgemm("N", "N", 2, 2, 2, 1.0, a, 2,
                    java.doubles(4), 2, 0.0, mine.doubles(4), 2));
            assertThrows(IllegalArgumentException.class, () -> JAVA.dgemm("N", "N", 2, 2, 2, 1.0, a, 2,
                    java.doubles(4), 2, 0.0, java.doubles(4), 2));
        }
    }

    @Test
    void sgemmMatchesJava() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(2);
        int m = 6, n = 4, k = 5;
        for (String ta : new String[] {"N", "T"}) {
            for (String tb : new String[] {"N", "T"}) {
                int lda = ta.equals("N") ? m : k, ldb = tb.equals("N") ? k : n;
                float[] a = floats(random, lda * (ta.equals("N") ? k : m));
                float[] b = floats(random, ldb * (tb.equals("N") ? n : k));
                float[] expected = floats(random, m * n), actual = expected.clone();
                sgemm(JAVA, ta, tb, m, n, k, 1.5f, a, lda, b, ldb, 0.5f, expected, m);
                sgemm(linearAlgebra, ta, tb, m, n, k, 1.5f, a, lda, b, ldb, 0.5f, actual, m);
                assertClose(expected, actual, 1e-5f, "sgemm " + ta + tb);
            }
        }
    }

    @Test
    void dsyrkMatchesJavaAndLeavesTheOtherTriangle() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(3);
        int n = 6, k = 9;
        for (String uplo : new String[] {"U", "L"}) {
            for (String trans : new String[] {"N", "T"}) {
                int lda = trans.equals("N") ? n : k;
                double[] a = doubles(random, lda * (trans.equals("N") ? k : n));
                double[] expected = doubles(random, n * n), actual = expected.clone();
                dsyrk(JAVA, uplo, trans, n, k, 1.0, a, lda, 0.25, expected, n);
                dsyrk(linearAlgebra, uplo, trans, n, k, 1.0, a, lda, 0.25, actual, n);
                // Both triangles: the referenced one is computed, the other must be untouched.
                assertClose(expected, actual, 1e-12, "dsyrk " + uplo + trans);
            }
        }
    }

    @Test
    void dsymvMatchesJava() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(4);
        int n = 8;
        for (String uplo : new String[] {"U", "L"}) {
            double[] a = doubles(random, n * n), x = doubles(random, n);
            double[] expected = doubles(random, n), actual = expected.clone();
            dsymv(JAVA, uplo, n, 2.0, a, n, x, 1, 0.5, expected, 1);
            dsymv(linearAlgebra, uplo, n, 2.0, a, n, x, 1, 0.5, actual, 1);
            assertClose(expected, actual, 1e-12, "dsymv " + uplo);
        }
    }

    @Test
    void dgesddMatchesJavaForEveryJobUsed() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(5);
        // "S" (ASHOrthogonalizer), "O" on a tall matrix and "A" on a wide one (ASHTraining).
        checkDgesdd(linearAlgebra, "S", 9, 6, random);
        checkDgesdd(linearAlgebra, "S", 5, 8, random);
        checkDgesdd(linearAlgebra, "O", 10, 4, random);
        checkDgesdd(linearAlgebra, "A", 4, 7, random);
    }

    private static void checkDgesdd(LinearAlgebra linearAlgebra, String job, int m, int n, Random random) {
        double[] input = doubles(random, m * n);
        int rank = Math.min(m, n);
        double[] expectedS = svd(JAVA, job, m, n, input.clone(), rank, null);
        double[] a = input.clone();
        double[][] factors = new double[2][];
        double[] actualS = svd(linearAlgebra, job, m, n, a, rank, factors);
        String label = "dgesdd " + job + " " + m + "x" + n;
        assertClose(expectedS, actualS, 1e-12, label);
        // Singular vectors are unique only up to sign, so check the factorization instead.
        double[] u = job.equals("O") ? a : factors[0];
        double[] vt = factors[1];
        int vtrows = job.equals("A") ? n : rank;
        for (int col = 0; col < n; col++) {
            for (int row = 0; row < m; row++) {
                double sum = 0;
                for (int i = 0; i < rank; i++) sum += u[row + i * m] * actualS[i] * vt[i + col * vtrows];
                assertEquals(input[row + col * m], sum, 1e-12, label + " reconstruction");
            }
        }
    }

    /** Runs a workspace query and the decomposition; stores U and VT in {@code factors} when given. */
    private static double[] svd(LinearAlgebra linearAlgebra, String job, int m, int n, double[] a, int rank, double[][] factors) {
        boolean all = job.equals("A"), overwrite = job.equals("O") && m >= n;
        int ldu = overwrite ? 1 : m, ldvt = all ? n : rank;
        double[] s = new double[rank];
        double[] u = new double[overwrite ? 1 : m * (all ? m : rank)];
        double[] vt = new double[ldvt * n];
        int[] iwork = new int[8 * rank];
        double[] query = new double[1];
        var info = new intW(0);
        dgesdd(linearAlgebra, job, m, n, a, m, s, u, ldu, vt, ldvt, query, -1, iwork, info);
        assertEquals(0, info.val, "workspace query");
        double[] work = new double[(int) query[0]];
        dgesdd(linearAlgebra, job, m, n, a, m, s, u, ldu, vt, ldvt, work, work.length, iwork, info);
        assertEquals(0, info.val, "decomposition");
        if (factors != null) {
            factors[0] = u;
            factors[1] = vt;
        }
        return s;
    }

    @Test
    void sgesddMatchesJava() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(6);
        int m = 9, n = 6, rank = 6;
        float[] input = floats(random, m * n);
        float[][] results = new float[2][];
        LinearAlgebra[] implementations = {JAVA, linearAlgebra};
        for (int r = 0; r < 2; r++) {
            float[] s = new float[rank], u = new float[m * rank], vt = new float[rank * n], query = new float[1];
            int[] iwork = new int[8 * rank];
            var info = new intW(0);
            sgesdd(implementations[r], "S", m, n, input.clone(), m, s, u, m, vt, rank, query, -1, iwork, info);
            assertEquals(0, info.val);
            float[] work = new float[(int) query[0]];
            sgesdd(implementations[r], "S", m, n, input.clone(), m, s, u, m, vt, rank, work, work.length, iwork, info);
            assertEquals(0, info.val);
            results[r] = s;
        }
        assertClose(results[0], results[1], 1e-5f, "sgesdd singular values");
    }

    @Test
    void dsyevdMatchesJava() {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(7);
        int n = 7;
        double[] symmetric = new double[n * n];
        for (int col = 0; col < n; col++) {
            for (int row = 0; row <= col; row++) {
                double value = random.nextGaussian();
                symmetric[row + col * n] = value;
                symmetric[col + row * n] = value;
            }
        }
        for (String uplo : new String[] {"U", "L"}) {
            double[] expected = eigen(JAVA, uplo, n, symmetric.clone());
            double[] vectors = symmetric.clone();
            double[] actual = eigen(linearAlgebra, uplo, n, vectors);
            assertClose(expected, actual, 1e-12, "dsyevd " + uplo + " eigenvalues");
            for (int col = 0; col < n; col++) {
                for (int row = 0; row < n; row++) {
                    double product = 0;
                    for (int i = 0; i < n; i++) product += symmetric[row + i * n] * vectors[i + col * n];
                    assertEquals(actual[col] * vectors[row + col * n], product, 1e-12, "dsyevd " + uplo + " A v = lambda v");
                }
            }
        }
    }

    /**
     * A thread in a long decomposition is in native code, in an ordinary FFM downcall, so a safepoint requested
     * meanwhile, here a thread dump, completes at once. A critical downcall would hold that safepoint, and every
     * thread stopped for it, until the decomposition returned.
     */
    @Test
    void longCallsDoNotHoldUpSafepoints() throws Exception {
        var linearAlgebra = nativeOrSkip();
        var random = new Random(8);
        // Grow the decomposition until one takes long enough to request a collection well inside it.
        int n = 256;
        long callNanos;
        do {
            n *= 2;
            long start = System.nanoTime();
            eigen(linearAlgebra, "U", n, doubles(random, n * n));
            callNanos = System.nanoTime() - start;
        } while (callNanos < 500_000_000L && n < 4096);
        assumeTrue(callNanos >= 200_000_000L, "a " + n + "x" + n + " decomposition takes only "
                + callNanos / 1_000_000 + " ms here, too short to request a collection inside it");

        int size = n;
        double[] matrix = doubles(random, size * size);
        var started = new CountDownLatch(1);
        var returned = new AtomicLong();
        var failure = new AtomicReference<Throwable>();
        var thread = new Thread(() -> {
            try {
                started.countDown();
                eigen(linearAlgebra, "U", size, matrix);
                returned.set(System.nanoTime());
            } catch (Throwable t) {
                failure.set(t);
            }
        });
        thread.start();
        started.await();
        Thread.sleep(callNanos / 4_000_000);
        // A thread dump is a VM operation at a safepoint every Java thread must reach.
        ManagementFactory.getThreadMXBean().dumpAllThreads(false, false);
        long dumped = System.nanoTime();
        thread.join();
        if (failure.get() != null) throw new AssertionError(failure.get());
        // Held up by the call, the dump would end as the call returned; it must end well before.
        assertTrue(returned.get() - dumped > callNanos / 4, "a thread dump requested during a " + callNanos / 1_000_000 + " ms decomposition ended "
                + (returned.get() - dumped) / 1_000_000 + " ms before the decomposition returned");
    }

    private static double[] eigen(LinearAlgebra linearAlgebra, String uplo, int n, double[] a) {
        double[] w = new double[n], query = new double[1];
        int[] iquery = new int[1];
        var info = new intW(0);
        dsyevd(linearAlgebra, "V", uplo, n, a, n, w, query, -1, iquery, -1, info);
        assertEquals(0, info.val, "workspace query");
        double[] work = new double[(int) query[0]];
        int[] iwork = new int[iquery[0]];
        dsyevd(linearAlgebra, "V", uplo, n, a, n, w, work, work.length, iwork, iwork.length, info);
        assertEquals(0, info.val, "decomposition");
        return w;
    }

    private static double[] doubles(Random random, int count) {
        double[] values = new double[count];
        for (int i = 0; i < count; i++) values[i] = random.nextGaussian();
        return values;
    }

    private static float[] floats(Random random, int count) {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float) random.nextGaussian();
        return values;
    }

    private static void assertClose(double[] expected, double[] actual, double tolerance, String label) {
        assertEquals(expected.length, actual.length, label);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], tolerance * Math.max(1.0, Math.abs(expected[i])), label + " [" + i + "]");
        }
    }

    private static void assertClose(float[] expected, float[] actual, float tolerance, String label) {
        assertEquals(expected.length, actual.length, label);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], tolerance * Math.max(1f, Math.abs(expected[i])), label + " [" + i + "]");
        }
    }

    // The routines with Java arrays, as the checks above are written: each array is copied into a buffer of the
    // implementation and back. Only tests copy; training keeps its matrices in buffers.

    private static void dgemm(LinearAlgebra la, String transa, String transb, int m, int n, int k, double alpha,
                              double[] a, int lda, double[] b, int ldb, double beta, double[] c, int ldc) {
        try (var buffers = la.buffers()) {
            var cs = buffers.doubles(c);
            la.dgemm(transa, transb, m, n, k, alpha, buffers.doubles(a), lda, buffers.doubles(b), ldb, beta, cs, ldc);
            back(cs, c);
        }
    }

    private static void sgemm(LinearAlgebra la, String transa, String transb, int m, int n, int k, float alpha,
                              float[] a, int lda, float[] b, int ldb, float beta, float[] c, int ldc) {
        try (var buffers = la.buffers()) {
            var cs = floats(buffers, c);
            la.sgemm(transa, transb, m, n, k, alpha, floats(buffers, a), lda, floats(buffers, b), ldb, beta, cs, ldc);
            back(cs, c);
        }
    }

    private static void dsyrk(LinearAlgebra la, String uplo, String trans, int n, int k, double alpha, double[] a,
                              int lda, double beta, double[] c, int ldc) {
        try (var buffers = la.buffers()) {
            var cs = buffers.doubles(c);
            la.dsyrk(uplo, trans, n, k, alpha, buffers.doubles(a), lda, beta, cs, ldc);
            back(cs, c);
        }
    }

    private static void dsymv(LinearAlgebra la, String uplo, int n, double alpha, double[] a, int lda, double[] x,
                              int incx, double beta, double[] y, int incy) {
        try (var buffers = la.buffers()) {
            var ys = buffers.doubles(y);
            la.dsymv(uplo, n, alpha, buffers.doubles(a), lda, buffers.doubles(x), incx, beta, ys, incy);
            back(ys, y);
        }
    }

    private static void dgesdd(LinearAlgebra la, String jobz, int m, int n, double[] a, int lda, double[] s,
                               double[] u, int ldu, double[] vt, int ldvt, double[] work, int lwork, int[] iwork,
                               intW info) {
        try (var buffers = la.buffers()) {
            var as = buffers.doubles(a);
            var ss = buffers.doubles(s);
            var us = buffers.doubles(u);
            var vts = buffers.doubles(vt);
            var works = buffers.doubles(work);
            var iworks = ints(buffers, iwork);
            la.dgesdd(jobz, m, n, as, lda, ss, us, ldu, vts, ldvt, works, lwork, iworks, info);
            back(as, a);
            back(ss, s);
            back(us, u);
            back(vts, vt);
            back(works, work);
            back(iworks, iwork);
        }
    }

    private static void sgesdd(LinearAlgebra la, String jobz, int m, int n, float[] a, int lda, float[] s,
                               float[] u, int ldu, float[] vt, int ldvt, float[] work, int lwork, int[] iwork,
                               intW info) {
        try (var buffers = la.buffers()) {
            var as = floats(buffers, a);
            var ss = floats(buffers, s);
            var us = floats(buffers, u);
            var vts = floats(buffers, vt);
            var works = floats(buffers, work);
            var iworks = ints(buffers, iwork);
            la.sgesdd(jobz, m, n, as, lda, ss, us, ldu, vts, ldvt, works, lwork, iworks, info);
            back(as, a);
            back(ss, s);
            back(us, u);
            back(vts, vt);
            back(works, work);
            back(iworks, iwork);
        }
    }

    private static void dsyevd(LinearAlgebra la, String jobz, String uplo, int n, double[] a, int lda, double[] w,
                               double[] work, int lwork, int[] iwork, int liwork, intW info) {
        try (var buffers = la.buffers()) {
            var as = buffers.doubles(a);
            var ws = buffers.doubles(w);
            var works = buffers.doubles(work);
            var iworks = ints(buffers, iwork);
            la.dsyevd(jobz, uplo, n, as, lda, ws, works, lwork, iworks, liwork, info);
            back(as, a);
            back(ws, w);
            back(works, work);
            back(iworks, iwork);
        }
    }

    private static LinearAlgebra.Floats floats(LinearAlgebra.Buffers buffers, float[] values) {
        var buffer = buffers.floats(values.length);
        for (int i = 0; i < values.length; i++) buffer.set(i, values[i]);
        return buffer;
    }

    private static LinearAlgebra.Ints ints(LinearAlgebra.Buffers buffers, int[] values) {
        var buffer = buffers.ints(values.length);
        for (int i = 0; i < values.length; i++) buffer.set(i, values[i]);
        return buffer;
    }

    private static void back(LinearAlgebra.Doubles buffer, double[] array) {
        buffer.get(0, array, 0, array.length);
    }

    private static void back(LinearAlgebra.Floats buffer, float[] array) {
        for (int i = 0; i < array.length; i++) array[i] = buffer.get(i);
    }

    private static void back(LinearAlgebra.Ints buffer, int[] array) {
        for (int i = 0; i < array.length; i++) array[i] = buffer.get(i);
    }
}
