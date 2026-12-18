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
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The routines, through libjvector's JNI entry points and through FFM, match netlib's pure-Java implementation,
 * and fall back to it, never netlib's JNI connector, when the system libraries are missing. JVector uses them only
 * where the connector does not load. Results are compared with Java with a tolerance, since native BLAS and LAPACK
 * block and order their sums differently, and with the connector and each other bit for bit.
 */
class NativeLinearAlgebraTest {
    private static final LinearAlgebra JAVA = LinearAlgebra.netlib(JavaBLAS.getInstance(), JavaLAPACK.getInstance());

    /** The JNI path, where libjvector loads, and the FFM path; skips the test without system libraries. */
    private static List<LinearAlgebra> bothPaths() {
        var paths = new ArrayList<LinearAlgebra>();
        if (NativeBlasJni.available()) paths.add(nativeOrSkip(true));
        paths.add(nativeOrSkip(false));
        return paths;
    }

    private static LinearAlgebra nativeOrSkip(boolean jni) {
        var linearAlgebra = NativeLinearAlgebra.create(NativeLinearAlgebra.blasLibrary(), NativeLinearAlgebra.lapackLibrary(), jni);
        assumeTrue(linearAlgebra instanceof NativeLinearAlgebra,
                "No system BLAS and LAPACK (" + NativeLinearAlgebra.blasLibrary() + ", "
                        + NativeLinearAlgebra.lapackLibrary() + "); set dev.ludovic.netlib.{blas,lapack}.nativeLib");
        return linearAlgebra;
    }

    private static LinearAlgebra nativeOrSkip() {
        var linearAlgebra = NativeLinearAlgebra.create(NativeLinearAlgebra.blasLibrary(), NativeLinearAlgebra.lapackLibrary());
        assumeTrue(linearAlgebra instanceof NativeLinearAlgebra,
                "No system BLAS and LAPACK (" + NativeLinearAlgebra.blasLibrary() + ", "
                        + NativeLinearAlgebra.lapackLibrary() + "); set dev.ludovic.netlib.{blas,lapack}.nativeLib");
        return linearAlgebra;
    }

    /**
     * JVector prefers netlib's connector, which passes Java arrays in place, and uses FFM, which copies
     * them, only where the connector does not load.
     */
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
        linearAlgebra.dgemm("N", "N", 2, 2, 2, 1.0, new double[] {1, 0, 0, 1}, 2, new double[] {1, 2, 3, 4}, 2, 0.0, c, 2);
        assertEquals(3.0, c[2]);
    }

    /**
     * Where netlib's connector loads, it calls the same routines in the same libraries, so both
     * paths must agree bit for bit; the comparison with Java above allows for rounding.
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
        for (var linearAlgebra : bothPaths()) {
            assertArrayEquals(expected, routines(linearAlgebra), linearAlgebra.description());
        }
    }

    /** The JNI and FFM paths call the same routines with the same values, so they agree bit for bit. */
    @Test
    void jniAndFfmAgreeBitForBit() {
        var ffm = nativeOrSkip(false);
        assumeTrue(NativeBlasJni.available(), "libjvector does not load here");
        assertArrayEquals(routines(ffm), routines(nativeOrSkip(true)));
    }

    /** Where libjvector loads, the routines are called through its JNI entry points, with the arrays in place. */
    @Test
    void theJniPathIsUsedWhereLibjvectorLoads() {
        var linearAlgebra = nativeOrSkip();
        assertEquals(NativeBlasJni.available(), linearAlgebra.description().startsWith("libjvector JNI"),
                linearAlgebra.description());
    }

    /** Runs every routine on fixed inputs and returns all outputs, as doubles. */
    private static double[] routines(LinearAlgebra linearAlgebra) {
        var random = new Random(8);
        int m = 12, n = 9, k = 10, rank = 9;
        var out = new java.util.ArrayList<Double>();
        double[] a = doubles(random, m * k), b = doubles(random, k * n), c = doubles(random, m * n);
        linearAlgebra.dgemm("N", "T", m, n, k, 1.0, a, m, doubles(random, n * k), n, 0.5, c, m);
        linearAlgebra.dgemm("T", "N", m, n, k, 1.0, doubles(random, k * m), k, b, k, 1.0, c, m);
        for (double v : c) out.add(v);
        float[] fc = new float[m * n];
        linearAlgebra.sgemm("N", "N", m, n, k, 1f, floats(random, m * k), m, floats(random, k * n), k, 0f, fc, m);
        for (float v : fc) out.add((double) v);
        double[] sym = new double[n * n];
        linearAlgebra.dsyrk("U", "T", n, m, 1.0, doubles(random, m * n), m, 0.0, sym, n);
        double[] y = new double[n];
        linearAlgebra.dsymv("U", n, 1.0, sym, n, doubles(random, n), 1, 0.0, y, 1);
        for (double v : sym) out.add(v);
        for (double v : y) out.add(v);
        double[] s = new double[rank], u = new double[m * rank], vt = new double[rank * n], query = new double[1];
        int[] iwork = new int[8 * rank];
        var info = new intW(0);
        double[] input = doubles(random, m * n);
        linearAlgebra.dgesdd("S", m, n, input.clone(), m, s, u, m, vt, rank, query, -1, iwork, info);
        linearAlgebra.dgesdd("S", m, n, input, m, s, u, m, vt, rank, new double[(int) query[0]], (int) query[0], iwork, info);
        out.add((double) info.val);
        for (double[] values : new double[][] {s, u, vt}) for (double v : values) out.add(v);
        float[] fs = new float[rank], fu = new float[m * rank], fvt = new float[rank * n], fquery = new float[1];
        float[] finput = floats(random, m * n);
        linearAlgebra.sgesdd("S", m, n, finput.clone(), m, fs, fu, m, fvt, rank, fquery, -1, iwork, info);
        linearAlgebra.sgesdd("S", m, n, finput, m, fs, fu, m, fvt, rank, new float[(int) fquery[0]], (int) fquery[0], iwork, info);
        out.add((double) info.val);
        for (float[] values : new float[][] {fs, fu, fvt}) for (float v : values) out.add((double) v);
        double[] w = new double[n];
        int[] iquery = new int[1];
        linearAlgebra.dsyevd("V", "U", n, sym.clone(), n, w, query, -1, iquery, -1, info);
        double[] work = new double[(int) query[0]];
        int[] iw = new int[iquery[0]];
        linearAlgebra.dsyevd("V", "U", n, sym, n, w, work, work.length, iw, iw.length, info);
        out.add((double) info.val);
        for (double v : w) out.add(v);
        for (double v : sym) out.add(v);
        return out.stream().mapToDouble(Double::doubleValue).toArray();
    }

    @Test
    void dgemmMatchesJava() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(1);
            int m = 7, n = 5, k = 3;
            for (String ta : new String[] {"N", "T"}) {
                for (String tb : new String[] {"N", "T"}) {
                    int lda = ta.equals("N") ? m : k, ldb = tb.equals("N") ? k : n;
                    double[] a = doubles(random, lda * (ta.equals("N") ? k : m));
                    double[] b = doubles(random, ldb * (tb.equals("N") ? n : k));
                    double[] expected = doubles(random, m * n), actual = expected.clone();
                    JAVA.dgemm(ta, tb, m, n, k, 1.5, a, lda, b, ldb, 0.5, expected, m);
                    linearAlgebra.dgemm(ta, tb, m, n, k, 1.5, a, lda, b, ldb, 0.5, actual, m);
                    assertClose(expected, actual, 1e-12, "dgemm " + ta + tb);
                }
            }
        }
    }

    /** With beta 0 the output is not copied in, which is safe because BLAS does not read it: NaNs there vanish. */
    @Test
    void outputsAreOverwrittenWhenBetaIsZero() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(3);
            int m = 6, n = 4, k = 5;
            double[] a = doubles(random, m * k), b = doubles(random, k * n), x = doubles(random, n);
            double[] expected = new double[m * n], actual = new double[m * n];
            java.util.Arrays.fill(actual, Double.NaN);
            JAVA.dgemm("N", "N", m, n, k, 1.0, a, m, b, k, 0.0, expected, m);
            linearAlgebra.dgemm("N", "N", m, n, k, 1.0, a, m, b, k, 0.0, actual, m);
            assertClose(expected, actual, 1e-12, "dgemm, beta 0");

            float[] fa = floats(random, m * k), fb = floats(random, k * n), fexpected = new float[m * n], factual = new float[m * n];
            java.util.Arrays.fill(factual, Float.NaN);
            JAVA.sgemm("N", "N", m, n, k, 1f, fa, m, fb, k, 0f, fexpected, m);
            linearAlgebra.sgemm("N", "N", m, n, k, 1f, fa, m, fb, k, 0f, factual, m);
            assertClose(fexpected, factual, 1e-5f, "sgemm, beta 0");

            double[] sym = doubles(random, n * n), yExpected = new double[n], yActual = new double[n];
            java.util.Arrays.fill(yActual, Double.NaN);
            JAVA.dsymv("U", n, 1.0, sym, n, x, 1, 0.0, yExpected, 1);
            linearAlgebra.dsymv("U", n, 1.0, sym, n, x, 1, 0.0, yActual, 1);
            assertClose(yExpected, yActual, 1e-12, "dsymv, beta 0");
        }
    }

    @Test
    void sgemmMatchesJava() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(2);
            int m = 6, n = 4, k = 5;
            for (String ta : new String[] {"N", "T"}) {
                for (String tb : new String[] {"N", "T"}) {
                    int lda = ta.equals("N") ? m : k, ldb = tb.equals("N") ? k : n;
                    float[] a = floats(random, lda * (ta.equals("N") ? k : m));
                    float[] b = floats(random, ldb * (tb.equals("N") ? n : k));
                    float[] expected = floats(random, m * n), actual = expected.clone();
                    JAVA.sgemm(ta, tb, m, n, k, 1.5f, a, lda, b, ldb, 0.5f, expected, m);
                    linearAlgebra.sgemm(ta, tb, m, n, k, 1.5f, a, lda, b, ldb, 0.5f, actual, m);
                    assertClose(expected, actual, 1e-5f, "sgemm " + ta + tb);
                }
            }
        }
    }

    @Test
    void dsyrkMatchesJavaAndLeavesTheOtherTriangle() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(3);
            int n = 6, k = 9;
            for (String uplo : new String[] {"U", "L"}) {
                for (String trans : new String[] {"N", "T"}) {
                    int lda = trans.equals("N") ? n : k;
                    double[] a = doubles(random, lda * (trans.equals("N") ? k : n));
                    double[] expected = doubles(random, n * n), actual = expected.clone();
                    JAVA.dsyrk(uplo, trans, n, k, 1.0, a, lda, 0.25, expected, n);
                    linearAlgebra.dsyrk(uplo, trans, n, k, 1.0, a, lda, 0.25, actual, n);
                    // Both triangles: the referenced one is computed, the other must be untouched.
                    assertClose(expected, actual, 1e-12, "dsyrk " + uplo + trans);
                }
            }
        }
    }

    @Test
    void dsymvMatchesJava() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(4);
            int n = 8;
            for (String uplo : new String[] {"U", "L"}) {
                double[] a = doubles(random, n * n), x = doubles(random, n);
                double[] expected = doubles(random, n), actual = expected.clone();
                JAVA.dsymv(uplo, n, 2.0, a, n, x, 1, 0.5, expected, 1);
                linearAlgebra.dsymv(uplo, n, 2.0, a, n, x, 1, 0.5, actual, 1);
                assertClose(expected, actual, 1e-12, "dsymv " + uplo);
            }
        }
    }

    @Test
    void dgesddMatchesJavaForEveryJobUsed() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(5);
            // "S" (ASHOrthogonalizer), "O" on a tall matrix and "A" on a wide one (ASHTraining).
            checkDgesdd(linearAlgebra, "S", 9, 6, random);
            checkDgesdd(linearAlgebra, "S", 5, 8, random);
            checkDgesdd(linearAlgebra, "O", 10, 4, random);
            checkDgesdd(linearAlgebra, "A", 4, 7, random);
        }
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
        linearAlgebra.dgesdd(job, m, n, a, m, s, u, ldu, vt, ldvt, query, -1, iwork, info);
        assertEquals(0, info.val, "workspace query");
        double[] work = new double[(int) query[0]];
        linearAlgebra.dgesdd(job, m, n, a, m, s, u, ldu, vt, ldvt, work, work.length, iwork, info);
        assertEquals(0, info.val, "decomposition");
        if (factors != null) {
            factors[0] = u;
            factors[1] = vt;
        }
        return s;
    }

    @Test
    void sgesddMatchesJava() {
        for (var linearAlgebra : bothPaths()) {
            var random = new Random(6);
            int m = 9, n = 6, rank = 6;
            float[] input = floats(random, m * n);
            float[][] results = new float[2][];
            LinearAlgebra[] implementations = {JAVA, linearAlgebra};
            for (int r = 0; r < 2; r++) {
                float[] s = new float[rank], u = new float[m * rank], vt = new float[rank * n], query = new float[1];
                int[] iwork = new int[8 * rank];
                var info = new intW(0);
                implementations[r].sgesdd("S", m, n, input.clone(), m, s, u, m, vt, rank, query, -1, iwork, info);
                assertEquals(0, info.val);
                float[] work = new float[(int) query[0]];
                implementations[r].sgesdd("S", m, n, input.clone(), m, s, u, m, vt, rank, work, work.length, iwork, info);
                assertEquals(0, info.val);
                results[r] = s;
            }
            assertClose(results[0], results[1], 1e-5f, "sgesdd singular values");
        }
    }

    @Test
    void dsyevdMatchesJava() {
        for (var linearAlgebra : bothPaths()) {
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
    }

    /**
     * A thread in a long decomposition is in native code, through JNI (arrays pinned, as with netlib's connector) or
     * an ordinary FFM downcall, so a safepoint requested meanwhile, here a thread dump, completes at once. A critical
     * downcall would hold that safepoint, and every thread stopped for it, until the decomposition returned. (With
     * arrays pinned, a garbage collection may still wait for the call on collectors that cannot pin regions, as with
     * the connector; a thread dump does not depend on the collector.)
     */
    @Test
    void longCallsDoNotHoldUpSafepoints() throws Exception {
        for (var linearAlgebra : bothPaths()) {
            assertSafepointsProceed(linearAlgebra);
        }
    }

    private static void assertSafepointsProceed(LinearAlgebra linearAlgebra) throws Exception {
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
        assertTrue(returned.get() - dumped > callNanos / 4, linearAlgebra.description() + ": a thread dump requested"
                + " during a " + callNanos / 1_000_000 + " ms decomposition ended "
                + (returned.get() - dumped) / 1_000_000 + " ms before the decomposition returned");
    }

    private static double[] eigen(LinearAlgebra linearAlgebra, String uplo, int n, double[] a) {
        double[] w = new double[n], query = new double[1];
        int[] iquery = new int[1];
        var info = new intW(0);
        linearAlgebra.dsyevd("V", uplo, n, a, n, w, query, -1, iquery, -1, info);
        assertEquals(0, info.val, "workspace query");
        double[] work = new double[(int) query[0]];
        int[] iwork = new int[iquery[0]];
        linearAlgebra.dsyevd("V", uplo, n, a, n, w, work, work.length, iwork, iwork.length, info);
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
}
