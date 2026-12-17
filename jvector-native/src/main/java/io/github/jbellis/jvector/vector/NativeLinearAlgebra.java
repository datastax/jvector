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
import dev.ludovic.netlib.lapack.JavaLAPACK;
import io.github.jbellis.jvector.util.LinearAlgebra;
import org.netlib.util.intW;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.util.Arrays;
import java.util.logging.Logger;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/**
 * Calls the system BLAS and LAPACK through FFM: the same Fortran entry points in the same libraries
 * that netlib's JNI connector calls, without the connector, whose prebuilt binary needs a newer glibc
 * than some supported distributions provide.
 *
 * <p>Every argument is passed by reference, as Fortran expects, in native memory: each call copies
 * the arrays the routine reads into a confined arena and copies back the ones it writes. The downcalls
 * are therefore ordinary ones, during which the thread is in native code and safepoints, garbage
 * collection among them, do not wait for it. A critical downcall could pass the Java arrays in place,
 * but would hold up every safepoint, and every thread stopped for one, until the routine returned,
 * which for a large decomposition takes seconds. The copies are O(n²) against the routines' O(n³)
 * work; workspaces are allocated, not copied. Unlike the connector, each option letter is followed by
 * its hidden length, which gfortran's calling convention requires.</p>
 */
public final class NativeLinearAlgebra implements LinearAlgebra {
    private static final Logger LOG = Logger.getLogger(LinearAlgebra.class.getName());
    private static final long LETTER = 1L;   // hidden length of a one-letter option

    private final String description;
    private final MethodHandle dgemm, sgemm, dsyrk, dsymv, dgesdd, sgesdd, dsyevd;

    private NativeLinearAlgebra(String description, MethodHandle[] handles) {
        this.description = description;
        dgemm = handles[0];
        sgemm = handles[1];
        dsyrk = handles[2];
        dsymv = handles[3];
        dgesdd = handles[4];
        sgesdd = handles[5];
        dsyevd = handles[6];
    }

    /**
     * The implementation for {@link LinearAlgebra#getInstance()}: this class when the libraries and all
     * seven routines are found, netlib's pure-Java implementation when they are not, and null when
     * native access is denied, which leaves the choice to netlib. Like the native vectorization
     * provider, it does not need {@code --enable-native-access}: without it the JVM allows the calls
     * and prints its native-access warning.
     */
    public static LinearAlgebra create() {
        return create(blasLibrary(), lapackLibrary());
    }

    static LinearAlgebra create(String blasLibrary, String lapackLibrary) {
        try {
            var blas = SymbolLookup.libraryLookup(blasLibrary, Arena.global());
            var lapack = SymbolLookup.libraryLookup(lapackLibrary, Arena.global());
            var handles = new MethodHandle[] {
                    downcall(blas, "dgemm_", 13, 2),
                    downcall(blas, "sgemm_", 13, 2),
                    downcall(blas, "dsyrk_", 10, 2),
                    downcall(blas, "dsymv_", 10, 1),
                    downcall(lapack, "dgesdd_", 14, 1),
                    downcall(lapack, "sgesdd_", 14, 1),
                    downcall(lapack, "dsyevd_", 11, 2),
            };
            String name = blasLibrary.equals(lapackLibrary) ? blasLibrary : blasLibrary + " and " + lapackLibrary;
            return new NativeLinearAlgebra("FFM (" + name + ")", handles);
        } catch (IllegalCallerException e) {
            // Native access is denied (--illegal-native-access=deny, or a named module not granted it).
            LOG.fine("Native access is denied (" + e.getMessage() + "); BLAS and LAPACK go through netlib.");
            return null;
        } catch (IllegalArgumentException | UnsupportedOperationException e) {
            // libraryLookup throws IllegalArgumentException for a library it cannot load,
            // downcall for a missing routine. Either one sends all seven routines to Java: a model is
            // never trained with some routines native and others not.
            LOG.fine("System BLAS and LAPACK are unavailable (" + e.getMessage() + "); using netlib's Java implementation.");
            return LinearAlgebra.netlib(JavaBLAS.getInstance(), JavaLAPACK.getInstance());
        }
    }

    /** The library netlib would load for BLAS: its nativeLibPath property, else nativeLib, else libblas.so.3. */
    static String blasLibrary() {
        return library("blas");
    }

    /** The library netlib would load for LAPACK: its nativeLibPath property, else nativeLib, else liblapack.so.3. */
    static String lapackLibrary() {
        return library("lapack");
    }

    private static String library(String name) {
        String path = System.getProperty("dev.ludovic.netlib." + name + ".nativeLibPath");
        return path != null ? path : System.getProperty("dev.ludovic.netlib." + name + ".nativeLib", "lib" + name + ".so.3");
    }

    /**
     * A void Fortran routine taking {@code references} pointers followed by {@code letters} hidden lengths. Not
     * {@link Linker.Option#critical critical}: these routines are long, and a critical call holds up safepoints.
     */
    private static MethodHandle downcall(SymbolLookup library, String routine, int references, int letters) {
        var symbol = library.find(routine).orElseThrow(() -> new IllegalArgumentException("no " + routine));
        var arguments = new MemoryLayout[references + letters];
        Arrays.fill(arguments, 0, references, ADDRESS);
        Arrays.fill(arguments, references, arguments.length, JAVA_LONG);
        return Linker.nativeLinker().downcallHandle(symbol, FunctionDescriptor.ofVoid(arguments));
    }

    @Override
    public String description() {
        return description;
    }

    @Override
    public void dgemm(String transa, String transb, int m, int n, int k, double alpha, double[] a, int lda,
                      double[] b, int ldb, double beta, double[] c, int ldc) {
        try (var arena = Arena.ofConfined()) {
            var cs = in(arena, c);
            dgemm.invokeExact(letter(arena, transa), letter(arena, transb), of(arena, m), of(arena, n), of(arena, k),
                    of(arena, alpha), in(arena, a), of(arena, lda), in(arena, b), of(arena, ldb), of(arena, beta), cs,
                    of(arena, ldc), LETTER, LETTER);
            out(cs, c);
        } catch (Throwable t) {
            throw failed("dgemm", t);
        }
    }

    @Override
    public void sgemm(String transa, String transb, int m, int n, int k, float alpha, float[] a, int lda,
                      float[] b, int ldb, float beta, float[] c, int ldc) {
        try (var arena = Arena.ofConfined()) {
            var cs = in(arena, c);
            sgemm.invokeExact(letter(arena, transa), letter(arena, transb), of(arena, m), of(arena, n), of(arena, k),
                    of(arena, alpha), in(arena, a), of(arena, lda), in(arena, b), of(arena, ldb), of(arena, beta), cs,
                    of(arena, ldc), LETTER, LETTER);
            out(cs, c);
        } catch (Throwable t) {
            throw failed("sgemm", t);
        }
    }

    @Override
    public void dsyrk(String uplo, String trans, int n, int k, double alpha, double[] a, int lda,
                      double beta, double[] c, int ldc) {
        try (var arena = Arena.ofConfined()) {
            // C is copied in whatever beta is: the triangle the routine does not reference must come back unchanged.
            var cs = in(arena, c);
            dsyrk.invokeExact(letter(arena, uplo), letter(arena, trans), of(arena, n), of(arena, k), of(arena, alpha),
                    in(arena, a), of(arena, lda), of(arena, beta), cs, of(arena, ldc), LETTER, LETTER);
            out(cs, c);
        } catch (Throwable t) {
            throw failed("dsyrk", t);
        }
    }

    @Override
    public void dsymv(String uplo, int n, double alpha, double[] a, int lda, double[] x, int incx,
                      double beta, double[] y, int incy) {
        try (var arena = Arena.ofConfined()) {
            var ys = in(arena, y);
            dsymv.invokeExact(letter(arena, uplo), of(arena, n), of(arena, alpha), in(arena, a), of(arena, lda),
                    in(arena, x), of(arena, incx), of(arena, beta), ys, of(arena, incy), LETTER);
            out(ys, y);
        } catch (Throwable t) {
            throw failed("dsymv", t);
        }
    }

    @Override
    public void dgesdd(String jobz, int m, int n, double[] a, int lda, double[] s, double[] u, int ldu,
                       double[] vt, int ldvt, double[] work, int lwork, int[] iwork, intW info) {
        try (var arena = Arena.ofConfined()) {
            // Every matrix is copied both ways: the job decides which ones the routine writes, and A among them.
            MemorySegment as = in(arena, a), ss = in(arena, s), us = in(arena, u), vts = in(arena, vt);
            MemorySegment works = workspace(arena, work), status = of(arena, info.val);
            dgesdd.invokeExact(letter(arena, jobz), of(arena, m), of(arena, n), as, of(arena, lda), ss, us,
                    of(arena, ldu), vts, of(arena, ldvt), works, of(arena, lwork), workspace(arena, iwork), status,
                    LETTER);
            out(as, a);
            out(ss, s);
            out(us, u);
            out(vts, vt);
            first(works, work);
            info.val = status.get(JAVA_INT, 0);
        } catch (Throwable t) {
            throw failed("dgesdd", t);
        }
    }

    @Override
    public void sgesdd(String jobz, int m, int n, float[] a, int lda, float[] s, float[] u, int ldu,
                       float[] vt, int ldvt, float[] work, int lwork, int[] iwork, intW info) {
        try (var arena = Arena.ofConfined()) {
            MemorySegment as = in(arena, a), ss = in(arena, s), us = in(arena, u), vts = in(arena, vt);
            MemorySegment works = workspace(arena, work), status = of(arena, info.val);
            sgesdd.invokeExact(letter(arena, jobz), of(arena, m), of(arena, n), as, of(arena, lda), ss, us,
                    of(arena, ldu), vts, of(arena, ldvt), works, of(arena, lwork), workspace(arena, iwork), status,
                    LETTER);
            out(as, a);
            out(ss, s);
            out(us, u);
            out(vts, vt);
            first(works, work);
            info.val = status.get(JAVA_INT, 0);
        } catch (Throwable t) {
            throw failed("sgesdd", t);
        }
    }

    @Override
    public void dsyevd(String jobz, String uplo, int n, double[] a, int lda, double[] w, double[] work,
                       int lwork, int[] iwork, int liwork, intW info) {
        try (var arena = Arena.ofConfined()) {
            MemorySegment as = in(arena, a), ws = in(arena, w), works = workspace(arena, work);
            MemorySegment iworks = workspace(arena, iwork), status = of(arena, info.val);
            dsyevd.invokeExact(letter(arena, jobz), letter(arena, uplo), of(arena, n), as, of(arena, lda), ws, works,
                    of(arena, lwork), iworks, of(arena, liwork), status, LETTER, LETTER);
            out(as, a);
            out(ws, w);
            first(works, work);
            first(iworks, iwork);
            info.val = status.get(JAVA_INT, 0);
        } catch (Throwable t) {
            throw failed("dsyevd", t);
        }
    }

    /** A Fortran option letter: one character, no terminator; its length is passed separately. */
    private static MemorySegment letter(Arena arena, String option) {
        if (option.length() != 1) throw new IllegalArgumentException("Expected one option letter, got \"" + option + "\"");
        return arena.allocateFrom(JAVA_BYTE, (byte) option.charAt(0));
    }

    private static MemorySegment of(Arena arena, int value) {
        return arena.allocateFrom(JAVA_INT, value);
    }

    private static MemorySegment of(Arena arena, double value) {
        return arena.allocateFrom(JAVA_DOUBLE, value);
    }

    private static MemorySegment of(Arena arena, float value) {
        return arena.allocateFrom(JAVA_FLOAT, value);
    }

    /** A native copy of an array the routine reads. */
    private static MemorySegment in(Arena arena, double[] array) {
        return arena.allocateFrom(JAVA_DOUBLE, array);
    }

    private static MemorySegment in(Arena arena, float[] array) {
        return arena.allocateFrom(JAVA_FLOAT, array);
    }

    /** Copies what the routine wrote back into the array its copy was made from. */
    private static void out(MemorySegment segment, double[] array) {
        MemorySegment.copy(segment, JAVA_DOUBLE, 0, array, 0, array.length);
    }

    private static void out(MemorySegment segment, float[] array) {
        MemorySegment.copy(segment, JAVA_FLOAT, 0, array, 0, array.length);
    }

    /**
     * Native room for a workspace, as large as the caller's array and not copied: LAPACK does not read a
     * workspace, and returns in its first element only the optimal size, from a workspace query.
     */
    private static MemorySegment workspace(Arena arena, double[] array) {
        return arena.allocate(JAVA_DOUBLE, array.length);
    }

    private static MemorySegment workspace(Arena arena, float[] array) {
        return arena.allocate(JAVA_FLOAT, array.length);
    }

    private static MemorySegment workspace(Arena arena, int[] array) {
        return arena.allocate(JAVA_INT, array.length);
    }

    /** Copies a workspace's first element, the optimal size a workspace query returns. */
    private static void first(MemorySegment segment, double[] array) {
        if (array.length > 0) array[0] = segment.get(JAVA_DOUBLE, 0);
    }

    private static void first(MemorySegment segment, float[] array) {
        if (array.length > 0) array[0] = segment.get(JAVA_FLOAT, 0);
    }

    private static void first(MemorySegment segment, int[] array) {
        if (array.length > 0) array[0] = segment.get(JAVA_INT, 0);
    }

    private static RuntimeException failed(String routine, Throwable t) {
        if (t instanceof RuntimeException e) return e;
        if (t instanceof Error e) throw e;
        return new IllegalStateException("Native " + routine + " failed", t);
    }
}
