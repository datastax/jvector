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
 * Calls the system BLAS and LAPACK: the same Fortran entry points in the same libraries that netlib's
 * JNI connector calls, without the connector, whose prebuilt binary needs a newer glibc (2.34) than
 * some supported distributions provide. {@link LinearAlgebra#getInstance()} uses it only where the
 * connector does not load. The libraries are opened and the routines found through FFM, which needs no
 * particular glibc.
 *
 * <p>Where libjvector loads, the routines are called through its JNI entry points ({@link NativeBlasJni}),
 * as the connector calls them: each Java array is pinned with {@code GetPrimitiveArrayCritical} and passed
 * in place, with no copy, while the thread stays in native code, so safepoints do not wait for the call.
 * FFM has no equivalent: it passes Java arrays in place only in a critical downcall, which keeps the
 * thread in Java and holds up every safepoint, and every thread stopped for one, until the routine
 * returns, which for a large product or decomposition takes seconds.</p>
 *
 * <p>Where libjvector does not load (an unsupported platform, or a library from an older JVector release),
 * the routines are called through ordinary FFM downcalls, which take native memory: each call copies the
 * arrays the routine reads into a confined arena and copies back the ones it writes. Arrays a routine
 * only writes, workspaces, C and y when beta is 0, and every matrix in a workspace query are allocated
 * without being copied. The copies run on the calling thread while the library computes on all of its
 * threads: measured on 48 cores with OpenBLAS, ASH training took 1.7-2.1x as long as with the arrays
 * passed in place, and peak native memory rose from about 40 MB to as much as 2.3 GB.</p>
 *
 * <p>Unlike the connector, each option letter is followed by its hidden length, which gfortran's
 * calling convention requires.</p>
 */
public final class NativeLinearAlgebra implements LinearAlgebra {
    private static final Logger LOG = Logger.getLogger(LinearAlgebra.class.getName());
    private static final long LETTER = 1L;   // hidden length of a one-letter option

    private static final String[] ROUTINES = {"dgemm_", "sgemm_", "dsyrk_", "dsymv_", "dgesdd_", "sgesdd_", "dsyevd_"};

    private final String description;
    // Through libjvector's JNI entry points, with the Java arrays in place; otherwise through FFM, with copies.
    private final boolean jni;
    // The routines' addresses, for the JNI entry points, in ROUTINES order.
    private final long dgemmAt, sgemmAt, dsyrkAt, dsymvAt, dgesddAt, sgesddAt, dsyevdAt;
    private final MethodHandle dgemm, sgemm, dsyrk, dsymv, dgesdd, sgesdd, dsyevd;

    private NativeLinearAlgebra(String description, boolean jni, MemorySegment[] symbols, MethodHandle[] handles) {
        this.description = description;
        this.jni = jni;
        dgemmAt = symbols[0].address();
        sgemmAt = symbols[1].address();
        dsyrkAt = symbols[2].address();
        dsymvAt = symbols[3].address();
        dgesddAt = symbols[4].address();
        sgesddAt = symbols[5].address();
        dsyevdAt = symbols[6].address();
        dgemm = handles[0];
        sgemm = handles[1];
        dsyrk = handles[2];
        dsymv = handles[3];
        dgesdd = handles[4];
        sgesdd = handles[5];
        dsyevd = handles[6];
    }

    /**
     * The implementation for {@link LinearAlgebra#getInstance()} where netlib's connector does not
     * load: this class when the libraries and all seven routines are found, netlib's pure-Java
     * implementation when they are not, and null when native access is denied, which leaves the
     * choice to netlib. Like the native vectorization
     * provider, it does not need {@code --enable-native-access}: without it the JVM allows the calls
     * and prints its native-access warning.
     */
    public static LinearAlgebra create() {
        return create(blasLibrary(), lapackLibrary());
    }

    static LinearAlgebra create(String blasLibrary, String lapackLibrary) {
        return create(blasLibrary, lapackLibrary, NativeBlasJni.available());
    }

    /**
     * As {@link #create()}, calling through libjvector's JNI entry points when {@code jni} is set and libjvector
     * provides them, else through FFM.
     */
    static LinearAlgebra create(String blasLibrary, String lapackLibrary, boolean jni) {
        jni = jni && NativeBlasJni.available(); // loads libjvector, which binds the entry points
        try {
            var blas = SymbolLookup.libraryLookup(blasLibrary, Arena.global());
            var lapack = SymbolLookup.libraryLookup(lapackLibrary, Arena.global());
            var symbols = new MemorySegment[ROUTINES.length];
            for (int i = 0; i < ROUTINES.length; i++) {
                String routine = ROUTINES[i];
                symbols[i] = (i < 4 ? blas : lapack).find(routine)
                        .orElseThrow(() -> new IllegalArgumentException("no " + routine));
            }
            var handles = new MethodHandle[] {
                    downcall(symbols[0], 13, 2),
                    downcall(symbols[1], 13, 2),
                    downcall(symbols[2], 10, 2),
                    downcall(symbols[3], 10, 1),
                    downcall(symbols[4], 14, 1),
                    downcall(symbols[5], 14, 1),
                    downcall(symbols[6], 11, 2),
            };
            String name = blasLibrary.equals(lapackLibrary) ? blasLibrary : blasLibrary + " and " + lapackLibrary;
            return new NativeLinearAlgebra((jni ? "libjvector JNI (" : "FFM (") + name + ")", jni, symbols, handles);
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
    private static MethodHandle downcall(MemorySegment symbol, int references, int letters) {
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
        if (jni) {
            NativeBlasJni.dgemm(dgemmAt, letter(transa), letter(transb), m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            return;
        }
        try (var arena = Arena.ofConfined()) {
            var cs = beta == 0 ? uncopied(arena, c) : in(arena, c); // BLAS does not read C when beta is 0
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
        if (jni) {
            NativeBlasJni.sgemm(sgemmAt, letter(transa), letter(transb), m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            return;
        }
        try (var arena = Arena.ofConfined()) {
            var cs = beta == 0 ? uncopied(arena, c) : in(arena, c); // BLAS does not read C when beta is 0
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
        if (jni) {
            NativeBlasJni.dsyrk(dsyrkAt, letter(uplo), letter(trans), n, k, alpha, a, lda, beta, c, ldc);
            return;
        }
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
        if (jni) {
            NativeBlasJni.dsymv(dsymvAt, letter(uplo), n, alpha, a, lda, x, incx, beta, y, incy);
            return;
        }
        try (var arena = Arena.ofConfined()) {
            var ys = beta == 0 ? uncopied(arena, y) : in(arena, y); // BLAS does not read y when beta is 0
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
        if (jni) {
            info.val = NativeBlasJni.dgesdd(dgesddAt, letter(jobz), m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork);
            return;
        }
        try (var arena = Arena.ofConfined()) {
            // A workspace query reads no matrix, so it gets placeholders. Otherwise S, U and VT are outputs only, and
            // A comes back only when JOBZ = 'O' stores U or VT in it; for other jobs LAPACK leaves it undefined.
            boolean query = lwork == -1;
            MemorySegment as = query ? placeholder(arena) : in(arena, a);
            MemorySegment ss = query ? placeholder(arena) : uncopied(arena, s);
            MemorySegment us = query ? placeholder(arena) : uncopied(arena, u);
            MemorySegment vts = query ? placeholder(arena) : uncopied(arena, vt);
            MemorySegment iworks = query ? placeholder(arena) : uncopied(arena, iwork);
            MemorySegment works = uncopied(arena, work), status = of(arena, info.val);
            dgesdd.invokeExact(letter(arena, jobz), of(arena, m), of(arena, n), as, of(arena, lda), ss, us,
                    of(arena, ldu), vts, of(arena, ldvt), works, of(arena, lwork), iworks, status,
                    LETTER);
            info.val = status.get(JAVA_INT, 0);
            first(works, work);
            if (!query) {
                if (jobz.equals("O")) out(as, a);
                out(ss, s);
                out(us, u);
                out(vts, vt);
            }
        } catch (Throwable t) {
            throw failed("dgesdd", t);
        }
    }

    @Override
    public void sgesdd(String jobz, int m, int n, float[] a, int lda, float[] s, float[] u, int ldu,
                       float[] vt, int ldvt, float[] work, int lwork, int[] iwork, intW info) {
        if (jni) {
            info.val = NativeBlasJni.sgesdd(sgesddAt, letter(jobz), m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork);
            return;
        }
        try (var arena = Arena.ofConfined()) {
            // A workspace query reads no matrix, so it gets placeholders. Otherwise S, U and VT are outputs only, and
            // A comes back only when JOBZ = 'O' stores U or VT in it; for other jobs LAPACK leaves it undefined.
            boolean query = lwork == -1;
            MemorySegment as = query ? placeholder(arena) : in(arena, a);
            MemorySegment ss = query ? placeholder(arena) : uncopied(arena, s);
            MemorySegment us = query ? placeholder(arena) : uncopied(arena, u);
            MemorySegment vts = query ? placeholder(arena) : uncopied(arena, vt);
            MemorySegment iworks = query ? placeholder(arena) : uncopied(arena, iwork);
            MemorySegment works = uncopied(arena, work), status = of(arena, info.val);
            sgesdd.invokeExact(letter(arena, jobz), of(arena, m), of(arena, n), as, of(arena, lda), ss, us,
                    of(arena, ldu), vts, of(arena, ldvt), works, of(arena, lwork), iworks, status,
                    LETTER);
            info.val = status.get(JAVA_INT, 0);
            first(works, work);
            if (!query) {
                if (jobz.equals("O")) out(as, a);
                out(ss, s);
                out(us, u);
                out(vts, vt);
            }
        } catch (Throwable t) {
            throw failed("sgesdd", t);
        }
    }

    @Override
    public void dsyevd(String jobz, String uplo, int n, double[] a, int lda, double[] w, double[] work,
                       int lwork, int[] iwork, int liwork, intW info) {
        if (jni) {
            info.val = NativeBlasJni.dsyevd(dsyevdAt, letter(jobz), letter(uplo), n, a, lda, w, work, lwork, iwork, liwork);
            return;
        }
        try (var arena = Arena.ofConfined()) {
            // A workspace query reads no matrix, so it gets placeholders. Otherwise W is an output only, and A, read
            // and overwritten, comes back holding the eigenvectors.
            boolean query = lwork == -1 || liwork == -1;
            MemorySegment as = query ? placeholder(arena) : in(arena, a);
            MemorySegment ws = query ? placeholder(arena) : uncopied(arena, w);
            MemorySegment works = uncopied(arena, work), iworks = uncopied(arena, iwork), status = of(arena, info.val);
            dsyevd.invokeExact(letter(arena, jobz), letter(arena, uplo), of(arena, n), as, of(arena, lda), ws, works,
                    of(arena, lwork), iworks, of(arena, liwork), status, LETTER, LETTER);
            info.val = status.get(JAVA_INT, 0);
            if (!query) {
                out(as, a);
                out(ws, w);
            }
            first(works, work);
            first(iworks, iwork);
        } catch (Throwable t) {
            throw failed("dsyevd", t);
        }
    }

    /** A Fortran option letter: one character, no terminator; its length is passed separately. */
    private static byte letter(String option) {
        if (option.length() != 1) throw new IllegalArgumentException("Expected one option letter, got \"" + option + "\"");
        return (byte) option.charAt(0);
    }

    private static MemorySegment letter(Arena arena, String option) {
        return arena.allocateFrom(JAVA_BYTE, letter(option));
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
     * Native room as large as the caller's array, not copied: for workspaces, which LAPACK does not read and
     * of which a workspace query sets only the first element, and for arrays a routine only writes.
     */
    private static MemorySegment uncopied(Arena arena, double[] array) {
        return arena.allocate(JAVA_DOUBLE, array.length);
    }

    private static MemorySegment uncopied(Arena arena, float[] array) {
        return arena.allocate(JAVA_FLOAT, array.length);
    }

    private static MemorySegment uncopied(Arena arena, int[] array) {
        return arena.allocate(JAVA_INT, array.length);
    }

    /** A valid pointer for a matrix a workspace query does not read, in place of a copy of the matrix. */
    private static MemorySegment placeholder(Arena arena) {
        return arena.allocate(JAVA_DOUBLE);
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
