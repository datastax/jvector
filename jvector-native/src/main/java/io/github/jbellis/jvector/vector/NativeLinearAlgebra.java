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
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/**
 * Calls the system BLAS and LAPACK through FFM: the same Fortran entry points in the same libraries
 * that netlib's JNI connector calls, without the connector, whose prebuilt binary needs a newer glibc
 * than some supported distributions provide.
 *
 * <p>Like the connector, every argument is passed by reference and Java arrays are passed in place:
 * a critical downcall with heap access pins them for the call, as JNI's
 * {@code GetPrimitiveArrayCritical} does. Unlike the connector, each option letter is followed by
 * its hidden length, which gfortran's calling convention requires. Scalars travel in one-element
 * arrays, so no call allocates native memory.</p>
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

    /** A void Fortran routine taking {@code references} pointers followed by {@code letters} hidden lengths. */
    private static MethodHandle downcall(SymbolLookup library, String routine, int references, int letters) {
        var symbol = library.find(routine).orElseThrow(() -> new IllegalArgumentException("no " + routine));
        var arguments = new MemoryLayout[references + letters];
        Arrays.fill(arguments, 0, references, ADDRESS);
        Arrays.fill(arguments, references, arguments.length, JAVA_LONG);
        return Linker.nativeLinker().downcallHandle(symbol, FunctionDescriptor.ofVoid(arguments),
                Linker.Option.critical(true));
    }

    @Override
    public String description() {
        return description;
    }

    @Override
    public void dgemm(String transa, String transb, int m, int n, int k, double alpha, double[] a, int lda,
                      double[] b, int ldb, double beta, double[] c, int ldc) {
        try {
            dgemm.invokeExact(letter(transa), letter(transb), of(m), of(n), of(k), of(alpha), MemorySegment.ofArray(a),
                    of(lda), MemorySegment.ofArray(b), of(ldb), of(beta), MemorySegment.ofArray(c), of(ldc),
                    LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("dgemm", t);
        }
    }

    @Override
    public void sgemm(String transa, String transb, int m, int n, int k, float alpha, float[] a, int lda,
                      float[] b, int ldb, float beta, float[] c, int ldc) {
        try {
            sgemm.invokeExact(letter(transa), letter(transb), of(m), of(n), of(k), of(alpha), MemorySegment.ofArray(a),
                    of(lda), MemorySegment.ofArray(b), of(ldb), of(beta), MemorySegment.ofArray(c), of(ldc),
                    LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("sgemm", t);
        }
    }

    @Override
    public void dsyrk(String uplo, String trans, int n, int k, double alpha, double[] a, int lda,
                      double beta, double[] c, int ldc) {
        try {
            dsyrk.invokeExact(letter(uplo), letter(trans), of(n), of(k), of(alpha), MemorySegment.ofArray(a), of(lda),
                    of(beta), MemorySegment.ofArray(c), of(ldc), LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("dsyrk", t);
        }
    }

    @Override
    public void dsymv(String uplo, int n, double alpha, double[] a, int lda, double[] x, int incx,
                      double beta, double[] y, int incy) {
        try {
            dsymv.invokeExact(letter(uplo), of(n), of(alpha), MemorySegment.ofArray(a), of(lda),
                    MemorySegment.ofArray(x), of(incx), of(beta), MemorySegment.ofArray(y), of(incy), LETTER);
        } catch (Throwable t) {
            throw failed("dsymv", t);
        }
    }

    @Override
    public void dgesdd(String jobz, int m, int n, double[] a, int lda, double[] s, double[] u, int ldu,
                       double[] vt, int ldvt, double[] work, int lwork, int[] iwork, intW info) {
        int[] status = {info.val};
        try {
            dgesdd.invokeExact(letter(jobz), of(m), of(n), MemorySegment.ofArray(a), of(lda), MemorySegment.ofArray(s),
                    MemorySegment.ofArray(u), of(ldu), MemorySegment.ofArray(vt), of(ldvt), MemorySegment.ofArray(work),
                    of(lwork), MemorySegment.ofArray(iwork), MemorySegment.ofArray(status), LETTER);
        } catch (Throwable t) {
            throw failed("dgesdd", t);
        }
        info.val = status[0];
    }

    @Override
    public void sgesdd(String jobz, int m, int n, float[] a, int lda, float[] s, float[] u, int ldu,
                       float[] vt, int ldvt, float[] work, int lwork, int[] iwork, intW info) {
        int[] status = {info.val};
        try {
            sgesdd.invokeExact(letter(jobz), of(m), of(n), MemorySegment.ofArray(a), of(lda), MemorySegment.ofArray(s),
                    MemorySegment.ofArray(u), of(ldu), MemorySegment.ofArray(vt), of(ldvt), MemorySegment.ofArray(work),
                    of(lwork), MemorySegment.ofArray(iwork), MemorySegment.ofArray(status), LETTER);
        } catch (Throwable t) {
            throw failed("sgesdd", t);
        }
        info.val = status[0];
    }

    @Override
    public void dsyevd(String jobz, String uplo, int n, double[] a, int lda, double[] w, double[] work,
                       int lwork, int[] iwork, int liwork, intW info) {
        int[] status = {info.val};
        try {
            dsyevd.invokeExact(letter(jobz), letter(uplo), of(n), MemorySegment.ofArray(a), of(lda),
                    MemorySegment.ofArray(w), MemorySegment.ofArray(work), of(lwork), MemorySegment.ofArray(iwork),
                    of(liwork), MemorySegment.ofArray(status), LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("dsyevd", t);
        }
        info.val = status[0];
    }

    /** A Fortran option letter: one character, no terminator; its length is passed separately. */
    private static MemorySegment letter(String option) {
        if (option.length() != 1) throw new IllegalArgumentException("Expected one option letter, got \"" + option + "\"");
        return MemorySegment.ofArray(new byte[] {(byte) option.charAt(0)});
    }

    private static MemorySegment of(int value) {
        return MemorySegment.ofArray(new int[] {value});
    }

    private static MemorySegment of(double value) {
        return MemorySegment.ofArray(new double[] {value});
    }

    private static MemorySegment of(float value) {
        return MemorySegment.ofArray(new float[] {value});
    }

    private static RuntimeException failed(String routine, Throwable t) {
        if (t instanceof RuntimeException e) return e;
        if (t instanceof Error e) throw e;
        return new IllegalStateException("Native " + routine + " failed", t);
    }
}
