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

import io.github.jbellis.jvector.annotations.Experimental;
import dev.ludovic.netlib.blas.BLAS;
import dev.ludovic.netlib.lapack.LAPACK;
import org.netlib.util.intW;

/**
 * The BLAS and LAPACK routines that ASH training uses, with netlib's argument conventions: column-major
 * matrices, Fortran option letters as strings, and LAPACK status in {@code info}. Matrices, vectors and
 * workspaces are {@link Buffers buffers} allocated by the same implementation, so each implementation
 * passes them to the library in place: netlib's as Java arrays, the FFM one as native memory.
 *
 * <p>JVector calls the system BLAS and LAPACK through netlib's JNI connector wherever it loads. The
 * connector's prebuilt binary needs glibc 2.34, so it does not load on distributions such as Ubuntu
 * 20.04 and 22.04; there, on Java 22 and later with jvector-native on the class path, JVector calls the
 * same libraries ({@code libblas.so.3} and {@code liblapack.so.3}, or the libraries named by netlib's
 * {@code dev.ludovic.netlib.blas.nativeLib}/{@code nativeLibPath} and
 * {@code dev.ludovic.netlib.lapack.nativeLib}/{@code nativeLibPath} properties) through the Foreign
 * Function and Memory API, and uses netlib's pure-Java implementation when they cannot be loaded. As
 * with the native vectorization provider, {@code --enable-native-access} only silences the JVM's
 * warning. Otherwise, as on older Java versions, {@link BLAS#getInstance()} and
 * {@link LAPACK#getInstance()} decide.</p>
 *
 * <p>This interface exists for JVector's own use; it is not a general linear-algebra API.</p>
 */
@Experimental
public interface LinearAlgebra {
    /** The implementation JVector uses, chosen once per JVM. */
    static LinearAlgebra getInstance() {
        return NetlibLinearAlgebra.Holder.INSTANCE;
    }

    /** Adapts netlib's interfaces. */
    static LinearAlgebra netlib(BLAS blas, LAPACK lapack) {
        return new NetlibLinearAlgebra(blas, lapack);
    }

    /** Which libraries this implementation calls, for diagnostics. */
    String description();

    /**
     * A new set of buffers for this implementation's routines. Buffers are passed only to the implementation
     * that allocated them, and are valid until their set is closed. A set may be used from several threads,
     * but not closed while a buffer is in use.
     */
    Buffers buffers();

    /** {@code C = alpha * op(A) * op(B) + beta * C}, double precision. */
    void dgemm(String transa, String transb, int m, int n, int k, double alpha, Doubles a, int lda,
               Doubles b, int ldb, double beta, Doubles c, int ldc);

    /** {@code C = alpha * op(A) * op(B) + beta * C}, single precision. */
    void sgemm(String transa, String transb, int m, int n, int k, float alpha, Floats a, int lda,
               Floats b, int ldb, float beta, Floats c, int ldc);

    /** {@code C = alpha * op(A) * op(A)^T + beta * C} for symmetric {@code C}, double precision. */
    void dsyrk(String uplo, String trans, int n, int k, double alpha, Doubles a, int lda,
               double beta, Doubles c, int ldc);

    /** {@code y = alpha * A * x + beta * y} for symmetric {@code A}, double precision. */
    void dsymv(String uplo, int n, double alpha, Doubles a, int lda, Doubles x, int incx,
               double beta, Doubles y, int incy);

    /** Divide-and-conquer singular value decomposition, double precision. */
    void dgesdd(String jobz, int m, int n, Doubles a, int lda, Doubles s, Doubles u, int ldu,
                Doubles vt, int ldvt, Doubles work, int lwork, Ints iwork, intW info);

    /** Divide-and-conquer singular value decomposition, single precision. */
    void sgesdd(String jobz, int m, int n, Floats a, int lda, Floats s, Floats u, int ldu,
                Floats vt, int ldvt, Floats work, int lwork, Ints iwork, intW info);

    /** Divide-and-conquer eigendecomposition of a symmetric matrix, double precision. */
    void dsyevd(String jobz, String uplo, int n, Doubles a, int lda, Doubles w, Doubles work,
                int lwork, Ints iwork, int liwork, intW info);

    /**
     * Buffers that are freed together, when the set is closed. New buffers are zero-filled. Training keeps its
     * matrices in buffers for their whole lifetime, so no routine call copies them.
     */
    interface Buffers extends AutoCloseable {
        Doubles doubles(int length);

        Floats floats(int length);

        Ints ints(int length);

        /** A buffer holding a copy of {@code values}. */
        default Doubles doubles(double[] values) {
            Doubles buffer = doubles(values.length);
            buffer.set(0, values, 0, values.length);
            return buffer;
        }

        /** Frees every buffer of this set. Closing again has no effect. */
        @Override
        void close();
    }

    /** A double-precision buffer. */
    interface Doubles {
        int length();

        double get(int index);

        void set(int index, double value);

        /** Copies {@code count} values starting at {@code index} into {@code destination}. */
        void get(int index, double[] destination, int offset, int count);

        /** Copies {@code count} values from {@code source} into this buffer, starting at {@code index}. */
        void set(int index, double[] source, int offset, int count);

        /** A copy of the whole buffer. */
        default double[] toArray() {
            double[] values = new double[length()];
            get(0, values, 0, values.length);
            return values;
        }
    }

    /** A single-precision buffer. */
    interface Floats {
        int length();

        float get(int index);

        void set(int index, float value);

        /** A copy of the whole buffer. */
        default float[] toArray() {
            float[] values = new float[length()];
            for (int i = 0; i < values.length; i++) values[i] = get(i);
            return values;
        }
    }

    /** An integer buffer, for LAPACK's integer workspaces. */
    interface Ints {
        int length();

        int get(int index);

        void set(int index, int value);
    }
}
