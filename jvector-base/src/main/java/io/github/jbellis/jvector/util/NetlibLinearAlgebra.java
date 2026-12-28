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

import dev.ludovic.netlib.blas.BLAS;
import dev.ludovic.netlib.blas.JavaBLAS;
import dev.ludovic.netlib.blas.NativeBLAS;
import dev.ludovic.netlib.lapack.JavaLAPACK;
import dev.ludovic.netlib.lapack.LAPACK;
import dev.ludovic.netlib.lapack.NativeLAPACK;
import org.netlib.util.intW;

import java.util.logging.Logger;

/** {@link LinearAlgebra} through netlib's interfaces, and the per-JVM choice of implementation. */
final class NetlibLinearAlgebra implements LinearAlgebra {
    private static final Logger LOG = Logger.getLogger(LinearAlgebra.class.getName());
    // Present only on Java 22 and later (jvector-native); calls the system libraries through FFM.
    private static final String NATIVE = "io.github.jbellis.jvector.vector.NativeLinearAlgebra";

    private final BLAS blas;
    private final LAPACK lapack;

    NetlibLinearAlgebra(BLAS blas, LAPACK lapack) {
        this.blas = blas;
        this.lapack = lapack;
    }

    static final class Holder {
        static final LinearAlgebra INSTANCE = choose();
    }

    /**
     * netlib's JNI connector when both its BLAS and LAPACK load: it passes Java arrays to the system
     * libraries in place. Otherwise jvector-native's implementation when it provides one, which reaches
     * the same libraries through FFM where the connector's prebuilt binary cannot load (it needs
     * glibc 2.34); it returns null when native access is denied, and netlib's pure-Java implementation when the system
     * libraries are missing. Otherwise netlib chooses, as before. A native library is used only if it
     * passes {@link LinearAlgebraSelfCheck}; one that does not is replaced by netlib's pure-Java
     * implementation.
     */
    private static LinearAlgebra choose() {
        LinearAlgebra chosen = connector();
        boolean library = chosen != null;
        if (chosen == null) {
            try {
                chosen = (LinearAlgebra) Class.forName(NATIVE).getMethod("create").invoke(null);
                library = chosen != null && chosen.getClass().getName().equals(NATIVE);
            } catch (ClassNotFoundException e) {
                // Before Java 22, or without jvector-native on the class path.
            } catch (ReflectiveOperationException | LinkageError e) {
                LOG.warning("Native BLAS and LAPACK through FFM are unavailable: " + e);
            }
        }
        if (library) {
            long start = System.nanoTime();
            String failure = LinearAlgebraSelfCheck.failure(chosen);
            LOG.fine("BLAS self-check of " + chosen.description() + " took "
                    + (System.nanoTime() - start) / 1_000_000 + " ms");
            if (failure != null) {
                LOG.warning("ASH training will not use " + chosen.description() + ": a multithreaded matrix product "
                        + "returned a wrong result in JVector's self-check (" + failure + "). Using netlib's "
                        + "pure-Java implementation, which is slower. OpenBLAS 0.3.8, as Ubuntu 20.04 ships it, has "
                        + "been seen to do this; a newer OpenBLAS, or MKL, avoids it.");
                chosen = new NetlibLinearAlgebra(JavaBLAS.getInstance(), JavaLAPACK.getInstance());
            }
        }
        if (chosen == null) {
            chosen = new NetlibLinearAlgebra(BLAS.getInstance(), LAPACK.getInstance());
        }
        LOG.info("ASH training uses BLAS and LAPACK through " + chosen.description());
        return chosen;
    }

    /** netlib's JNI connector for both BLAS and LAPACK, or null when either one does not load. */
    static LinearAlgebra connector() {
        try {
            return new NetlibLinearAlgebra(NativeBLAS.getInstance(), NativeLAPACK.getInstance());
        } catch (RuntimeException | LinkageError e) {
            return null;
        }
    }

    @Override
    public String description() {
        return "netlib (" + blas.getClass().getSimpleName() + ", " + lapack.getClass().getSimpleName() + ")";
    }

    /** Buffers backed by Java arrays, which netlib takes as they are. */
    @Override
    public Buffers buffers() {
        return ArrayBuffers.INSTANCE;
    }

    @Override
    public void dgemm(String transa, String transb, int m, int n, int k, double alpha, Doubles a, int lda,
                      Doubles b, int ldb, double beta, Doubles c, int ldc) {
        blas.dgemm(transa, transb, m, n, k, alpha, array(a), lda, array(b), ldb, beta, array(c), ldc);
    }

    @Override
    public void sgemm(String transa, String transb, int m, int n, int k, float alpha, Floats a, int lda,
                      Floats b, int ldb, float beta, Floats c, int ldc) {
        blas.sgemm(transa, transb, m, n, k, alpha, array(a), lda, array(b), ldb, beta, array(c), ldc);
    }

    @Override
    public void dsyrk(String uplo, String trans, int n, int k, double alpha, Doubles a, int lda,
                      double beta, Doubles c, int ldc) {
        blas.dsyrk(uplo, trans, n, k, alpha, array(a), lda, beta, array(c), ldc);
    }

    @Override
    public void dsymv(String uplo, int n, double alpha, Doubles a, int lda, Doubles x, int incx,
                      double beta, Doubles y, int incy) {
        blas.dsymv(uplo, n, alpha, array(a), lda, array(x), incx, beta, array(y), incy);
    }

    @Override
    public void dgesdd(String jobz, int m, int n, Doubles a, int lda, Doubles s, Doubles u, int ldu,
                       Doubles vt, int ldvt, Doubles work, int lwork, Ints iwork, intW info) {
        lapack.dgesdd(jobz, m, n, array(a), lda, array(s), array(u), ldu, array(vt), ldvt, array(work), lwork,
                array(iwork), info);
    }

    @Override
    public void sgesdd(String jobz, int m, int n, Floats a, int lda, Floats s, Floats u, int ldu,
                       Floats vt, int ldvt, Floats work, int lwork, Ints iwork, intW info) {
        lapack.sgesdd(jobz, m, n, array(a), lda, array(s), array(u), ldu, array(vt), ldvt, array(work), lwork,
                array(iwork), info);
    }

    @Override
    public void dsyevd(String jobz, String uplo, int n, Doubles a, int lda, Doubles w, Doubles work,
                       int lwork, Ints iwork, int liwork, intW info) {
        lapack.dsyevd(jobz, uplo, n, array(a), lda, array(w), array(work), lwork, array(iwork), liwork, info);
    }

    private static double[] array(Doubles buffer) {
        if (buffer instanceof ArrayDoubles) return ((ArrayDoubles) buffer).array;
        throw foreign(buffer);
    }

    private static float[] array(Floats buffer) {
        if (buffer instanceof ArrayFloats) return ((ArrayFloats) buffer).array;
        throw foreign(buffer);
    }

    private static int[] array(Ints buffer) {
        if (buffer instanceof ArrayInts) return ((ArrayInts) buffer).array;
        throw foreign(buffer);
    }

    private static IllegalArgumentException foreign(Object buffer) {
        return new IllegalArgumentException("Not a buffer of netlib's LinearAlgebra: "
                + (buffer == null ? "null" : buffer.getClass().getName()));
    }

    /** Arrays need no freeing, so one stateless set serves every caller. */
    private static final class ArrayBuffers implements Buffers {
        static final ArrayBuffers INSTANCE = new ArrayBuffers();

        @Override
        public Doubles doubles(int length) {
            return new ArrayDoubles(new double[length]);
        }

        @Override
        public Floats floats(int length) {
            return new ArrayFloats(new float[length]);
        }

        @Override
        public Ints ints(int length) {
            return new ArrayInts(new int[length]);
        }

        @Override
        public void close() {
        }
    }

    private static final class ArrayDoubles implements Doubles {
        final double[] array;

        ArrayDoubles(double[] array) {
            this.array = array;
        }

        @Override
        public int length() {
            return array.length;
        }

        @Override
        public double get(int index) {
            return array[index];
        }

        @Override
        public void set(int index, double value) {
            array[index] = value;
        }

        @Override
        public void get(int index, double[] destination, int offset, int count) {
            System.arraycopy(array, index, destination, offset, count);
        }

        @Override
        public void set(int index, double[] source, int offset, int count) {
            System.arraycopy(source, offset, array, index, count);
        }
    }

    private static final class ArrayFloats implements Floats {
        final float[] array;

        ArrayFloats(float[] array) {
            this.array = array;
        }

        @Override
        public int length() {
            return array.length;
        }

        @Override
        public float get(int index) {
            return array[index];
        }

        @Override
        public void set(int index, float value) {
            array[index] = value;
        }
    }

    private static final class ArrayInts implements Ints {
        final int[] array;

        ArrayInts(int[] array) {
            this.array = array;
        }

        @Override
        public int length() {
            return array.length;
        }

        @Override
        public int get(int index) {
            return array[index];
        }

        @Override
        public void set(int index, int value) {
            array[index] = value;
        }
    }
}
