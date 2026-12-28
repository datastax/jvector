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
import java.util.concurrent.atomic.AtomicBoolean;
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
 * <p>Its {@link #buffers() buffers} are native memory, 64-byte aligned, from a shared arena per set, so
 * the routines are called through ordinary FFM downcalls with the caller's matrices in place: nothing is
 * copied, and the thread is in native code during the call, so safepoints do not wait for it. (FFM passes
 * Java arrays in place only in a critical downcall, which keeps the thread in Java and holds up every
 * safepoint until the routine returns.) Only the scalar arguments, option letters and LAPACK status are
 * passed through a few bytes of per-call memory.</p>
 *
 * <p>Unlike the connector, each option letter is followed by its hidden length, which gfortran's
 * calling convention requires.</p>
 */
public final class NativeLinearAlgebra implements LinearAlgebra {
    private static final Logger LOG = Logger.getLogger(LinearAlgebra.class.getName());
    private static final long LETTER = 1L;   // hidden length of a one-letter option
    // Cache-line alignment for matrices, as BLAS libraries prefer.
    private static final long ALIGNMENT = 64;

    private static final String[] ROUTINES = {"dgemm_", "sgemm_", "dsyrk_", "dsymv_", "dgesdd_", "sgesdd_", "dsyevd_"};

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
    public Buffers buffers() {
        return new SegmentBuffers();
    }

    @Override
    public void dgemm(String transa, String transb, int m, int n, int k, double alpha, Doubles a, int lda,
                      Doubles b, int ldb, double beta, Doubles c, int ldc) {
        try (var arena = Arena.ofConfined()) {
            dgemm.invokeExact(letter(arena, transa), letter(arena, transb), of(arena, m), of(arena, n), of(arena, k),
                    of(arena, alpha), segment(a), of(arena, lda), segment(b), of(arena, ldb), of(arena, beta),
                    segment(c), of(arena, ldc), LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("dgemm", t);
        }
    }

    @Override
    public void sgemm(String transa, String transb, int m, int n, int k, float alpha, Floats a, int lda,
                      Floats b, int ldb, float beta, Floats c, int ldc) {
        try (var arena = Arena.ofConfined()) {
            sgemm.invokeExact(letter(arena, transa), letter(arena, transb), of(arena, m), of(arena, n), of(arena, k),
                    of(arena, alpha), segment(a), of(arena, lda), segment(b), of(arena, ldb), of(arena, beta),
                    segment(c), of(arena, ldc), LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("sgemm", t);
        }
    }

    @Override
    public void dsyrk(String uplo, String trans, int n, int k, double alpha, Doubles a, int lda,
                      double beta, Doubles c, int ldc) {
        try (var arena = Arena.ofConfined()) {
            dsyrk.invokeExact(letter(arena, uplo), letter(arena, trans), of(arena, n), of(arena, k), of(arena, alpha),
                    segment(a), of(arena, lda), of(arena, beta), segment(c), of(arena, ldc), LETTER, LETTER);
        } catch (Throwable t) {
            throw failed("dsyrk", t);
        }
    }

    @Override
    public void dsymv(String uplo, int n, double alpha, Doubles a, int lda, Doubles x, int incx,
                      double beta, Doubles y, int incy) {
        try (var arena = Arena.ofConfined()) {
            dsymv.invokeExact(letter(arena, uplo), of(arena, n), of(arena, alpha), segment(a), of(arena, lda),
                    segment(x), of(arena, incx), of(arena, beta), segment(y), of(arena, incy), LETTER);
        } catch (Throwable t) {
            throw failed("dsymv", t);
        }
    }

    @Override
    public void dgesdd(String jobz, int m, int n, Doubles a, int lda, Doubles s, Doubles u, int ldu,
                       Doubles vt, int ldvt, Doubles work, int lwork, Ints iwork, intW info) {
        try (var arena = Arena.ofConfined()) {
            var status = of(arena, info.val);
            dgesdd.invokeExact(letter(arena, jobz), of(arena, m), of(arena, n), segment(a), of(arena, lda), segment(s),
                    segment(u), of(arena, ldu), segment(vt), of(arena, ldvt), segment(work), of(arena, lwork),
                    segment(iwork), status, LETTER);
            info.val = status.get(JAVA_INT, 0);
        } catch (Throwable t) {
            throw failed("dgesdd", t);
        }
    }

    @Override
    public void sgesdd(String jobz, int m, int n, Floats a, int lda, Floats s, Floats u, int ldu,
                       Floats vt, int ldvt, Floats work, int lwork, Ints iwork, intW info) {
        try (var arena = Arena.ofConfined()) {
            var status = of(arena, info.val);
            sgesdd.invokeExact(letter(arena, jobz), of(arena, m), of(arena, n), segment(a), of(arena, lda), segment(s),
                    segment(u), of(arena, ldu), segment(vt), of(arena, ldvt), segment(work), of(arena, lwork),
                    segment(iwork), status, LETTER);
            info.val = status.get(JAVA_INT, 0);
        } catch (Throwable t) {
            throw failed("sgesdd", t);
        }
    }

    @Override
    public void dsyevd(String jobz, String uplo, int n, Doubles a, int lda, Doubles w, Doubles work,
                       int lwork, Ints iwork, int liwork, intW info) {
        try (var arena = Arena.ofConfined()) {
            var status = of(arena, info.val);
            dsyevd.invokeExact(letter(arena, jobz), letter(arena, uplo), of(arena, n), segment(a), of(arena, lda),
                    segment(w), segment(work), of(arena, lwork), segment(iwork), of(arena, liwork), status,
                    LETTER, LETTER);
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

    private static MemorySegment segment(Doubles buffer) {
        if (buffer instanceof SegmentDoubles doubles) return doubles.segment;
        throw foreign(buffer);
    }

    private static MemorySegment segment(Floats buffer) {
        if (buffer instanceof SegmentFloats floats) return floats.segment;
        throw foreign(buffer);
    }

    private static MemorySegment segment(Ints buffer) {
        if (buffer instanceof SegmentInts ints) return ints.segment;
        throw foreign(buffer);
    }

    private static IllegalArgumentException foreign(Object buffer) {
        return new IllegalArgumentException("Not a buffer of NativeLinearAlgebra: "
                + (buffer == null ? "null" : buffer.getClass().getName()));
    }

    private static RuntimeException failed(String routine, Throwable t) {
        if (t instanceof RuntimeException e) return e;
        if (t instanceof Error e) throw e;
        return new IllegalStateException("Native " + routine + " failed", t);
    }

    /**
     * Native buffers from one shared arena, so the threads that encode training rows can use them. Closing frees
     * them all at once; closing again has no effect.
     */
    private static final class SegmentBuffers implements Buffers {
        private final Arena arena = Arena.ofShared();
        private final AtomicBoolean closed = new AtomicBoolean();

        @Override
        public Doubles doubles(int length) {
            return new SegmentDoubles(allocate(JAVA_DOUBLE.byteSize(), length));
        }

        @Override
        public Floats floats(int length) {
            return new SegmentFloats(allocate(JAVA_FLOAT.byteSize(), length));
        }

        @Override
        public Ints ints(int length) {
            return new SegmentInts(allocate(JAVA_INT.byteSize(), length));
        }

        // Zero-filled, like a new Java array. A zero-length buffer still gets an element, so a routine never
        // receives the null address for an argument it does not read.
        private MemorySegment allocate(long elementSize, int length) {
            if (length < 0) throw new IllegalArgumentException("Negative buffer length " + length);
            return arena.allocate(elementSize * Math.max(1, length), ALIGNMENT).asSlice(0, elementSize * length);
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) arena.close();
        }
    }

    private static final class SegmentDoubles implements Doubles {
        final MemorySegment segment;
        private final int length;

        SegmentDoubles(MemorySegment segment) {
            this.segment = segment;
            length = (int) (segment.byteSize() / JAVA_DOUBLE.byteSize());
        }

        @Override
        public int length() {
            return length;
        }

        @Override
        public double get(int index) {
            return segment.getAtIndex(JAVA_DOUBLE, index);
        }

        @Override
        public void set(int index, double value) {
            segment.setAtIndex(JAVA_DOUBLE, index, value);
        }

        @Override
        public void get(int index, double[] destination, int offset, int count) {
            MemorySegment.copy(segment, JAVA_DOUBLE, index * JAVA_DOUBLE.byteSize(), destination, offset, count);
        }

        @Override
        public void set(int index, double[] source, int offset, int count) {
            MemorySegment.copy(source, offset, segment, JAVA_DOUBLE, index * JAVA_DOUBLE.byteSize(), count);
        }
    }

    private static final class SegmentFloats implements Floats {
        final MemorySegment segment;
        private final int length;

        SegmentFloats(MemorySegment segment) {
            this.segment = segment;
            length = (int) (segment.byteSize() / JAVA_FLOAT.byteSize());
        }

        @Override
        public int length() {
            return length;
        }

        @Override
        public float get(int index) {
            return segment.getAtIndex(JAVA_FLOAT, index);
        }

        @Override
        public void set(int index, float value) {
            segment.setAtIndex(JAVA_FLOAT, index, value);
        }
    }

    private static final class SegmentInts implements Ints {
        final MemorySegment segment;
        private final int length;

        SegmentInts(MemorySegment segment) {
            this.segment = segment;
            length = (int) (segment.byteSize() / JAVA_INT.byteSize());
        }

        @Override
        public int length() {
            return length;
        }

        @Override
        public int get(int index) {
            return segment.getAtIndex(JAVA_INT, index);
        }

        @Override
        public void set(int index, int value) {
            segment.setAtIndex(JAVA_INT, index, value);
        }
    }
}
