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

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.util.Objects;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

/**
 * FFM access to the Highway block kernels of canonical ASH codes: scoring a block of lane-interleaved codes against one
 * fp32 query table ({@code ash_lut_score_f32}, the native {@code VectorUtilSupport.ashLutScore}), and building that
 * table from a rotated query ({@code ash_build_query_lut_f32}, the native {@code ashBuildQueryLut}). Short calls pass
 * heap arrays through critical downcalls; a block whose work exceeds {@link #MAX_CRITICAL_WORK} is copied to native
 * memory first. Handles are static finals so {@code invokeExact} links to them as constants (see
 * {@link NativeASHSymmetricKernels}).
 */
final class NativeASHLutKernels {
    private static final int MAX_CRITICAL_WORK = 1 << 16;
    private static final String SCORE_SYMBOL = "ash_lut_score_f32", BUILD_SYMBOL = "ash_build_query_lut_f32";
    private static final FunctionDescriptor SCORE_DESCRIPTOR =
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS);
    private static final FunctionDescriptor BUILD_DESCRIPTOR = FunctionDescriptor.ofVoid(ADDRESS, JAVA_INT, JAVA_INT, ADDRESS);
    private static final MemorySegment SCORE_ADDRESS = find(SCORE_SYMBOL), BUILD_ADDRESS = find(BUILD_SYMBOL);
    private static final MethodHandle SCORE_CRITICAL = downcall(SCORE_ADDRESS, SCORE_DESCRIPTOR, true);
    private static final MethodHandle SCORE_ORDINARY = downcall(SCORE_ADDRESS, SCORE_DESCRIPTOR, false);
    private static final MethodHandle BUILD_CRITICAL = downcall(BUILD_ADDRESS, BUILD_DESCRIPTOR, true);
    private static final MethodHandle BUILD_ORDINARY = downcall(BUILD_ADDRESS, BUILD_DESCRIPTOR, false);

    private NativeASHLutKernels() {
    }

    static boolean hasScoreKernel() { return SCORE_CRITICAL != null; }
    static boolean hasBuildKernel() { return BUILD_CRITICAL != null; }

    /** {@code VectorUtilSupport.ashLutScore}: codes from {@code offset}, the table 16 floats per group, {@code count} scores from {@code outOffset}. */
    static void score(byte[] codes, int offset, int groups, int stride, int lane, int count, float[] lut, float[] out, int outOffset) {
        Objects.requireNonNull(codes, "codes"); Objects.requireNonNull(lut, "lut"); Objects.requireNonNull(out, "out");
        if (SCORE_CRITICAL == null) throw new UnsupportedOperationException("native ASH block scoring is unavailable");
        if (groups < 0 || stride <= 0) throw new IllegalArgumentException("ASH groups/stride");
        Objects.checkFromIndexSize(lane, count, stride);
        Objects.checkFromIndexSize(outOffset, count, out.length);
        long codeBytes = ((groups + 1L) / 2) * stride;
        Objects.checkFromIndexSize(offset, (int) Math.min(Integer.MAX_VALUE, codeBytes), codes.length);
        if ((long) groups * 16 > lut.length) throw new IndexOutOfBoundsException("ASH table shorter than groups * 16");
        if (count == 0) return;
        long slots = ((count + 15L) / 16) * 16;   // padded lanes count as work too
        if ((long) groups * slots <= MAX_CRITICAL_WORK) {
            scoreCritical(codes, offset, groups, stride, lane, count, lut, out, outOffset);
        } else {
            scoreOrdinary(codes, offset, groups, stride, lane, count, lut, out, outOffset, codeBytes);
        }
    }

    private static void scoreCritical(byte[] codes, int offset, int groups, int stride, int lane, int count, float[] lut, float[] out, int outOffset) {
        try {
            SCORE_CRITICAL.invokeExact(MemorySegment.ofArray(codes).asSlice(offset), MemorySegment.ofArray(lut), groups, stride, lane, count,
                                       MemorySegment.ofArray(out).asSlice((long) outOffset * Float.BYTES));
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw unexpected(SCORE_SYMBOL, t);
        }
    }

    private static void scoreOrdinary(byte[] codes, int offset, int groups, int stride, int lane, int count, float[] lut, float[] out, int outOffset, long codeBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nc = arena.allocate(Math.max(1, codeBytes));
            MemorySegment nl = arena.allocate(Math.max(Float.BYTES, (long) groups * 16 * Float.BYTES), Float.BYTES);
            MemorySegment no = arena.allocate((long) count * Float.BYTES, Float.BYTES);
            MemorySegment.copy(MemorySegment.ofArray(codes), offset, nc, 0, codeBytes);
            MemorySegment.copy(MemorySegment.ofArray(lut), 0, nl, 0, (long) groups * 16 * Float.BYTES);
            SCORE_ORDINARY.invokeExact(nc, nl, groups, stride, lane, count, no);
            MemorySegment.copy(no, 0, MemorySegment.ofArray(out), (long) outOffset * Float.BYTES, (long) count * Float.BYTES);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw unexpected(SCORE_SYMBOL, t);
        }
    }

    /** {@code VectorUtilSupport.ashBuildQueryLut}: {@code groups} complete groups of a 1-, 2- or 4-bit code. */
    static void buildQueryLut(float[] qProj, int groups, int bits, float[] lut) {
        Objects.requireNonNull(qProj, "qProj"); Objects.requireNonNull(lut, "lut");
        if (BUILD_CRITICAL == null) throw new UnsupportedOperationException("native ASH table building is unavailable");
        if (bits != 1 && bits != 2 && bits != 4) throw new IllegalArgumentException("query tables are built for 1, 2 or 4 bits per dimension, not " + bits);
        if (groups < 0) throw new IllegalArgumentException("ASH groups");
        int dimsPerGroup = bits == 4 ? 1 : bits == 2 ? 2 : 4;
        Objects.checkFromIndexSize(0, Math.multiplyExact(groups, dimsPerGroup), qProj.length);
        Objects.checkFromIndexSize(0, Math.multiplyExact(groups, 16), lut.length);
        if (groups == 0) return;
        if ((long) groups * 16 <= MAX_CRITICAL_WORK) {
            try {
                BUILD_CRITICAL.invokeExact(MemorySegment.ofArray(qProj), groups, bits, MemorySegment.ofArray(lut));
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw unexpected(BUILD_SYMBOL, t);
            }
            return;
        }
        try (Arena arena = Arena.ofConfined()) {
            long qBytes = (long) groups * dimsPerGroup * Float.BYTES, lutBytes = (long) groups * 16 * Float.BYTES;
            MemorySegment nq = arena.allocate(qBytes, Float.BYTES), nl = arena.allocate(lutBytes, Float.BYTES);
            MemorySegment.copy(MemorySegment.ofArray(qProj), 0, nq, 0, qBytes);
            BUILD_ORDINARY.invokeExact(nq, groups, bits, nl);
            MemorySegment.copy(nl, 0, MemorySegment.ofArray(lut), 0, lutBytes);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw unexpected(BUILD_SYMBOL, t);
        }
    }

    private static MemorySegment find(String symbol) {
        return SymbolLookup.loaderLookup().find(symbol).orElse(null);
    }

    private static MethodHandle downcall(MemorySegment address, FunctionDescriptor descriptor, boolean critical) {
        if (address == null) return null;
        return critical
                ? Linker.nativeLinker().downcallHandle(address, descriptor, Linker.Option.critical(true))
                : Linker.nativeLinker().downcallHandle(address, descriptor);
    }

    private static IllegalStateException unexpected(String symbol, Throwable t) {
        return new IllegalStateException(symbol + " failed", t);
    }
}
