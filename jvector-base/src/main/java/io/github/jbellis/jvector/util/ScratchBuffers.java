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

import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

/**
 * Internal to JVector: public only so its packages can share it, and not a supported API.
 * <p>
 * Per-search scratch buffers that any index may use. A score function borrows its buffers when it is created and gives
 * them back when its search ends ({@code ScoreFunction.release}), so the buffers held at any time match the searches
 * that are open, not the indexes a thread has searched. Each thread keeps its own free buffers, by length, so borrowing
 * and giving back take no lock and, once a thread has seen its peak, allocate nothing. A buffer must be given back on
 * the thread that borrowed it. A buffer that is never given back is simply garbage collected.
 * <p>
 * Free buffers are not trimmed: each thread keeps, per length, as many as it once had out at the same time, even
 * after no index of that length is searched any more. That is at most what the per-index thread-locals it replaces
 * kept.
 */
public final class ScratchBuffers {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();
    // not a ThreadLocal: the JDK 24+ common pool erases those between tasks, so each task would reallocate its
    // buffers (see TestProductQuantization.testPartialSumsSurvivePoolTasks)
    private static final ThreadScratch<ScratchBuffers> PER_THREAD = new ThreadScratch<>(ScratchBuffers::new);

    private static final int FLOATS = 0, BYTES = 1, INTS = 2;

    /** Free buffers of one kind and length, used as a stack. */
    private static final class Free {
        final int length;
        final int kind;
        Object[] items = new Object[4];
        int size;

        Free(int length, int kind) {
            this.length = length;
            this.kind = kind;
        }
    }

    private Free[] free = new Free[0];

    private ScratchBuffers() {
    }

    /** A float buffer of {@code length}; its contents are undefined. */
    public static VectorFloat<?> borrowFloats(int length) {
        Object buffer = PER_THREAD.get().pop(length, FLOATS);
        return buffer != null ? (VectorFloat<?>) buffer : vectorTypeSupport.createFloatVector(length);
    }

    /** A byte buffer of {@code length}; its contents are undefined. */
    public static ByteSequence<?> borrowBytes(int length) {
        Object buffer = PER_THREAD.get().pop(length, BYTES);
        return buffer != null ? (ByteSequence<?>) buffer : vectorTypeSupport.createByteSequence(length);
    }

    /** An int buffer of {@code length}; its contents are undefined. */
    public static int[] borrowInts(int length) {
        Object buffer = PER_THREAD.get().pop(length, INTS);
        return buffer != null ? (int[]) buffer : new int[length];
    }

    /** Gives back a buffer from {@link #borrowFloats}; the caller must not use it afterwards. */
    public static void giveBack(VectorFloat<?> buffer) {
        PER_THREAD.get().push(buffer, buffer.length(), FLOATS);
    }

    /** Gives back a buffer from {@link #borrowBytes}; the caller must not use it afterwards. */
    public static void giveBack(ByteSequence<?> buffer) {
        PER_THREAD.get().push(buffer, buffer.length(), BYTES);
    }

    /** Gives back a buffer from {@link #borrowInts}; the caller must not use it afterwards. */
    public static void giveBack(int[] buffer) {
        PER_THREAD.get().push(buffer, buffer.length, INTS);
    }

    private Object pop(int length, int kind) {
        Free f = find(length, kind);
        if (f.size == 0) return null;
        Object buffer = f.items[--f.size];
        f.items[f.size] = null;
        return buffer;
    }

    private void push(Object buffer, int length, int kind) {
        Free f = find(length, kind);
        if (f.size == f.items.length) {
            Object[] grown = new Object[f.items.length * 2];
            System.arraycopy(f.items, 0, grown, 0, f.size);
            f.items = grown;
        }
        f.items[f.size++] = buffer;
    }

    // A thread sees few lengths (one per index shape it searches), so a linear scan is the cheapest lookup.
    private Free find(int length, int kind) {
        Free[] all = free;
        for (Free f : all) {
            if (f.length == length && f.kind == kind) return f;
        }
        Free f = new Free(length, kind);
        Free[] grown = new Free[all.length + 1];
        System.arraycopy(all, 0, grown, 0, all.length);
        grown[all.length] = f;
        free = grown;
        return f;
    }
}
