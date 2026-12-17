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

import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;

/**
 * A reusable value per thread, held by its owner rather than by the thread. Unlike a {@link ThreadLocal}, a thread
 * keeps its value when a pool erases its threads' locals between tasks (the common pool does on JDK 24 and later).
 * Unlike an {@link ExplicitThreadLocal}, the values of threads that have exited are dropped as new threads add
 * theirs, so an owner that lives long and is used from short-lived threads holds at most about twice as many values as
 * there are live threads (or 64).
 */
public final class ThreadScratch<V> {
    /** Fewest values at which adding one first drops those of exited threads. */
    private static final int MIN_PRUNE = 64;

    private final ConcurrentHashMap<Thread, V> values = new ConcurrentHashMap<>();
    private final Supplier<V> initial;
    // Size at which adding a value drops exited threads' values first; racy updates only shift when that happens.
    private int pruneAt = MIN_PRUNE;

    public ThreadScratch(Supplier<V> initial) {
        this.initial = initial;
    }

    /** The calling thread's value, made on its first call. */
    public V get() {
        V value = values.get(Thread.currentThread());
        return value != null ? value : add();
    }

    /** Makes the calling thread's value, first dropping exited threads' values once the count has doubled. */
    private V add() {
        if (values.size() >= pruneAt) {
            values.keySet().removeIf(thread -> !thread.isAlive());
            pruneAt = Math.max(MIN_PRUNE, 2 * values.size());
        }
        V value = initial.get();
        values.put(Thread.currentThread(), value);
        return value;
    }

    /** How many threads' values are held. */
    int size() {
        return values.size();
    }
}
