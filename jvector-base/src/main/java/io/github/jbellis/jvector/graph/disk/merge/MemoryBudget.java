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
package io.github.jbellis.jvector.graph.disk.merge;

/**
 * The memory one merge may hold, and what it holds. Every array and buffer whose size depends on the graphs or the
 * settings is reserved here before it is allocated and given back when it is dropped, on or off the heap, and so is output that waits
 * in the file cache. A reservation that would pass the limit fails instead. Small fixed objects are not counted, nor is
 * garbage the collector has yet to reclaim: the caller's heap must have room for those besides the limit.
 */
final class MemoryBudget {
    final long limit;
    private long held, peak;

    MemoryBudget(long limit) {
        this.limit = limit;
    }

    static MemoryBudget unlimited() {
        return new MemoryBudget(Long.MAX_VALUE);
    }

    /** Memory held until it is closed; closing it again does nothing. */
    final class Lease implements AutoCloseable {
        private long bytes;

        private Lease(long bytes) {
            this.bytes = bytes;
        }

        @Override
        public void close() {
            synchronized (MemoryBudget.this) {
                held -= bytes;
                bytes = 0;
            }
        }
    }

    /** @throws IllegalStateException if the limit does not leave {@code bytes} */
    synchronized Lease reserve(String what, long bytes) {
        if (bytes < 0) throw new IllegalArgumentException(what + ": " + bytes + " bytes");
        if (bytes > limit - held) {
            throw new IllegalStateException(String.format("the merge's memory limit of %d MB leaves %d MB, but %s need %d MB",
                                                          limit >> 20, limit - held >> 20, what, (bytes + (1 << 20) - 1) >> 20));
        }
        held += bytes;
        peak = Math.max(peak, held);
        return new Lease(bytes);
    }

    synchronized long available() {
        return limit - held;
    }

    synchronized long held() {
        return held;
    }

    /** The most held at once since the last call. */
    synchronized long takePeak() {
        long p = peak;
        peak = held;
        return p;
    }
}
