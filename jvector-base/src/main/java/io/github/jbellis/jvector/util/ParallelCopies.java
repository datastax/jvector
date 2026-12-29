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

import java.util.concurrent.ForkJoinPool;
import java.util.function.IntConsumer;
import java.util.function.Supplier;
import java.util.stream.IntStream;

/**
 * Parallel loops that read through per-thread copies (such as a {@code threadLocalSupplier()}) and close them when
 * done. A failed parallel loop can return while sibling tasks still run, so the copies are closed only after every
 * worker has stopped; workers that have not started by then skip their element. The source the copies were made
 * from stays open.
 */
public final class ParallelCopies {
    private ParallelCopies() {}

    /**
     * Runs {@code body} for each of [start, end) in parallel on {@code executor}, then closes {@code copies} if they
     * are {@link AutoCloseable}. When they are not there is nothing to close, and the loop runs without waiting for
     * workers after a failure. A failure to close the copies is added to the loop's own failure, if any.
     */
    public static void forEach(ForkJoinPool executor, Supplier<?> copies, int start, int end, IntConsumer body) {
        run(executor, copies, start, end, body, copies instanceof AutoCloseable);
    }

    /**
     * As {@link #forEach}, but always waits for the workers, so none still runs once this returns or throws. For
     * loops whose work per element outweighs counting the workers.
     */
    public static void forEachAndWait(ForkJoinPool executor, Supplier<?> copies, int start, int end, IntConsumer body) {
        run(executor, copies, start, end, body, true);
    }

    private static void run(ForkJoinPool executor, Supplier<?> copies, int start, int end, IntConsumer body,
                            boolean wait) {
        if (!wait) {
            executor.submit(() -> IntStream.range(start, end).parallel().forEach(body)).join();
            return;
        }
        var workers = new ActiveWorkers();
        Throwable failure = null;
        try {
            executor.submit(() -> IntStream.range(start, end).parallel().forEach(i -> {
                if (!workers.enter()) {
                    return; // a sibling failed
                }
                try {
                    body.accept(i);
                } finally {
                    workers.exit();
                }
            })).join();
        } catch (Throwable t) {
            failure = t;
            throw t;
        } finally {
            workers.stopAndAwait();
            ExceptionUtils.closeAll(failure, copies);
        }
    }

    /**
     * Counts workers inside the parallel loop so cleanup can wait for them. Once stopped, workers
     * that have not started yet skip their element instead of touching resources about to be closed.
     */
    private static final class ActiveWorkers {
        private int active;
        private boolean stopped;

        synchronized boolean enter() {
            if (stopped) {
                return false;
            }
            active++;
            return true;
        }

        synchronized void exit() {
            if (--active == 0) {
                notifyAll();
            }
        }

        synchronized void stopAndAwait() {
            stopped = true;
            boolean interrupted = false;
            while (active > 0) {
                try {
                    wait();
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }
}
