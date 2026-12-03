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

import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorCompletionService;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;
import java.util.function.Function;

/**
 * Runs one task per item through an executor with at most {@code window} tasks in flight, handing each result to
 * {@code onComplete} on the calling thread in completion order. Never returns while a submitted task is still
 * running: after a task failure, an {@code onComplete} throw or an interrupt, no new task is submitted, the tasks
 * in flight are awaited with their results dropped, and the first failure propagates with later ones suppressed
 * on it; an interrupt during that wait is re-asserted when it ends. The optional {@code stop} flag is set as soon
 * as the run stops submitting, for tasks that poll it to leave early. Not for use from within a task of the same
 * bounded executor: the run blocks its thread waiting for the window, which the window's tasks may then never get.
 */
@Experimental
public final class TaskWindow {
    private TaskWindow() {
    }

    public static <S, T> void run(List<S> items, int window, Executor executor,
                                  Function<S, Callable<T>> task, Consumer<T> onComplete)
            throws InterruptedException, ExecutionException {
        run(items, window, executor, null, task, onComplete);
    }

    public static <S, T> void run(List<S> items, int window, Executor executor, AtomicBoolean stop,
                                  Function<S, Callable<T>> task, Consumer<T> onComplete)
            throws InterruptedException, ExecutionException {
        var ecs = new ExecutorCompletionService<T>(executor);
        window = Math.max(1, window);   // a window of nothing would wait forever
        final int total = items.size();
        int next = 0, inFlight = 0, completed = 0;
        Throwable failure = null;
        try {
            while (inFlight < window && next < total) {
                ecs.submit(task.apply(items.get(next++)));
                inFlight++;
            }
            while (completed < total) {
                Future<T> done = ecs.take();
                inFlight--;
                onComplete.accept(done.get());
                completed++;
                if (next < total) {
                    ecs.submit(task.apply(items.get(next++)));
                    inFlight++;
                }
            }
        } catch (InterruptedException | ExecutionException | RuntimeException | Error e) {
            failure = e;
            throw e;
        } finally {
            if (completed < total && stop != null) {
                stop.set(true);
            }
            boolean interrupted = false;
            while (inFlight > 0) {
                try {
                    Future<T> done = ecs.take();
                    inFlight--;
                    done.get();
                } catch (InterruptedException e) {
                    interrupted = true;
                } catch (ExecutionException e) {
                    if (failure != null) {   // on the cause, which is what callers unwrap and throw
                        Throwable target = failure instanceof ExecutionException && failure.getCause() != null ? failure.getCause() : failure;
                        target.addSuppressed(e.getCause());
                    }
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }
}
