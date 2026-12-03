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

import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** The bounded task window: at most so many in flight, every result delivered, nothing left running after a failure. */
public class TestTaskWindow {
    @Test(timeout = 60_000)
    public void runsEveryItemWithinTheWindow() throws Exception {
        var pool = new ForkJoinPool(8);
        try {
            var inFlight = new AtomicInteger(); var peak = new AtomicInteger();
            var seen = new ArrayList<Integer>();
            List<Integer> items = IntStream.range(0, 100).boxed().collect(Collectors.toList());
            TaskWindow.run(items, 3, pool, i -> () -> {
                int now = inFlight.incrementAndGet();
                peak.accumulateAndGet(now, Math::max);
                Thread.sleep(2);
                inFlight.decrementAndGet();
                return i * 2;
            }, seen::add);
            assertEquals(100, seen.size());
            assertEquals(items.stream().mapToInt(i -> 2 * i).sum(), seen.stream().mapToInt(Integer::intValue).sum());
            assertTrue("at most the window in flight, saw " + peak.get(), peak.get() <= 3);
        } finally {
            pool.shutdown();
        }
    }

    @Test(timeout = 60_000)
    public void propagatesTheFirstFailureAndDrainsTheRest() throws Exception {
        var pool = new ForkJoinPool(4);
        try {
            var stop = new AtomicBoolean();
            var running = new AtomicInteger(); var finished = new AtomicInteger();
            var release = new CountDownLatch(1);
            List<Integer> items = IntStream.range(0, 8).boxed().collect(Collectors.toList());
            var failure = assertThrows(ExecutionException.class, () -> TaskWindow.run(items, 4, pool, stop, i -> () -> {
                running.incrementAndGet();
                try {
                    if (i == 1) {
                        release.countDown();    // the others, in flight while the failure lands, may finish once it has
                        throw new IllegalStateException("boom " + i);
                    }
                    release.await();
                    return i;
                } finally {
                    finished.incrementAndGet();
                }
            }, ignored -> {}));
            assertTrue("the first failure propagates: " + failure.getCause(), String.valueOf(failure.getCause()).contains("boom 1"));
            assertTrue("the stop flag is set once the run stops submitting", stop.get());
            assertEquals("every started task was joined before returning", running.get(), finished.get());
            assertTrue("no more than the items were started", running.get() <= items.size());
        } finally {
            pool.shutdown();
        }
    }

    @Test(timeout = 60_000)
    public void aNonPositiveWindowStillRuns() throws Exception {
        var pool = new ForkJoinPool(2);
        try {
            var sum = new AtomicInteger();
            TaskWindow.run(List.of(1, 2, 3), 0, pool, i -> () -> i, sum::addAndGet);
            assertEquals(6, sum.get());
        } finally {
            pool.shutdown();
        }
    }
}
