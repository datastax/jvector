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

import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

public class TestThreadScratch {
    /** A thread gets the same value on every call. */
    @Test
    public void testSameValuePerThread() {
        var scratch = new ThreadScratch<>(Object::new);
        assertSame(scratch.get(), scratch.get());
    }

    /** Values of threads that have exited are dropped, so short-lived threads do not grow the holder without bound. */
    @Test
    public void testExitedThreadsAreDropped() throws InterruptedException {
        var made = new AtomicInteger();
        var scratch = new ThreadScratch<>(() -> {
            made.incrementAndGet();
            return new Object();
        });
        for (int i = 0; i < 1000; i++) {
            var thread = new Thread(scratch::get);
            thread.start();
            thread.join();
        }
        assertEquals("made one value per thread", 1000, made.get());
        assertTrue("held values: " + scratch.size(), scratch.size() <= 64);
    }
}
