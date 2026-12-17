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
package io.github.jbellis.jvector.bench;

import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.openjdk.jmh.annotations.*;
import org.openjdk.jmh.infra.Blackhole;

import java.util.Random;
import java.util.concurrent.TimeUnit;

/**
 * Scoring four targets against one query: one bulk call ({@code VectorUtil.dotProduct(q, targets, 4, results)}, as
 * BulkScoring makes) versus four single-pair calls. Each operation scores one group of four random targets from a
 * pool of {@code vectors} vectors: 64 stays in cache, 200,000 comes from DRAM, as graph search does. Pick the
 * provider with {@code -jvmArgsAppend "--add-modules=jdk.incubator.vector --enable-native-access=ALL-UNNAMED
 * -Djvector.vectorization_provider=native"} (or panama).
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@State(Scope.Thread)
@Fork(value = 1, jvmArgsAppend = {"--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED", "-Xmx4g"})
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 4, time = 1)
@Threads(1)
public class BulkScoringBenchmark {
    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int GROUPS = 1 << 14;   // random groups of four, cycled

    @Param({"128", "768", "1024"})
    int dimension;

    @Param({"64", "200000"})
    int vectors;

    private VectorFloat<?> query;
    private VectorFloat<?>[] pool;
    private int[] picks;                      // GROUPS * 4 random pool indices
    private final VectorFloat<?>[] targets = new VectorFloat<?>[4];
    private final float[] results = new float[4];
    private int next;

    @Setup
    public void setup() {
        Random random = new Random(42);
        query = randomVector(random);
        pool = new VectorFloat<?>[vectors];
        for (int i = 0; i < vectors; i++) pool[i] = randomVector(random);
        picks = new int[GROUPS * 4];
        for (int i = 0; i < picks.length; i++) picks[i] = random.nextInt(vectors);
    }

    private VectorFloat<?> randomVector(Random random) {
        VectorFloat<?> v = VTS.createFloatVector(dimension);
        for (int j = 0; j < dimension; j++) v.set(j, (float) random.nextGaussian());
        return v;
    }

    /** Fills {@link #targets} with the next group, the same way for both variants. */
    private void nextGroup() {
        int at = (next++ & (GROUPS - 1)) * 4;
        targets[0] = pool[picks[at]];
        targets[1] = pool[picks[at + 1]];
        targets[2] = pool[picks[at + 2]];
        targets[3] = pool[picks[at + 3]];
    }

    @Benchmark
    public void dotBulk(Blackhole bh) {
        nextGroup();
        VectorUtil.dotProduct(query, targets, 4, results);
        bh.consume(results);
    }

    @Benchmark
    public void dotSingle(Blackhole bh) {
        nextGroup();
        for (int i = 0; i < 4; i++) results[i] = VectorUtil.dotProduct(query, targets[i]);
        bh.consume(results);
    }

    @Benchmark
    public void cosineBulk(Blackhole bh) {
        nextGroup();
        VectorUtil.cosine(query, targets, 4, results);
        bh.consume(results);
    }

    @Benchmark
    public void cosineSingle(Blackhole bh) {
        nextGroup();
        for (int i = 0; i < 4; i++) results[i] = VectorUtil.cosine(query, targets[i]);
        bh.consume(results);
    }

    @Benchmark
    public void l2Bulk(Blackhole bh) {
        nextGroup();
        VectorUtil.squareL2Distance(query, targets, 4, results);
        bh.consume(results);
    }

    @Benchmark
    public void l2Single(Blackhole bh) {
        nextGroup();
        for (int i = 0; i < 4; i++) results[i] = VectorUtil.squareL2Distance(query, targets[i]);
        bh.consume(results);
    }
}
