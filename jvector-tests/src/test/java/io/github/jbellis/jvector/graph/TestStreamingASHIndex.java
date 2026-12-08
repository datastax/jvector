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

package io.github.jbellis.jvector.graph;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.quantization.ASHQueryProjection;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.OrdinalReservoir;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.function.Function;

import static org.junit.Assert.*;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestStreamingASHIndex extends RandomizedTest {
    private static final int DIM = 32;
    private static final int PROJECTED = 24;
    private static final VectorSimilarityFunction DOT = VectorSimilarityFunction.DOT_PRODUCT;

    /** Unit vectors around a shared offset, so the mean (the landmark) is far from zero. */
    private static List<VectorFloat<?>> vectors(int n, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(seed);
        var out = new ArrayList<VectorFloat<?>>(n);
        for (int i = 0; i < n; i++) {
            var v = vts.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian() + (d < 4 ? 2f : 0f));
            VectorUtil.l2normalize(v);
            out.add(v);
        }
        return out;
    }

    @SuppressWarnings("deprecation")
    private static Function<BuildScoreProvider, GraphIndexBuilder> builders() {
        return scores -> new GraphIndexBuilder(scores, DIM, 16, 64, 1.2f, 1.2f, false, false);
    }

    private static int encodedBits(int bits) {
        return AsymmetricHashing.HEADER_BITS + PROJECTED * bits;
    }

    /** The exact top {@code k} among ordinals below {@code limit} that {@code accept} allows. */
    private static int[] exactTop(List<VectorFloat<?>> data, int limit, VectorFloat<?> q, int k, Bits accept) {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < limit; i++) if (accept.get(i)) order.add(i);
        order.sort((a, b) -> Float.compare(DOT.compare(q, data.get(b)), DOT.compare(q, data.get(a))));
        int[] top = new int[Math.min(k, order.size())];
        for (int i = 0; i < top.length; i++) top[i] = order.get(i);
        return top;
    }

    private static double recall(StreamingASHIndex index, List<VectorFloat<?>> data, List<VectorFloat<?>> queries,
                                 int k, int rerankK, Bits accept) {
        int hits = 0;
        for (var q : queries) {
            var expected = new HashSet<Integer>();
            for (int o : exactTop(data, data.size(), q, k, accept)) expected.add(o);
            for (var ns : index.search(q, k, rerankK, accept).getNodes()) if (expected.contains(ns.node)) hits++;
        }
        return hits / (double) (k * queries.size());
    }

    /** Recall of the same model's codes, encoded up front and built into a graph in one pass, as batch builds do. */
    private static double batchRecall(AsymmetricHashing model, List<VectorFloat<?>> data, List<VectorFloat<?>> queries,
                                      int k, int rerankK, Bits accept) {
        var ravv = new ListRandomAccessVectorValues(data, DIM);
        var codes = (ASHVectors) model.encodeAll(ravv);
        var scores = BuildScoreProvider.ashBuildScoreProvider(codes);
        var builder = builders().apply(scores);
        for (int i = 0; i < data.size(); i++) builder.addGraphNode(i, scores.searchProviderFor(i));
        int hits = 0;
        try (var searcher = new GraphSearcher(builder.getGraph())) {
            for (var q : queries) {
                var expected = new HashSet<Integer>();
                for (int o : exactTop(data, data.size(), q, k, accept)) expected.add(o);
                var provider = new DefaultSearchScoreProvider(codes.precomputedScoreFunctionFor(q, DOT), ravv.rerankerFor(q, DOT));
                for (var ns : searcher.search(provider, k, rerankK, 0f, 0f, accept).getNodes())
                    if (expected.contains(ns.node)) hits++;
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return hits / (double) (k * queries.size());
    }

    @Test
    public void reservoirKeepsAUniformSampleOfOrdinals() {
        var small = new OrdinalReservoir(10);
        for (int i = 0; i < 6; i++) small.offer(i);
        assertArrayEquals(new int[]{0, 1, 2, 3, 4, 5}, small.sample());

        var reservoir = new OrdinalReservoir(2000);
        for (int i = 0; i < 200_000; i++) reservoir.offer(i);
        int[] sample = reservoir.sample();
        assertEquals(200_000, reservoir.offered());
        assertTrue(sample.length > 1900 && sample.length <= 2000);
        double mean = Arrays.stream(sample).average().orElse(0);
        assertEquals(100_000, mean, 6000);
    }

    @Test
    public void coldStartRejectsSettingsTrainingWouldReject() {
        var source = new ListRandomAccessVectorValues(vectors(10, 1), DIM);
        var options = new StreamingASHIndex.Options();
        int header = AsymmetricHashing.HEADER_BITS;
        assertThrows(IllegalArgumentException.class,
                () -> StreamingASHIndex.coldStart(source, DOT, header + 24, 0, builders(), options));
        assertThrows(IllegalArgumentException.class,
                () -> StreamingASHIndex.coldStart(source, DOT, header + 30, 10, builders(), options));
        assertThrows(IllegalArgumentException.class, // payload not a multiple of the bits per dimension
                () -> StreamingASHIndex.coldStart(source, DOT, header + 25, 2, builders(), options));
        assertThrows(IllegalArgumentException.class, // more projected dimensions than the vectors have
                () -> StreamingASHIndex.coldStart(source, DOT, header + 2 * (DIM + 1), 2, builders(), options));
        options.optimizer = 0;
        assertThrows(IllegalArgumentException.class,
                () -> StreamingASHIndex.coldStart(source, DOT, encodedBits(2), 2, builders(), options));
    }

    @Test
    public void aColdIndexSwitchesToITQCodesAtItsTrainingCount() {
        var data = vectors(3000, 1);
        var queries = vectors(30, 2);
        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        var index = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(4), 4,
                builders(), options);
        // Before the training count, the index is a graph searched with exact scores.
        for (int i = 0; i < 100; i++) index.add(i);
        index.markDeleted(3);
        assertFalse(index.hasModel());
        assertNull(index.model());
        assertNull(index.queryPreparer());
        assertEquals(100, index.graph().size(0));
        var q = queries.get(0);
        Bits notThree = node -> node != 3;
        int[] expected = exactTop(data, 100, q, 5, notThree);
        var found = index.search(q, 5, 100, Bits.ALL).getNodes();
        for (int i = 0; i < 5; i++) {
            assertEquals(expected[i], found[i].node);
            assertEquals(DOT.compare(q, data.get(expected[i])), found[i].score, 1e-6f);
        }

        // At the training count the model is trained once, every vector in the graph gets its code, and the index
        // switches to ASH scores in the same graph; the deletion stays marked.
        for (int i = 100; i < data.size(); i++) index.add(i);
        while (index.isTraining()) Thread.onSpinWait();
        assertTrue(index.hasModel());
        assertEquals(AsymmetricHashing.ITQ, index.model().optimizer);
        assertTrue(index.graph().getDeletedNodes().get(3));
        assertEquals(data.size(), index.graph().size(0));
        var model = index.model();
        var codes = index.codes();
        assertSame(model, codes.getCompressor());
        for (int i = 0; i < data.size(); i++) assertEquals(model.encode(data.get(i)), codes.get(i));
        // The mean kept as vectors arrived covers both phases, deleted vectors included.
        var mean = index.mean();
        for (int d = 0; d < DIM; d++) {
            double sum = 0;
            for (var v : data) sum += v.get(d);
            assertEquals(sum / data.size(), mean.get(d), 1e-5);
        }
        double streamed = recall(index, data, queries, 10, 50, notThree);
        double batch = batchRecall(model, data, queries, 10, 50, notThree);
        assertTrue("switched recall " + streamed + " vs batch " + batch, streamed > batch - 0.05);
    }

    @Test
    public void searchKeepsNeighboursWhoseDotProductScoresAreNegative() {
        // Vectors of varied length, and queries pointing away from all of them: every dot product is below -1, so
        // every score (1 + dot) / 2 is negative. A search must still return topK neighbours, reranked exactly.
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(41);
        var data = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 3000; i++) {
            var v = vts.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, 1f + Math.abs((float) random.nextGaussian()));
            VectorUtil.l2normalize(v);
            VectorUtil.scale(v, 2f + 8f * random.nextFloat());
            data.add(v);
        }
        var queries = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 10; i++) {
            var q = vts.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) q.set(d, -1f - Math.abs((float) random.nextGaussian()));
            VectorUtil.l2normalize(q);
            queries.add(q);
        }
        for (var q : queries) for (var v : data) assertTrue(DOT.compare(q, v) < 0);

        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        var index = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(4), 4,
                builders(), options);
        for (int i = 0; i < 500; i++) index.add(i);
        // Exact scores while cold, then codes reranked exactly.
        for (var q : queries) {
            var found = index.search(q, 10, 50, Bits.ALL).getNodes();
            assertEquals(10, found.length);
            for (var ns : found) assertEquals(DOT.compare(q, data.get(ns.node)), ns.score, 1e-5f);
        }
        for (int i = 500; i < data.size(); i++) index.add(i);
        while (index.isTraining()) Thread.onSpinWait();
        assertTrue(index.hasModel());
        for (var q : queries) {
            var found = index.search(q, 10, 50, Bits.ALL).getNodes();
            assertEquals(10, found.length);
            for (var ns : found) assertEquals(DOT.compare(q, data.get(ns.node)), ns.score, 0f);
        }
    }

    @Test
    public void aCallerSearchesTheGraphWithItsOwnSearcherInEitherPhaseAndAddsReportTheirBytes() {
        var data = vectors(3000, 11);
        var q = vectors(1, 12).get(0);
        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        var index = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(2), 2,
                builders(), options);
        // A caller's searcher (one that may resume), made once and pointed at the index's graph per search.
        var searcher = new GraphSearcher(index.graph());
        for (int i = 0; i < 500; i++) assertTrue("a cold insert adds a graph node", index.add(i) > 0);
        searcher.setView(index.graph().getView());
        var exact = searcher.search(index.searchScoreProviderFor(q), 5, 100, 0f, 0f, Bits.ALL).getNodes();
        int[] expected = exactTop(data, 500, q, 5, Bits.ALL);
        for (int i = 0; i < 5; i++) assertEquals(expected[i], exact[i].node);

        int last = data.size() - 1;
        for (int i = 500; i < last; i++) index.add(i);
        while (index.isTraining()) Thread.onSpinWait();
        assertTrue(index.hasModel());
        assertTrue("an insert after the switch adds a graph node and a code",
                index.add(last) > index.codes().bytesPerVector());

        // The caller's searcher, now with ASH scores reranked exactly: every score is exact.
        searcher.setView(index.graph().getView());
        var found = searcher.search(index.searchScoreProviderFor(q), 10, 40, 0f, 0f, Bits.ALL).getNodes();
        assertEquals(10, found.length);
        for (int i = 0; i < found.length; i++) {
            assertEquals(DOT.compare(q, data.get(found[i].node)), found[i].score, 1e-6f);
            if (i > 0) assertTrue(found[i - 1].score >= found[i].score);
        }
        // A prepared query scores with the same codes.
        var preparer = index.queryPreparer();
        var prepared = preparer.newState();
        preparer.prepare(q, prepared);
        var viaPrepared = index.search(prepared, 10, 40, Bits.ALL).getNodes();
        assertEquals(10, viaPrepared.length);
        for (var ns : viaPrepared) assertEquals(DOT.compare(q, data.get(ns.node)), ns.score, 1e-6f);
    }

    @Test
    public void addsReportTheHeapTheIndexHoldsAndNativeMemoryIsReportedApart() {
        var data = vectors(6000, 21);
        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        var index = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(2), 2,
                builders(), options);
        long heap = 0, nativeBytes = 0;
        for (int i = 0; i < data.size() - 1; i++) {
            heap += index.add(i);
            nativeBytes += index.takeNativeBytes();
        }
        while (index.isTraining()) Thread.onSpinWait();
        // The first insert after the switch reports the model and the codes of the vectors added while cold.
        heap += index.add(data.size() - 1);
        nativeBytes += index.takeNativeBytes();
        assertTrue(index.hasModel());

        long held = index.heapBytesUsed();
        // Inserts report conservatively: never less than the index holds, and per-thread scratch with headroom.
        assertTrue("reported heap " + heap + " vs held " + held, heap >= held && heap <= held + index.chargedScratchBytes());
        assertEquals("native memory is reported apart from heap", index.nativeBytesUsed(), nativeBytes);
        assertEquals(index.ramBytesUsed(), index.heapBytesUsed() + index.nativeBytesUsed());
    }

    @Test
    public void theTrainedModelProjectsQueriesAsTheOptionsSay() {
        var data = vectors(2000, 3);
        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        options.queryProjection = ASHQueryProjection.FP32;
        options.queryBatchSize = 4;
        var index = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(2), 2,
                builders(), options);
        for (int i = 0; i < data.size(); i++) index.add(i);
        while (index.isTraining()) Thread.onSpinWait();
        assertEquals(ASHQueryProjection.FP32, index.model().getQueryProjection());
        assertEquals(4, index.model().getQueryBatchSize());
    }

    @Test
    public void aFlushOnNoMoreVectorsThanProjectedDimensionsFinishesWithARandomProjection() {
        var data = vectors(400, 13);
        for (int n : new int[]{PROJECTED, 400}) {
            var options = new StreamingASHIndex.Options();
            options.trainingCount = 5000;
            options.finishModelAtFlush = true;
            var index = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(2), 2,
                    builders(), options);
            for (int i = 0; i < n; i++) index.add(i);
            assertFalse(index.hasModel());
            index.prepareForFlush();
            assertTrue(index.hasModel());
            assertEquals(n <= PROJECTED ? AsymmetricHashing.RANDOM : AsymmetricHashing.ITQ, index.model().optimizer);
            for (int i = 0; i < n; i++) assertEquals(index.model().encode(data.get(i)), index.codes().get(i));
            index.close();
        }
    }

    @Test
    public void aWarmIndexStartsWithTheTrainedModel() {
        var data = vectors(4000, 8);
        var queries = vectors(30, 9);
        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        var first = StreamingASHIndex.coldStart(new ListRandomAccessVectorValues(data, DIM), DOT, encodedBits(2), 2,
                builders(), options);
        for (int i = 0; i < data.size(); i++) first.add(i);
        while (first.isTraining()) Thread.onSpinWait();
        var model = first.model();
        assertEquals(AsymmetricHashing.ITQ, model.optimizer);
        var warm = StreamingASHIndex.withModel(new ListRandomAccessVectorValues(data, DIM), model, builders(),
                new StreamingASHIndex.Options());
        assertTrue(warm.hasModel());
        assertSame(model, warm.model());
        for (int i = 0; i < data.size(); i++) warm.add(i);
        assertFalse(warm.isTraining());
        double warmRecall = recall(warm, data, queries, 10, 40, Bits.ALL);
        double batch = batchRecall(model, data, queries, 10, 40, Bits.ALL);
        assertTrue("warm recall " + warmRecall + " vs batch " + batch, warmRecall > batch - 0.05);
    }
}
