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

package io.github.jbellis.jvector.quantization;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.List;
import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestEMeansClusterer extends RandomizedTest {
    /**
     * Well-separated blobs with k-means++ seeding: every blob should get its own centroid, so MSE ends near the
     * noise variance. (Uniform seeding can put two centroids in one blob, which no k-means variant undoes.)
     */
    @Test
    public void testRecoversSeparatedBlobs() {
        int k = 16, dim = 8, perBlob = 500;
        float noise = 0.05f;
        var points = blobs(k, dim, perBlob, noise, 42);
        var clusterer = new EMeansClusterer(points, k, 5, 128, Double.NaN, 7, true, EMeansClusterer.Revival.COST);
        var centroids = clusterer.cluster();
        double mse = EMeansClusterer.meanSquaredError(points, centroids, k);
        double expected = dim * noise * noise;
        assertTrue("mse " + mse + " should be near " + expected, mse < 1.5 * expected);
    }

    @Test
    public void testSameSeedIsReproducible() {
        var points = blobs(8, 4, 300, 0.3f, 1);
        for (var revival : EMeansClusterer.Revival.values()) {
            var a = new EMeansClusterer(points, 32, 3, 64, Double.NaN, 99, false, revival).cluster();
            var b = new EMeansClusterer(points, 32, 3, 64, Double.NaN, 99, false, revival).cluster();
            for (int i = 0; i < a.length(); i++) {
                assertEquals(revival.toString(), a.get(i), b.get(i), 0f);
            }
        }
    }

    @Test
    public void testCentroidsFiniteAndNotWorseThanLloydOnSmallSubspace() {
        // PQ-like: 8 dimensions, 256 clusters, unstructured data
        var points = gaussian(20_000, 8, 3);
        int k = 256;
        var lloyd = new KMeansPlusPlusClusterer(points, k).cluster(6, 0);
        double lloydMse = EMeansClusterer.meanSquaredError(points, lloyd, k);
        for (var revival : EMeansClusterer.Revival.values()) {
            var centroids = new EMeansClusterer(points, k, 5, 0, Double.NaN, 11, false, revival).cluster();
            for (int i = 0; i < centroids.length(); i++) {
                assertTrue(Float.isFinite(centroids.get(i)));
            }
            double emMse = EMeansClusterer.meanSquaredError(points, centroids, k);
            assertTrue(revival + ": e-means " + emMse + " vs lloyd " + lloydMse, emMse < 1.05 * lloydMse);
        }
    }

    @Test
    public void testScalingLaws() {
        // PQ default: 128k training points, 256 clusters, low-dimensional subspaces
        int b = EMeansClusterer.autoBatchSize(128_000, 256, 8, 3);
        assertEquals(Integer.bitCount(b), 1);
        assertTrue(b >= 256 && b <= 2048);
        double a = EMeansClusterer.autoAlpha0(128_000, 256, b, 3);
        assertTrue(a > 0 && a <= 1);
        // tiny inputs are capped at n / 2
        assertTrue(EMeansClusterer.autoBatchSize(10, 2, 8, 25) <= 5);
        // values from faiss/contrib/e_means/base.py _resolve_recipe
        assertEquals(512, EMeansClusterer.autoBatchSize(128_000, 256, 8, 3));
        assertEquals(0.0786601148208777, EMeansClusterer.autoAlpha0(128_000, 256, 512, 3), 1e-9);
        assertEquals(4096, EMeansClusterer.autoBatchSize(128_000, 256, 128, 3));
        assertEquals(0.5114538961310143, EMeansClusterer.autoAlpha0(128_000, 256, 4096, 3), 1e-9);
        assertEquals(16384, EMeansClusterer.autoBatchSize(1 << 20, 256, 768, 1));
        assertEquals(512, EMeansClusterer.autoBatchSize(80_000, 256, 4, 5));
        assertEquals(1, EMeansClusterer.autoBatchSize(10, 2, 8, 25));
    }

    /** Duplicate points: more clusters than distinct values must still produce finite, distinct-or-equal centroids. */
    @Test
    public void testDuplicatePointsStayFinite() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var points = new VectorFloat<?>[1000];
        for (int p = 0; p < points.length; p++) {
            points[p] = vts.createFloatVector(new float[]{p % 3, 0, 1, 2});
        }
        for (var revival : EMeansClusterer.Revival.values()) {
            var c = new EMeansClusterer(points, 16, 3, 0, Double.NaN, 5, false, revival).cluster();
            for (int i = 0; i < c.length(); i++) {
                assertTrue(revival.toString(), Float.isFinite(c.get(i)));
            }
            assertTrue(EMeansClusterer.meanSquaredError(points, c, 16) < 1e-6);
        }
    }

    /** The PQ switch trains with e-means, reconstructs no worse than Lloyd, and rejects unknown values. */
    @Test
    public void testProductQuantizationSwitch() {
        int dim = 32, m = 4;
        var ravv = new ListRandomAccessVectorValues(List.of(gaussian(20_000, dim, 4)), dim);
        String old = System.getProperty(ProductQuantization.CLUSTERER_PROPERTY);
        try {
            System.clearProperty(ProductQuantization.CLUSTERER_PROPERTY);
            double lloyd = reconstructionError(ProductQuantization.compute(ravv, m, 256, false), ravv);
            System.setProperty(ProductQuantization.CLUSTERER_PROPERTY, "emeans");
            var pq = ProductQuantization.compute(ravv, m, 256, false);
            double eMeans = reconstructionError(pq, ravv);
            assertTrue("e-means " + eMeans + " vs lloyd " + lloyd, eMeans < 1.02 * lloyd);
            // same seed per subspace, so training is reproducible
            assertEquals(eMeans, reconstructionError(ProductQuantization.compute(ravv, m, 256, false), ravv), 0);
            // anisotropic training falls back to Lloyd rather than failing
            ProductQuantization.compute(ravv, m, 256, false, 0.2f);
            System.setProperty(ProductQuantization.CLUSTERER_PROPERTY, "bogus");
            assertThrows(IllegalArgumentException.class, () -> ProductQuantization.compute(ravv, m, 256, false));
        } finally {
            if (old == null) System.clearProperty(ProductQuantization.CLUSTERER_PROPERTY);
            else System.setProperty(ProductQuantization.CLUSTERER_PROPERTY, old);
        }
    }

    private static double reconstructionError(ProductQuantization pq, ListRandomAccessVectorValues ravv) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var codes = (PQVectors) pq.encodeAll(ravv);
        var decoded = vts.createFloatVector(ravv.dimension());
        double sum = 0;
        for (int i = 0; i < ravv.size(); i++) {
            pq.decode(codes.get(i), decoded);
            sum += VectorUtil.squareL2Distance(ravv.getVector(i), decoded);
        }
        return sum / ravv.size();
    }

    private static VectorFloat<?>[] blobs(int count, int dim, int perBlob, float noise, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var rnd = new Random(seed);
        var points = new VectorFloat<?>[count * perBlob];
        for (int c = 0; c < count; c++) {
            float[] center = new float[dim];
            for (int i = 0; i < dim; i++) center[i] = rnd.nextFloat() * 20;
            for (int p = 0; p < perBlob; p++) {
                float[] v = new float[dim];
                for (int i = 0; i < dim; i++) v[i] = center[i] + (float) rnd.nextGaussian() * noise;
                points[c * perBlob + p] = vts.createFloatVector(v);
            }
        }
        return points;
    }

    private static VectorFloat<?>[] gaussian(int n, int dim, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var rnd = new Random(seed);
        var points = new VectorFloat<?>[n];
        for (int p = 0; p < n; p++) {
            float[] v = new float[dim];
            for (int i = 0; i < dim; i++) v[i] = (float) rnd.nextGaussian();
            points[p] = vts.createFloatVector(v);
        }
        return points;
    }
}
