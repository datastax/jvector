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

package io.github.jbellis.jvector.graph.disk;

import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedFeature;
import io.github.jbellis.jvector.graph.disk.feature.IndexSimilarity;
import io.github.jbellis.jvector.graph.disk.feature.PageAlignment;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;

/**
 * The size of an on-disk graph file, computed from its features and layer sizes without writing it.
 *
 * <p>The arithmetic follows {@link AbstractGraphIndexWriter} and {@link AbstractGraphIndexFormat}: a header,
 * one base-layer record per node (padded when page-aligned), one record per node of each upper layer, the
 * fused source codes of layer 1 (version 6 and later), separated features, and a footer that repeats the
 * header (version 5 and later). Given a graph's actual layer sizes the result is exact; with
 * {@link #expectedLayers} it is the expected size of a graph not yet built.</p>
 *
 * <p>It lives in this package to share the writer's package-private {@link L0Layout} and {@link Header}.</p>
 */
public final class DiskFootprint {
    /** Header bytes, including page-alignment padding. */
    public final long headerBytes;
    /** Base-layer records, including page-alignment padding. */
    public final long baseLayerBytes;
    /** Records of the layers above the base layer. */
    public final long upperLayerBytes;
    /** Fused source codes of layer 1, or of the entry node when there is no upper layer. */
    public final long fusedSourceBytes;
    /** Features stored after the graph rather than in its records. */
    public final long separatedBytes;
    /** Footer: a copy of the header, its offset and the footer magic. */
    public final long footerBytes;
    /** The base-layer record layout. */
    public final String recordLayout;

    private DiskFootprint(long headerBytes, long baseLayerBytes, long upperLayerBytes, long fusedSourceBytes,
                          long separatedBytes, long footerBytes, String recordLayout) {
        this.headerBytes = headerBytes;
        this.baseLayerBytes = baseLayerBytes;
        this.upperLayerBytes = upperLayerBytes;
        this.fusedSourceBytes = fusedSourceBytes;
        this.separatedBytes = separatedBytes;
        this.footerBytes = footerBytes;
        this.recordLayout = recordLayout;
    }

    /** Bytes of the whole file. */
    public long totalBytes() {
        return headerBytes + baseLayerBytes + upperLayerBytes + fusedSourceBytes + separatedBytes + footerBytes;
    }

    /**
     * The expected layer sizes of a graph of {@code size} nodes. Node levels are drawn as in
     * {@code GraphIndexBuilder}: with hierarchy a node reaches level {@code l} with probability
     * {@code degree(0)^-l}; without it every node stays in the base layer.
     *
     * @param degrees maximum degree per layer; the last entry applies to every higher layer
     */
    public static List<CommonHeader.LayerInfo> expectedLayers(int size, List<Integer> degrees, boolean addHierarchy) {
        var layers = new ArrayList<CommonHeader.LayerInfo>();
        layers.add(new CommonHeader.LayerInfo(size, degrees.get(0)));
        if (addHierarchy && degrees.get(0) > 1) {
            for (int level = 1; ; level++) {
                long nodes = Math.round(size * Math.pow(degrees.get(0), -level));
                if (nodes < 1) break;
                layers.add(new CommonHeader.LayerInfo((int) nodes, degrees.get(Math.min(level, degrees.size() - 1))));
            }
        }
        return layers;
    }

    /**
     * Sizes a graph file.
     *
     * @param version     on-disk format version
     * @param features    the graph's features, excluding page alignment
     * @param layers      size and maximum degree of each layer, base layer first
     * @param pageBytes   page alignment in bytes, or 0 for unaligned records
     */
    public static DiskFootprint of(int version, Map<FeatureId, Feature> features,
                                   List<CommonHeader.LayerInfo> layers, int pageBytes) {
        var format = GraphIndexFormatFactory.forVersion(version);
        var all = new EnumMap<>(features);
        // a version 7 index records its similarity in the header, the same size whichever it is
        if (format.supportsFeature(FeatureId.SIMILARITY)) {
            all.putIfAbsent(FeatureId.SIMILARITY, new IndexSimilarity(VectorSimilarityFunction.EUCLIDEAN));
        }
        int inlineBytes = all.values().stream()
                .filter(f -> !(f instanceof SeparatedFeature))
                .mapToInt(Feature::featureSize).sum();
        int recordBytes = L0Layout.recordBytes(inlineBytes, layers.get(0).degree);

        // as AbstractGraphIndexWriter.Builder.build, for a graph written at the start of its file
        var layout = L0Layout.unaligned(recordBytes);
        if (pageBytes > 0 && L0Layout.alignmentPays(recordBytes, pageBytes)) {
            all.put(FeatureId.PAGE_ALIGNMENT, new PageAlignment(pageBytes, 0));
            int unpadded = header(version, layers, format.orderFeatures(all)).size();
            all.put(FeatureId.PAGE_ALIGNMENT, new PageAlignment(pageBytes, (pageBytes - unpadded % pageBytes) % pageBytes));
            layout = L0Layout.aligned(recordBytes, pageBytes);
        }
        long headerBytes = header(version, layers, format.orderFeatures(all)).size();

        long upperBytes = 0;
        for (int level = 1; level < layers.size(); level++) {
            upperBytes += (long) layers.get(level).size * L0Layout.recordBytes(0, layers.get(level).degree);
        }

        long fusedBytes = 0;
        if (version >= 6) {
            for (var feature : all.values()) {
                if (feature.isFused()) {
                    long nodes = layers.size() > 1 ? layers.get(1).size : 1;
                    // each node's own code, written by the compressor, not the fused per-neighbor layout
                    int codeBytes = feature instanceof FusedASH
                            ? ((FusedASH) feature).getASH().compressedVectorSize()
                            : ((FusedFeature) feature).getCompressor().compressedVectorSize();
                    fusedBytes = nodes * (Integer.BYTES + codeBytes);
                }
            }
        }

        long separatedBytes = all.values().stream()
                .filter(f -> f instanceof SeparatedFeature)
                .mapToLong(f -> (long) layers.get(0).size * f.featureSize()).sum();

        long footerBytes = format.usesFooter() ? headerBytes + AbstractGraphIndexFormat.FOOTER_SIZE : 0;

        return new DiskFootprint(headerBytes, layout.totalBytes(layers.get(0).size), upperBytes, fusedBytes,
                separatedBytes, footerBytes, layout.toString());
    }

    private static Header header(int version, List<CommonHeader.LayerInfo> layers, Map<FeatureId, Feature> features) {
        return new Header(new CommonHeader(version, 0, 0, layers, layers.get(0).size), features);
    }
}
