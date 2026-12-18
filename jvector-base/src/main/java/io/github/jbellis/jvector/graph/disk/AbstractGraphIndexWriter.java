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

import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.IndexSimilarity;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.PageAlignment;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import org.agrona.collections.Int2IntHashMap;

import java.io.IOException;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.stream.Collectors;

/**
 * Abstract base class for writing graph indexes to disk.
 * @param <T> the type of the output writer
 */
public abstract class AbstractGraphIndexWriter<T extends IndexWriter> implements GraphIndexWriter {
    /** A magic number to indicate the file footer */
    public static final int FOOTER_MAGIC = 0x4a564244;
    /** The size of the offset in the footer. */
    public static final int FOOTER_OFFSET_SIZE = Long.BYTES;
    /** The size of the magic number in the footer. */
    public static final int FOOTER_MAGIC_SIZE = Integer.BYTES;
    /** The total size of the footer. */
    public static final int FOOTER_SIZE = FOOTER_MAGIC_SIZE + FOOTER_OFFSET_SIZE;
    final int version;
    final ImmutableGraphIndex graph;
    final OrdinalMapper ordinalMapper;
    final int dimension;
    final Map<FeatureId, Feature> featureMap;
    final T out; /* output for graph nodes and inline features */
    final long headerSize;

    volatile int maxOrdinalWritten = -1;
    final List<Feature> inlineFeatures;
    final GraphIndexFormat graphIndexFormat;
    /** Placement of base-layer records. */
    final L0Layout l0Layout;
    /** Why a requested page alignment was not applied, or null. */
    String alignmentNote;

    AbstractGraphIndexWriter(T out,
                             int version,
                             ImmutableGraphIndex graph,
                             OrdinalMapper oldToNewOrdinals,
                             int dimension,
                             EnumMap<FeatureId, Feature> features)
    {
        graphIndexFormat = GraphIndexFormatFactory.forVersion(version);
        if (graph.isHierarchical() && !graphIndexFormat.supportsMultiLayer()) {
            throw new IllegalArgumentException("Multilayer graphs must be written with version 4 or higher");
        }
        this.version = version;
        this.graph = graph;
        this.ordinalMapper = oldToNewOrdinals;
        this.dimension = dimension;

        this.featureMap = graphIndexFormat.orderFeatures(features);
        // Header-only features, such as page alignment, add no bytes to records, so they are not inline features.
        this.inlineFeatures = this.featureMap.values().stream()
                .filter(f -> !(f instanceof SeparatedFeature) && !f.id().isHeaderOnly())
                .collect(Collectors.toList());

        long fusedFeaturesCount = this.inlineFeatures.stream().filter(Feature::isFused).count();
        if (fusedFeaturesCount > 1) {
            throw new IllegalArgumentException("At most one fused feature is allowed");
        }
        if (fusedFeaturesCount == 1 && !graphIndexFormat.supportsFeature(FeatureId.FUSED_PQ)) {
            throw new IllegalArgumentException("Fused features require version 6 or higher");
        }
        this.out = out;
        // create a mock Header to determine the correct size
        var layerInfo = CommonHeader.LayerInfo.fromGraph(graph, ordinalMapper);
        var ch = new CommonHeader(version, dimension, 0, layerInfo, 0);
        var placeholderHeader = new Header(ch, featureMap);
        this.headerSize = placeholderHeader.size();
        int recordBytes = L0Layout.recordBytes(inlineFeatures.stream().mapToInt(Feature::featureSize).sum(), graph.getDegree(0));
        var alignment = (PageAlignment) featureMap.get(FeatureId.PAGE_ALIGNMENT);
        this.l0Layout = alignment == null ? L0Layout.unaligned(recordBytes) : L0Layout.aligned(recordBytes, alignment.pageBytes());
    }

    /**
     * Describes how base-layer records are placed: their size and, for page-aligned indexes, how many share a
     * page and how much padding that adds; or why a requested alignment was not applied.
     */
    public String describeRecordLayout() {
        return alignmentNote == null ? l0Layout.toString() : l0Layout + "; " + alignmentNote;
    }

    /**
     * Gets the maximum ordinal written so far.
     * @return the maximum ordinal written so far, or -1 if no ordinals have been written yet
     */
    public int getMaxOrdinal() {
        return maxOrdinalWritten;
    }

    /**
     * Gets the set of features.
     * @return the feature set
     */
    public Set<FeatureId> getFeatureSet() {
        // The similarity is written among the header's features but is a property of the index, not a feature.
        if (!featureMap.containsKey(FeatureId.SIMILARITY)) return featureMap.keySet();
        var features = EnumSet.copyOf(featureMap.keySet());
        features.remove(FeatureId.SIMILARITY);
        return features;
    }

    WriteContext createContext(long startOffset) {
        return new WriteContext(graph, ordinalMapper, featureMap, inlineFeatures, startOffset, headerSize, dimension, l0Layout);
    }

    long featureOffsetForOrdinal(long startOffset, int ordinal) {
        return graphIndexFormat.featureOffsetForOrdinal(createContext(startOffset), ordinal);
    }

    /**
     * Computes sequential renumbering for graph ordinals.
     * @param graph the graph index to renumber
     * @return a Map of old to new graph ordinals where the new ordinals are sequential starting at 0,
     * while preserving the original relative ordering in `graph`.  That is, for all node ids i and j,
     * if i &lt; j in `graph` then map[i] &lt; map[j] in the returned map.  "Holes" left by
     * deleted nodes are filled in by shifting down the new ordinals.
     * @deprecated The returned map holds at most about 349M entries; use {@link #sequentialMapper}, which has no
     * such limit and costs no memory when the graph has no holes.
     */
    @Deprecated
    public static Map<Integer, Integer> sequentialRenumbering(ImmutableGraphIndex graph) {
        try (var view = graph.getView()) {
            Int2IntHashMap oldToNewMap = new Int2IntHashMap(-1);
            int nextOrdinal = 0;
            for (int i = 0; i < view.getIdUpperBound(); i++) {
                if (view.contains(0, i)) {
                    oldToNewMap.put(i, nextOrdinal++);
                }
            }
            return oldToNewMap;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Computes sequential renumbering for graph ordinals, as {@link #sequentialRenumbering} does, as an
     * {@link OrdinalMapper}: new ordinals are sequential from 0 and keep the original relative order, and "holes"
     * left by deleted nodes are filled in by shifting down the new ordinals.
     * <p>
     * A graph without holes gets an {@link OrdinalMapper.IdentityMapper}. Otherwise a sparse graph (fewer than one
     * node per eight ordinals) is mapped by hash maps and a denser one by arrays, so any graph whose ordinals fit in
     * an int can be renumbered. It is not safe to call this while the graph is being modified.
     * @param graph the graph index to renumber
     */
    public static OrdinalMapper sequentialMapper(ImmutableGraphIndex graph) {
        try (var view = graph.getView()) {
            int oldOrdinalUpperBound = view.getIdUpperBound();
            int nodeCount = graph.size(0);
            if (nodeCount == oldOrdinalUpperBound) {
                return new OrdinalMapper.IdentityMapper(oldOrdinalUpperBound - 1);
            }
            // a sparse mapper holds at most oldOrdinalUpperBound / 8 < 2^28 nodes, within its hash maps' capacity
            OrdinalMapper.MutableOrdinalMapper mapper = oldOrdinalUpperBound / 8 > nodeCount
                    ? new OrdinalMapper.SparseOrdinalMapper()
                    : new OrdinalMapper.DenseOrdinalMapper(oldOrdinalUpperBound, nodeCount);
            int nextOrdinal = 0;
            for (int i = 0; i < oldOrdinalUpperBound; i++) {
                if (view.contains(0, i)) {
                    mapper.set(i, nextOrdinal++);
                }
            }
            return mapper;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Write the {@link Header} as a footer for the graph index.
     * <p>
     * To read the graph later, we will perform the following steps:
     * <ol>
     *     <li> Find the magic number at the end of the slice
     *     <li> Read the header offset from the end of the slice
     *     <li> Read the header
     *     <li> Read the neighbors offsets and graph metadata
     * </ol>
     * @param headerOffset the offset of the header in the slice
     * @throws IOException IOException
     */
    void writeFooter(ImmutableGraphIndex.View view, long headerOffset, long startOffset) throws IOException {
        graphIndexFormat.writeFooter(createContext(startOffset), headerOffset, out);
    }

    /**
     * Writes the index header, including the graph size, so that OnDiskGraphIndex can open it.
     * The output IS flushed.
     * @param view the graph index view
     * @param startOffset the start offset
     * @throws IOException if an I/O error occurs
     */
    protected synchronized void writeHeader(ImmutableGraphIndex.View view, long startOffset) throws IOException {
        graphIndexFormat.writeHeader(createContext(startOffset), out);
    }

    void writeSparseLevels(ImmutableGraphIndex.View view, Map<FeatureId, IntFunction<Feature.State>> featureStateSuppliers, long startOffset) throws IOException {
        graphIndexFormat.writeSparseLevels(createContext(startOffset), out, featureStateSuppliers);
    }

    void writeSeparatedFeatures(Map<FeatureId, IntFunction<Feature.State>> featureStateSuppliers, long startOffset) throws IOException {
        graphIndexFormat.writeSeparatedFeatures(createContext(startOffset), out, featureStateSuppliers);
    }

    /**
     * Builder for {@link AbstractGraphIndexWriter}, with optional features.
     * <p>
     * Subclasses should implement `reallyBuild` to return the appropriate type.
     * <p>
     * K - the type of the writer to build
     * T - the type of the output stream
     * @param <K> the type of the writer to build
     * @param <T> the type of the output stream
     */
    public abstract static class Builder<K extends AbstractGraphIndexWriter<T>, T extends IndexWriter> {
        final ImmutableGraphIndex graphIndex;
        final EnumMap<FeatureId, Feature> features;
        // null until build() for a builder that opens its own output (see openOutput)
        T out;
        OrdinalMapper ordinalMapper;
        int version;
        int pageAlignment;
        IndexSimilarity similarity;

        /**
         * Constructs a Builder.
         * @param graphIndex the graph index
         * @param out the output writer
         */
        public Builder(ImmutableGraphIndex graphIndex, T out) {
            this.graphIndex = graphIndex;
            this.out = out;
            this.features = new EnumMap<>(FeatureId.class);
            this.version = OnDiskGraphIndex.CURRENT_VERSION;
        }

        /**
         * Opens the output of a builder constructed without one. {@link #build} calls it once the settings are
         * checked, so a refused build opens no file.
         * @return the output
         * @throws IOException if the output cannot be opened
         */
        protected T openOutput() throws IOException {
            throw new IllegalStateException("No output to write to");
        }

        /**
         * Sets the version.
         * @param version the version
         * @return this builder
         */
        public Builder<K, T> withVersion(int version) {
            if (version > OnDiskGraphIndex.CURRENT_VERSION) {
                throw new IllegalArgumentException("Unsupported version: " + version);
            }

            this.version = version;
            return this;
        }

        /**
         * Places base-layer node records so that none crosses a {@code pageBytes} boundary, counted from the start
         * of the file, so reading one node from disk reads only the pages its record needs; an index written at a
         * start offset pads its header so its records still line up with the file's pages. Records that fit in a
         * page are packed as many per page as fit; larger records each start on a page and are padded to whole
         * pages, but only when their last page would be at least half full, since otherwise the padding costs more
         * space than the page reads it saves (the index is then written unaligned; {@link #build()} still
         * succeeds and {@link AbstractGraphIndexWriter#describeRecordLayout()} says why). The header is padded to
         * whole pages. This helps indexes served from disk, where each page read costs a device read; it does not
         * change search results. Requires format version 7 or later.
         *
         * @param pageBytes the page size in bytes, a power of two from 512 to 1 MiB; 4096 matches common
         *                  operating-system page and SSD sector sizes
         * @return this builder
         */
        public Builder<K, T> withPageAlignment(int pageBytes) {
            if (pageBytes < 512 || pageBytes > (1 << 20) || Integer.bitCount(pageBytes) != 1) {
                throw new IllegalArgumentException("Page alignment must be a power of two from 512 to 1048576: " + pageBytes);
            }
            this.pageAlignment = pageBytes;
            return this;
        }

        /**
         * Sets the similarity a version 7 index records, for a graph that does not know its own (one built with a
         * caller's own {@link io.github.jbellis.jvector.graph.similarity.BuildScoreProvider} that does not say, or
         * read from a file that does not record it). A graph that knows its similarity records that one, and this
         * must agree with it. Earlier versions record no similarity.
         *
         * @param similarity the similarity of an index over float vectors
         * @return this builder
         */
        public Builder<K, T> withSimilarity(VectorSimilarityFunction similarity) {
            this.similarity = new IndexSimilarity(similarity);
            return this;
        }

        /**
         * As {@link #withSimilarity(VectorSimilarityFunction)}, for an index over int8 vectors.
         *
         * @param similarity the similarity of an index over int8 vectors
         * @return this builder
         */
        public Builder<K, T> withSimilarity(ByteVectorSimilarityFunction similarity) {
            this.similarity = new IndexSimilarity(similarity);
            return this;
        }

        /**
         * Returns where in the file the index starts; page alignment counts pages from the start of the file.
         * @return the start offset, 0 for writers that always start at the beginning of their output
         */
        protected long startOffset() {
            return 0;
        }

        /**
         * Adds a feature. Page alignment is set with {@link #withPageAlignment} instead, and the similarity is taken
         * from the graph or set with {@link #withSimilarity}.
         * @param feature the feature
         * @return this builder
         */
        public Builder<K, T> with(Feature feature) {
            if (feature.id() == FeatureId.PAGE_ALIGNMENT) {
                throw new IllegalArgumentException("Use withPageAlignment instead of adding PAGE_ALIGNMENT directly");
            }
            if (feature.id() == FeatureId.SIMILARITY) {
                throw new IllegalArgumentException("The similarity is taken from the graph or set with withSimilarity");
            }
            features.put(feature.id(), feature);
            return this;
        }

        /**
         * Sets the ordinal mapper.
         * @param ordinalMapper the ordinal mapper
         * @return this builder
         */
        public Builder<K, T> withMapper(OrdinalMapper ordinalMapper) {
            this.ordinalMapper = ordinalMapper;
            return this;
        }

        /**
         * Builds the writer.
         * @return the writer
         * @throws IOException if an I/O error occurs
         */
        public K build() throws IOException {
            var format = GraphIndexFormatFactory.forVersion(version);
            for (var featureId : features.keySet()) {
                if (!format.supportsFeature(featureId)) {
                    throw new IllegalArgumentException(String.format(
                            "Feature %s is not supported by version %d (supported features: %s)",
                            featureId, version, format.getSupportedFeatures()));
                }
            }

            int dimension;
            if (features.containsKey(FeatureId.INLINE_VECTORS)) {
                dimension = ((InlineVectors) features.get(FeatureId.INLINE_VECTORS)).dimension();
            } else if (features.containsKey(FeatureId.INLINE_BYTE_VECTORS)) {
                dimension = ((InlineByteVectors) features.get(FeatureId.INLINE_BYTE_VECTORS)).dimension();
            } else if (features.containsKey(FeatureId.NVQ_VECTORS)) {
                dimension = ((NVQ) features.get(FeatureId.NVQ_VECTORS)).dimension();
            } else if (features.containsKey(FeatureId.SEPARATED_VECTORS)) {
                dimension = ((SeparatedVectors) features.get(FeatureId.SEPARATED_VECTORS)).dimension();
            } else if (features.containsKey(FeatureId.SEPARATED_BYTE_VECTORS)) {
                dimension = ((SeparatedByteVectors) features.get(FeatureId.SEPARATED_BYTE_VECTORS)).dimension();
            } else if (features.containsKey(FeatureId.SEPARATED_NVQ)) {
                dimension = ((SeparatedNVQ) features.get(FeatureId.SEPARATED_NVQ)).dimension();
            } else if (features.containsKey(FeatureId.INLINE_AINT8_VECTORS)) {
                dimension = ((InlineAffineInt8Vectors) features.get(FeatureId.INLINE_AINT8_VECTORS)).dimension();
            } else {
                throw new IllegalArgumentException("Inline or separated vector feature must be provided");
            }

            if (ordinalMapper == null) {
                ordinalMapper = sequentialMapper(graphIndex);
            }
            // Versions before 4 record no id upper bound: a reader takes it to be the node count, so a gap would
            // hide the nodes numbered past it.
            if (version < 4 && ordinalMapper.maxOrdinal() + 1 > graphIndex.size(0)) {
                throw new IllegalArgumentException(String.format(
                        "Version %d cannot store gaps in the ordinal space: the mapper's ordinals [0..%d] exceed the"
                        + " graph's %d nodes. Use version 4 or later, or a mapper without gaps",
                        version, ordinalMapper.maxOrdinal(), graphIndex.size(0)));
            }
            // Recomputed on every build, so a builder can be built again.
            features.remove(FeatureId.SIMILARITY);
            if (format.supportsFeature(FeatureId.SIMILARITY)) {
                features.put(FeatureId.SIMILARITY, recordedSimilarity());
            }
            features.remove(FeatureId.PAGE_ALIGNMENT);
            String note = null;
            if (pageAlignment > 0) {
                if (!format.supportsFeature(FeatureId.PAGE_ALIGNMENT)) {
                    throw new IllegalArgumentException("Page alignment requires format version 7 or later; version " + version + " does not support it");
                }
                int inlineBytes = features.values().stream()
                        .filter(f -> !(f instanceof SeparatedFeature))
                        .mapToInt(Feature::featureSize).sum();
                int recordBytes = L0Layout.recordBytes(inlineBytes, graphIndex.getDegree(0));
                if (L0Layout.alignmentPays(recordBytes, pageAlignment)) {
                    features.put(FeatureId.PAGE_ALIGNMENT, new PageAlignment(pageAlignment, 0));
                    var layerInfo = CommonHeader.LayerInfo.fromGraph(graphIndex, ordinalMapper);
                    var common = new CommonHeader(version, dimension, 0, layerInfo, 0);
                    int unpadded = new Header(common, format.orderFeatures(features)).size();
                    // pages are counted from the start of the file, so the graph may start anywhere in it
                    int headerPad = (int) ((pageAlignment - (startOffset() + unpadded) % pageAlignment) % pageAlignment);
                    features.put(FeatureId.PAGE_ALIGNMENT, new PageAlignment(pageAlignment, headerPad));
                } else {
                    note = String.format("%d-byte page alignment not applied: the last of the record's pages would be"
                            + " under half full, so padding would cost more space than the page reads it saves",
                            pageAlignment);
                }
            }
            boolean opened = out == null;
            if (opened) out = openOutput();
            K writer;
            try {
                writer = reallyBuild(dimension);
            } catch (RuntimeException e) {
                if (opened) {
                    try {
                        out.close();
                    } catch (IOException closing) {
                        e.addSuppressed(closing);
                    }
                    out = null;
                }
                throw e;
            }
            writer.alignmentNote = note;
            return writer;
        }

        /**
         * The similarity the index records: the graph's own, or the one set with {@link #withSimilarity}, which must
         * agree with it and with the kind of vectors the index stores.
         */
        private IndexSimilarity recordedSimilarity() {
            var graphSimilarity = graphIndex.similarityFunction() != null
                    ? new IndexSimilarity(graphIndex.similarityFunction())
                    : graphIndex.byteSimilarityFunction() != null
                            ? new IndexSimilarity(graphIndex.byteSimilarityFunction()) : null;
            if (graphSimilarity != null && similarity != null && !graphSimilarity.equals(similarity)) {
                throw new IllegalArgumentException("The graph was built for similarity " + graphSimilarity
                        + ", not " + similarity);
            }
            var recorded = graphSimilarity != null ? graphSimilarity : similarity;
            if (recorded == null) {
                throw new IllegalArgumentException("A version " + version + " index records its similarity, and this"
                        + " graph does not know its own: set it with withSimilarity");
            }
            boolean byteVectors = features.containsKey(FeatureId.INLINE_BYTE_VECTORS)
                    || features.containsKey(FeatureId.SEPARATED_BYTE_VECTORS);
            if (byteVectors != (recorded.byteSimilarityFunction() != null)) {
                throw new IllegalArgumentException("An index over " + (byteVectors ? "int8" : "float")
                        + " vectors cannot record similarity " + recorded);
            }
            // The index's similarity governs everything in it; a model that records its own must agree.
            var fusedASH = (FusedASH) features.get(FeatureId.FUSED_ASH);
            if (fusedASH != null && fusedASH.getASH().similarityFunction() != recorded.similarityFunction()) {
                throw new IllegalArgumentException("The index's similarity is " + recorded + ", but its fused ASH"
                        + " model was trained for " + fusedASH.getASH().similarityFunction());
            }
            var aint8 = (InlineAffineInt8Vectors) features.get(FeatureId.INLINE_AINT8_VECTORS);
            if (aint8 != null && aint8.getQuantization().similarityFunction() != recorded.similarityFunction()) {
                throw new IllegalArgumentException("The index's similarity is " + recorded + ", but its inline AINT8"
                        + " rows were quantized for " + aint8.getQuantization().similarityFunction());
            }
            return recorded;
        }

        /**
         * Actually builds the writer with the given dimension.
         * @param dimension the dimension
         * @return the writer
         * @throws IOException if an I/O error occurs
         */
        protected abstract K reallyBuild(int dimension) throws IOException;

        /**
         * Sets the ordinal mapping.
         * @param oldToNewOrdinals the old to new ordinals map
         * @return this builder
         */
        public Builder<K, T> withMap(Map<Integer, Integer> oldToNewOrdinals) {
            return withMapper(new OrdinalMapper.MapMapper(oldToNewOrdinals));
        }

        /**
         * Gets a feature by ID.
         * @param featureId the feature ID
         * @return the feature
         */
        public Feature getFeature(FeatureId featureId) {
            return features.get(featureId);
        }
    }
}
