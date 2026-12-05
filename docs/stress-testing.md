# Randomized stress testing

`jvector-examples/run-stress.py` runs BenchYAML on randomly generated index
configurations and records how each one ends. Each case samples a dataset, an
index type (in memory, on disk, streaming), construction and search compression
(None, ASH, PQ, BQ), reranking (None, FP32, NVQ), graph settings and search
settings, within the rules BenchYAML documents in the
[BenchYAML Guide](benchyaml-guide.md). It writes the case as an index-parameters
YAML and runs it in a JVM of its own, so a crash ends one case and leaves its
`hs_err` file behind.

The script looks for:

- **Exceptions and crashes** anywhere in training, construction, writing,
  reloading or search, with assertions enabled (`-ea`). Before measuring, BenchYAML
  also checks that every query returns the same results when repeated, and that
  queued searches match serial ones (`jvector.bench.verifyConcurrentResults`). A
  query that differs is checked again with a freshly prepared query: the check runs
  before warmup, and a Panama kernel compiled between two searches can round a
  score differently and reorder a tie. A query that matches when checked again is
  counted in the run's `transients` column; more than 1% of queries (at least 10)
  that only match when checked again, or any that never match, fail the run.
- **Recall collapses.** Each result row must reach a recall floor that depends on
  how much the search can be expected to lose; see [Recall floors](#recall-floors).
- **Differences between implementations.** A share of the cases also runs under
  other variants, such as the Panama provider or the native provider capped at
  AVX2, and their recall is compared row by row.

## Prerequisites

On a Linux x86-64 or AArch64 machine:

- JDK 22 or newer (the native provider needs it), with `JAVA_HOME` set.
- Maven, and the native toolchain from [Building and installing](building-and-installing.md):
  GCC 12 or newer, Meson and Ninja.
- Python 3.8 or newer. The script uses only the standard library.
- Disk for the datasets (about 2 GB for the default ones) and for failed cases,
  which keep their indexes.

## Run it

From the repository root, a first short run:

```sh
python3 jvector-examples/run-stress.py run --output ~/jvector-stress/first --cases 20
```

The script builds `jvector-examples` with its dependencies (`mvn package
-DskipTests`, logged to `jvector-examples/target/stress-build.log`), downloads the
datasets it samples on first use into `dataset_cache/`, and prints one line per run:

```
Seed 1712093344, source 2b44bdaa3..., variants ['native', 'panama'], output /home/me/jvector-stress/first
00000-478163327  native         pass        41.2s  gecko-100k onDisk build=PQ search=ASH rerank=NVQ
00001-107420369  native         pass        18.9s  e5-small-v2-100k inMemory build=None search=BQ rerank=FP32
00001-107420369  panama         pass        25.0s  e5-small-v2-100k inMemory build=None search=BQ rerank=FP32
...
```

The exit status is 0 when every run passed and 1 otherwise.

For an overnight run, give it a time budget and keep it running after you log out:

```sh
nohup python3 jvector-examples/run-stress.py run --output ~/jvector-stress/night \
    --hours 10 --data /data/vectors > ~/jvector-stress/night.log 2>&1 &
tail -f ~/jvector-stress/night.log
```

`--hours` stops starting new cases after that time; the case in progress finishes.
Ctrl-C (or `kill -INT`) stops the run at once, kills its JVM and still writes the
summary. To build once and reuse the jar across runs, pass `--jar`:

```sh
mvn -q package -DskipTests -pl jvector-examples -am
python3 jvector-examples/run-stress.py run --output ~/jvector-stress/a --cases 50 \
    --jar jvector-examples/target/jvector-examples-*-jar-with-dependencies.jar
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--output DIR` | required | Directory for the cases and results. A later run into the same directory adds to it. |
| `--cases N`, `--hours H` | one is required | Stop after N cases, or stop starting cases after H hours; with both, whichever comes first. |
| `--seed S` | random | Master seed. The seed is printed and saved in `runs.jsonl`; the same seed, datasets and variants regenerate the same cases. |
| `--datasets NAME...` | `e5-small-v2-100k gecko-100k cohere-english-v3-100k glove-50-angular sift-128-euclidean` | Datasets to sample from. Any of the public datasets listed in the script's `DATASETS` table; it covers dot-product and Euclidean data from 25 to 1536 dimensions. |
| `--variants V...` | `native panama` | Each is `native`, `panama` or `default` (scalar Java), and `native@ISA` caps the native kernels, for example `native@avx2`, `native@sse42`, or `native@neon` on AArch64. The first variant runs every case. |
| `--compare-rate F` | `0.25` | Fraction of cases that also run under the other variants. |
| `--data DIR` | `<repo>/dataset_cache` | Where datasets are downloaded and reused. |
| `--catalog FILE` | none | An extra dataset catalog, for datasets outside the public catalog; `${JVECTOR_BENCH_DATA_DIR}` in it becomes `--data`. Add the dataset and its dimension to `DATASETS` in the script. |
| `--jar FILE` | build the checkout | A BenchYAML jar-with-dependencies to run. |
| `--java-home DIR` | `$JAVA_HOME` | JDK to build and run with. |
| `--heap SIZE` | `16g` | Maximum heap per JVM. |
| `--timeout S` | `1800` | Seconds before a JVM is killed and the run counted as a timeout. |
| `--no-assertions` | off | Run with `-da` instead of `-ea`. |
| `--jvm-arg ARG` | none | Extra JVM argument, repeatable, for example `--jvm-arg=-XX:+UseZGC`. |
| `--recall-floor F` | `0.5` | The strict recall floor; see [Recall floors](#recall-floors). |
| `--recall-floor-unreranked F` | `0.2` | The loose recall floor; see [Recall floors](#recall-floors). |
| `--recall-floor-bq F` | `0.05` | The recall floor for cases that search or build with BQ; see [Recall floors](#recall-floors). |
| `--compare-tolerance F` | `0.03` | Largest recall difference between two variants of a case. Graph construction is concurrent, so two builds of one configuration differ a little. |
| `--keep-artifacts` | off | Keep the indexes and caches of passing runs too. |
| `--on-disk-version N` | the checkout's `default.yml` | `onDiskIndexVersion` written into each case. |

## Outcomes

| Outcome | Meaning |
| --- | --- |
| `pass` | The JVM exited normally and every row's recall is above its floor. |
| `low-recall` | A row's recall is below its floor. |
| `mismatch` | This variant's recall differs from the first variant's on a matching row by more than the tolerance. |
| `rejected` | BenchYAML's configuration checks rejected the case. The sampler only generates configurations the guide allows, so this is either a sampler bug or a rule that BenchYAML enforces but does not document. |
| `error` | The JVM exited with an exception. |
| `crash` | The JVM died on a signal or wrote an `hs_err` file. |
| `timeout` | The JVM ran longer than `--timeout` and was killed. |

## Recall floors

A floor that suits exact search would fail every small compressed code, so each
row gets the floor for what it searched with:

| Row | Floor |
| --- | --- |
| Search scores source vectors (search compression `None`) | `--recall-floor` (0.5) |
| ASH or PQ codes of at least one bit per original dimension, reranked with FP32 or NVQ, overquery 2 or more | `--recall-floor` (0.5) |
| BQ search or BQ construction, reranked or not | `--recall-floor-bq` (0.05) |
| Any other row with codes of at least one bit per dimension | `--recall-floor-unreranked` (0.2) |
| Codes under one bit per dimension | a quarter of `--recall-floor-unreranked` (0.05) |

The lowest floors only catch a collapse, such as codes scored against the wrong
vectors. BQ gets one because its recall depends heavily on the data: on
e5-small-v2 with `outDegree: 8` it reached 0.09 at overquery 1, reranked. A graph
built from BQ codes is weak whatever searches it: exact search on one reached 0.43. `cases.csv` records each case's `code_bits_per_dim`. A `low-recall` run
is worth a look, not proof of a bug: graph settings such as `outDegree: 8` without
hierarchy can be weak on hard datasets. Raise or lower the floors for your
datasets once you have seen a few runs.

## Results

```
<output>/
  runs.jsonl               one line per invocation: seed, first case, source commit, jar,
                           datasets, variants and arguments
  cases.jsonl              one record per case and variant, appended as runs finish
  cases.csv                the same as a table: outcome, detail, time, transients (queries
                           that matched only when checked again) and the sampled settings
  results.csv              every BenchYAML result row (recall, QPS, visited nodes, build time),
                           with the case, variant and outcome
  summary.txt              outcome counts, the runs that did not pass, failure rates by
                           setting, and failures grouped by message
  cases/<case>/
    index.yml              the generated index parameters
    <variant>/
      command.txt          the exact command, to rerun the JVM by hand
      output.log           BenchYAML's console output and any stack trace
      run.yml              the run configuration
      logging/             BenchYAML's experiments.csv
      hs_err_pid*.log      present after a JVM crash
```

Start with `summary.txt`. Its failure rates by setting show patterns such as
every failure having `search: BQ` or `streaming: Yes`, and its grouped messages
separate one bug hit fifty times from fifty different bugs. Then open the
`output.log` of a failing run.

`results.csv` has a column for every field any case logged; load it in a
spreadsheet or pandas to compare recall or build time across settings. Its
throughput (`search.throughput.avg_qps`) is measured cold, with no warmup and one
timed pass, and the variants of a case always run in the same order. It shows
large differences and nothing finer; to compare throughput, run the case's
`index.yml` with BenchYAML's default run configuration or `benchyaml-play.sh`.
`summarize` rebuilds the three summary files, for example after copying an output
directory from another machine:

```sh
python3 jvector-examples/run-stress.py summarize ~/jvector-stress/night
```

## Reproduce a failure

`replay` reruns a saved case with the same YAML and variants, into a new
`replay-<time>` directory inside the case, and prints each row's recall:

```sh
python3 jvector-examples/run-stress.py replay ~/jvector-stress/night/cases/00042-1181241943 \
    --jar jvector-examples/target/jvector-examples-*-jar-with-dependencies.jar
```

Pass `--variants` to replay under others, for example `--variants native@sse42
panama`. To debug, run the command in the run's `command.txt` from its directory,
adding JVM options such as `-agentlib:jdwp=...`, or copy `index.yml` and run it
with `benchyaml-play.sh`.

The same index can be built from the case alone: `index.yml` is a normal
index-parameters file.

## Notes

- Each case loads its dataset in a new JVM, so the small datasets keep cases short.
  Most cases take under a minute on a 16-core machine; streaming ASH cases with
  a cold start, single-worker builds and the 1M-vector datasets (glove, sift) take
  longer. Datasets above 300,000 vectors are never built on a single worker.
- ASH codes are sampled with at least 16 projected dimensions (a quarter of the
  dimension for smaller datasets), so a graph is never built or searched with
  scores close to noise.
- Runs do not reuse saved indexes or trained models; every case trains and
  builds from scratch.
- The sampler does not generate configurations that the guide says BenchYAML
  rejects. To add a setting, extend `sample_case` in the script and add it to
  `describe` so the summary breaks failures down by it.
- BenchYAML only adds vectors. Deletes, `cleanup()`, remapping and writing an
  index after deletes are outside what this script can test.
