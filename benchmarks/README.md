# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine


## CPU vs NumPy Alignment

### Test configuration
- Reference genome: 1,000,000 base pairs
- Guide length: 20 base pairs
- Maximum mismatches: 3
- Repetitions: 3 after warm-up
- Input: Reproducible synthetic DNA

### Results

| Metric | Python CPU | NumPy |
|---|---:|---:|
| Execution time | 2.9942 seconds | 0.1847 seconds |
| Matches found | 1 | 1 |

### Performance
- Measured speedup: 16.21x
- Result verification: Passed

### Notes
This is an initial synthetic benchmark.
It does not represent full human-genome performance.
GPU acceleration and large-genome memory optimization remain future work.
## Chunked NumPy Alignment

### Test configuration
- Reference genome: 1,000,000 base pairs
- Guide length: 20 base pairs
- Maximum mismatches: 3
- Chunk size: 100,000 base pairs
- Input: Reproducible synthetic DNA

### Results

| Metric | Standard NumPy | Chunked NumPy |
|---|---:|---:|
| Execution time | 0.1620 seconds | 0.1575 seconds |
| Matches found | 1 | 1 |

### Performance
- Chunked/standard execution time ratio: 0.97x
- Result verification: Passed
- Approximate measured time reduction: 2.8%

### Notes
This is a single-run synthetic benchmark, not a statistically
conclusive performance comparison.
Chunking reduces the size of intermediate comparison arrays.
The reference sequence is still encoded in memory in full.
Further memory optimization is needed for genome-scale FASTA processing.

## Streaming FASTA Alignment

### Test configuration
- Reference genome: 1,000,000 base pairs
- Guide length: 20 base pairs
- Maximum mismatches: 3
- Streaming chunk size: 100,000 base pairs
- Input: Reproducible synthetic FASTA

### Results

| Metric | Standard NumPy | Streaming |
|---|---:|---:|
| Execution time | 0.1666 seconds | 0.2252 seconds |
| Peak traced memory | 28.67 MB | 3.83 MB |
| Matches found | 2 | 2 |

### Performance
- Streaming traced-memory reduction: approximately 86.6%
- Standard/streaming traced-memory ratio: approximately 7.48x
- Streaming execution was approximately 35% slower in this run.
- Result verification: Passed

### Notes
This is a single-run synthetic benchmark.
Memory was measured using Python tracemalloc and does not
represent total process RAM or all native NumPy allocations.
The results demonstrate lower traced Python memory usage,
not a statistically conclusive performance improvement.

## Dask Distributed Alignment Benchmark

### Configuration
- Reference: 1,000,000 synthetic DNA base pairs
- Guide length: 20 base pairs
- Mismatch threshold: 3
- Chunk size: 100,000 base pairs
- Dask workers: 2 local workers, one thread each
- Scheduler: Local Dask cluster (`processes=False`)
- An exact guide match was inserted at position 500,000.

### Results

| Metric | Streaming | Dask |
|---|---:|---:|
| Runtime | 0.1928 s | 0.7434 s |
| Traced peak memory | 3.95 MB | 9.97 MB |
| Matches found | 2 | 2 |

- Result verification: PASSED
- Known exact-match verification: PASSED
- Dask runtime was approximately 3.86x the streaming runtime.
- Dask traced peak memory was approximately 2.52x the streaming result.

### Analysis and limitations

For this 1-million-base single-machine workload, Dask was slower than the streaming implementation. Cluster initialization, task scheduling, and result collection introduced overhead that outweighed the benefit of distributing this relatively small workload.

This benchmark demonstrates local Dask task scheduling, not multi-machine or multi-GPU execution. The workers used local threads (`processes=False`). Traced memory comes from Python `tracemalloc` and does not represent total process or system RAM.

The benchmark uses synthetic DNA and is not a human-genome performance measurement. Larger workloads and a multi-machine environment are needed to evaluate Dask's scalability.

## Dask Scalability and Process Memory Benchmark

### Requirements
- Run using the GeneWeaver Python environment.
- `dask` and `distributed` are required for Dask execution.
- `psutil` is required for process-tree RSS measurement.

### Usage

Run the default thread-based benchmark:

    python .\benchmarks\benchmark_dask.py

Run with separate worker processes:

    python .\benchmarks\benchmark_dask.py --processes

Example smaller test:

    python .\benchmarks\benchmark_dask.py --reference-size 600000 --chunk-size 100000 --workers 1 2 --batch-sizes 4 8 --repeats 2

### Memory metrics

- Traced MB measures client-process Python allocations using `tracemalloc`.
- Process RSS MB is the sampled RSS summed across the benchmark process and its descendants.
- In thread mode, worker memory is part of the benchmark process.
- In process mode, the total can include Dask worker and scheduler processes.
- Sampling can miss brief peaks, and summed RSS can double-count shared memory pages.

These measurements are local process-memory observations, not total system memory or worker-only memory.

## Adaptive Dask Scheduling Experiment

### Configuration

- Synthetic DNA reference: 5 million and 20 million base pairs.
- Chunk size: 100,000 base pairs.
- Guide length: 20 base pairs.
- Maximum mismatches: 3.
- Scheduling modes: fixed and adaptive.
- Initial task batch sizes: 1, 2, 4, 8, and 16 (5M); 1, 4, 8, and 16 (20M).
- Worker counts: 1, 2, 4, and 8 (5M); 1 and 2 (20M).
- Repetitions: 3 per configuration.
- Worker execution: local threads (`processes=False`).
- Every Dask result was verified against the streaming reference.

### Selected results

The following are median runtimes from the three repetitions.

| Reference size | Mode | Workers | Initial batch | Median runtime |
|---|---|---:|---:|---:|
| 5M | Fixed | 1 | 16 | 1.3830 s |
| 5M | Adaptive | 1 | 16 | 1.6528 s |
| 20M | Fixed | 2 | 8 | 5.1980 s |
| 20M | Adaptive | 2 | 8 | 4.7918 s |

At 5M bases, the fastest fixed configuration was approximately 16.3% faster than the fastest adaptive configuration. At 20M bases, adaptive scheduling was approximately 7.8% faster than fixed scheduling at the same two-worker, batch-size-8 configuration.

### Memory observations

Process-tree RSS was higher for adaptive scheduling in the measured configurations. For example:

- At 5M bases, one worker and initial batch size 16: fixed 154.92 MB; adaptive 281.33 MB.
- At 20M bases, two workers and initial batch size 8: fixed 262.44 MB; adaptive 291.28 MB.

These are sampled process-tree RSS measurements, not worker-only memory measurements. RSS can include shared pages and is sensitive to the local runtime environment.

### Interpretation and limitations

Adaptive scheduling adjusts the task batch size using observed end-to-end task completion latency. This latency includes queueing and scheduling time, not only worker execution time. The initial batch size is capped at 16 in adaptive mode, and the in-flight submission limit is bounded using the active worker count.

The results are workload-dependent: adaptive scheduling did not improve the 5M-base benchmark, but improved the 20M-base result at the tested two-worker, batch-size-8 configuration. It also showed higher process-tree RSS in the measured comparisons.

Adaptive scheduling therefore remains an opt-in experimental feature. Fixed scheduling remains the default. These synthetic, single-machine experiments do not establish performance for human-genome datasets or multi-machine clusters.

### Reproducing the experiments

5-million-base comparison:

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 5000000 --chunk-size 100000 --workers 1 2 4 8 --batch-sizes 1 2 4 8 16 --scheduling-modes fixed adaptive --repeats 3 --output .\benchmarks\dask_adaptive_5m.csv

20-million-base comparison:

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 20000000 --chunk-size 100000 --workers 1 2 --batch-sizes 1 4 8 16 --scheduling-modes fixed adaptive --repeats 3 --output .\benchmarks\dask_adaptive_20m.csv

## Process-Based Dask Scheduling Experiment

### Configuration

- Synthetic DNA reference sizes: 5 million and 20 million base pairs.
- Chunk size: 100,000 base pairs.
- Guide length: 20 base pairs.
- Maximum mismatches: 3.
- Scheduling modes: fixed and adaptive.
- Worker execution: separate Dask worker processes (`processes=True`).
- Repetitions: 3 per configuration.
- Every Dask result was verified against the streaming reference.

The 5M experiment tested 1, 2, 4, and 8 workers with batch sizes 1, 2, 4, 8, and 16. The 20M experiment tested 1 and 2 workers with batch sizes 1, 4, 8, and 16.

### Selected results

| Reference size | Mode | Workers | Initial batch | Median runtime |
|---|---|---:|---:|---:|
| 5M | Fixed | 1 | 16 | 3.3125 s |
| 5M | Adaptive | 1 | 2 | 3.1757 s |
| 20M | Fixed | 2 | 16 | 4.8080 s |
| 20M | Adaptive | 2 | 16 | 5.2322 s |

At 5M bases, adaptive was approximately 4.1% faster than fixed at the best observed configurations. At 20M bases, fixed was approximately 8.1% faster than adaptive.

### Memory and scaling observations

Process-tree RSS increased with worker count. In the 5M experiment, eight workers used approximately 680-735 MB of process-tree RSS and were substantially slower than one worker.

In the 20M experiment, two workers produced the fastest configurations among the tested worker counts.

Process-tree RSS is sampled across the benchmark process and its descendants. It can count shared pages more than once, and sampling may miss brief peaks.

### Interpretation and limitations

Separate worker processes introduce memory and startup overhead. They did not improve the best runtime over threads in the 5M experiment. At 20M, the best thread and process configurations were nearly tied.

Adaptive scheduling had a small advantage at 5M, while fixed scheduling was faster at 20M in the latest process run. These results are specific to the tested synthetic workloads and machine. They do not establish a universally optimal worker count or scheduling mode.

Adaptive scheduling remains opt-in, and fixed scheduling remains the default.

### Reproducing the experiments

5-million-base process-mode comparison:

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 5000000 --chunk-size 100000 --workers 1 2 4 8 --batch-sizes 1 2 4 8 16 --scheduling-modes fixed adaptive --repeats 3 --processes --output .\benchmarks\dask_process_5m.csv

20-million-base process-mode comparison:

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 20000000 --chunk-size 100000 --workers 1 2 --batch-sizes 1 4 8 16 --scheduling-modes fixed adaptive --repeats 3 --processes --output .\benchmarks\dask_process_20m.csv

## Serial Streaming vs Dask Performance Comparison

### Purpose and configuration

This experiment compares the streaming serial implementation against local thread-based Dask scheduling. It uses the same synthetic reference, guide, mismatch threshold, and chunk size for both implementations.

- Synthetic DNA reference sizes: 5 million and 20 million base pairs.
- Chunk size: 100,000 base pairs.
- Guide length: 20 base pairs.
- Maximum mismatches: 3.
- Dask scheduling modes: fixed and adaptive.
- Dask worker counts: 1, 2, 4, and 8.
- Initial task batch sizes: 1, 2, 4, 8, and 16.
- Repetitions: 3 per configuration, including the streaming baseline.
- Worker execution: local threads (`processes=False`).
- Every Dask result was verified against the streaming reference.

The 20M experiment used 1 and 2 workers, with batch sizes 1, 4, 8, and 16.

### Selected results

| Reference size | Execution mode | Configuration | Median runtime | Relative speed |
|---|---|---|---:|---:|
| 5M | Streaming | Serial | 0.8569 s | 1.00x |
| 5M | Dask fixed | 1 worker, batch 8 | 1.3992 s | 0.61x |
| 5M | Dask adaptive | 1 worker, batch 4 | 1.4510 s | 0.59x |
| 20M | Streaming | Serial | 3.3922 s | 1.00x |
| 20M | Dask fixed | 2 workers, batch 8 | 5.0109 s | 0.68x |
| 20M | Dask adaptive | 2 workers, batch 16 | 4.8122 s | 0.70x |

Relative speed is calculated as the streaming median runtime divided by the Dask median runtime. Values below 1.0x mean Dask was slower than serial streaming.

At 5M bases, the fastest Dask configuration was approximately 63% slower than streaming. At 20M bases, the fastest Dask configuration was approximately 42% slower.

### Memory observations

The streaming baseline's median client-process Python traced peak was approximately 3.95 MB at both reference sizes.

The fastest Dask configurations had median client-process traced peaks of approximately 13.86 MB at 5M and 45.33 MB at 20M.

These traced allocations are not directly equivalent to total process memory. Process-tree RSS is separately sampled across the benchmark process and its descendants. RSS may include shared pages and sampling can miss brief peaks.

### Interpretation and limitations

For both tested reference sizes, serial streaming outperformed every tested Dask configuration. Dask scheduling, task submission, and coordination overhead outweighed the benefits of parallel execution on this single-machine workload.

Adaptive scheduling improved the best Dask runtime over the best fixed configuration at 20M, but neither mode surpassed serial streaming. At 5M, fixed scheduling produced the fastest Dask result.

These results do not mean Dask cannot help with larger workloads, distributed execution, or different hardware. They show that Dask did not provide a single-machine runtime improvement for these particular synthetic workloads and configurations.

Streaming should remain the performance baseline for these tests. Dask remains an optional distributed-scheduling capability rather than a demonstrated speed optimization for these cases.

### Reproducing the experiments

5-million-base serial-versus-Dask comparison:

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 5000000 --chunk-size 100000 --workers 1 2 4 8 --batch-sizes 1 2 4 8 16 --scheduling-modes fixed adaptive --repeats 3 --output "$env:TEMP\geneweaver_serial_dask_5m_threads.csv"

20-million-base serial-versus-Dask comparison:

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 20000000 --chunk-size 100000 --workers 1 2 --batch-sizes 1 2 4 8 16 --scheduling-modes fixed adaptive --repeats 3 --output "$env:TEMP\geneweaver_serial_dask_20m_threads.csv"

## 50M Serial Streaming vs Dask Scalability Experiment

A third experiment evaluated a 50-million-base reference to investigate whether Dask could approach or exceed serial streaming performance at a larger workload.

The experiment used:
- Reference size: 50 million bases.
- Chunk size: 100,000.
- Guide length: 20 bases.
- Maximum mismatches: 3.
- Scheduling modes: fixed and adaptive.
- Workers: 1 and 2.
- Initial batch sizes: 8 and 16.
- Repeats: 3 per configuration.
- Execution mode: Dask threads, not processes.

### Serial baseline

| Execution mode | Median runtime | Client traced peak |
|---|---:|---:|
| Streaming serial | 8.1317 s | 3.97 MB |

### Dask results

| Scheduling mode | Workers | Batch size | Median runtime | Relative speed |
|---|---:|---:|---:|---:|
| Fixed | 1 | 8 | 13.9957 s | 0.58x |
| Fixed | 2 | 8 | 13.0068 s | 0.63x |
| Fixed | 1 | 16 | 12.6314 s | 0.64x |
| Fixed | 2 | 16 | 12.3915 s | 0.66x |
| Adaptive | 1 | 8 | 13.5618 s | 0.60x |
| Adaptive | 2 | 8 | 12.4886 s | 0.65x |
| Adaptive | 1 | 16 | 12.0024 s | 0.68x |
| Adaptive | 2 | 16 | 13.7969 s | 0.59x |

Relative speed is calculated as the streaming median runtime divided by the Dask median runtime. Values below 1.0x mean Dask was slower than serial streaming.

The fastest Dask configuration was adaptive scheduling with 1 worker and batch size 16. Its median runtime was 12.0024 seconds, approximately 47.6% slower than serial streaming.

### Memory observations

The serial streaming baseline had a median client-process Python traced peak of approximately 3.97 MB.

The fastest Dask configuration had:
- Client-process traced peak: 101.26 MB.
- Sampled process-tree RSS: 409.54 MB.

Across all Dask configurations, client-process traced peaks ranged from approximately 100.97 to 103.77 MB. Sampled process-tree RSS ranged from approximately 226.38 to 436.95 MB.

Traced allocations and process-tree RSS measure different aspects of memory usage and should not be treated as directly equivalent. RSS may include shared pages, and sampling can miss brief peaks.

### Interpretation and limitations

Serial streaming remained faster than all tested Dask configurations at 50M bases. Adaptive scheduling with one worker and batch size 16 produced the best Dask runtime, but scheduling overhead continued to outweigh the benefits of parallel execution.

Across the 5M, 20M, and 50M experiments, Dask did not demonstrate a runtime crossover against serial streaming on this machine.

These findings apply to the tested synthetic workloads, hardware, and single-machine configurations. They do not establish how Dask would perform on a distributed cluster or substantially different hardware.

Serial streaming remains the performance baseline. Dask remains an optional scheduling capability whose performance benefits have not yet been demonstrated for these workloads.

### Reproducing the 50M experiment

    .\.venv-cuda\Scripts\python.exe .\benchmarks\benchmark_dask.py --reference-size 50000000 --chunk-size 100000 --workers 1 2 --batch-sizes 8 16 --scheduling-modes fixed adaptive --repeats 3 --output "$env:TEMP\geneweaver_serial_dask_50m_threads.csv"

## Compact Dask Result Serialization Experiment

### Configuration

- Synthetic DNA reference: 5 million base pairs.
- Guide length: 10 base pairs.
- Maximum mismatches: 3.
- Chunk size: 100,000 base pairs.
- Dask workers: 1.
- Initial task batch size: 1.
- Scheduling mode: fixed.
- Worker execution: local threads (`processes=False`).
- Repetitions: 3 per configuration.
- Matching results: 17,824.
- Every Dask result was verified against the streaming reference.

The 10-base guide was used temporarily to produce a higher number
of matches and better exercise result collection and serialization.
The benchmark script was restored to its original 20-base guide
after the experiment.

### Results

| Metric | Original dictionary results | Compact NumPy results |
|---|---:|---:|
| Dask median runtime | 2.7867 s | 2.5234 s |
| Client traced peak memory | 17.40 MB | 17.50 MB |
| Process-tree RSS | 122.96 MB | 122.51 MB |
| Matches found | 17,824 | 17,824 |

### Analysis

The compact-result implementation was approximately 9.45% faster
than the original implementation in this experiment.

Client traced peak memory was approximately 0.6% higher, while
process-tree RSS was approximately 0.4% lower. These differences
are small and do not establish a meaningful memory reduction.

The streaming serial median was 1.2260 seconds in the baseline
run and 1.1712 seconds in the compact run. Dask remained slower
than serial streaming in both runs.

### Interpretation and limitations

The results suggest that returning compact NumPy arrays from
Dask workers may improve runtime when collecting a larger number
of matching results.

However, this experiment does not demonstrate a memory
optimization. The observed memory differences are too small
to establish a reliable improvement.

This was a single-machine, thread-based experiment with one
worker and one fixed scheduling configuration. Three repetitions
were used, and the results are workload- and environment-dependent.

The benchmark used a temporary 10-base guide. The benchmark
script was subsequently restored to its original 20-base guide,
so reproducing this exact experiment requires temporarily
changing the guide in `generate_fasta()` to `ACGTACGTAC`
and restoring it afterward.

Further testing across larger result sets, worker counts,
and process-based execution is needed before drawing broader
conclusions.

## Incremental Mismatch Counting Memory Experiment

### Configuration

- Synthetic DNA reference: 5 million base pairs.
- Guide length: 10 base pairs.
- Maximum mismatches: 3.
- Chunk size: 100,000 base pairs.
- Dask workers: 1.
- Initial task batch size: 1.
- Scheduling mode: fixed.
- Worker execution: local threads (`processes=False`).
- Repetitions: 3 per configuration.
- Matching results: 17,824.
- Every Dask result passed correctness verification.

The benchmark used the same compact-result serialization
implementation in both configurations. Only the mismatch-count
calculation inside the compact worker was changed.

### Results

| Metric | Original calculation | Incremental calculation |
|---|---:|---:|
| Dask median runtime | 2.6154 s | 2.6887 s |
| Client traced peak memory | 17.94 MB | 16.87 MB |
| Process-tree RSS | 117.71 MB | 121.53 MB |
| Matches found | 17,824 | 17,824 |

The serial streaming medians were 1.2325 seconds for the
original calculation and 1.2344 seconds for the incremental
calculation.

### Implementation

The original calculation creates a Boolean comparison
temporary for all sliding windows:

    mismatch_counts = np.count_nonzero(
        windows != guide_array, axis=1
    )

The experimental implementation accumulates mismatches
one guide position at a time:

    mismatch_counts = np.zeros(windows.shape[0], dtype=np.intp)

    for offset, guide_base in enumerate(guide_array):
        mismatch_counts += windows[:, offset] != guide_base

The incremental implementation avoids constructing the
full two-dimensional Boolean comparison array. It instead
uses a one-dimensional mismatch-count array and creates
temporary Boolean arrays during each guide-position iteration.

### Analysis

The incremental implementation reduced client traced peak
memory by approximately 6.0%, but increased median Dask
runtime by approximately 2.8%.

Process-tree RSS increased by approximately 3.2%, so the
experiment did not demonstrate a reduction in overall
process memory usage.

Both implementations found exactly 17,824 matches and
passed correctness verification.

### Decision and limitations

The incremental mismatch-count implementation was rejected
and was not retained in the codebase. The original
`np.count_nonzero` implementation remains in use.

The reduction in traced Python allocation was modest and
did not translate into lower process-tree RSS. The runtime
trade-off was also unfavorable for this workload.

These results apply to one machine, one worker, thread-based
execution, one fixed scheduling configuration, and three
repetitions. RSS measurements are sampled and may miss brief
peaks. The results do not establish how the implementation
would behave with different guide lengths, chunk sizes,
worker counts, or process-based execution.

The benchmark guide was temporarily changed to
`ACGTACGTAC` for this experiment and restored to the original
20-base guide afterward.

## Dask Thread versus Process Execution Experiment

### Configuration

- Synthetic DNA reference: 500,020 base pairs.
- Guide length: 10 base pairs.
- Maximum mismatches: 3.
- Matching results: 1,743.
- Chunk size: 50,000 base pairs.
- Worker counts: 1 and 2.
- Initial task batch size: 1.
- Scheduling mode: fixed.
- Repetitions: 3 per configuration.
- Thread execution: local Dask threads (`processes=False`).
- Process execution: separate Dask worker processes (`processes=True`).

All configurations passed result verification and found exactly
1,743 matches.

### Results

| Execution mode | Workers | Median Dask runtime | Client traced peak | Process-tree RSS |
|---|---:|---:|---:|---:|
| Threads | 1 | 0.5284 s | 3.10 MB | 77.31 MB |
| Threads | 2 | 0.5422 s | 3.92 MB | 81.59 MB |
| Processes | 1 | 2.6769 s | 2.88 MB | 151.68 MB |
| Processes | 2 | 3.3080 s | 2.69 MB | 225.79 MB |

The serial streaming median was 0.1321 seconds in the thread
benchmark run and 0.1322 seconds in the process benchmark run.

### Analysis

For this workload, one thread worker was the fastest Dask
configuration.

Increasing the thread worker count from one to two increased
median runtime by approximately 2.6% and process-tree RSS
by approximately 5.5%.

Using one process worker instead of one thread worker increased
median runtime by approximately 406.8% and process-tree RSS
by approximately 96.2%.

Increasing the process worker count from one to two increased
median runtime by approximately 23.6% and process-tree RSS
by approximately 48.8%.

The lower client-traced allocation in process mode does not
indicate lower total worker memory use. `tracemalloc` measures
the benchmark client process, while process-tree RSS includes
the benchmark process and its descendants.

### Decision and limitations

For this tested workload, thread-based execution with one
worker was preferable. Adding a second worker did not improve
runtime in either execution mode.

These results apply to one machine, a 500,020-base synthetic
reference, a 10-base guide, 50,000-base chunks, batch size 1,
fixed scheduling, and three repetitions. They do not establish
that threads are universally faster than processes.

The benchmark uses a synthetic high-match workload. Different
reference sizes, guide lengths, chunk sizes, batch sizes,
scheduling modes, and hardware may produce different results.

Process-tree RSS is sampled and may miss brief peaks. Summed
RSS may also count shared memory pages more than once.

The benchmark guide was temporarily changed to
`ACGTACGTAC` for this experiment and restored to the original
20-base guide afterward.

## Fixed versus Adaptive Dask Scheduling Experiment

### Configuration

Two scheduling experiments were conducted using the same synthetic
500,020-base reference and 50,000-base chunks.

Both experiments used thread-based Dask workers, three repetitions,
and an initial task batch size of 4.

The original 20-base guide was used for the low-match experiment.
A temporary 10-base guide (`ACGTACGTAC`) was used for the
high-match experiment and restored afterward.

### Low-match results

- Guide length: 20 bases.
- Matches: 2.
- Worker counts: 1 and 2.
- Scheduling modes: fixed and adaptive.
- Serial streaming median: 0.0944 seconds.

| Scheduling | Workers | Median runtime | Traced peak | Process-tree RSS |
|---|---:|---:|---:|---:|
| Fixed | 1 | 0.3533 s | 3.28 MB | 75.38 MB |
| Fixed | 2 | 0.3492 s | 4.93 MB | 77.51 MB |
| Adaptive | 1 | 0.3087 s | 3.20 MB | 78.53 MB |
| Adaptive | 2 | 0.3597 s | 4.92 MB | 81.39 MB |

Adaptive scheduling with one worker was approximately 12.6%
faster than fixed scheduling with one worker.

With two workers, adaptive scheduling was approximately 3.0%
slower than fixed scheduling.

### High-match results

- Guide length: 10 bases.
- Matches: 1,743.
- Worker count: 1.
- Scheduling modes: fixed and adaptive.
- Serial streaming median: 0.1111 seconds.

| Scheduling | Workers | Median runtime | Traced peak | Process-tree RSS |
|---|---:|---:|---:|---:|
| Fixed | 1 | 0.4034 s | 3.45 MB | 77.38 MB |
| Adaptive | 1 | 0.3397 s | 2.96 MB | 79.48 MB |

Adaptive scheduling was approximately 15.8% faster than fixed
scheduling in this high-match experiment.

### Analysis

Adaptive scheduling performed better than fixed scheduling
in both one-worker experiments.

However, the two-worker low-match experiment showed that
adaptive scheduling was not consistently faster.

The adaptive one-worker configurations also used more
process-tree RSS than their fixed one-worker counterparts:
approximately 4.2% more in the low-match experiment and
2.7% more in the high-match experiment.

All configurations passed result verification.

### Decision and limitations

The results are promising for adaptive scheduling with one
worker, but they are not sufficient to establish a universally
optimal scheduling strategy.

The experiments were conducted on one machine using synthetic
references, 50,000-base chunks, batch size 4, and three repetitions.
The high-match comparison tested only one worker count.

The first fixed-mode trial in the high-match experiment was
noticeably slower than its subsequent trials, indicating possible
startup or warm-up effects.

Dask execution was slower than serial streaming in every tested
configuration. Adaptive scheduling reduced measured Dask runtime in the one-worker comparisons, but did not make Dask faster than the serial baseline for these workloads.

Process-tree RSS is sampled and may miss brief peaks. Summed
RSS may also count shared memory pages more than once.
Client-traced memory measures Python allocations in the
benchmark client process, not total worker memory.

The benchmark guide was restored to its original 20-base
sequence after the high-match experiment.

Results are saved in:

- `fixed_vs_adaptive_500k.csv`
- `fixed_vs_adaptive_high_match_500k.csv`

