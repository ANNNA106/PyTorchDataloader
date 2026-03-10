# PyTorch DataLoader Microbenchmark and Darshan I/O Analysis

## 1. Summary of Phase 1–3 Results

This exercise evaluated the performance of disk-based data loading in machine learning workflows and analyzed I/O behavior using Darshan profiling reports.

In Phase 1, a synthetic dataset of approximately 8 GB was generated to simulate a realistic ML training workload. The dataset consisted of 40 files (~200 MB each) stored in NumPy .npz format with a fixed random seed to ensure reproducibility. Using multiple moderately sized files allows different DataLoader workers to access different files concurrently while avoiding the high metadata overhead that would occur with a very large number of small files. This setup also approximates the structure of many real scientific datasets, which are often stored as collections of medium-sized files.

In Phase 2, a custom PyTorch `Dataset` class was implemented to load samples from disk. The dataset maps a global index to the corresponding file and sample within that file. A PyTorch `DataLoader` was then used to iterate through the dataset with varying levels of parallelism.

The benchmark evaluated the following worker configurations:

```
num_workers = 1, 2, 4, 8
```

Each run processed the entire dataset once (one epoch) with a fixed batch size of 64. Initialization overhead was excluded by performing warm-up batches before measuring execution time.

In Phase 3, performance metrics were collected, including total iteration time, throughput (samples per second), and scaling efficiency.

Observed benchmark results:

| Workers | Epoch Time (s) | Throughput (samples/s) |
|-------|------|------|
| 1 | 44.30 | 180,594 |
| 2 | 42.37 | 188,835 |
| 4 | 59.58 | 134,264 |
| 8 | 102.51 | 78,045 |

Scaling efficiency was computed using:

\[
E = \frac{T_1}{n \times T_n} \times 100
\]

Resulting efficiencies were approximately:

| Workers | Efficiency |
|------|------|
| 1 | 100% |
| 2 | ~52% |
| 4 | ~19% |
| 8 | ~5% |

---

# 2. Observed Scaling Trends from the Benchmarks

The benchmark results show that increasing the number of workers initially improved throughput slightly when moving from 1 to 2 workers. However, performance degraded significantly for larger worker counts.

For 4 and 8 workers, total runtime increased and throughput decreased. Scaling efficiency dropped rapidly as the number of workers increased.

This behavior indicates that the workload is primarily I/O-bound. Multiple workers simultaneously attempt to read data from disk, creating contention for filesystem resources. As concurrency increases, the storage system becomes the limiting factor, preventing effective scaling.

These results demonstrate that increasing parallelism in the DataLoader does not necessarily improve performance when disk I/O is the dominant bottleneck.

---

# 3. Key Findings from the Darshan Analysis

Darshan summary reports from distributed PyTorch training runs with different MPI ranks (1, 2, 4, 8, and 32) were mostly analyzed to understand filesystem behavior at scale.

The analysis focused on total bytes read and written, POSIX I/O statistics, and time spent performing I/O.

The reports show that total bytes read increase as the number of MPI ranks increases. Since Darshan aggregates statistics across all processes, the reported values represent the cumulative I/O activity of the entire job.

POSIX I/O statistics indicate that the number of filesystem operations such as file opens and read calls increases significantly as the number of ranks increases. This reflects the fact that each rank performs independent file accesses.

Additionally, the time spent performing I/O grows with the number of ranks. This suggests that filesystem contention increases at larger scales, causing storage operations to take longer and limiting overall scalability.

---

# 4. Identified Bottlenecks and Their Causes

The results highlight several I/O bottlenecks common in large-scale ML workloads.

**Filesystem bandwidth contention**

When many workers or MPI ranks read data simultaneously, they compete for the same storage bandwidth. This reduces effective throughput and increases I/O wait time.

**Metadata overhead**

Frequent file open operations and metadata queries increase the load on filesystem metadata servers. At large scale, these operations can become a significant bottleneck.

**Inefficient access patterns**

ML data loading often involves many small or random reads instead of large sequential reads. Parallel filesystems perform better with large contiguous accesses, so random access patterns reduce efficiency.

---

# 5. Recommendations for Improving ML Data Loading Scalability

Several strategies can improve data loading performance and scalability.

**Dataset sharding**

Partitioning the dataset across workers or MPI ranks ensures that each process reads a unique subset of the data, reducing redundant I/O and improving parallel efficiency.

**Larger sequential reads**

Using chunked or columnar data layouts can reduce the number of small read operations and increase effective disk throughput.

**Optimized data formats**

Binary scientific data formats such as ROOT RNTuple or HDF5 provide better support for large-scale parallel access compared to simple file formats.

**Prefetching and caching**

Overlapping data loading with computation and caching frequently accessed data can reduce idle compute time.

**Local data staging**

Copying datasets to node-local storage (such as SSDs) before training can reduce pressure on shared parallel filesystems and improve performance.
