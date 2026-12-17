# GeneWeaver - GPU-Accelerated CRISPR Alignment Engine

GeneWeaver is a Python-based CRISPR off-target alignment engine designed to explore CPU, NumPy, CUDA, streaming, and distributed processing approaches for DNA sequence alignment.

## Features

- FASTA sequence parsing and chunk-based processing.
- CPU alignment baseline.
- Vectorized NumPy alignment.
- CUDA acceleration using Numba.
- Chunked and memory-conscious streaming alignment.
- Dask-based distributed alignment.
- Reverse-complement and both-strand search.
- Canonical SpCas9 PAM recognition (NGG).
- Textual terminal dashboard with optional GPU telemetry.

## Project Structure

```text
GeneWeaver/
â”œâ”€â”€ benchmarks/
â”‚   â”œâ”€â”€ README.md
â”‚   â””â”€â”€ benchmark scripts and CSV results
â”œâ”€â”€ data/
â”‚   â””â”€â”€ input/
â”‚       â””â”€â”€ sample.fasta
â”œâ”€â”€ src/
â”‚   â””â”€â”€ geneweaver/
â”œâ”€â”€ tests/
â”œâ”€â”€ README.md
â””â”€â”€ .gitignore
```

## Requirements

- Python 3.10 or newer
- NumPy
- BioPython
- Numba
- Dask
- Textual
- pytest

CUDA execution requires a compatible NVIDIA GPU, driver, and CUDA environment supported by Numba.

## Installation

Clone the repository:

```powershell
git clone https://github.com/avinashrajegore2-cell/GeneWeaver.git
cd GeneWeaver
```

Install dependencies:

```powershell
python -m pip install numpy biopython numba dask textual pytest
```

Set the source directory for the current PowerShell session:

```powershell
$env:PYTHONPATH = "src"
```

## Running the Dashboard

```powershell
python -m geneweaver.dashboard
```

GPU telemetry is available when a compatible NVIDIA environment is detected. Otherwise, GPU metrics are reported as unavailable.

## Usage Examples

### CPU alignment

```python
from geneweaver.cpu_aligner import find_off_targets

hits = find_off_targets(
    reference="ACGTACGTACGTACGTACGT",
    guide="ACGTACGTACGTACGTACGT",
    max_mismatches=3
)
```

### NumPy alignment

```python
from geneweaver.numpy_aligner import find_off_targets_numpy

hits = find_off_targets_numpy(reference, guide, max_mismatches=3)
```

### CUDA alignment

```python
from geneweaver.cuda_aligner import find_off_targets_cuda

hits = find_off_targets_cuda(reference, guide, max_mismatches=3)
```

### GPU streaming alignment

```python
from geneweaver.gpu_streaming_fast import find_off_targets_gpu_fast

hits = find_off_targets_gpu_fast(
    "data/input/sample.fasta",
    guide,
    max_mismatches=3,
    chunk_size=1_000_000
)
```

### Dask distributed alignment

```python
from geneweaver.dask_aligner import find_off_targets_dask

hits = find_off_targets_dask(
    "data/input/sample.fasta",
    guide,
    max_mismatches=3,
    chunk_size=100_000,
    n_workers=2
)
```

### Both-strand alignment

```python
from geneweaver.gpu_strand_aligner import find_off_targets_both_strands

hits = find_off_targets_both_strands(
    "data/input/sample.fasta",
    guide,
    max_mismatches=3
)
```

### PAM-aware alignment

```python
from geneweaver.pam_aligner import find_off_targets_with_pam

hits = find_off_targets_with_pam(
    "data/input/sample.fasta",
    guide,
    max_mismatches=3
)
```

The PAM-aware implementation checks canonical SpCas9 NGG PAM sites on both strands.

## Running Tests

From the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/ -q
```

Latest Colab regression result:

- 97 passed
- 7 skipped

## Benchmark Results

Selected measurements from reproducible synthetic workloads:

| Test | Result |
|---|---:|
| Python CPU, 1 million bases | 2.9942 seconds |
| NumPy, 1 million bases | 0.1847 seconds |
| CPU-to-NumPy speedup | 16.21x |
| GPU streaming, 1 billion synthetic bases | 17.05 seconds |
| GPU streaming throughput | 58.66 million bases/second |

The 1-billion-base GPU test recovered all five inserted exact-match targets.

These measurements use separate benchmark configurations and should not be interpreted as a direct CPU-versus-GPU comparison.

See `benchmarks/README.md` for methodology and additional results.

## Known Limitations

- Benchmarks use synthetic DNA and do not establish full human-reference-genome performance.
- The target of scanning approximately 3.2 billion bases in three minutes has not been demonstrated.
- A minimum 100x speedup over the CPU baseline has not been established.
- GPU performance depends on hardware, CUDA compatibility, chunk size, and data-transfer overhead.
- Dask performance depends on worker configuration and scheduling overhead.
- The included FASTA is a demonstration input, not a complete human reference genome.

## License

No license has been specified in this repository. Contact the project owner before redistribution or reuse.
