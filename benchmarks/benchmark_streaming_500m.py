import random
import time
import tracemalloc
from pathlib import Path

from src.geneweaver.streaming_aligner import find_off_targets_streaming

random.seed(42)

fasta_path = Path("data/streaming_500m_test.fasta")
guide = "ACGTACGTACGTACGTACGT"

print("Generating 500-million-base FASTA...")

with fasta_path.open("w") as f:
    f.write(">synthetic_500m\n")
    remaining = 500_000_000

    while remaining > 0:
        length = min(remaining, 80)
        f.write("".join(random.choices("ACGT", k=length)) + "\n")
        remaining -= length

print("FASTA generated.")

tracemalloc.start()
start = time.perf_counter()

results = find_off_targets_streaming(
    fasta_path,
    guide,
    max_mismatches=3,
    chunk_size=100_000,
)

elapsed = time.perf_counter() - start
_, peak_memory = tracemalloc.get_traced_memory()
tracemalloc.stop()

print("\n500M streaming benchmark:")
print("Execution time:", round(elapsed, 3), "seconds")
print("Peak traced Python memory:", round(peak_memory / 1024 / 1024, 2), "MB")
print("Matches:", len(results))
