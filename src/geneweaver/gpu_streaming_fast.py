
import numpy as np
from numba import cuda

from geneweaver.cuda_experimental import (
    THREADS_PER_BLOCK,
    encode_dna_fast,
    find_matches_compact_kernel,
)
from geneweaver.parser import iter_fasta_chunks


def find_off_targets_gpu_fast(
    file_path,
    guide,
    max_mismatches=3,
    chunk_size=1_000_000,
):
    if not guide:
        raise ValueError("Guide sequence cannot be empty.")
    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if not cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    guide_encoded = encode_dna_fast(guide)
    guide_length = len(guide_encoded)
    d_guide = cuda.to_device(guide_encoded)

    results = []
    carryover = ""
    previous_record = None

    for chunk in iter_fasta_chunks(file_path, chunk_size=chunk_size):
        record_id = chunk["record_id"]
        chunk_start = chunk["start"]
        sequence = chunk["sequence"]

        if record_id != previous_record or chunk_start == 0:
            carryover = ""

        combined = carryover + sequence
        combined_start = chunk_start - len(carryover)

        reference = encode_dna_fast(combined)
        window_count = len(reference) - guide_length + 1

        if window_count > 0:
            d_reference = cuda.to_device(reference)
            d_positions = cuda.device_array(window_count, dtype=np.int64)
            d_counts = cuda.device_array(window_count, dtype=np.int32)
            d_total = cuda.to_device(np.zeros(1, dtype=np.int32))

            blocks = (window_count + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK

            find_matches_compact_kernel[blocks, THREADS_PER_BLOCK](
                d_reference,
                d_guide,
                max_mismatches,
                d_positions,
                d_counts,
                d_total,
            )

            total = int(d_total.copy_to_host()[0])

            if total:
                positions = d_positions[:total].copy_to_host()
                counts = d_counts[:total].copy_to_host()

                for position, mismatches in zip(positions, counts):
                    global_position = combined_start + int(position)

                    if global_position + guide_length <= chunk_start:
                        continue

                    results.append({
                        "record_id": record_id,
                        "position": global_position,
                        "sequence": combined[int(position):int(position) + guide_length],
                        "mismatches": int(mismatches),
                    })

        carryover = combined[-(guide_length - 1):] if guide_length > 1 else ""
        previous_record = record_id

    return results
