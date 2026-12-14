import numpy as np
from numba import cuda

from src.geneweaver.cuda_aligner import (
    THREADS_PER_BLOCK,
    count_mismatches_kernel,
    encode_dna,
)
from src.geneweaver.parser import iter_fasta_chunks


def find_off_targets_gpu_streaming(
    file_path,
    guide: str,
    max_mismatches: int = 3,
    chunk_size: int = 1_000_000,
    progress_callback=None,
) -> list[dict]:
    """Find off-targets from a FASTA file using bounded CUDA chunks."""

    if not guide:
        raise ValueError("Guide sequence cannot be empty.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable.")

    if not cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. Use an NVIDIA CUDA-compatible GPU."
        )

    guide = guide.upper()
    guide_array = encode_dna(guide)
    guide_length = len(guide_array)

    device_guide = cuda.to_device(guide_array)

    results = []
    current_record = None
    carryover = ""
    carryover_start = 0
    processed_bases = 0

    for item in iter_fasta_chunks(file_path, chunk_size):
        record_id = item["record_id"]
        chunk_start = item["start"]
        sequence = item["sequence"]
        processed_bases += len(sequence)

        if chunk_start == 0 or record_id != current_record:
            current_record = record_id
            carryover = ""
            carryover_start = 0

        combined_sequence = carryover + sequence
        combined_start = carryover_start

        if len(combined_sequence) >= guide_length:
            encoded = encode_dna(combined_sequence)

            window_count = len(encoded) - guide_length + 1

            device_reference = cuda.to_device(encoded)
            device_counts = cuda.device_array(
                window_count,
                dtype=np.int32,
            )

            blocks = (
                window_count + THREADS_PER_BLOCK - 1
            ) // THREADS_PER_BLOCK

            count_mismatches_kernel[blocks, THREADS_PER_BLOCK](
                device_reference,
                device_guide,
                device_counts,
            )

            mismatch_counts = device_counts.copy_to_host()

            positions = np.flatnonzero(
                mismatch_counts <= max_mismatches
            )

            for local_position in positions:
                global_position = (
                    combined_start + int(local_position)
                )

                # Do not report windows already completed
                # in the preceding chunk.
                if global_position + guide_length <= chunk_start:
                    continue

                results.append(
                    {
                        "record_id": record_id,
                        "position": global_position,
                        "sequence": combined_sequence[
                            local_position:local_position + guide_length
                        ],
                        "mismatches": int(
                            mismatch_counts[local_position]
                        ),
                    }
                )

            del device_reference, device_counts

        keep = min(guide_length - 1, len(combined_sequence))

        carryover = (
            combined_sequence[-keep:] if keep else ""
        )

        carryover_start = (
            chunk_start + len(sequence) - len(carryover)
        )

        if progress_callback is not None:
            progress_callback({
                "record_id": record_id,
                "processed_bases": processed_bases,
                "chunk_bases": len(sequence),
                "chunk_start": chunk_start,
            })

    return results
