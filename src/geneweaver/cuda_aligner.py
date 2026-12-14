import numpy as np
from numba import cuda

THREADS_PER_BLOCK = 256


@cuda.jit
def count_mismatches_kernel(reference, guide, mismatch_counts):
    """
    Count DNA mismatches for each sliding window.

    One CUDA thread processes one reference window.
    """
    window_index = cuda.grid(1)

    guide_length = guide.size

    if window_index < mismatch_counts.size:
        mismatches = 0

        for j in range(guide_length):
            if reference[window_index + j] != guide[j]:
                mismatches += 1

        mismatch_counts[window_index] = mismatches


def encode_dna(sequence: str) -> np.ndarray:
    base_lookup = np.full(256, 255, dtype=np.uint8)

    base_lookup[ord("A")] = 0
    base_lookup[ord("C")] = 1
    base_lookup[ord("G")] = 2
    base_lookup[ord("T")] = 3
    base_lookup[ord("N")] = 4

    try:
        sequence_bytes = sequence.upper().encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError("Invalid DNA base: non-ASCII character") from error

    encoded = np.frombuffer(sequence_bytes, dtype=np.uint8)
    result = base_lookup[encoded]

    invalid_positions = np.flatnonzero(result == 255)

    if invalid_positions.size:
        invalid_base = chr(sequence_bytes[invalid_positions[0]])
        raise ValueError(f"Invalid DNA base: {invalid_base}")

    return result.copy()


def find_off_targets_cuda(
    reference: str,
    guide: str,
    max_mismatches: int = 3,
) -> list[dict]:
    """
    Find matching DNA windows using a CUDA GPU.

    Requires a compatible NVIDIA GPU.
    """
    if not guide:
        raise ValueError("Guide sequence cannot be empty.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    if not cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. " "Use an NVIDIA CUDA-compatible GPU."
        )

    reference_array = encode_dna(reference)
    guide_array = encode_dna(guide)

    guide_length = len(guide_array)

    if guide_length > len(reference_array):
        return []

    window_count = len(reference_array) - guide_length + 1

    mismatch_counts = np.empty(
        window_count,
        dtype=np.int32,
    )

    device_reference = cuda.to_device(reference_array)
    device_guide = cuda.to_device(guide_array)
    device_counts = cuda.device_array(
        window_count,
        dtype=np.int32,
    )

    blocks = (window_count + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK

    count_mismatches_kernel[blocks, THREADS_PER_BLOCK](
        device_reference,
        device_guide,
        device_counts,
    )

    device_counts.copy_to_host(mismatch_counts)

    positions = np.flatnonzero(mismatch_counts <= max_mismatches)

    return [
        {
            "position": int(position),
            "sequence": reference[position : position + guide_length].upper(),
            "mismatches": int(mismatch_counts[position]),
        }
        for position in positions
    ]
