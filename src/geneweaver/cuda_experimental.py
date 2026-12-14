import numpy as np
from numba import cuda

THREADS_PER_BLOCK = 256

DNA_LOOKUP = np.full(256, 255, dtype=np.uint8)

for base, value in {
    "A": 0, "C": 1, "G": 2, "T": 3, "N": 4,
    "a": 0, "c": 1, "g": 2, "t": 3, "n": 4,
}.items():
    DNA_LOOKUP[ord(base)] = value


def encode_dna_fast(sequence):
    try:
        raw = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError as error:
        raise ValueError("DNA sequence must contain ASCII characters.") from error

    encoded = DNA_LOOKUP[raw]

    if np.any(encoded == 255):
        invalid = chr(int(raw[np.flatnonzero(encoded == 255)[0]]))
        raise ValueError(f"Invalid DNA base: {invalid}")

    return encoded


@cuda.jit
def find_matches_compact_kernel(
    reference, guide, max_mismatches,
    match_positions, match_counts, match_total
):
    window_index = cuda.grid(1)

    if window_index < reference.size - guide.size + 1:
        mismatches = 0

        for j in range(guide.size):
            if reference[window_index + j] != guide[j]:
                mismatches += 1
                if mismatches > max_mismatches:
                    break

        if mismatches <= max_mismatches:
            output_index = cuda.atomic.add(match_total, 0, 1)
            match_positions[output_index] = window_index
            match_counts[output_index] = mismatches
