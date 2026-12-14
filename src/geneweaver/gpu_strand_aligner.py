
from geneweaver.gpu_streaming_fast import find_off_targets_gpu_fast


def reverse_complement(sequence):
    sequence = sequence.upper()

    if any(base not in "ACGTN" for base in sequence):
        raise ValueError("Invalid DNA base.")

    return sequence.translate(
        str.maketrans("ACGTN", "TGCAN")
    )[::-1]


def find_off_targets_both_strands(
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

    # Validate the guide before launching either GPU search.
    reverse_guide = reverse_complement(guide)

    forward_results = find_off_targets_gpu_fast(
        file_path, guide, max_mismatches, chunk_size
    )

    reverse_results = find_off_targets_gpu_fast(
        file_path, reverse_guide, max_mismatches, chunk_size
    )

    for result in forward_results:
        result["strand"] = "+"

    for result in reverse_results:
        result["strand"] = "-"

    return forward_results + reverse_results
