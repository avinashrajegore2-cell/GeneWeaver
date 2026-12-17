from geneweaver.parser import iter_fasta_chunks

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(sequence):
    sequence = sequence.upper()
    if not sequence:
        raise ValueError("Sequence cannot be empty.")
    if any(base not in "ACGTN" for base in sequence):
        raise ValueError("Invalid DNA base.")
    return sequence.translate(_COMPLEMENT)[::-1]


def _mismatch_count(sequence, guide):
    return sum(a != b for a, b in zip(sequence, guide))


def find_off_targets_with_pam(
    file_path,
    guide,
    max_mismatches=3,
    chunk_size=1_000_000,
):
    """Find both-strand guide matches adjacent to canonical NGG PAMs.

    Positions are zero-based coordinates within each FASTA record.
    """
    guide = guide.upper()

    if not guide:
        raise ValueError("Guide sequence cannot be empty.")
    if any(base not in "ACGTN" for base in guide):
        raise ValueError("Invalid DNA base in guide.")
    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    reverse_guide = reverse_complement(guide)
    guide_length = len(guide)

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

        # Forward strand: protospacer followed by NGG.
        for i in range(len(combined) - guide_length - 2):
            target = combined[i:i + guide_length]
            pam = combined[i + guide_length:i + guide_length + 3]
            position = combined_start + i

            if position + guide_length + 3 <= chunk_start:
                continue
            if pam[1:] != "GG":
                continue

            mismatches = _mismatch_count(target, guide)
            if mismatches <= max_mismatches:
                results.append({
                    "record_id": record_id,
                    "position": position,
                    "sequence": target,
                    "mismatches": mismatches,
                    "strand": "+",
                    "pam": pam,
                })

        # Reverse strand: CCN followed by the reference protospacer.
        for i in range(len(combined) - guide_length - 2):
            pam = combined[i:i + 3]
            target = combined[i + 3:i + 3 + guide_length]
            position = combined_start + i + 3

            if combined_start + i + 3 + guide_length <= chunk_start:
                continue
            if pam[:2] != "CC":
                continue

            reverse_target = reverse_complement(target)
            mismatches = _mismatch_count(reverse_target, guide)

            if mismatches <= max_mismatches:
                results.append({
                    "record_id": record_id,
                    "position": position,
                    "sequence": reverse_target,
                    "mismatches": mismatches,
                    "strand": "-",
                    "pam": reverse_complement(pam),
                })

        carryover = combined[-(guide_length + 2):]
        previous_record = record_id

    return results
