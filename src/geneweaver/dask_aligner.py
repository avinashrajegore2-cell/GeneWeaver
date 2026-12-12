from pathlib import Path
import time

import numpy as np
from distributed import wait
from dask.distributed import Client, LocalCluster

from src.geneweaver.parser import iter_fasta_chunks
from src.geneweaver.numpy_aligner import encode_dna


def _align_chunk_compact(
    record_id,
    combined_start,
    sequence,
    new_chunk_start,
    guide,
    max_mismatches,
):
    """Return matching positions and mismatch counts as compact arrays."""
    guide_array = encode_dna(guide)
    sequence_array = encode_dna(sequence)
    guide_length = len(guide_array)

    if len(sequence_array) < guide_length:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty.copy()

    windows = np.lib.stride_tricks.sliding_window_view(
        sequence_array, guide_length
    )
    mismatch_counts = np.count_nonzero(
        windows != guide_array, axis=1
    )

    positions = np.flatnonzero(
        mismatch_counts <= max_mismatches
    )

    global_positions = combined_start + positions
    valid = global_positions + guide_length > new_chunk_start

    valid_positions = positions[valid]
    valid_mismatches = mismatch_counts[valid_positions]

    return valid_positions, valid_mismatches


def _align_chunk_batch_compact(chunk_tasks, guide, max_mismatches):
    """Align a batch and return compact arrays for each chunk."""
    return [
        _align_chunk_compact(
            *chunk_task,
            guide,
            max_mismatches,
        )
        for chunk_task in chunk_tasks
    ]

def _adjust_batch_size(current_size, elapsed_seconds, min_size=1, max_size=16):
    """Adjust batch size using observed end-to-end task completion time."""
    if elapsed_seconds < 0.25:
        return min(max_size, current_size + 1)
    if elapsed_seconds > 0.75:
        return max(min_size, current_size - 1)
    return current_size

def find_off_targets_dask(
    file_path: str | Path,
    guide: str,
    max_mismatches: int = 3,
    chunk_size: int = 100_000,
    n_workers: int = 2,
    task_batch_size: int = 8,
    max_in_flight: int | None = None,
    processes: bool = False,
    adaptive: bool = False,
    telemetry: dict | None = None,
) -> list[dict]:
    """Find off-targets using bounded Dask scheduling.

    Workers return compact NumPy arrays. The client reconstructs the
    public list of dictionaries in original FASTA order.
    """
    if not guide:
        raise ValueError("Guide sequence cannot be empty.")
    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if n_workers <= 0:
        raise ValueError("n_workers must be greater than zero.")
    if task_batch_size <= 0:
        raise ValueError("task_batch_size must be greater than zero.")
    if max_in_flight is None:
        max_in_flight = 2 * n_workers
    elif max_in_flight <= 0:
        raise ValueError("max_in_flight must be greater than zero.")

    guide = guide.upper()
    encode_dna(guide)
    guide_length = len(guide)

    results = []
    pending_batch = []
    current_record = None
    carryover = ""

    in_flight = {}
    completed = {}
    next_batch_index = 0
    next_result_index = 0

    current_batch_size = min(16, task_batch_size) if adaptive else task_batch_size
    submission_limit = max_in_flight
    observed_batch_sizes = []
    increases = 0
    decreases = 0
    unchanged = 0
    adjustments = 0

    def drain_completed():
        nonlocal next_result_index

        while next_result_index in completed:
            compact_batch, batch = completed.pop(next_result_index)

            if len(compact_batch) != len(batch):
                raise RuntimeError(
                    "Compact worker results do not match submitted chunks."
                )

            for chunk_task, compact_result in zip(batch, compact_batch):
                record_id, combined_start, sequence, _ = chunk_task
                positions, mismatch_counts = compact_result

                for position, mismatch_count in zip(
                    positions, mismatch_counts
                ):
                    local_position = int(position)
                    results.append({
                        "record_id": record_id,
                        "position": combined_start + local_position,
                        "sequence": sequence[
                            local_position:local_position + guide_length
                        ],
                        "mismatches": int(mismatch_count),
                    })

            next_result_index += 1

    def collect_one():
        nonlocal current_batch_size, increases, decreases
        nonlocal unchanged, adjustments

        if not in_flight:
            return

        futures = [
            submitted[0] for submitted in in_flight.values()
        ]
        done, _ = wait(futures, return_when="FIRST_COMPLETED")

        for future in done:
            batch_index = next(
                index
                for index, submitted in in_flight.items()
                if submitted[0] is future
            )

            submitted_at = in_flight[batch_index][1]
            batch = in_flight[batch_index][2]
            compact_batch = future.result()

            completed[batch_index] = (compact_batch, batch)

            if adaptive:
                elapsed = time.perf_counter() - submitted_at
                previous_size = current_batch_size
                adjustments += 1
                current_batch_size = _adjust_batch_size(
                    current_batch_size,
                    elapsed,
                )
                if current_batch_size > previous_size:
                    increases += 1
                elif current_batch_size < previous_size:
                    decreases += 1
                else:
                    unchanged += 1

            del in_flight[batch_index]

        drain_completed()

    def submit_batch(client, batch):
        nonlocal next_batch_index

        while len(in_flight) + len(completed) >= submission_limit:
            collect_one()

        observed_batch_sizes.append(len(batch))
        future = client.submit(
            _align_chunk_batch_compact,
            batch,
            guide,
            max_mismatches,
        )

        in_flight[next_batch_index] = (
            future,
            time.perf_counter(),
            batch,
        )
        next_batch_index += 1

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=1,
        processes=processes,
        dashboard_address=None,
    )

    try:
        with Client(cluster) as client:
            if adaptive:
                active_workers = len(
                    client.scheduler_info().get("workers", {})
                )
                if active_workers > 0:
                    submission_limit = min(
                        max_in_flight,
                        2 * active_workers,
                    )

            for item in iter_fasta_chunks(file_path, chunk_size):
                record_id = item["record_id"]
                chunk_start = item["start"]
                sequence = item["sequence"]

                if record_id != current_record or chunk_start == 0:
                    carryover = ""
                    current_record = record_id

                combined = carryover + sequence
                combined_start = chunk_start - len(carryover)

                pending_batch.append((
                    record_id,
                    combined_start,
                    combined,
                    chunk_start,
                ))

                if len(pending_batch) >= current_batch_size:
                    submit_batch(client, pending_batch)
                    pending_batch = []

                keep = min(guide_length - 1, len(combined))
                carryover = combined[-keep:] if keep else ""

            if pending_batch:
                submit_batch(client, pending_batch)

            while in_flight:
                collect_one()

            drain_completed()

    finally:
        cluster.close()

    if telemetry is not None:
        telemetry.clear()
        telemetry.update({
            "batches_submitted": len(observed_batch_sizes),
            "batch_sizes": observed_batch_sizes.copy(),
            "min_batch_size": min(observed_batch_sizes, default=0),
            "max_batch_size": max(observed_batch_sizes, default=0),
            "average_batch_size": (
                sum(observed_batch_sizes) / len(observed_batch_sizes)
                if observed_batch_sizes else 0.0
            ),
            "batch_size_increases": increases,
            "batch_size_decreases": decreases,
            "batch_size_unchanged": unchanged,
            "batch_size_adjustments": adjustments,
        })

    return results
