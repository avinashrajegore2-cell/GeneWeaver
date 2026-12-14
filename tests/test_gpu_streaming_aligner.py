import pytest

from src.geneweaver.gpu_streaming_aligner import (
    find_off_targets_gpu_streaming,
)


def test_empty_guide():
    with pytest.raises(ValueError, match="Guide sequence cannot be empty"):
        find_off_targets_gpu_streaming("missing.fasta", "")


def test_negative_mismatches():
    with pytest.raises(ValueError, match="cannot be negative"):
        find_off_targets_gpu_streaming(
            "missing.fasta",
            "ACGT",
            max_mismatches=-1,
        )


def test_invalid_chunk_size():
    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        find_off_targets_gpu_streaming(
            "missing.fasta",
            "ACGT",
            chunk_size=0,
        )


def test_cuda_unavailable(monkeypatch, tmp_path):
    import src.geneweaver.gpu_streaming_aligner as module

    fasta = tmp_path / "test.fasta"
    fasta.write_text(">test\nACGTACGT\n", encoding="utf-8")

    monkeypatch.setattr(module.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA GPU is unavailable"):
        module.find_off_targets_gpu_streaming(
            fasta,
            "ACGT",
        )

import src.geneweaver.gpu_streaming_aligner as gpu_module


@pytest.mark.skipif(
    not gpu_module.cuda.is_available(),
    reason="Requires an NVIDIA CUDA GPU",
)
def test_does_not_match_across_repeated_fasta_records(tmp_path):
    guide = "ACGTACGTACGTACGTACGT"
    fasta = tmp_path / "repeated_ids.fasta"

    fasta.write_text(
        ">duplicate\n"
        + "T" * 95 + guide[:10] + "\n"
        + ">duplicate\n"
        + guide[10:] + "T" * 95 + "\n",
        encoding="utf-8",
    )

    result = find_off_targets_gpu_streaming(
        fasta, guide, max_mismatches=0, chunk_size=20
    )

    assert result == []


@pytest.mark.skipif(
    not gpu_module.cuda.is_available(),
    reason="Requires an NVIDIA CUDA GPU",
)
@pytest.mark.parametrize("chunk_size", [5, 7, 10, 19, 20, 21])
def test_finds_matches_with_small_chunks(tmp_path, chunk_size):
    guide = "ACGTACGTACGTACGTACGT"
    fasta = tmp_path / "small_chunks.fasta"

    fasta.write_text(
        ">record1\n" + "T" * 37 + guide + "T" * 40 + "\n"
        ">record2\n" + "T" * 25 + guide + "T" * 30 + "\n",
        encoding="utf-8",
    )

    result = find_off_targets_gpu_streaming(
        fasta, guide, max_mismatches=0, chunk_size=chunk_size
    )

    assert [item["position"] for item in result] == [37, 25]
