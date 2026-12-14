
import pytest
from geneweaver import gpu_strand_aligner as strand_aligner


def test_reverse_complement():
    assert strand_aligner.reverse_complement("ACGT") == "ACGT"
    assert strand_aligner.reverse_complement("AAAACCCCGGGG") == "CCCCGGGGTTTT"


def test_reverse_complement_case_insensitive():
    assert strand_aligner.reverse_complement("acgt") == "ACGT"


@pytest.mark.parametrize("sequence", ["ACGTX", "ACGT123", "ACGT-"])
def test_reverse_complement_rejects_invalid_bases(sequence):
    with pytest.raises(ValueError):
        strand_aligner.reverse_complement(sequence)


def test_finds_forward_and_reverse_strands(monkeypatch):
    calls = []

    def fake_aligner(file_path, guide, max_mismatches, chunk_size):
        calls.append(guide)
        return [{"position": len(calls) * 50, "mismatches": 0}]

    monkeypatch.setattr(
        strand_aligner, "find_off_targets_gpu_fast", fake_aligner
    )

    results = strand_aligner.find_off_targets_both_strands(
        "unused.fasta", "ACGT", max_mismatches=0
    )

    assert calls == ["ACGT", "ACGT"]
    assert results[0]["strand"] == "+"
    assert results[1]["strand"] == "-"


def test_rejects_empty_guide(monkeypatch):
    monkeypatch.setattr(
        strand_aligner, "find_off_targets_gpu_fast",
        lambda *args, **kwargs: []
    )

    with pytest.raises(ValueError):
        strand_aligner.find_off_targets_both_strands("unused.fasta", "")


def test_rejects_negative_mismatch_threshold(monkeypatch):
    monkeypatch.setattr(
        strand_aligner, "find_off_targets_gpu_fast",
        lambda *args, **kwargs: []
    )

    with pytest.raises(ValueError):
        strand_aligner.find_off_targets_both_strands(
            "unused.fasta", "ACGT", max_mismatches=-1
        )


def test_rejects_zero_chunk_size(monkeypatch):
    monkeypatch.setattr(
        strand_aligner, "find_off_targets_gpu_fast",
        lambda *args, **kwargs: []
    )

    with pytest.raises(ValueError):
        strand_aligner.find_off_targets_both_strands(
            "unused.fasta", "ACGT", chunk_size=0
        )
