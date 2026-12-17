import pytest

from geneweaver.pam_aligner import find_off_targets_with_pam, reverse_complement


GUIDE = "ACGTACGTACGTACGTACGT"


def write_fasta(tmp_path, content):
    path = tmp_path / "test.fasta"
    path.write_text(content)
    return path


def test_forward_strand_match(tmp_path):
    path = write_fasta(tmp_path, f">record1\n{GUIDE}AGG\n")

    results = find_off_targets_with_pam(path, GUIDE, max_mismatches=0)

    assert len(results) == 1
    assert results[0]["strand"] == "+"
    assert results[0]["position"] == 0
    assert results[0]["pam"] == "AGG"
    assert results[0]["mismatches"] == 0


def test_reverse_strand_match(tmp_path):
    reverse_target = reverse_complement(GUIDE)
    path = write_fasta(tmp_path, f">record1\nCCA{reverse_target}\n")

    results = find_off_targets_with_pam(path, GUIDE, max_mismatches=0)

    assert len(results) == 1
    assert results[0]["strand"] == "-"
    assert results[0]["position"] == 3
    assert results[0]["pam"] == "TGG"
    assert results[0]["mismatches"] == 0


def test_forward_match_across_chunk_boundary(tmp_path):
    path = write_fasta(tmp_path, f">record1\n{GUIDE}AGG\n")

    results = find_off_targets_with_pam(
        path, GUIDE, max_mismatches=0, chunk_size=21
    )

    assert len(results) == 1
    assert results[0]["position"] == 0
    assert results[0]["strand"] == "+"


def test_reverse_match_across_chunk_boundary(tmp_path):
    sequence = "CCA" + reverse_complement(GUIDE)
    path = write_fasta(tmp_path, f">record1\n{sequence}\n")

    results = find_off_targets_with_pam(
        path, GUIDE, max_mismatches=0, chunk_size=22
    )

    assert len(results) == 1
    assert results[0]["position"] == 3
    assert results[0]["strand"] == "-"


def test_invalid_pam_is_ignored(tmp_path):
    path = write_fasta(tmp_path, f">record1\n{GUIDE}ATA\n")

    results = find_off_targets_with_pam(path, GUIDE, max_mismatches=0)

    assert results == []


def test_duplicate_record_ids_do_not_join_sequences(tmp_path):
    content = (
        f">same\n{GUIDE}ATA\n"
        f">same\n{GUIDE}AGG\n"
    )
    path = write_fasta(tmp_path, content)

    results = find_off_targets_with_pam(
        path, GUIDE, max_mismatches=0, chunk_size=21
    )

    assert len(results) == 1
    assert results[0]["record_id"] == "same"
    assert results[0]["position"] == 0
    assert results[0]["strand"] == "+"


def test_empty_guide_raises():
    with pytest.raises(ValueError, match="empty"):
        find_off_targets_with_pam("unused.fasta", "")


def test_invalid_guide_raises():
    with pytest.raises(ValueError, match="Invalid DNA"):
        find_off_targets_with_pam("unused.fasta", "ACGTX")


def test_negative_mismatches_raise():
    with pytest.raises(ValueError, match="negative"):
        find_off_targets_with_pam("unused.fasta", GUIDE, max_mismatches=-1)


def test_invalid_chunk_size_raises():
    with pytest.raises(ValueError, match="chunk_size"):
        find_off_targets_with_pam("unused.fasta", GUIDE, chunk_size=0)
