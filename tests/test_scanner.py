from pathlib import Path

from deepdcr_pericare.release_scan import scan


def test_scanner_rejects_weight_file(tmp_path: Path):
    (tmp_path / "model.pth").write_bytes(b"synthetic")
    assert any("forbidden file type" in error for error in scan(tmp_path))


def test_scanner_rejects_compound_medical_image_suffix(tmp_path: Path):
    (tmp_path / "scan.nii.gz").write_bytes(b"synthetic")
    assert any("forbidden file type" in error for error in scan(tmp_path))


def test_scanner_allows_declared_synthetic_fixture(tmp_path: Path):
    fixture = tmp_path / "examples" / "synthetic_case" / "synthetic_features.csv"
    fixture.parent.mkdir(parents=True)
    fixture.write_text("case_id,value\nSYN-1,1\n", encoding="utf-8")
    assert scan(tmp_path) == []


def test_scanner_uses_paths_relative_to_release_root(tmp_path: Path):
    release = tmp_path / "outputs" / "release"
    release.mkdir(parents=True)
    (release / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    assert scan(release) == []
