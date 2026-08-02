import pytest

from deepdcr_pericare.privacy import assert_no_phi


def test_clean_payload_passes():
    assert_no_phi({"case_id": "SYN-001", "score": 0.7})


@pytest.mark.parametrize("key", ["patient_name", "mrn", "phone", "raw_ct", "dl_embeddings"])
def test_forbidden_fields_fail(key):
    with pytest.raises(ValueError):
        assert_no_phi({key: "x"})
