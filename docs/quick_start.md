# Quick start

This repository does not include patient CT-DCG data or trained model weights.

A typical DeepDCR workflow includes:

1. Prepare de-identified CT-DCG data.
2. Run two-stage segmentation.
3. Extract morphology and bone-window thickness features.
4. Extract PCA-reduced deep imaging embeddings.
5. Apply the calibrated surgical difficulty classifier.
6. Review the case-level output in the research-use workstation.
7. Export a structured report.

Synthetic placeholder files are provided in `examples/synthetic_case/` for schema inspection only.

## PeriCare code-only layer

Install only the lightweight PeriCare package and tests:

```bash
python -m pip install -e ".[test]"
pytest
python scripts/scan_public_release.py .
```

Print a synthetic internal prediction dictionary and validate it without retaining
patient content:

```bash
python scripts/make_synthetic_request.py
deepdcr-pericare validate-input --input path/to/deidentified_result.json
```

The case reference must be pseudonymous. The minimizer discards raw/derived image
fields, embeddings, clinical blocks and unapproved fields; direct identifiers are
rejected. See `docs/pericare_architecture.md` and `PRIVACY.md` before configuring an
institution-approved language-model endpoint.
