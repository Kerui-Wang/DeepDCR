# Changelog

## Unreleased

- Switched surgical difficulty prediction to A2 Ridge logistic regression
  (`Ridge2`) with the fixed internal out-of-fold threshold `0.308558315190382`.
- Added `deepdcr-ridge` commands for local fitting, evaluation and single-case
  prediction, with output compatible with the PeriCare input validator.
- Updated the feature schema, synthetic examples and model documentation.
  The exploratory six-month outcome model is unchanged.

## PeriCare v0.2.0

- Added a code-only, privacy-bounded DeepDCR-to-PeriCare translation layer.
- Added strict public schemas, allowlisted case minimization and recursive privacy checks.
- Added evidence-constrained bilingual prompts and provider-neutral runtime configuration.
- Added deterministic schema, numeric-fidelity and patient-safety validation.
- Added hash-only audit records, CLI tools, an optional in-memory Streamlit validator and CI tests.
- Added a public-release scanner; no patient data, model weights, evidence content or credentials are included.

## DeepDCR v1.0.0

- Initial public release of the de-identified DeepDCR source code.
- Included segmentation, feature extraction, classification and inference scripts.
- Added documentation for research-use deployment and case-level review.
- Added feature definitions, model card, app user guide and security notes.
- Excluded patient CT-DCG data, manual masks, identifiable metadata, trained weights and institutional file paths.
