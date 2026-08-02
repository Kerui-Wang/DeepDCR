# DeepDCR-PeriCare code-only upgrade

## 0.2.0

- Added a public, minimized DeepDCR-to-PeriCare input schema.
- Added recursive privacy checks that reject common identifiers, raw imaging payloads and deep embeddings.
- Added evidence-card schemas without bundling any clinical evidence content.
- Added constrained prompt construction for clinician-facing and patient-facing drafts.
- Added a provider-neutral OpenAI-compatible client with runtime-only credentials.
- Added output schema validation, numeric-fidelity checks, patient-safety checks and five locked reminder timepoints.
- Added hash-only audit records.
- Added CLI, optional Streamlit validation interface, tests and public-release scanner.
- Added strict `.gitignore` rules for clinical data, outputs, fitted objects and model weights.
