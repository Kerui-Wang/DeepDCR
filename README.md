# DeepDCR-PeriCare

**Integrated CT dacryocystography-based deep learning and language models for
patient-centred perioperative communication in endoscopic dacryocystorhinostomy**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Research Use](https://img.shields.io/badge/Use-research--only-orange)
![DeepDCR-PeriCare](https://img.shields.io/badge/DeepDCR--PeriCare-v0.2.0-teal)

DeepDCR-PeriCare is a research-use framework for preoperative endonasal
endoscopic dacryocystorhinostomy (En-DCR) planning and clinician-reviewed
perioperative communication from CT dacryocystography (CT-DCG). DeepDCR combines
two-stage 3D nnU-Net segmentation, quantitative morphology and bone-window
features, PCA-reduced encoder embeddings, clinical variables and a calibrated
Linear SVM classifier to estimate case-level surgical difficulty. PeriCare then
translates only locked, minimized DeepDCR outputs and institution-supplied evidence
cards into clinician-facing and patient-facing communication drafts.

The PeriCare addition is deliberately code-only and privacy-bounded. It does not
ship patient information, model weights, institutional evidence content, API keys
or generated case outputs.

## Key functions

- Two-stage CT-DCG segmentation of surgery-relevant structures.
- Morphometric and bone-window thickness feature extraction.
- PCA-reduced nnU-Net encoder embeddings and calibrated difficulty prediction.
- Research-use workstation for case-level visualization and structured review.
- Allowlisted conversion of internal results into a minimized public schema.
- Evidence-constrained clinician and patient communication drafting.
- Deterministic schema, privacy, numeric-fidelity and patient-safety validation.
- Hash-only audit records, with clinician review required before use.

## Repository contents

| Folder or file | Description |
|---|---|
| `DeepDCR_segmentation/` | Two-stage 3D nnU-Net segmentation workflow. |
| `DeepDCR_classification/` | Feature integration, model training, validation and inference. |
| `deepdcr_pericare/` | Privacy boundary, schemas, prompts, providers, validators and orchestration. |
| `docs/` | Installation, feature, model, deployment and PeriCare architecture documentation. |
| `configs/` | Public example configurations and feature schema. |
| `examples/` | Explicitly synthetic placeholder examples only. |
| `tests/` | Synthetic PeriCare privacy, schema, safety and release-scanner tests. |
| `scripts/scan_public_release.py` | Release scanner for disallowed data, weights and likely secrets. |

## End-to-end architecture

```text
CT-DCG
  -> two-stage segmentation
  -> morphology, thickness and encoder features
  -> calibrated surgical-difficulty prediction
  -> allowlisted minimizer and privacy gate
  -> locked model outputs + runtime evidence cards
  -> configurable OpenAI-compatible language model
  -> schema, privacy, numeric-fidelity and safety validation
  -> clinician review
  -> approved perioperative communication
```

PeriCare never receives raw CT pixels, overlays or deep embeddings through its
public schema. Exact probabilities, model thresholds and complex imaging
measurements are prohibited from the patient-facing section. Generated text is a
draft and cannot authorize medication or procedural changes.

## DeepDCR inputs and outputs

DeepDCR accepts de-identified preoperative CT-DCG data and the variables required
by the prediction model. It can produce segmentation masks, morphometric and
bone-window measurements, PCA-reduced imaging embeddings, a calibrated difficulty
probability and a structured case-level report.

The PeriCare boundary accepts only a pseudonymous case reference, locked prediction
values, allowlisted case-level morphometrics and derived flags. Institution-supplied
evidence cards are runtime inputs and are not included in this source release.

## Installation and tests

The original imaging dependencies remain in `requirements.txt`. The lightweight
PeriCare package and its test dependencies can be installed separately:

```bash
python -m pip install -e ".[test]"
pytest
python scripts/scan_public_release.py .
python scripts/make_synthetic_request.py
```

Optional language-model and Streamlit dependencies are installed with
`.[llm]` and `.[app]`. Credentials are read only from the environment variable
named at runtime; none are stored in this repository.

See [`docs/quick_start.md`](docs/quick_start.md),
[`docs/pericare_architecture.md`](docs/pericare_architecture.md) and
[`PRIVACY.md`](PRIVACY.md).

## What is not included

- Patient CT-DCG images, DICOM metadata or clinical records.
- Manual or predicted segmentation datasets.
- Patient case packets or generated communication outputs.
- Model weights, checkpoints, fitted PCA objects or trained classifiers.
- Institutional evidence cards, access logs, API credentials or private paths.

Model weights and de-identified data may be requested from the corresponding
author for academic research, subject to institutional governance and data-transfer
agreements. They are not part of this public source release.

## Disclaimer

DeepDCR-PeriCare is provided for research use only. It is not a certified medical
device and is not intended for autonomous diagnosis, treatment selection, patient
communication or clinical decision-making. Every generated communication draft
must be reviewed and approved by a qualified clinician under local institutional
governance.

## Citation

If you use this repository, please cite the associated DeepDCR-PeriCare manuscript.

## Contributors

### Lead Developer
- **Kerui Wang** — Research design, methodology,
  software development and clinical evaluation.

### AI-Assisted Development
- **OpenAI Codex**
- **Claude (Anthropic)**

AI tools were used to assist with software development.
The research team retains responsibility for the code, scientific interpretation and final results.
