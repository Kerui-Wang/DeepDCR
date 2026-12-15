# Quick start

## A2 Ridge surgical difficulty prediction

Run these commands from the repository root. For tabular prediction, install
the Ridge dependencies without the CT segmentation stack.

```bash
python -m pip install -e ".[ridge,test]"
python -m pytest
```

### Evaluate and fit locally

Supply your own approved, de-identified development data. The examples use a
private directory outside the checkout. Keep patient data, fitted models and
results there and out of version control. The repository contains neither
clinical training data nor fitted weights.

Prepare `../private/train.csv` with the [19 A2 inputs](feature_definitions.md)
and a binary `difficult` target (1 for difficult, 0 otherwise). Use
`--target COLUMN` on both commands if your target has another name. Keep
external cases separate. If the CSV includes `cohort`, every training and
evaluation row must be `Internal`.

```bash
deepdcr-ridge evaluate --input ../private/train.csv
deepdcr-ridge fit --input ../private/train.csv --model ../private/ridge.joblib
```

`evaluate` reports aggregate five-fold out-of-fold metrics and a local Youden
threshold. That estimate leaves the [fixed Ridge2 cutoff](model_card.md)
unchanged. `fit` uses all supplied development rows. An in-sample score from
this fit may differ from the corresponding held-out fold prediction.

### Predict one case and validate the result

Use only a trusted local model file. The prediction CSV needs one row with
a pseudonymous `case_id` and the 19 inputs. The example below uses synthetic
features. For a new scan, first run two-stage segmentation and extract the
required morphology and bone thickness measurements.

```bash
deepdcr-ridge predict --input examples/synthetic_case/synthetic_features.csv --model ../private/ridge.joblib --output ../private/result.json
deepdcr-pericare validate-input --input ../private/result.json
```

These commands run locally. The validator prints the minimized result, so
keep terminal output private when using real cases.

## PeriCare code-only layer

For PeriCare alone, install the lightweight package and tests.

```bash
python -m pip install -e ".[test]"
python -m pytest
python scripts/scan_public_release.py .
```

To test the input boundary without a fitted classifier, print a synthetic
example and validate the supplied synthetic prediction.

```bash
python scripts/make_synthetic_request.py
deepdcr-pericare validate-input --input examples/synthetic_case/synthetic_prediction.json
```

The case reference must be pseudonymous. The minimizer discards raw/derived image
fields, embeddings, clinical blocks and unapproved fields. Direct identifiers are
rejected. See `docs/pericare_architecture.md` and `PRIVACY.md` before configuring an
institution-approved language-model endpoint.
