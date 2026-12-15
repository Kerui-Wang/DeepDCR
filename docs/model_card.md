# DeepDCR model card

## Model name

DeepDCR A2 Ridge logistic regression (`Ridge2`) for surgical difficulty.

## Tasks

1. CT-DCG anatomical segmentation.
2. Segmentation-derived feature extraction.
3. Surgical difficulty prediction.
4. Exploratory 6-month outcome prediction.
5. Clinician-reviewed, evidence-constrained perioperative communication drafting.

## Input

The imaging workflow extracts measurements from de-identified preoperative
CT dacryocystography. The classifier accepts [seven clinical variables and
twelve morphometric measurements](feature_definitions.md).

## Fitting and classification

The encoder learns symptom categories from the training data. An unseen category
produces an all-zero indicator block before standardization. All other inputs
retain their numeric values before scaling. The pipeline standardizes all
columns and fits L2-penalized logistic regression with `C=0.25`,
`solver="lbfgs"` and `max_iter=1000`.

Internal evaluation uses stratified five-fold cross-validation with shuffling
and seed 42. Each fold fits the encoder, scaler and classifier on its training
partition. The archived cutoff maximized Youden's index on pooled internal
out-of-fold (OOF) probabilities. The classifier uses the full precision cutoff
`0.308558315190382`. Values at or above the cutoff map to `difficult`, and
lower values map to `general`. Round only for display.

The historical `train_eval_hybrid_ablation_modelzoo.py` script remains available
for model comparisons. Use `deepdcr-ridge` for the A2 workflow. The six-month
outcome is a separate exploratory task.

## Output

- Segmentation masks.
- Morphometric and thickness measurements.
- Surgical difficulty probability, threshold, class and model version.
- Structured case-level report.
- Validated clinician-facing and patient-facing communication drafts generated only from minimized locked outputs and runtime evidence cards.

## Intended use

DeepDCR is intended for research-use preoperative En-DCR planning support, case-level review and prospective evaluation.

## Non-intended use

DeepDCR is not intended for:

- Autonomous clinical decision-making.
- Emergency decision-making.
- Diagnosis or treatment selection without clinician review.
- Use on non-CT-DCG imaging modalities without validation.
- Use outside institutional research governance.
- Autonomous patient communication or use of an unreviewed generated draft.

## Limitations

Refitting on local data produces new weights. Evaluate the fitted model and the
fixed decision threshold on independent data before considering use beyond research.

- Retrospective development.
- Single tertiary surgical centre.
- Limited number of operating surgeons.
- Requires prospective multicentre validation.
- Model weights are not publicly released because of institutional data-governance restrictions.
- Language-model output may be incomplete, unsupported or unsafe despite deterministic checks; clinician review remains mandatory.

## Safety statement

All outputs must be interpreted by qualified clinicians. The software is provided for research use only and is not a certified medical device.
