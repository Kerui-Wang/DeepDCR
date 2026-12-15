# DeepDCR-PeriCare architecture

```text
DeepDCR segmentation / feature extraction / prediction
                         |
                         v
Public case minimizer and privacy gate
  - allowlisted case-level outputs only
  - no raw pixels, overlays or embeddings
  - direct identifiers rejected
  - local case reference removed before provider call
                         |
                         v
Locked model values + institution-supplied evidence cards
                         |
                         v
Evidence-constrained bilingual prompt builder
                         |
                         v
Configurable OpenAI-compatible LLM endpoint
                         |
                         v
Schema + privacy + numeric-fidelity + safety validation
                         |
                         v
Clinician-reviewed draft + content-free audit hashes
```

The PeriCare translation layer consumes predictions from an upstream classifier.
The separate `deepdcr-ridge` command handles A2 training and prediction.

## Public input boundary

`build_public_deepdcr_result()` accepts either an internal prediction dictionary or
an already minimized dictionary. It preserves only:

- a pseudonymous local case reference;
- surgical side;
- locked probability, threshold and derived difficulty class;
- explicitly allowlisted morphometrics and controlled derived flags;
- a follow-up priority seed and model version.

Clinical blocks, image paths, raw pixels, overlays, embeddings, free-text notes and
unapproved fields are discarded. Direct identifiers are rejected before
minimization. The local case reference is not included in the language-model prompt.

For `model_version="Ridge2"`, the minimizer uses the fixed threshold
`0.308558315190382` and rejects a conflicting value. Legacy and unversioned
packets must supply their own `surgical_difficulty_threshold`. Preserve the
original threshold and model version when importing archived scores.

## Runtime sequence

1. Minimize and validate a DeepDCR result.
2. Validate institution-supplied evidence cards.
3. Build a prompt from locked values and a strict output JSON schema.
4. Call an institution-approved OpenAI-compatible endpoint configured at runtime.
5. Validate output structure, language, privacy, numbers and patient-safety rules.
6. Present only the validated draft for qualified-clinician review.
7. Store content only when explicitly authorized; the provided audit helper stores hashes.

## Provider configuration

No provider, model, endpoint or credential is hard-coded. The CLI accepts a model
name, an optional base URL and the name of an environment variable containing the
API key. For example, after local governance approval:

```bash
deepdcr-pericare generate \
  --input minimized_or_internal_result.json \
  --evidence approved_evidence_cards.json \
  --language zh-CN \
  --model APPROVED_MODEL_NAME \
  --api-key-env APPROVED_PROVIDER_API_KEY \
  --out reviewed_draft_pending.json \
  --audit-out audit_record.json
```

Do not place input files, evidence content, generated output, audit logs or API keys
inside the public repository.

## Validation limits

The deterministic validators reduce foreseeable failure modes but cannot establish
clinical correctness or complete semantic grounding. A passing validation report
is therefore necessary but insufficient: every draft still requires clinician
review under institutional policy.
