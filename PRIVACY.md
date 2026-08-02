# Privacy and public-release boundary

This upgrade is intentionally **code-only**. It contains no patient records, CT-DCG images, segmentation masks, free-text notes, case packets, generated clinical outputs, access logs, fitted preprocessing objects or model weights.

## Runtime boundary

`deepdcr_pericare.case_packet.build_public_deepdcr_result()` converts an internal DeepDCR result into a minimized case-level object. The converter discards clinical-demographic blocks, raw/derived image paths, deep embeddings, internal reference distributions and unapproved fields. `deepdcr_pericare.privacy.assert_no_phi()` rejects common identifier, imaging and embedding fields.

`case_id` must be a locally assigned pseudonymous reference. It is retained for local correlation and audit hashing but is removed by the prompt builder before any request is sent to a language-model provider. The public input schema is not a replacement for formal de-identification.

These checks are defense-in-depth only. Institutions remain responsible for formal de-identification, ethics approval, access control, data-transfer governance and clinical review.

## Storage behavior

The library does not persist input by default. Raw provider responses are not retained unless a caller explicitly constructs `PeriCarePipeline(include_raw_response=True)`. The command-line interface writes output only when an explicit path is provided. Audit records contain hashes and provider metadata rather than duplicated case content.

Runtime evidence cards and minimized case-level values are sent to the configured provider. Institutions must therefore use an approved endpoint, contractual controls and local access policies. The package contains no provider presets or credentials.
