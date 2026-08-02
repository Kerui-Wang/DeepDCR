# Apply the code-only upgrade to `Kerui-Wang/DeepDCR`

## Recommended branch workflow

```bash
git clone https://github.com/Kerui-Wang/DeepDCR.git
cd DeepDCR
git checkout -b feature/deepdcr-pericare-code-only
```

Extract this patch beside the repository and run:

```bash
python ../DeepDCR-PeriCare_code_only_patch/scripts/apply_pericare_upgrade.py . --force
python -m pip install -e ".[test]"
pytest
python scripts/scan_public_release.py .
```

Review the staged change:

```bash
git status
git diff --stat
git add .
git commit -m "feat: add code-only DeepDCR-PeriCare translation layer"
git push -u origin feature/deepdcr-pericare-code-only
```

Then open a pull request into `main` and verify that no data, outputs, weights, credentials or institution-specific paths are present.

## Repository rename

After merging, GitHub repository settings may be used to rename `DeepDCR` to `DeepDCR-PeriCare`. GitHub normally redirects old repository URLs, but external documentation and citation links should still be updated deliberately.
