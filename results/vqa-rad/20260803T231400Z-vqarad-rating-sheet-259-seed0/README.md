# VQA-RAD image-ignoring rating sheet (#259)

52 cases: 32 flip (grounded) + 20 automatically image-ignoring, shuffled.

For each row in `sheet.csv`, open the `image` (under the VQA-RAD OSF release, relative to
the raw root) and read the `question`. Mark `human_label` as `grounded` if the image is
needed to answer, or `image-ignoring` if the question is answerable from text/priors alone.
Leave `model_answer` as-is; use `human_notes` for anything ambiguous.

When rated, run `python scripts/vqarad_rating_sheet.py --score sheet.csv` for raw agreement
and Cohen's kappa against the automatic labels in `key.csv` (don't open key.csv while rating).
