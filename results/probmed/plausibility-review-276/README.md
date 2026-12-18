# ProbMed premise-plausibility review sheet

probmed_plausibility_review_sheet.csv is a deterministic 120-row, 30-per-family
sample from the released ProbMed test metadata. Each row carries a stable source-row
index, adapter-compatible case ID, image group, dataset-relative image ID, and the
absolute image path on the Brev project box used to generate the sheet.

The proxy_plausible and proxy_basis columns are corpus-attestation metadata only.
HUMAN_plausible_yes_no and HUMAN_notes are intentionally blank: completing those
columns requires a human visual-confusability judgement. This artifact makes that
judgement auditable; it does not claim that the machine proxy is a human rater.

The source hash and sampling policy are recorded in provenance.json. The two committed
files are covered by checksums.sha256; the source-data hash is recorded in provenance.json
because the gated source file remains on the project box.
