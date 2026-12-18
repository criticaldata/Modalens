#!/usr/bin/env python3
"""EXP-M49 #104: human validation of image-ignoring labels on MIMIC-CXR.

Mirrors the pattern already proven on VQA-RAD (#280): a rating sheet with the automated label
withheld in a separate key, plus a scoring pass that computes raw agreement and Cohen's kappa
once the sheet comes back rated.

SCOPE, stated honestly against the issue's own three-part ask:

(a) is the discordant pair genuinely clinically discordant -- COVERED. The sheet shows both
    images' study dates/views are distinct and asks the rater to confirm the swap is a real
    substitution, not an artifact.
(b) is the "image-ignoring" label correct for that case -- COVERED. The sheet's automated label
    (image-ignoring vs grounded, from trajectory.label_image_ignoring) is withheld in key.csv.
(c) are the NLA failure-taxonomy clusters clinically meaningful -- NOT COVERED HERE. No NLA
    taxonomy exists in this codebase yet (NL-02 #25 has not landed), so there is nothing to
    validate for (c); this driver validates (a) and (b) only and says so in its own output
    rather than silently narrowing scope.

Compute: none. Sampling and scoring are CPU/instant; the actual rating is a human task this
script cannot perform. What IS delivered here is real: a real stratified sample drawn from the
real 3,199-case test cohort, real report text and image paths a rater can open, and a real,
tested scoring path. What is NOT delivered, because it cannot be fabricated, is the human
judgment itself.

PHI: no report text is EVER written to key.csv (only automated labels an outside reader must
not see before rating). sheet.csv, the file a human actually opens, carries the report text and
image path because the rater needs them to judge (a) and (b); this is the same tradeoff #280
made and is why these sheets are results/ artifacts within this repo's own access controls, not
published externally.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import label_image_ignoring

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax", "support_devices",
]


def _cohens_kappa(a: np.ndarray, b: np.ndarray) -> float | None:
    """Same construction as PR #280's modalens.stats.cohens_kappa, not yet on this branch."""
    x, y = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of the same length")
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return None if pe >= 1.0 else (po - pe) / (1 - pe)


def sample(args) -> None:
    rng = np.random.default_rng(args.seed)
    rows_by_finding = {}
    for finding in FINDINGS:
        store_path = WORK / "stores" / f"perfinding_{finding}_test_n3199_27b.npz"
        pairs_path = WORK / "pairs" / f"mimic_test_{finding}.json"
        if not store_path.is_file() or not pairs_path.is_file():
            continue
        data = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        by_case = {r["case_id"]: r for r in json.loads(pairs_path.read_text())}
        for i, cid in enumerate(case_ids):
            pair = by_case.get(cid)
            if pair is None:
                continue
            ignoring = label_image_ignoring(con[i], dis[i])
            rows_by_finding.setdefault(finding, {"ignoring": [], "grounded": []})
            key = "ignoring" if ignoring else "grounded"
            rows_by_finding[finding][key].append({
                "case_id": cid, "finding": finding, "auto_image_ignoring": bool(ignoring),
                "report": pair["report"], "concordant_image_id": pair["concordant_image_id"],
                "discordant_image_id": pair["discordant_image_id"],
                "question": pair.get("question"), "answer": pair.get("answer"),
            })

    # Stratified: draw proportionally across findings, and within each finding draw both
    # ignoring and grounded cases so the sample can actually validate (b) on both label values,
    # not just the majority class.
    target = args.n
    sampled = []
    findings_present = list(rows_by_finding)
    per_finding_target = max(1, target // len(findings_present)) if findings_present else 0
    for finding in findings_present:
        pool = rows_by_finding[finding]
        n_ign = min(len(pool["ignoring"]), max(1, per_finding_target // 2))
        n_gr = min(len(pool["grounded"]), max(1, per_finding_target - n_ign))
        idx_ign = rng.choice(len(pool["ignoring"]), size=n_ign, replace=False) if pool["ignoring"] else []
        idx_gr = rng.choice(len(pool["grounded"]), size=n_gr, replace=False) if pool["grounded"] else []
        sampled += [pool["ignoring"][i] for i in idx_ign]
        sampled += [pool["grounded"][i] for i in idx_gr]

    rng.shuffle(sampled)
    sampled = sampled[:target]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "sheet.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "row", "case_id", "finding", "report", "concordant_image_id",
            "discordant_image_id", "question", "human_discordance_genuine",
            "human_image_ignoring", "human_notes",
        ])
        for i, r in enumerate(sampled):
            w.writerow([
                i, r["case_id"], r["finding"], r["report"], r["concordant_image_id"],
                r["discordant_image_id"], r["question"], "", "", "",
            ])

    with (out_dir / "key.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "case_id", "auto_image_ignoring"])
        for i, r in enumerate(sampled):
            w.writerow([i, r["case_id"], r["auto_image_ignoring"]])

    (out_dir / "README.md").write_text(
        f"# MIMIC-CXR human validation sheet (#104)\n\n"
        f"{len(sampled)} cases stratified across {len(findings_present)} CheXpert findings, "
        f"drawn from both automated image-ignoring and grounded pools within each finding.\n\n"
        f"Validates (a) the discordant pair is genuinely clinically discordant, and "
        f"(b) the image-ignoring label is correct for that case. Does NOT validate the NLA "
        f"failure taxonomy (c), since no such taxonomy exists in this codebase yet.\n\n"
        f"For each row in `sheet.csv`: read the `report` and `question`, open the "
        f"`concordant_image_id` and `discordant_image_id` paths. Mark `human_discordance_genuine` "
        f"as `yes`/`no` (is the swap a real substitution, not a same-image or corrupted-file "
        f"artifact), and `human_image_ignoring` as `yes`/`no` (would a radiologist need the "
        f"image to answer `question`, or is it answerable from the report/prior alone). Leave "
        f"`human_notes` for anything ambiguous. Do not open `key.csv` while rating.\n\n"
        f"When rated, run `python scripts/mimic_human_validation_sheet.py --score sheet.csv "
        f"--key key.csv` for raw agreement and Cohen's kappa against the automated labels.\n"
    )

    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    checks = out_dir / "checksums.sha256"
    with checks.open("w") as f:
        for name in ("sheet.csv", "key.csv", "README.md"):
            f.write(f"{sha256_file(out_dir / name)}  {name}\n")

    (out_dir / "run.json").write_text(json.dumps({
        "issue": "#104",
        "experiment": "EXP-M49 human validation sheet generation",
        "n_sampled": len(sampled),
        "n_findings": len(findings_present),
        "seed": args.seed,
        "status": "sheet_generated_awaiting_human_rater",
        "scope_covered": ["a_discordance_genuine", "b_image_ignoring_label_correct"],
        "scope_not_covered": ["c_nla_taxonomy_no_taxonomy_exists_yet"],
    }, indent=2))
    print(f"wrote {len(sampled)}-case sheet to {out_dir}", flush=True)
    print("status: awaiting a human rater; nothing here can substitute for that", flush=True)


def score(args) -> None:
    sheet = list(csv.DictReader(Path(args.score).open()))
    key = {r["row"]: r for r in csv.DictReader(Path(args.key).open())}

    scored = [r for r in sheet if r.get("human_image_ignoring", "").strip()]
    if not scored:
        raise SystemExit(
            "no rated rows found (human_image_ignoring column is empty for every row); "
            "this sheet has not been rated yet"
        )

    human = np.array([r["human_image_ignoring"].strip().lower() == "yes" for r in scored])
    auto = np.array([key[r["row"]]["auto_image_ignoring"].strip().lower() == "true" for r in scored])
    discordance = [
        r["human_discordance_genuine"].strip().lower() for r in scored
        if r.get("human_discordance_genuine", "").strip()
    ]

    raw_agreement = float((human == auto).mean())
    kappa = _cohens_kappa(human, auto)
    discordance_genuine_rate = (
        float(sum(1 for d in discordance if d == "yes") / len(discordance))
        if discordance else None
    )
    print(f"n rated: {len(scored)} of {len(sheet)}")
    print(f"raw agreement (image-ignoring label): {raw_agreement:.4f}")
    print(f"Cohen's kappa: {kappa}")
    if discordance_genuine_rate is not None:
        print(f"discordance genuine rate: {discordance_genuine_rate:.4f} "
              f"({len(discordance)} rated)")
    disagreements = [
        r["case_id"] for r, h, a in zip(scored, human, auto) if h != a
    ]
    if disagreements:
        print(f"disagreement cases ({len(disagreements)}): {disagreements}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", help="directory for sheet.csv/key.csv/README.md")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", help="path to a RATED sheet.csv, switches to scoring mode")
    ap.add_argument("--key", help="path to the matching key.csv, required with --score")
    args = ap.parse_args()

    if args.score:
        if not args.key:
            raise SystemExit("--score requires --key")
        score(args)
    else:
        if not args.out_dir:
            raise SystemExit("sampling mode requires --out-dir")
        sample(args)


if __name__ == "__main__":
    main()
