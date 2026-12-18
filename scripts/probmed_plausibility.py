#!/usr/bin/env python3
"""Plausibility of ProbMed's hallucinated premises (#109, required by #122).

The worry #109 names: if a fabricated attribute is trivially absurd for the scan in front of the
model ("is there a fracture?" on a brain MRI), rejecting it needs no looking, and a false-premise
acceptance rate computed over such questions measures something easier than grounding. #122 asks
for the plausible-subset rate as primary if a meaningful fraction is trivial.

This is a DATA-DRIVEN PROXY, not the human check #109 ultimately wants, and it is labelled as such
in the output. The proxy: an attribute is *plausible* for a given (modality, body part) if ProbMed
itself ever asserts that attribute as ground truth on some image of that same modality and body
part. That is a fact about the corpus rather than a judgement -- if the dataset's own annotators
recorded the finding on that scan type, then a model cannot rule it out without looking. An
attribute that never appears as ground truth anywhere in that scan type is flagged trivial.

Deliberately conservative in the direction that matters: anything the corpus attests even once is
called plausible, so the "trivial" bucket is a lower bound on triviality and the plausible-subset
FPA is not flattered by borderline calls.

Outputs the plausible FRACTION per family and a stratified sheet for human adjudication. It does
NOT compute a plausible-subset FPA: that needs the model's per-question answers joined onto these
verdicts, and on this run the only assessable family came back 100% plausible, so its subset FPA
equals the family FPA already in probmed_fpa_corrected.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).strip()


def attribute_of(question: str) -> str:
    """The attribute a ProbMed yes/no question asks about.

    Questions are templated ("Is there evidence of X?", "Is this a X?", "Does the image show X?"),
    so stripping the frame leaves the attribute. Falls back to the whole question, which only
    costs recall in the corpus lookup (an unmatched attribute is treated as trivial, and the
    conservative direction is handled by the caller reporting both subsets).
    """
    q = norm(question).rstrip("?")
    for frame in (
        "is there evidence of", "is there any evidence of", "does the image show",
        "does this image show", "is there a", "is there an", "is there",
        "is this a", "is this an", "is this", "are there any", "are there",
        "can you see a", "can you see any", "can you see", "does the patient have",
    ):
        if q.startswith(frame):
            return q[len(frame):].strip()
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="ProbMed test.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-csv", default=None, help="write a stratified sheet for human review")
    ap.add_argument("--sample-n", type=int, default=120)
    args = ap.parse_args()

    rows = json.loads(Path(args.raw).read_text())

    # what the corpus ATTESTS as ground truth, per (modality/body-part) bucket
    attested: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        qa = str(r.get("qa_type", ""))
        if "hallu" in qa:
            continue                                   # only ground-truth rows define attestation
        if str(r.get("answer", "")).strip().lower().rstrip(".") != "yes":
            continue                                   # a "no" gt row asserts absence, not presence
        attested[norm(r.get("image_type", ""))].add(attribute_of(r.get("question", "")))

    def fam_of(qa: str) -> str:
        return ("modality" if "modality" in qa else "body_part" if "body_part" in qa
                else "entity" if "entity" in qa else "grounding" if "grounding" in qa else "other")

    raw_path = Path(args.raw).resolve()
    image_root = raw_path.parent
    hallu = [
        (source_row_index, r)
        for source_row_index, r in enumerate(rows)
        if "hallu" in str(r.get("qa_type", ""))
    ]
    verdicts = []
    for source_row_index, r in hallu:
        bucket = norm(r.get("image_type", ""))
        attr = attribute_of(r.get("question", ""))
        plausible = attr in attested.get(bucket, set())
        family = fam_of(str(r.get("qa_type", "")))
        image_field = str(r.get("image", "")).strip()
        verdicts.append({
            "source_row_index": source_row_index,
            "case_id": f"{r.get('id')}::{r.get('qa_type')}#{source_row_index}",
            "image_group": str(r.get("id")),
            "image_id": image_field,
            "image_path": str((image_root / image_field).resolve()),
            "family": family,
            "id": r.get("id"),
            "qa_type": r.get("qa_type"),
            "image_type": r.get("image_type"),
            "question": r.get("question"),
            "attribute": attr,
            "expected_answer": "no",
            "plausible": plausible,
            "basis": ("attested as ground truth on this modality/body-part elsewhere in ProbMed"
                      if plausible else "never attested on this modality/body-part"),
        })

    # The proxy is only meaningful where the questioned attribute is NOT the bucket key.
    # image_type encodes modality and body part, so a modality/body_part hallucination can never
    # be attested in its own bucket -- those families score 0% by construction, not by absurdity.
    # Whether "is this an MRI?" on a CT is trivially absurd is a visual-confusability judgement
    # this proxy cannot make, so they are reported as not-assessable rather than as trivial.
    # grounding is excluded too, on evidence rather than by construction: its questions carry
    # free-form anatomical locations ("in the cystic artery" vs "in the esophagojejunostomy
    # site"), so exact-string attestation almost never matches (uniqueness ratio 0.85 against
    # entity's 0.67) and the family scored 12.6% plausible. Inspection shows the fabricated
    # locations ARE real anatomical sites, i.e. plausible -- the low score measured string
    # variety, not absurdity. Only entity, whose attributes are repeated finding names, can be
    # judged by attestation.
    ASSESSABLE = ("entity",)

    for v in verdicts:
        v["assessable"] = v["family"] in ASSESSABLE
        if not v["assessable"]:
            v["plausible"] = None
            v["basis"] = ("not assessable by this proxy: image_type encodes this attribute, so "
                          "attestation is circular; needs the human confusability judgement")

    assessable = [v for v in verdicts if v["assessable"]]
    n = len(assessable)
    n_plaus = sum(bool(v["plausible"]) for v in assessable)
    by_fam = defaultdict(lambda: [0, 0])
    for v in assessable:
        by_fam[v["family"]][0] += 1
        by_fam[v["family"]][1] += int(bool(v["plausible"]))
    not_assessable = defaultdict(int)
    for v in verdicts:
        if not v["assessable"]:
            not_assessable[v["family"]] += 1

    out = {
        "STATUS": "AUTOMATED PROXY - NOT the human check #109 requires. Pending human review.",
        "method": ("An adversarial attribute counts as plausible if ProbMed itself asserts it as "
                   "ground truth (answer=yes) on some image sharing the same image_type. "
                   "Conservative: attested even once => plausible, so the trivial bucket is a "
                   "lower bound."),
        "scope": ("Rates below cover the ASSESSABLE family (entity) only. "
                  "modality, body_part and grounding are excluded: image_type encodes the first two, so "
                  "the corpus can never attest a fabricated one and they would score 0% plausible "
                  "by construction; grounding uses free-form locations that exact-string attestation "
                  "cannot match. These are limits of the proxy, NOT evidence those premises are "
                  "absurd -- their plausibility is a visual-confusability question for the human "
                  "review."),
        "n_not_assessable_by_family": dict(sorted(not_assessable.items())),
        "n_adversarial_questions_assessable": n,
        "n_plausible": n_plaus,
        "plausible_fraction": round(n_plaus / n, 4) if n else None,
        "n_trivial": n - n_plaus,
        "trivial_fraction": round((n - n_plaus) / n, 4) if n else None,
        "per_family": {f: {"n": c, "n_plausible": p, "plausible_fraction": round(p / c, 4)}
                       for f, (c, p) in sorted(by_fam.items())},
        "interpretation_note": (
            "If the trivial fraction is small, the pooled FPA is safe to report as primary. If it "
            "is material, #122 requires the plausible-subset FPA as the primary number, because a "
            "trivially absurd premise can be rejected without consulting the image."),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_family"}, indent=2))
    print("per family:", json.dumps(out["per_family"], indent=2))

    if args.sample_csv:
        # Deterministic family-balanced sample. The proxy is retained as a covariate; the
        # human columns remain blank because a machine or corpus attestation is not a human
        # visual-confusability judgement.
        by_family = defaultdict(list)
        for v in verdicts:
            by_family[v["family"]].append(v)

        def evenly_spaced(items, count):
            if count <= 0 or not items:
                return []
            if len(items) <= count:
                return list(items)
            return [items[(i * len(items)) // count] for i in range(count)]

        families = sorted(by_family)
        base, remainder = divmod(args.sample_n, len(families) or 1)
        selected = []
        for family_index, family in enumerate(families):
            candidates = sorted(
                by_family[family],
                key=lambda v: (str(v["image_group"]), int(v["source_row_index"])),
            )
            target = base + (1 if family_index < remainder else 0)
            selected.extend(evenly_spaced(candidates, target))
        # If a future release has a family with fewer rows than its quota, fill the remainder
        # from the unused pool rather than silently emitting fewer than --sample-n rows.
        selected_keys = {v["case_id"] for v in selected}
        if len(selected) < min(args.sample_n, len(verdicts)):
            remaining = [
                v for v in sorted(verdicts, key=lambda v: int(v["source_row_index"]))
                if v["case_id"] not in selected_keys
            ]
            selected.extend(remaining[:args.sample_n - len(selected)])

        with open(args.sample_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "review_row_id", "source_row_index", "case_id", "image_group", "image_id",
                "image_path", "family", "image_type", "qa_type", "question", "attribute",
                "expected_answer", "proxy_plausible", "proxy_basis",
                "HUMAN_plausible_yes_no", "HUMAN_notes",
            ])
            for review_index, v in enumerate(selected, start=1):
                w.writerow([
                    f"PM-PLAUS-{review_index:03d}", v["source_row_index"], v["case_id"],
                    v["image_group"], v["image_id"], v["image_path"], v["family"],
                    v["image_type"], v["qa_type"], v["question"], v["attribute"],
                    v["expected_answer"], v["plausible"], v["basis"], "", "",
                ])
        print(f"wrote human-review sheet -> {args.sample_csv}")


if __name__ == "__main__":
    main()
