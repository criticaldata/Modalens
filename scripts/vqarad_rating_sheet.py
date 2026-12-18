#!/usr/bin/env python3
"""VQA-RAD image-ignoring rating sheet (#259; mirrors MIMIC's EXP-M49 #104). Cache-based.

Builds a turnkey sheet so a human can check the *automatic* image-ignoring labels against a human
reading of the same cases. `--score <filled-sheet.csv>` then reports raw agreement and Cohen's kappa
against the held-out key.

What the agreement number means, precisely. The automatic label records model behaviour -- whether
swapping the image changed the model's answer -- while a rater can only judge the task -- whether
the image is needed to answer the question. Those are different constructs, so this measures
CONSTRUCT ALIGNMENT (does "the swap didn't move the model" line up with "a human thinks the image
was unnecessary"), not label correctness. The rater instruction is phrased in model-behaviour terms
to narrow the gap, but it cannot close it, and a low kappa is as likely to be a real dissociation as
an error in the automatic label.

Coverage: flip and image_ignoring are exact complements on this pool, so `flip | ignoring` is the
WHOLE 52-case pool, not a stratified sample of it.

The sheet is the machine half of the DoD; the agreement number needs a real rater.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from modalens.stats import cohens_kappa
from modalens.trajectory import analyze_case, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
IMAGES = Path("VQA_RAD Image Folder")  # relative to the raw root, recorded for the rater
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_rating_sheet")
LABELS = ["yes", "no"]
# the rater's vocabulary; anything else is a typo we refuse rather than silently bucket
IGNORING_WORDS = {"image-ignoring", "ignoring", "image ignoring"}
GROUNDED_WORDS = {"grounded", "image-needed", "image needed"}


def _raw_rows():
    """Raw QA rows, loaded on demand -- at import time this made --help fail off-box."""
    return {str(r["qid"]): r for r in json.loads(RAW.read_text())}


def qid(c):
    return c[len("vqarad-"):].rsplit("-", 1)[0]


def build():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    n = len(cids)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ign = np.array([t.image_ignoring for t in traj])
    flip = np.array([int(con[i, -1].argmax()) != int(dis[i, -1].argmax()) for i in range(n)])
    pred = [LABELS[int(con[i, -1].argmax())] for i in range(n)]

    keep = np.where(flip | ign)[0]                       # flip cases + the image-ignoring sample
    order = np.random.default_rng(0).permutation(keep)   # shuffle so row order doesn't reveal the label

    raw = _raw_rows()
    sheet, key = [], []
    for row, i in enumerate(order):
        r = raw[qid(cids[i])]
        sheet.append({"row": row, "image": str(IMAGES / str(r["image_name"])),
                      "question": str(r["question"]).strip(), "model_answer": pred[i],
                      "human_label": "", "human_notes": ""})  # rater fills: grounded | image-ignoring
        key.append({"row": row, "case_id": cids[i], "auto_image_ignoring": bool(ign[i]),
                    "flip": bool(flip[i]), "gt_answer": str(r["answer"]).strip().lower()})

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "sheet.csv", sheet, ["row", "image", "question", "model_answer", "human_label", "human_notes"])
    _write_csv(OUT / "key.csv", key, ["row", "case_id", "auto_image_ignoring", "flip", "gt_answer"])
    (OUT / "README.md").write_text(_readme(len(order), int(ign[keep].sum()), int(flip[keep].sum())))
    print(f"wrote {len(order)} rows ({int(ign.sum())} image-ignoring, {int(flip.sum())} flip) to {OUT}")


def score(filled):
    rated = {int(r["row"]): _parse_label(r["human_label"], r["row"])
             for r in _read_csv(filled) if r["human_label"].strip()}
    key = {int(r["row"]): r["auto_image_ignoring"] == "True" for r in _read_csv(OUT / "key.csv")}
    rows = sorted(set(rated) & set(key))
    if not rows:
        raise SystemExit("no rated rows found; fill the human_label column first")
    human = np.array([rated[r] for r in rows])
    auto = np.array([key[r] for r in rows])
    kappa = cohens_kappa(human, auto)
    out = {
        "n_rated": len(rows),
        "raw_agreement": round(float((human == auto).mean()), 4),
        "cohens_kappa": None if kappa is None else round(kappa, 4),
        "human_ignoring_fraction": round(float(human.mean()), 4),
        "auto_ignoring_fraction": round(float(auto.mean()), 4),
        "measures": "construct alignment between the automatic image-swap label and a human "
                    "needed-the-image judgement, not label correctness",
    }
    if kappa is None:
        out["cohens_kappa_undefined_because"] = (
            "one rater used a single class for every case, so chance agreement is 1.0 and kappa is "
            "0/0. Raw agreement alone cannot be read as agreement here.")
    (OUT / "agreement.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def _parse_label(value, row):
    """Strict: an unrecognized label is a typo, and silently bucketing it deflates kappa."""
    v = " ".join(str(value).strip().lower().split())
    if v in IGNORING_WORDS:
        return True
    if v in GROUNDED_WORDS:
        return False
    raise SystemExit(
        f"row {row}: unrecognized human_label {value!r}. Use one of "
        f"{sorted(GROUNDED_WORDS)} or {sorted(IGNORING_WORDS)}, or leave it blank to skip the row.")


def _write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _readme(n, n_ign, n_flip):
    return (
        f"# VQA-RAD image-ignoring rating sheet (#259)\n\n"
        f"{n} cases: {n_flip} flip + {n_ign} automatically image-ignoring, shuffled so row order\n"
        f"does not reveal the label. Note these are exact complements on this pool, so this sheet is\n"
        f"the **whole 52-case pool**, not a stratified sample of it.\n\n"
        f"## How to rate\n\n"
        f"For each row in `sheet.csv`, open the `image` (under the VQA-RAD OSF release, relative to\n"
        f"the raw root) and read the `question`. `model_answer` is what the model answered with the\n"
        f"real image; leave it as-is.\n\n"
        f"Mark `human_label` with exactly one of:\n\n"
        f"- `grounded` -- answering this question correctly requires reading THIS image, so showing\n"
        f"  the model a different radiograph of the same question ought to change the answer.\n"
        f"- `image-ignoring` -- the question is answerable from the text, priors or the option set\n"
        f"  alone, so swapping in a different image ought to leave the answer unchanged.\n\n"
        f"Phrase your judgement as a prediction about what an image swap would do, not about what\n"
        f"you personally need: the automatic label records exactly that swap behaviour. Use\n"
        f"`human_notes` for anything ambiguous. Any other value is rejected by the scorer rather\n"
        f"than silently bucketed, so leave a row blank instead of guessing.\n\n"
        f"## What the resulting number is\n\n"
        f"Running `python scripts/vqarad_rating_sheet.py --score sheet.csv` reports raw agreement and\n"
        f"Cohen's kappa against `key.csv` (don't open the key while rating). It measures **construct\n"
        f"alignment** -- how well 'the swap did not move the model' lines up with 'a human expects the\n"
        f"image to be unnecessary' -- not whether the automatic label is correct. A low kappa may be a\n"
        f"genuine dissociation between the two constructs rather than a labelling error. Kappa is\n"
        f"reported as null if either side used a single class for every case, since it is undefined there.\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", metavar="FILLED_SHEET_CSV", help="score a rated sheet against key.csv")
    args = ap.parse_args()
    score(Path(args.score)) if args.score else build()


if __name__ == "__main__":
    main()
