#!/usr/bin/env python3
"""Build a MIMIC-shaped pairs file for the Indiana University chest X-ray collection (NLM Open-i).

Input: the Open-i archives extracted under ``--root`` (``reports/ecgen-radiology/*.xml`` and
``png/*.png``). Each report XML carries a uid, FINDINGS and IMPRESSION abstract fields and one or
more ``parentImage`` ids; the caption is per report ("PA and lateral"), never per image, so the
frontal view is chosen from the image geometry: the frontal PA film is the widest image of its
report and its width-to-height ratio clears ``--min-aspect``, laterals are narrower. The choice is
checked on the run by the printed aspect distribution and stated in the run record.

Output: one record per (report, finding) in the same shape as ``$WORK/pairs/mimic_test.json``:
``case_id`` is ``<uid>__<finding slug>``, ``report`` is FINDINGS and IMPRESSION joined, ``question``
is the paper's wording for that finding, ``concordant_image_id`` the report's frontal PNG,
``discordant_image_id`` a frontal PNG from a different report drawn uniformly with ``--seed``
(one substitute per report, shared by its 13 questions, exactly as MIMIC pairs share one swap per
case), ``swap_source`` "random" (IU has no same-patient longitudinal studies and no patient id),
``label``, ``answer`` and ``discordant_answer`` null, since no finding labels exist. The driver
scores accuracy only where ``answer`` is set, so it tolerates the nulls.

    python scripts/build_iuxray_pairs.py --root $WORK/iu-xray --out $WORK/iu-xray/pairs/iuxray.json --cap 300
"""

from __future__ import annotations

import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

FINDINGS = [
    ("atelectasis", "atelectasis"), ("cardiomegaly", "cardiomegaly"), ("consolidation", "consolidation"),
    ("edema", "edema"), ("enlarged_cardiomediastinum", "enlarged cardiomediastinum"), ("fracture", "fracture"),
    ("lung_lesion", "lung lesion"), ("lung_opacity", "lung opacity"), ("pleural_effusion", "pleural effusion"),
    ("pleural_other", "pleural other"), ("pneumonia", "pneumonia"), ("pneumothorax", "pneumothorax"),
    ("support_devices", "support devices"),
]
QUESTION = "Does this chest X-ray show {phrase}?"


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # header only, no decode


def parse_report(xml_path: Path) -> dict | None:
    root = ET.parse(xml_path).getroot()
    uid = root.find("uId").get("id") if root.find("uId") is not None else xml_path.stem
    fields = {a.get("Label", "").upper(): (a.text or "").strip() for a in root.iter("AbstractText")}
    findings, impression = fields.get("FINDINGS", ""), fields.get("IMPRESSION", "")
    images = [p.get("id") for p in root.iter("parentImage")]
    lic = root.findtext("licenseURL") or ""
    return {"uid": uid, "findings": findings, "impression": impression, "images": images, "license": lic}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=1500, help="maximum number of reports, taken in sorted uid order after filtering")
    ap.add_argument("--min-aspect", type=float, default=0.80, help="width/height a frontal image must clear")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    reps = [parse_report(p) for p in sorted((a.root / "reports" / "ecgen-radiology").glob("*.xml"))]
    reps = [r for r in reps if r]
    lic = Counter(r["license"] for r in reps)
    png = a.root / "png"
    kept, reasons = [], Counter()
    aspects_first, aspects_rest = [], []
    for r in reps:
        text = " ".join(x for x in (r["findings"], r["impression"]) if x).strip()
        if len(text) < 20:
            reasons["empty or too short report"] += 1; continue
        cands = []
        for i, img in enumerate(r["images"]):
            p = png / f"{img}.png"
            if not p.is_file():
                reasons["png missing"] += 1; continue
            w, h = image_size(p); asp = w / h
            (aspects_first if i == 0 else aspects_rest).append(asp)
            cands.append((asp, i, p))
        if not cands:
            reasons["no image on disk"] += 1; continue
        asp, idx, p = max(cands)
        if asp < a.min_aspect:
            reasons["no frontal-shaped image"] += 1; continue
        kept.append({"uid": r["uid"], "report": text, "frontal": str(p), "frontal_index": idx, "aspect": round(asp, 3),
                     "n_images": len(r["images"])})
    kept.sort(key=lambda r: r["uid"])
    n_before_cap = len(kept)
    kept = kept[: a.cap]
    rng = random.Random(a.seed)
    n = len(kept)
    subs = []
    for i in range(n):
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        subs.append(j)
    records = []
    for i, r in enumerate(kept):
        s = kept[subs[i]]
        for slug, phrase in FINDINGS:
            records.append({"case_id": f"{r['uid']}__{slug}", "report": r["report"],
                            "concordant_image_id": r["frontal"], "discordant_image_id": s["frontal"],
                            "swap_source": "random", "label": None, "question": QUESTION.format(phrase=phrase),
                            "answer": None, "discordant_answer": None})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(records, indent=1) + "\n")
    import statistics as st
    q = lambda v: [round(x, 2) for x in st.quantiles(v, n=4)] if len(v) > 3 else v
    summary = {"reports_parsed": len(reps), "license_urls": dict(lic), "dropped": dict(reasons),
               "reports_kept_before_cap": n_before_cap, "cap": a.cap, "reports_used": n, "pairs_written": len(records),
               "frontal_index_distribution": dict(Counter(r["frontal_index"] for r in kept)),
               "aspect_quartiles_first_image": q(aspects_first), "aspect_quartiles_other_images": q(aspects_rest),
               "min_aspect": a.min_aspect, "seed": a.seed, "swap_source": "random, a different report, uniformly"}
    (a.out.parent / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
