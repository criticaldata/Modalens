#!/usr/bin/env python3
"""Deterministic rule-based CheXpert 13-pathology labeler with unit tests & MIMIC-CXR GT verification."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

FINDINGS_13 = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]

MENTION_PATTERNS: dict[str, list[str]] = {
    "Atelectasis": [
        r"\batelecta\w*",
        r"\bvolume loss\b",
        r"\bsubsegmental\b",
    ],
    "Cardiomegaly": [
        r"\bcardiomegal\w*",
        r"\benlarged heart\b",
        r"\bcardiac enlargement\b",
        r"\benlarged cardiac silhouette\b",
        r"\bheart(?:\s+size)?\s+(?:is\s+|remains\s+)?(?:mildly|moderately|markedly|severely|upper limits|enlarged|increased|prominent)",
        r"\bcardiac silhouette\s+(?:is\s+|remains\s+)?(?:mildly|moderately|markedly|enlarged|prominent)",
        r"\bcardiomediastinal silhouette\s+(?:is\s+|remains\s+)?(?:mildly|moderately|markedly|enlarged|prominent)",
    ],
    "Consolidation": [
        r"\bconsolidat\w*",
        r"\bairspace\s+(?:consolidat\w*|disease|process)",
    ],
    "Edema": [
        r"\bedema\b",
        r"\bvascular congestion\b",
        r"\bpulmonary congestion\b",
        r"\bpulmonary vascular engorgement\b",
        r"\bcephalization\b",
        r"\bkerley\b",
        r"\bfluid overload\b",
    ],
    "Enlarged Cardiomediastinum": [
        r"\benlarged cardiomediastin\w*",
        r"\bwidened mediastin\w*",
        r"\bmediastinal widening\b",
        r"\benlarged mediastin\w*",
        r"\bcardiomediastinal\s+(?:silhouette\s+)?(?:is\s+)?(?:widened|widening|enlarged)\b",
        r"\bmediastinum\s+(?:is\s+)?(?:widened|enlarged|prominent)\b",
    ],
    "Fracture": [
        r"\bfracture\w*",
        r"\bcompression deformity\b",
    ],
    "Lung Lesion": [
        r"\bnodule\w*",
        r"\bmass(?:es)?\b",
        r"\bpulmonary lesion\w*",
        r"\blung lesion\w*",
        r"\bgranuloma\w*",
        r"\bneoplasm\w*",
        r"\bcarcinoma\w*",
        r"\btumor\w*",
    ],
    "Lung Opacity": [
        r"\bopacit\w*",
        r"\bopacification\b",
        r"\bground[- ]glass\b",
        r"\bhaziness\b",
        r"\bhazy\b",
        r"\binfiltrate\w*",
    ],
    "Pleural Effusion": [
        r"\bpleural effusion\w*",
        r"\beffusion\w*",
        r"\bpleural fluid\b",
        r"\bhydrothorax\b",
        r"\bhydropneumothorax\b",
        r"\bhemothorax\b",
    ],
    "Pleural Other": [
        r"\bpleural thickening\b",
        r"\bpleural plaque\w*",
        r"\bpleural calcification\w*",
        r"\bpleural scar\w*",
        r"\bapical thickening\b",
        r"\bfibrothorax\b",
    ],
    "Pneumonia": [
        r"\bpneumonia\b",
        r"\binfectious process\b",
        r"\bpulmonary infection\b",
        r"\bbronchopneumonia\b",
    ],
    "Pneumothorax": [
        r"\bpneumothora\w*",
        r"\bhydropneumothorax\b",
    ],
    "Support Devices": [
        r"\bendotracheal\s+tube\b",
        r"\bet\s+tube\b",
        r"\btracheostomy\s+tube\b",
        r"\bnasogastric\s+tube\b",
        r"\bng\s+tube\b",
        r"\borogastric\s+tube\b",
        r"\bfeeding\s+tube\b",
        r"\bdobbhoff\b",
        r"\bpicc(?:\s+line)?\b",
        r"\bcentral\s+(?:venous\s+)?(?:catheter|line)\b",
        r"\bij\s+(?:catheter|line)\b",
        r"\bsubclavian\s+(?:catheter|line)\b",
        r"\bchest\s+tube\b",
        r"\bthoracostomy\s+tube\b",
        r"\bpacemaker\b",
        r"\bicd\b",
        r"\bdefibrillator\b",
        r"\bpacer\s+(?:wires?|leads?)\b",
        r"\bsternotomy\s+wires?\b",
        r"\bmediport\b",
        r"\bport-a-cath\b",
        r"\bswan-ganz\b",
        r"\bsupport\s+device\w*",
        r"\b(?:et|ng|chest)\s+tube\b",
        r"\bcatheter\b",
        r"\bdrainage\s+tube\b",
    ],
}

COMPILED_MENTIONS: dict[str, list[re.Pattern[str]]] = {
    k: [re.compile(p, re.IGNORECASE) for p in pats] for k, pats in MENTION_PATTERNS.items()
}

PRE_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|negative for|free of|absence of|absent|resolved|resolution of|"
    r"cleared|clear of|rules out|ruled out|neither|nor|denies|no evidence of|no definite|"
    r"no acute|no new|no significant|no focal|no convincing|unremarkable|normal|"
    r"removal of|removed|discontinued)"
    r"(?:\s+\w+){0,8}$",
    re.IGNORECASE,
)

POST_NEGATION_RE = re.compile(
    r"^(?:\s+\w+){0,5}\s+\b(?:is absent|are absent|has resolved|have resolved|resolved|"
    r"is not seen|are not seen|not seen|not identified|not present|not evident|excluded|"
    r"ruled out|has been removed|was removed|removed)\b",
    re.IGNORECASE,
)

UNCERTAIN_RE = re.compile(
    r"\b(?:possible|possibly|probable|probably|likely|may represent|may be|might be|could be|"
    r"cannot exclude|cannot be excluded|cannot rule out|equivocal|questionable|suspected|"
    r"suspicious for|concerning for|differential includes|suggests|suggestive of|versus|vs\.?|"
    r"or\s+(?:less likely|early)|indeterminate|rule out|r/o|evaluate for|assess for)\b",
    re.IGNORECASE,
)

SECTION_HDR_RE = re.compile(
    r"^\s*(INDICATION|HISTORY|CLINICAL HISTORY|REASON FOR EXAM|COMPARISON|TECHNIQUE|EXAMINATION|"
    r"FINDINGS|IMPRESSION|CONCLUSION|RECOMMENDATION)\s*:",
    re.IGNORECASE | re.MULTILINE,
)

SENT_SPLIT_RE = re.compile(r"(?<!\bvs)(?<!\bDr)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+")
CLAUSE_SPLIT_RE = re.compile(r"\s*[;]\s*|\s+\b(?:but|however|although|whereas|except)\b\s+", re.IGNORECASE)


def extract_findings_impression(text: str) -> str:
    """If report has MIMIC section headers, keep only FINDINGS + IMPRESSION (like CheXpert)."""
    matches = list(SECTION_HDR_RE.finditer(text))
    if not matches:
        return text
    kept: list[str] = []
    for i, m in enumerate(matches):
        hdr = m.group(1).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        if hdr in ("FINDINGS", "IMPRESSION", "CONCLUSION"):
            kept.append(text[start:end].strip())
    return "\n".join(kept) if kept else text


def label_report(text: str) -> dict[str, int]:
    """Return {finding: 1 (pos) | 0 (neg/absent) | -1 (uncertain)} for all 13 CheXpert findings."""
    out = {f: 0 for f in FINDINGS_13}
    if not text or not text.strip():
        return out

    body = re.sub(r"\s+", " ", extract_findings_impression(text))
    states: dict[str, list[int]] = {f: [] for f in FINDINGS_13}

    for sent in SENT_SPLIT_RE.split(body):
        sent = sent.strip()
        if not sent:
            continue
        for clause in CLAUSE_SPLIT_RE.split(sent):
            clause = clause.strip()
            if not clause:
                continue
            for finding, pats in COMPILED_MENTIONS.items():
                for pat in pats:
                    for m in pat.finditer(clause):
                        pre = clause[: m.start()]
                        post = clause[m.end() :]
                        is_neg = bool(PRE_NEGATION_RE.search(pre)) or bool(POST_NEGATION_RE.search(post))
                        if not is_neg:
                            m_neg = re.search(
                                r"\b(?:no|without|negative for|absent|resolved|resolution of)\b(.*)$",
                                pre,
                                re.IGNORECASE,
                            )
                            if m_neg and len(m_neg.group(1)) <= 80:
                                between = m_neg.group(1)
                                if not re.search(
                                    r"\b(?:demonstrates|shows|with|persists|however|but)\b",
                                    between,
                                    re.IGNORECASE,
                                ):
                                    is_neg = True

                        if is_neg:
                            states[finding].append(0)
                        elif UNCERTAIN_RE.search(pre[-80:] + " " + post[:80]):
                            states[finding].append(-1)
                        else:
                            states[finding].append(1)

    for f in FINDINGS_13:
        vals = states[f]
        if 1 in vals:
            out[f] = 1
        elif -1 in vals:
            out[f] = -1
        else:
            out[f] = 0
    return out


def run_self_test() -> None:
    cases = [
        (
            "No focal consolidation, pleural effusion, or pneumothorax. Heart size is normal.",
            {"Consolidation": 0, "Pleural Effusion": 0, "Pneumothorax": 0, "Cardiomegaly": 0},
        ),
        (
            "Moderate bilateral pleural effusions and cardiomegaly. Possible early pneumonia.",
            {"Pleural Effusion": 1, "Cardiomegaly": 1, "Pneumonia": -1, "Pneumothorax": 0},
        ),
        (
            "Endotracheal tube in standard position. Right-sided PICC line. No pneumothorax.",
            {"Support Devices": 1, "Pneumothorax": 0},
        ),
        (
            "Pulmonary edema has resolved. Bibasilar atelectasis persists.",
            {"Edema": 0, "Atelectasis": 1},
        ),
        (
            "Lungs are clear without consolidation or edema.",
            {"Consolidation": 0, "Edema": 0},
        ),
        (
            "INDICATION: Rule out pneumothorax.\nFINDINGS: Lungs are clear. No pneumothorax.",
            {"Pneumothorax": 0},
        ),
    ]
    for txt, expected in cases:
        got = label_report(txt)
        for k, v in expected.items():
            assert got[k] == v, f"Failed on {txt!r} for {k}: got {got[k]}, expected {v}"
    print(f"[self-test] All {len(cases)} unit test cases passed!", flush=True)


def verify_mimic_400(out_json: Path | None = None) -> dict:
    from modalens.schema import Pair
    from run_report_knockout_sweep import stratified_subsample

    all_pairs = [Pair(**r) for r in json.loads((ROOT / "work/modalens-runs/pairs/mimic_test.json").read_text())]
    pairs, _ = stratified_subsample(all_pairs, 400, 0, 0.75)

    study_re = re.compile(r"/(p\d{2}/p\d+/s\d+)/")
    reports_root = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-reports")
    chex_csv = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz")

    studies: dict[tuple[str, str], str] = {}
    for p in pairs:
        m = study_re.search(p.concordant_image_id)
        assert m
        rel = m.group(1)
        parts = rel.split("/")
        subj = parts[1][1:]
        stud = parts[2][1:]
        studies[(subj, stud)] = (reports_root / f"{rel}.txt").read_text()

    gt: dict[tuple[str, str], dict[str, int]] = {}
    with gzip.open(chex_csv, "rt") as f:
        for row in csv.DictReader(f):
            k = (row["subject_id"], row["study_id"])
            if k in studies:
                gt[k] = {
                    fn: (1 if row[fn] == "1.0" else (-1 if row[fn] == "-1.0" else 0))
                    for fn in FINDINGS_13
                }

    metrics = {}
    precs, recs, f1s = [], [], []
    for fn in FINDINGS_13:
        tp = fp = fn_cnt = tn = 0
        for k, txt in studies.items():
            if k not in gt:
                continue
            y_true = 1 if gt[k][fn] == 1 else 0
            y_pred = 1 if label_report(txt)[fn] == 1 else 0
            if y_true == 1 and y_pred == 1:
                tp += 1
            elif y_true == 0 and y_pred == 1:
                fp += 1
            elif y_true == 1 and y_pred == 0:
                fn_cnt += 1
            else:
                tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn_cnt) if (tp + fn_cnt) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        metrics[fn] = {
            "tp": tp, "fp": fp, "fn": fn_cnt, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    summary = {
        "n_studies": len(studies),
        "macro_precision": round(sum(precs) / len(precs), 4),
        "macro_recall": round(sum(recs) / len(recs), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_finding": metrics,
    }
    print(json.dumps(summary, indent=2))
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--verify-mimic400", action="store_true")
    ap.add_argument("--out-json", type=Path, default=ROOT / "work/modalens-runs/wave3/p41/chexpert_labeler_eval.json")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    if args.verify_mimic400:
        verify_mimic_400(args.out_json)


if __name__ == "__main__":
    main()
