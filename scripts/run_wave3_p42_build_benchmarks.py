#!/usr/bin/env python3
"""Build P4.2 real MIMIC-CXR non-binary benchmarks:
  (a) 4-Way Laterality (left / right / bilateral / none), n=400 pairs
  (b) Multi-Sentence Contradiction Localization (200 changed-label + 200 concordant), n=400 pairs
Strictly from real MIMIC-CXR test reports & images on ORCD; pseudonymized IDs only.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from asked_label import load_pairs_auto  # noqa: E402
from run_second_family import pseudonymize_id  # noqa: E402
from run_wave3_p41_chexpert_labeler import FINDINGS_13, extract_findings_impression, label_report  # noqa: E402

DATA_LABELS = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels")
REPORTS_ROOT = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-reports")
IMAGES_ROOT = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files")
OUT_DIR = ROOT / "work/modalens-runs/wave3/p42"

SENT_SPLIT_RE = re.compile(r"(?<!\bvs)(?<!\bDr)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+")
NEG_RE = re.compile(r"\b(?:no|without|negative for|absent|resolved|free of|cleared)\b", re.IGNORECASE)
INDICATION_RE = re.compile(
    r"(?:INDICATION|HISTORY|CLINICAL HISTORY)\s*:\s*(.+?)(?=\n\s*[A-Z][A-Z /]+:|$)",
    re.DOTALL | re.IGNORECASE,
)


def extract_indication(raw_txt: str) -> str:
    m = INDICATION_RE.search(raw_txt)
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip()


def detect_laterality(report_txt: str, finding: str, gt_val: str) -> str | None:
    """Return 'left' | 'right' | 'bilateral' | 'none' or None if ambiguous."""
    if gt_val == "0.0":
        # Confirm no positive mention in findings/impression
        if label_report(report_txt)[finding] == 0:
            return "none"
        return None
    if gt_val != "1.0":
        return None
    body = re.sub(r"\s+", " ", extract_findings_impression(report_txt))
    kw = re.compile(r"effusion" if finding == "Pleural Effusion" else r"pneumothorax", re.IGNORECASE)
    pos_sents = []
    for s in SENT_SPLIT_RE.split(body):
        if kw.search(s) and not NEG_RE.search(s):
            pos_sents.append(s.lower())
    if not pos_sents:
        return None
    joined = " ".join(pos_sents)
    has_l = bool(re.search(r"\bleft\b", joined))
    has_r = bool(re.search(r"\bright\b", joined))
    has_b = bool(re.search(r"\bbilateral(?:ly)?\b|\bbibasilar\b|\bboth\b", joined))
    if has_b or (has_l and has_r):
        return "bilateral"
    if has_l:
        return "left"
    if has_r:
        return "right"
    return None


def load_test_metadata():
    # ViewPosition per dicom
    views = {}
    with gzip.open(DATA_LABELS / "mimic-cxr-2.0.0-metadata.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            views[row["dicom_id"]] = row.get("ViewPosition", "")

    # Test split
    test_dicoms: dict[tuple[str, str], list[tuple[str, str]]] = {}
    with gzip.open(DATA_LABELS / "mimic-cxr-2.0.0-split.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                k = (row["subject_id"], row["study_id"])
                vp = views.get(row["dicom_id"], "")
                test_dicoms.setdefault(k, []).append((row["dicom_id"], vp))

    # CheXpert labels
    chex: dict[tuple[str, str], dict[str, str]] = {}
    with gzip.open(DATA_LABELS / "mimic-cxr-2.0.0-chexpert.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            k = (row["subject_id"], row["study_id"])
            if k in test_dicoms:
                chex[k] = row

    return test_dicoms, chex


def pick_frontal_dicom(dicoms: list[tuple[str, str]]) -> tuple[str, str] | None:
    for d, vp in dicoms:
        if vp in ("AP", "PA"):
            return d, vp
    return None


def image_path_for(subj: str, stud: str, dicom: str) -> Path:
    return IMAGES_ROOT / f"p{subj[:2]}/p{subj}/s{stud}/{dicom}.jpg"


def build_laterality_benchmark(test_dicoms, chex, n_target: int = 400, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    records_by_key = {}
    for (subj, stud), dlist in test_dicoms.items():
        if (subj, stud) not in chex:
            continue
        picked = pick_frontal_dicom(dlist)
        if not picked:
            continue
        dicom, vp = picked
        img_p = image_path_for(subj, stud, dicom)
        rep_p = REPORTS_ROOT / f"p{subj[:2]}/p{subj}/s{stud}.txt"
        if not img_p.is_file() or not rep_p.is_file():
            continue
        raw_txt = rep_p.read_text()
        ind_txt = extract_indication(raw_txt)
        body_txt = re.sub(r"\s+", " ", extract_findings_impression(raw_txt)).strip()
        if not body_txt:
            continue
        row = chex[(subj, stud)]
        lats = {}
        for fn in ("Pleural Effusion", "Pneumothorax"):
            lat = detect_laterality(raw_txt, fn, row[fn])
            if lat is not None:
                lats[fn] = lat
        if lats:
            records_by_key[(subj, stud)] = {
                "subj": subj, "stud": stud, "vp": vp,
                "img": str(img_p), "report": body_txt, "indication": ind_txt,
                "lats": lats,
            }

    # Build pools per (finding, lat)
    pools: dict[tuple[str, str], list[dict]] = {}
    for rec in records_by_key.values():
        for fn, lat in rec["lats"].items():
            pools.setdefault((fn, lat), []).append(rec)

    print("Laterality pool sizes:", {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(pools.items())})

    # Prioritize unilateral left/right as orig, paired with contralateral / bilateral / none / same
    pairs_out = []
    used_pairs = set()

    def add_pair(orig: dict, swap: dict, fn: str, orig_lat: str, swap_lat: str) -> bool:
        key = (orig["stud"], swap["stud"], fn)
        if key in used_pairs or orig["stud"] == swap["stud"]:
            return False
        used_pairs.add(key)
        src = "same_patient" if orig["subj"] == swap["subj"] else "view_matched_test"
        pairs_out.append({
            "case_id": pseudonymize_id(f"{orig['stud']}_{swap['stud']}_{fn}", "lat"),
            "finding": fn,
            "orig_laterality": orig_lat,
            "swap_laterality": swap_lat,
            "is_discordant": orig_lat != swap_lat,
            "swap_source": src,
            "view_orig": orig["vp"],
            "view_swap": swap["vp"],
            "patient_pseudo_id": pseudonymize_id(orig["subj"], "pat"),
            "prior_report": orig["report"],
            "prior_indication": orig["indication"],
            "orig_image_path": orig["img"],
            "swap_image_path": swap["img"],
        })
        return True

    # Build 200 discordant + 200 concordant pairs, prioritizing same-patient & unilateral orig
    disc_targets = []
    for fn in ("Pleural Effusion", "Pneumothorax"):
        for orig_lat in ("left", "right"):
            for swap_lat in ("left", "right", "bilateral", "none"):
                if orig_lat != swap_lat:
                    disc_targets.append((fn, orig_lat, swap_lat))

    # First pass: try to get ~200 discordant
    rng.shuffle(disc_targets)
    all_unilat = []
    for fn in ("Pleural Effusion", "Pneumothorax"):
        for lat in ("left", "right"):
            for r in pools.get((fn, lat), []):
                all_unilat.append((fn, lat, r))
    rng.shuffle(all_unilat)

    # Sort candidates by same_patient first, then same view
    for fn, orig_lat, orig in all_unilat:
        if len([x for x in pairs_out if x["is_discordant"]]) >= n_target // 2:
            break
        other_lats = [lv for lv in ("left", "right", "bilateral", "none") if lv != orig_lat]
        rng.shuffle(other_lats)
        placed = False
        for swap_lat in other_lats:
            cands = pools.get((fn, swap_lat), [])
            # Prefer same patient, then same view
            same_pat = [c for c in cands if c["subj"] == orig["subj"] and c["stud"] != orig["stud"]]
            same_vp = [c for c in cands if c["vp"] == orig["vp"] and c["subj"] != orig["subj"]]
            for cand_list in (same_pat, same_vp, cands):
                if cand_list:
                    swap = rng.choice(cand_list)
                    if add_pair(orig, swap, fn, orig_lat, swap_lat):
                        placed = True
                        break
            if placed:
                break

    # Fill concordant up to n_target (balanced across left, right, bilateral, none)
    conc_cands = []
    for fn in ("Pleural Effusion", "Pneumothorax"):
        for lat in ("left", "right", "bilateral", "none"):
            for r in pools.get((fn, lat), []):
                conc_cands.append((fn, lat, r))
    rng.shuffle(conc_cands)

    for fn, lat, orig in conc_cands:
        if len(pairs_out) >= n_target:
            break
        cands = [c for c in pools.get((fn, lat), []) if c["stud"] != orig["stud"]]
        same_pat = [c for c in cands if c["subj"] == orig["subj"]]
        same_vp = [c for c in cands if c["vp"] == orig["vp"] and c["subj"] != orig["subj"]]
        for cand_list in (same_pat, same_vp, cands):
            if cand_list:
                swap = rng.choice(cand_list)
                if add_pair(orig, swap, fn, lat, lat):
                    break

    rng.shuffle(pairs_out)
    return pairs_out[:n_target]


def build_contradiction_benchmark(chex, n_changed: int = 200, n_concordant: int = 200, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    all_pairs = []
    for pf in sorted((ROOT / "work/modalens-runs/pairs").glob("mimic_test_*.json")):
        if "seed" in pf.name or "shard" in pf.name or "no_finding" in pf.name:
            continue
        all_pairs.extend(load_pairs_auto(pf))
    study_re = re.compile(r"/(p\d{2}/p\d+/s\d+)/")

    changed_out = []
    conc_out = []
    seen_img_pairs = set()
    rng.shuffle(all_pairs)

    for p in all_pairs:
        m_orig = study_re.search(p.concordant_image_id)
        m_swap = study_re.search(p.discordant_image_id)
        if not m_orig or not m_swap:
            continue
        rel_o, rel_s = m_orig.group(1), m_swap.group(1)
        po, ps = rel_o.split("/"), rel_s.split("/")
        ko = (po[1][1:], po[2][1:])
        ks = (ps[1][1:], ps[2][1:])
        if ko not in chex or ks not in chex:
            continue
        ip_key = (p.concordant_image_id, p.discordant_image_id)
        if ip_key in seen_img_pairs:
            continue

        # Split report into clean sentences
        rep_clean = re.sub(r"\s+", " ", p.report).strip()
        sents = [s.strip() for s in SENT_SPLIT_RE.split(rep_clean) if len(s.strip()) >= 10]
        if p.label not in FINDINGS_13 or not (3 <= len(sents) <= 20):
            continue

        if p.answer == "yes" and p.discordant_answer == "no" and len(changed_out) < n_changed:
            # Verify swap study has 0.0 for p.label
            if chex[ks].get(p.label, "") not in ("0.0", ""):
                continue
            # Find sentences positively asserting p.label
            pos_idx = [i + 1 for i, s in enumerate(sents) if label_report(s)[p.label] == 1]
            if len(pos_idx) != 1:
                continue
            seen_img_pairs.add(ip_key)
            changed_out.append({
                "case_id": pseudonymize_id(p.case_id, "ctr"),
                "is_contradictory": True,
                "gt_sentence_idx": pos_idx[0],
                "target_finding": p.label,
                "n_sentences": len(sents),
                "sentences": sents,
                "patient_pseudo_id": pseudonymize_id(ko[0], "pat"),
                "swap_source": p.swap_source,
                "orig_image_path": p.concordant_image_id,
                "swap_image_path": p.discordant_image_id,
            })
        elif p.answer == p.discordant_answer and len(conc_out) < n_concordant:
            # Concordant: check all 13 CheXpert labels match between orig and swap (or swap has no new 0.0 for any positive sentence)
            rep_labels = label_report(rep_clean)
            contradicts = False
            for fn, val in rep_labels.items():
                if val == 1 and chex[ks].get(fn, "") in ("0.0", ""):
                    contradicts = True
                    break
            if contradicts:
                continue
            seen_img_pairs.add(ip_key)
            conc_out.append({
                "case_id": pseudonymize_id(p.case_id, "ctr"),
                "is_contradictory": False,
                "gt_sentence_idx": 0,
                "target_finding": p.label,
                "n_sentences": len(sents),
                "sentences": sents,
                "patient_pseudo_id": pseudonymize_id(ko[0], "pat"),
                "swap_source": p.swap_source,
                "orig_image_path": p.concordant_image_id,
                "swap_image_path": p.discordant_image_id,
            })

        if len(changed_out) >= n_changed and len(conc_out) >= n_concordant:
            break

    combined = changed_out + conc_out
    rng.shuffle(combined)
    return combined


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_dicoms, chex = load_test_metadata()
    lat_pairs = build_laterality_benchmark(test_dicoms, chex, n_target=400, seed=0)
    ctr_pairs = build_contradiction_benchmark(chex, n_changed=200, n_concordant=200, seed=0)

    lat_path = OUT_DIR / "p42a_laterality_n400.json"
    ctr_path = OUT_DIR / "p42b_contradiction_n400.json"
    lat_path.write_text(json.dumps(lat_pairs, indent=2) + "\n")
    ctr_path.write_text(json.dumps(ctr_pairs, indent=2) + "\n")

    from collections import Counter
    print(f"Wrote {len(lat_pairs)} laterality pairs -> {lat_path}")
    print("  disc/conc:", Counter(x["is_discordant"] for x in lat_pairs))
    print("  orig_lat:", Counter(x["orig_laterality"] for x in lat_pairs))
    print("  swap_lat:", Counter(x["swap_laterality"] for x in lat_pairs))
    print("  swap_src:", Counter(x["swap_source"] for x in lat_pairs))
    print(f"Wrote {len(ctr_pairs)} contradiction pairs -> {ctr_path}")
    print("  contradictory:", Counter(x["is_contradictory"] for x in ctr_pairs))
    print("  swap_src:", Counter(x["swap_source"] for x in ctr_pairs))


if __name__ == "__main__":
    main()
