#!/usr/bin/env python3
"""#453: record MIMIC's pairing tiers and split the image-ignoring rate by decisiveness.

The concern (#453, from @PeterLi-jpg's ProbMed finding on #451): if a swapped image does
not change the correct answer, an unchanged model answer is correct behaviour, and a naive
scorer counts it as image-ignoring. ProbMed's rate moved 0.850 -> 0.601 once its pairs were
made decisive, so MIMIC's 0.9512 needs the same audit.

Two things are computed here and they are NOT the same thing:

1. The pairing TIER (``Pair.swap_source``), which ``PairingReport`` counts and nothing
   records. ``build_pairs`` tries same-patient first, and only falls to the
   ``different_label`` tier when a patient has no other image at all, so on MIMIC the tier
   is dominated by ``same_patient`` and carries almost no information about decisiveness.
   Crucially, the same-patient branch PREFERS a different-label candidate but falls back to
   any same-patient image, so ``same_patient`` mixes decisive and non-decisive swaps and
   cannot be read as "non-decisive" the way the issue assumes.

2. DECISIVENESS as measured, ``answer != discordant_answer`` on the pairs record itself.
   Every MIMIC pairs row has carried ``discordant_answer`` since #149, so the decisive
   subset is directly observable per case and needs no re-pairing and no GPU.

The image-ignoring label is ``label_image_ignoring``: the final-layer argmax is unchanged
between the concordant and discordant readouts. CPU only, reads the cached stores.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from modalens.stats import wilson_ci
from modalens.trajectory import softmax

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]


def _predictions(logits: np.ndarray, answer_labels: list[str]) -> list[str]:
    idx = softmax(logits[:, -1, :], axis=-1).argmax(-1)
    return [answer_labels[i] for i in idx]


def _rate(mask: np.ndarray, ignoring: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "rate": None, "ci95": None}
    k = int(ignoring[mask].sum())
    ci = wilson_ci(k, n)
    lo, hi = ci.low, ci.high
    return {"n": n, "k": k, "rate": k / n, "ci95": [lo, hi]}


def asked_finding_gold(finding: str, split: str) -> dict[str, str]:
    """Per-image ground truth FOR THE ASKED FINDING, from that finding's own manifest.

    This exists because the pairs record's ``discordant_answer`` is not finding specific.
    @maximinl found it on #455: the same case carries ``discordant_answer: "yes"`` in the
    fracture pairs file and in the atelectasis one, and fracture reports 1319 "decisive" pairs
    against only 93 gold-yes cases, which no true fracture-status change can produce. The
    field tracks the swapped image's PRIMARY CheXpert label changing, not the asked finding's
    status, so pairing it with the finding-specific ``answer`` compares two different things.

    Every per-finding manifest carries ``image_id`` and the finding-specific ``answer``, and
    every discordant image id in the pairs file resolves in it, so the correct gold needs a
    lookup rather than a re-pairing or a GPU pass.
    """
    manifest = WORK / "manifests" / f"mimic_{split}_{finding}.csv"
    if not manifest.is_file():
        return {}
    gold: dict[str, str] = {}
    with manifest.open() as fh:
        for row in csv.DictReader(fh):
            answer = str(row.get("answer", "")).strip().lower()
            image = row.get("image_id")
            # a blank answer is "no ground truth for this image", not a negative
            if image and answer:
                gold[image] = answer
    return gold


def summarize_one(finding: str, split: str, model: str, limit: int) -> dict | None:
    store = WORK / "stores" / f"perfinding_{finding}_{split}_n{limit}_{model}.npz"
    pairs_path = WORK / "pairs" / f"mimic_{split}_{finding}.json"
    if not store.is_file() or not pairs_path.is_file():
        return None

    d = np.load(store, allow_pickle=True)
    case_ids = [str(c) for c in d["case_ids"]]
    answer_labels = [str(a) for a in d["answer_labels"]]
    pred_con = _predictions(d["concordant"], answer_labels)
    pred_dis = _predictions(d["discordant"], answer_labels)

    rows = {p["case_id"]: p for p in json.loads(pairs_path.read_text())}
    matched = [i for i, c in enumerate(case_ids) if c in rows]
    if not matched:
        return None

    ignoring = np.array([pred_con[i] == pred_dis[i] for i in matched], dtype=bool)
    tier = [rows[case_ids[i]].get("swap_source") for i in matched]
    gold_con = [str(rows[case_ids[i]].get("answer", "")).strip().lower() or None
                for i in matched]

    # THE DECISIVE SPLIT, scored on the asked finding. A case is decisive when the swapped
    # image's status FOR THE QUESTION ASKED differs from the original's, which is when an
    # unchanged answer is evidence of ignoring rather than correct behaviour.
    gold = asked_finding_gold(finding, split)
    gold_swap = [gold.get(rows[case_ids[i]].get("discordant_image_id")) for i in matched]
    scorable = np.array([a is not None and b is not None
                         for a, b in zip(gold_con, gold_swap)], dtype=bool)
    decisive = np.array([bool(scorable[k] and gold_con[k] != gold_swap[k])
                         for k in range(len(matched))], dtype=bool)
    non_decisive = scorable & ~decisive

    # The superseded definition, kept and reported so the size of the correction is visible
    # rather than only asserted. Do not read it as a second measurement of the same thing.
    prev_swap = [rows[case_ids[i]].get("discordant_answer") for i in matched]
    prev_scorable = np.array([a is not None and b is not None
                              for a, b in zip(gold_con, prev_swap)], dtype=bool)
    prev_decisive = np.array([bool(prev_scorable[k] and gold_con[k] != prev_swap[k])
                              for k in range(len(matched))], dtype=bool)
    same_patient = np.array([t == "same_patient" for t in tier], dtype=bool)

    return {
        "finding": finding,
        "n_cases": len(matched),
        "n_unmatched_store_cases": len(case_ids) - len(matched),
        "n_unscorable_decisiveness": int((~scorable).sum()),
        "decisiveness_source": "per-finding manifest, asked-finding gold for the swapped image",
        "tiers": dict(Counter(tier)),
        "overall": _rate(np.ones(len(matched), dtype=bool), ignoring),
        "decisive": _rate(decisive, ignoring),
        "non_decisive": _rate(non_decisive, ignoring),
        "tier_same_patient": _rate(same_patient, ignoring),
        "tier_different_label": _rate(
            np.array([t == "different_label" for t in tier], dtype=bool), ignoring),
        "tier_random": _rate(np.array([t == "random" for t in tier], dtype=bool), ignoring),
        "same_patient_decisive": _rate(same_patient & decisive, ignoring),
        "same_patient_non_decisive": _rate(same_patient & non_decisive, ignoring),
        "superseded_pairs_record_decisive": _rate(prev_decisive, ignoring),
        "superseded_pairs_record_non_decisive": _rate(prev_scorable & ~prev_decisive, ignoring),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="27b")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per_finding = []
    for f in FINDINGS:
        r = summarize_one(f, args.split, args.model, args.limit)
        if r is not None:
            per_finding.append(r)

    pooled_tiers: Counter = Counter()
    tot = {k: [0, 0] for k in ("overall", "decisive", "non_decisive",
                               "tier_same_patient", "tier_different_label", "tier_random",
                               "same_patient_decisive", "same_patient_non_decisive",
                               "superseded_pairs_record_decisive",
                               "superseded_pairs_record_non_decisive")}
    for r in per_finding:
        pooled_tiers.update(r["tiers"])
        for k in tot:
            if r[k]["n"]:
                tot[k][0] += r[k]["k"]
                tot[k][1] += r[k]["n"]

    pooled = {"n_findings": len(per_finding), "tiers": dict(pooled_tiers)}
    for k, (kk, nn) in tot.items():
        ci = wilson_ci(kk, nn) if nn else None
        lo, hi = (ci.low, ci.high) if ci else (None, None)
        pooled[k] = {"n": nn, "k": kk, "rate": (kk / nn) if nn else None,
                     "ci95": [lo, hi] if nn else None}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"pooled": pooled, "per_finding": per_finding}, indent=2))

    p = pooled
    print(f"findings={p['n_findings']}  tiers={p['tiers']}")
    for k in ("overall", "decisive", "non_decisive", "tier_same_patient",
              "tier_different_label", "same_patient_decisive", "same_patient_non_decisive",
              "superseded_pairs_record_decisive", "superseded_pairs_record_non_decisive"):
        b = p[k]
        if b["n"]:
            print(f"{k:28s} n={b['n']:6d}  image_ignoring={b['rate']:.4f}  "
                  f"95% CI [{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}]")
        else:
            print(f"{k:28s} n=0")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
