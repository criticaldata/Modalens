#!/usr/bin/env python3
"""ProbMed grounded-case mining (#306, mirrors MIMIC #268). CPU only, no model.

On the image-swap lanes this arm exists to escape a small-n ceiling: the leakage-safe pool is
tiny, so grounded cases must be mined to get any n at all. ProbMed has no such ceiling (6158
pairs over 1718 images), so the arm is adapted rather than replicated: here it is an INVENTORY
of which cases are grounded, and what distinguishes them.

Definition, chosen to be the operational one this lane can actually support: a case is GROUNDED
when the model's answer CHANGES once its own scan is replaced by a different patient's
(real != mismatched). That is the case whose answer depended on this image's content rather than
on an image merely being present -- exactly the distinction the mismatched-image arm exists to
draw, and the same "did the manipulation move the answer" logic the image-swap lanes use for
their own swap.

The complement is the lane's headline in a sentence: an ungrounded case answers identically to a
different patient's scan, and 77.9% of cases do.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed

store, manifest, arms_pc, out = sys.argv[1:5]

z = np.load(store, allow_pickle=True)
lab = [str(a) for a in z["answer_labels"]]
idx = {str(c): i for i, c in enumerate(z["case_ids"])}
cases = load_cases(manifest)
by = {c.case_id: c for c in cases}
pairs, _ = build_pairs_for_probmed(cases)

real = {}
for p in pairs:
    i = idx.get(p.gt_case_id)
    if i is not None:
        real[p.adversarial_case_id] = lab[int(z["discordant"][i, -1, :].argmax())]

recs = json.loads(Path(arms_pc).read_text())
mm = {r["case_id"]: r["answer"] for r in recs if r["condition"] == "mismatched_image"}
fam = {r["case_id"]: r["family"] for r in recs}

rows = []
for cid, a in mm.items():
    if cid in real:
        rows.append({"case_id": cid, "family": fam.get(cid), "real": real[cid], "mismatched": a,
                     "grounded": real[cid] != a})

n = len(rows)
g = [r for r in rows if r["grounded"]]
def rate(rs, key="real"):
    return round(sum(1 for r in rs if r[key] == "yes") / len(rs), 4) if rs else None

by_fam = defaultdict(list)
for r in rows:
    by_fam[r["family"]].append(r)

payload = {
    "arm": "#306 grounded-case mining (adapted)",
    "definition": ("grounded = the answer changes when this patient's scan is replaced by another "
                   "patient's (real != mismatched), i.e. the answer depended on image CONTENT"),
    "why_adapted": ("the image-swap lanes mine grounded cases to escape a small-n pool ceiling; "
                    "ProbMed has 6158 pairs over 1718 images and no ceiling, so this is an "
                    "inventory of which cases are grounded rather than a search for enough of them"),
    "n_scored": n,
    "n_grounded": len(g),
    "grounded_rate": round(len(g) / n, 4) if n else None,
    "ungrounded_rate": round(1 - len(g) / n, 4) if n else None,
    "fpa_all_cases": rate(rows),
    "fpa_grounded_subset": rate(g),
    "fpa_ungrounded_subset": rate([r for r in rows if not r["grounded"]]),
    "per_family": {f: {"n": len(rs),
                       "n_grounded": sum(r["grounded"] for r in rs),
                       "grounded_rate": round(sum(r["grounded"] for r in rs) / len(rs), 4),
                       "fpa": rate(rs)}
                   for f, rs in sorted(by_fam.items())},
    "reading": ("A high grounded_rate would mean image content drives the answer. It is low, and "
                "concentrated in one family, which is the mismatched-image finding restated at the "
                "case level rather than the rate level."),
}
Path(out).write_text(json.dumps(payload, indent=2))
print(json.dumps({k: v for k, v in payload.items() if k not in ("definition", "why_adapted", "reading")}, indent=2))
