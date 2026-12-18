#!/usr/bin/env python3
"""Emit self-pair records for the ProbMed blank-image control + a case->(family,polarity) map.

Blank ablation renders each Pair CONCORDANT vs BLANK_IMAGE, so a "self pair" (same image on both
sides) is all it needs. We test BOTH sides of every adversarial pair: the gt case (real attribute)
and the adversarial case (hallucinated attribute). Reuses `_self_pair` from the commitment runner
so the Pair is built identically to the cached run.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_probmed_commitment import _self_pair

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed

manifest, out_pairs, out_meta = sys.argv[1:4]
cases = load_cases(manifest)
by_id = {c.case_id: c for c in cases}
pairs, report = build_pairs_for_probmed(cases)
recs, meta = [], {}
for p in pairs:
    for cid, pol in ((p.gt_case_id, "gt"), (p.adversarial_case_id, "adversarial")):
        recs.append(asdict(_self_pair(by_id[cid])))
        meta[cid] = {"family": p.family, "polarity": pol}
Path(out_pairs).write_text(json.dumps(recs))
Path(out_meta).write_text(json.dumps(meta, indent=2))
print(f"pairs_report={report}")
print(f"wrote {len(recs)} self-pair records -> {out_pairs}")
