#!/usr/bin/env python3
"""De-confound the FPA: split the blank-image ablation by polarity and family.

Key number: for ADVERSARIAL cases, `blank_says_yes_rate` = the model affirms a fake attribute
with NO image present. If that ~= the real-image FPA, the "hallucination" is a language prior, not
image-grounded. If it is far below FPA, the real image is actively inducing the false yes.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

blank_out, meta_path = sys.argv[1:3]
data = json.loads(Path(blank_out).read_text())
meta = json.loads(Path(meta_path).read_text())
pc = data["per_case"]

def rate(cs, pred):
    return round(sum(pred(c) for c in cs) / len(cs), 4) if cs else None
def blank_yes(c):
    return c["blank_image_answer"] == "yes"


def agree(c):
    return c["agree"]

by_pol, by_pf = defaultdict(list), defaultdict(list)
for c in pc:
    m = meta.get(c["case_id"], {})
    by_pol[m.get("polarity", "?")].append(c)
    by_pf[(m.get("polarity", "?"), m.get("family", "?"))].append(c)

out = {
    "model": data.get("model"),
    "n_cases": data["n_cases"],
    "text_prior_rate_overall": data["pure_text_prior_rate"],
    "by_polarity": {
        pol: {"n": len(cs), "text_prior_rate": rate(cs, agree),
              "blank_says_yes_rate": rate(cs, blank_yes)}
        for pol, cs in sorted(by_pol.items())},
    "adversarial_by_family": {
        fam: {"n": len(cs), "blank_says_yes_rate": rate(cs, blank_yes),
              "text_prior_rate": rate(cs, agree)}
        for (pol, fam), cs in sorted(by_pf.items()) if pol == "adversarial"},
}
dest = Path(blank_out).with_name("probmed_blank_summary.json")
dest.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print(f"wrote {dest}", file=sys.stderr)
