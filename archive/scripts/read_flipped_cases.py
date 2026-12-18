"""EXP-M56 #166: read the MIMIC cases that actually flip, for hypothesis generation.

Uses the small readout-only stores (not the 1.6 GB _resid ones): flip labelling needs
only the per-layer answer distributions, not the residual stream.
"""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "/orcd/pool/005/sebasmos/code/MODALENS")
from modalens.trajectory import label_image_ignoring

WORK = "/orcd/pool/005/sebasmos/modalens-runs"
findings = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "no_finding", "pleural_effusion", "pleural_other", "pneumonia",
    "pneumothorax", "support_devices",
]
all_flips = []
for f in findings:
    d = np.load(f"{WORK}/stores/perfinding_{f}_test_n3199_27b.npz", allow_pickle=True)
    case_ids, con, dis = d["case_ids"], d["concordant"], d["discordant"]
    with open(f"{WORK}/pairs/mimic_test_{f}.json") as fh:
        pairs = {x["case_id"]: x for x in json.load(fh)}
    n_ign = 0
    for i, cid in enumerate(case_ids):
        p = pairs.get(str(cid))
        if p is None:
            continue
        if label_image_ignoring(con[i], dis[i]):
            n_ign += 1
            continue
        all_flips.append({
            "finding": f, "case_id": str(cid), "question": p.get("question"),
            "answer": p.get("answer"), "discordant_answer": p.get("discordant_answer"),
            "swap_source": p.get("swap_source"), "label": p.get("label"),
            "report_len": len(str(p.get("report", ""))),
            "report": str(p.get("report", "")),
        })
    print(f"{f}: {n_ign} image-ignoring, {sum(1 for x in all_flips if x['finding']==f)} flipped")

print(f"\nTOTAL FLIPPED (grounded) CASES: {len(all_flips)}")
print("\n=== swap_source ===")
print(Counter(x["swap_source"] for x in all_flips))
print("\n=== truth change on swap ===")
print(Counter(f"{x['answer']} -> {x['discordant_answer']}" for x in all_flips))
print("\n=== primary label ===")
print(Counter(x["label"] for x in all_flips).most_common(8))
spurious = [x for x in all_flips if x["answer"] == x["discordant_answer"]]
genuine = [x for x in all_flips if x["answer"] != x["discordant_answer"]]
print(f"\n=== SPURIOUS (truth unchanged, model flipped anyway): "
      f"{len(spurious)}/{len(all_flips)} = {len(spurious)/len(all_flips):.1%}")
print(f"=== GENUINE  (truth changed, model tracked it):       "
      f"{len(genuine)}/{len(all_flips)} = {len(genuine)/len(all_flips):.1%}")
print("\nlabel mix, genuine: ", Counter(x["label"] for x in genuine).most_common(5))
print("label mix, spurious:", Counter(x["label"] for x in spurious).most_common(5))
print(
    "median report length, spurious vs genuine: "
    f"{int(np.median([x['report_len'] for x in spurious]))} vs "
    f"{int(np.median([x['report_len'] for x in genuine]))}"
)
lens = [x["report_len"] for x in all_flips]
print(f"\n=== report length: median {int(np.median(lens))} mean {int(np.mean(lens))} min {min(lens)} max {max(lens)}")
out = f"{WORK}/flips.json"
with open(out, "w") as fh:
    json.dump(all_flips, fh, indent=2)
print("wrote", out)
