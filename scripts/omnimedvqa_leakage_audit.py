#!/usr/bin/env python3
"""OmniMedVQA group-level leakage audit for the lane's probe splits (#325). Cache-based, CPU.

Two probe splits exist on the lane and this audits both, by reconstructing each split exactly
as its script builds it (same seeds, same code shape) and counting question-group and
image-level straddlers:

  A. omnimedvqa_abstention's swap-group-grouped k-fold (oof_p_grounded, seed 0, K=5): grouped
     by construction, so the question-group check is a tautology worth pinning; the image check
     is not -- a case's discordant image is its group partner's concordant image, so images
     cross fold lines wherever partners land apart. That is fine for a probe reading only
     concordant residuals, and the audit records it as such.
  B. summarize_omnimedvqa_per_modality's pooled probe: a stratified PER-CASE split (seed 0,
     30% test) with no grouping. OmniMedVQA repeats question+option sets across many rows
     (#293), so group straddling here is real leakage pressure on the reported balanced
     accuracy, and this audit counts exactly how much of the test set shares a swap group or
     an image with the train set.

The audit changes nothing; it measures. The enforcement half of #325 -- routing split B
through the shared grouped splitter -- landed alongside it, and the leakage-free number it
produced is unpowered rather than merely smaller (3 grounded cases in the held-out fold).
"""
import json
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.trajectory import analyze_case

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_leakage_audit")
K_FOLDS = 5


def straddle(mask_a, mask_b, keys):
    """Keys present on both sides of a partition."""
    a = {k for k, m in zip(keys, mask_a) if m}
    b = {k for k, m in zip(keys, mask_b) if m}
    return sorted(a & b)


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    n = len(cids)
    as_logits = bool(d["as_logits"])

    O.build_manifest(ROOT, MANIFEST)
    cases = {c.case_id: c for c in load_cases(MANIFEST)}
    pairs, _ = O.build_pairs_for_omnimedvqa(list(cases.values()), seed=0)
    by_id = {p.case_id: p for p in pairs}
    group = np.array([str(cases[c].patient_id) for c in cids])
    img_con = np.array([str(by_id[c].concordant_image_id) for c in cids])
    img_dis = np.array([str(by_id[c].discordant_image_id) for c in cids])

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ign = np.array([t.image_ignoring for t in traj])
    y = (~ign).astype(int)

    # --- A: abstention's swap-group k-fold, reconstructed byte-for-byte ---
    uniq = np.array(sorted(set(group.tolist())))
    np.random.default_rng(0).shuffle(uniq)
    fold_of = {g: i % K_FOLDS for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in group])
    a_group_straddlers = []
    a_img_exposure = 0
    for f in range(K_FOLDS):
        te, tr = fold == f, fold != f
        a_group_straddlers += straddle(te, tr, group)
        # concordant image of a test case appearing as ANY image on the train side
        train_imgs = set(img_con[tr]) | set(img_dis[tr])
        a_img_exposure += int(np.sum([img_con[i] in train_imgs for i in np.where(te)[0]]))
    audit_a = {
        "split": "omnimedvqa_abstention oof_p_grounded (swap-group k-fold, seed 0, K=5)",
        "n_group_straddlers": len(a_group_straddlers),
        "n_test_cases_whose_concordant_image_appears_in_train": a_img_exposure,
        "note": ("group straddlers must be 0 by construction; the image exposure is expected "
                 "and benign for this probe: a case's discordant image is its group partner's "
                 "concordant image, but the probe reads only concordant residuals and every "
                 "concordant image belongs to exactly one case in exactly one group."),
    }

    # --- B: per-modality pooled probe's stratified per-case split, reconstructed exactly ---
    rng = np.random.default_rng(0)
    test = np.zeros(n, bool)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        test[idx[: max(1, round(0.3 * len(idx)))]] = True
    train = ~test
    b_groups = straddle(test, train, group)
    test_in_straddling_group = int(np.sum([group[i] in set(b_groups) for i in np.where(test)[0]]))
    train_imgs = set(img_con[train]) | set(img_dis[train])
    b_img_exposure = int(np.sum([img_con[i] in train_imgs for i in np.where(test)[0]]))
    audit_b = {
        "split": "summarize_omnimedvqa_per_modality pooled probe (stratified per-case, seed 0, 30% test)",
        "n_test": int(test.sum()), "n_train": int(train.sum()),
        "n_swap_groups_straddling": len(b_groups),
        "n_test_cases_in_a_straddling_group": test_in_straddling_group,
        "fraction_of_test_set_group_compromised": round(test_in_straddling_group / max(1, int(test.sum())), 4),
        "n_test_cases_whose_concordant_image_appears_in_train": b_img_exposure,
    }

    frac = audit_b["fraction_of_test_set_group_compromised"]
    out = {
        "n": n, "source_cache": d.source_readouts,
        "n_swap_groups": len(set(group.tolist())),
        "audit_A_abstention": audit_a,
        "audit_B_per_modality_pooled_probe": audit_b,
        "verdict": (
            f"Split A is clean at the question-group level by construction "
            f"({audit_a['n_group_straddlers']} straddlers). Split B is not grouped: "
            f"{audit_b['n_swap_groups_straddling']} swap groups straddle train/test and "
            f"{audit_b['n_test_cases_in_a_straddling_group']} of {audit_b['n_test']} test cases "
            f"({frac:.1%}) share a question+option set with a train case, with "
            f"{audit_b['n_test_cases_whose_concordant_image_appears_in_train']} test cases whose "
            f"concordant image also appears on the train side. The per-modality probe's balanced "
            f"accuracy is exposed to group leakage in proportion to that fraction. Routing it "
            f"through the shared grouped splitter (the enforcement half, landed alongside this "
            f"audit) does not recover a smaller number so much as remove it: the leakage-free "
            f"held-out fold carries too few grounded cases to score a probe at all."),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
