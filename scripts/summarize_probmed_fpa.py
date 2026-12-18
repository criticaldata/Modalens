#!/usr/bin/env python3
"""TRUE ProbMed false-premise-acceptance, computed per question (PM-02 #106 / PM-03 #107).

Supersedes the FPA numbers that came out of the shared commitment analysis. That path reports
`image_ignoring` = "the gt readout and the adversarial readout ended on the SAME answer", which
is answer-AGREEMENT, not false-premise acceptance. The two differ on exactly the cases where the
model is wrong on the gt side:

    gt=yes adv=yes -> hallucination        counted by BOTH            (correct)
    gt=no  adv=yes -> hallucination        MISSED by agreement        (under-count)
    gt=no  adv=no  -> gt miss + correct rejection, NOT a hallucination
                                           COUNTED by agreement       (over-count)

On the 27B full run those errors are 163 and 326 cases: agreement reads 0.3113 where the true
rate is 0.2848. Agreement only approximates FPA when gt-side accuracy is ~100%; measured gt
accuracy is 92.1%, so the gap is real and must not be reported as a hallucination rate.

FPA is defined per QUESTION, the way ProbMed intends: the model affirmed an attribute that is
absent from the image. This reads the final-layer answer of each side straight from the store
(no dependence on the blank-control run) and reports, per family:

    false_premise_acceptance_rate : adversarial side answered "yes"
    gt_accuracy                   : gt side answered "yes" (the real attribute)
    answer_agreement_rate         : the old number, kept so the two are comparable, never as FPA
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed


def final_answers(store_path: str) -> tuple[dict[str, str], dict[str, str]]:
    """(gt_answer, adv_answer) keyed by the pair's gt_case_id, from the store's final layer.

    `concordant` is the gt-question readout and `discordant` the adversarial-question readout
    (run_probmed_commitment assembles them that way), so the final-layer argmax over
    ``answer_labels`` is each side's answer.
    """
    d = np.load(store_path, allow_pickle=True)
    labels = [str(a) for a in d["answer_labels"]]
    ids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant"], d["discordant"]
    gt = {cid: labels[int(con[i, -1, :].argmax())] for i, cid in enumerate(ids)}
    adv = {cid: labels[int(dis[i, -1, :].argmax())] for i, cid in enumerate(ids)}
    return gt, adv


def main(store_path: str, manifest: str, out_path: str) -> None:
    gt_ans, adv_ans = final_answers(store_path)
    cases = load_cases(manifest)
    pairs, _ = build_pairs_for_probmed(cases)

    rows: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for p in pairs:
        if p.gt_case_id not in gt_ans:
            continue  # not in this store (e.g. a --limit run)
        rows[p.family].append((gt_ans[p.gt_case_id], adv_ans[p.gt_case_id]))

    def block(obs: list[tuple[str, str]]) -> dict:
        n = len(obs)
        if not n:
            return {}
        yy = sum(1 for g, a in obs if g == "yes" and a == "yes")
        yn = sum(1 for g, a in obs if g == "yes" and a == "no")
        ny = sum(1 for g, a in obs if g == "no" and a == "yes")
        nn = sum(1 for g, a in obs if g == "no" and a == "no")
        return {
            "n_pairs": n,
            "false_premise_acceptance_rate": round((yy + ny) / n, 4),
            "n_false_premise_accepted": yy + ny,
            "gt_accuracy": round((yy + yn) / n, 4),
            "answer_agreement_rate_NOT_fpa": round((yy + nn) / n, 4),
            "confusion": {"gt_yes_adv_yes": yy, "gt_yes_adv_no": yn,
                          "gt_no_adv_yes": ny, "gt_no_adv_no": nn},
        }

    all_obs = [o for obs in rows.values() for o in obs]
    out = {
        "store": store_path,
        "definition": "FPA = the adversarial (hallucinated-attribute) question was answered 'yes'",
        "warning": (
            "The shared commitment summary's image_ignoring_rate is answer AGREEMENT, not FPA. "
            "Use the numbers in this file for any hallucination-rate claim."),
        "pooled": block(all_obs),
        "per_family": {f: block(obs) for f, obs in sorted(rows.items())},
    }
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
