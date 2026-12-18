#!/usr/bin/env python3
"""Per-modality + per-question-type grounding breakdown for OmniMedVQA (#231).

Runs on the box against the corrected MedGemma-27B lane-render store, with legacy cache metadata
joined by case_id order, reusing the repo's own definitions (analyze_case, partition_commitment,
fit_layer_probes) so the numbers are apples-to-apples with MIMIC #79 / SLAKE #185.

Commitment per group goes through ``partition_commitment`` (#241): never-diverged cases carry
``commitment_layer == 0`` (the image never mattered, not "committed at layer 0"), survive the
``is not None`` guard, and drag a raw median toward 0 — so they are split out, their rate is
reported per group, and still-apart cases enter the median at ``n_layers``. The MIMIC sibling
``summarize_per_finding.py`` reports the never-diverged rate side by side for the same reason.

Columns per group: n, generation flip rate (gen_con != gen_dis), readout image-ignoring rate,
never-diverged rate, median commitment layer over diverged cases, and — where powered — the
pooled probe's balanced accuracy on that group's held-out cases. question_type is joined back
from the raw QA_information JSONs by question_id (== case_id in the adapter).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from modalens.datasets.omnimedvqa_cache import (
    CORRECTED_READOUT_STORE as CACHE,
)
from modalens.datasets.omnimedvqa_cache import (
    LEGACY_CACHE,
    load_omnimedvqa_cache,
)
from modalens.datasets.omnimedvqa import item_to_case
from modalens.eval import commitment_layer_by_group
from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.trajectory import analyze_case, partition_commitment

ROOT = Path("/data/PROJECTS/modalens")
QA_DIR = ROOT / "data/omnimedvqa/extracted/OmniMedVQA/QA_information"
OUT_DIR = ROOT / "results/omnimedvqa/per-modality-breakdown-231"
MIN_GROUNDED = 5  # a group needs >= this many grounded cases before a per-group probe is trustworthy


def question_type_map() -> dict[str, str]:
    m: dict[str, str] = {}
    for fp in glob.glob(str(QA_DIR / "**" / "*.json"), recursive=True):
        with open(fp) as f:
            for it in json.load(f):
                m[str(it["question_id"])] = str(it["question_type"])
    return m


def swap_group_map() -> dict[str, str]:
    """question_id -> the adapter's swap-group id (Case.patient_id), the only valid CV group."""
    m: dict[str, str] = {}
    for fp in glob.glob(str(QA_DIR / "**" / "*.json"), recursive=True):
        for it in json.load(open(fp)):
            case = item_to_case(it)
            if case is not None:
                m[str(it["question_id"])] = case.patient_id
    return m


def _balanced_acc(y: np.ndarray, pred: np.ndarray) -> float | None:
    y = y.astype(int)
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None  # one class absent -> undefined, do not fake it
    tpr = (pred[y == 1] == 1).mean()
    tnr = (pred[y == 0] == 0).mean()
    return round(float((tpr + tnr) / 2), 3)


def _group(labels, ign, traj, genflip, probe_ok, probe_pred, test_mask):
    """Per-group columns. Commitment goes through ``commitment_layer_by_group`` (#241) rather than
    a hand-rolled per-group partition, so this driver and GE-03 #39 cannot drift apart."""
    labels = np.asarray(labels)
    cbg = commitment_layer_by_group(traj, labels)
    by_group = {g.group: g for g in cbg.groups}
    out = {}
    for g in sorted(set(labels.tolist())):
        m = labels == g
        n = int(m.sum())
        gc = by_group[str(g)]
        gt = m & test_mask
        n_gr_test = int((ign[gt] == 0).sum())
        pacc = (
            _balanced_acc(1 - ign[gt].astype(int), probe_pred[gt])
            if probe_ok and n_gr_test >= MIN_GROUNDED
            else None
        )
        out[g] = {
            "n": n,
            "n_grounded_gen": int(genflip[m].sum()),
            "gen_flip_rate": round(float(genflip[m].mean()), 4),
            "readout_image_ignoring_rate": round(float(ign[m].mean()), 4),
            "never_diverged_rate": round(gc.never_diverged_rate, 4),
            "n_never_diverged": round(gc.never_diverged_rate * n),
            "n_with_commitment_depth": gc.n,     # reconverged + still-apart; the median's support
            "median_commitment_layer_diverged_only": gc.median,
            "commitment_layer_iqr": gc.iqr,
            "probe_balanced_acc_testfold": pacc,
            "probe_underpowered": pacc is None,
            "underpowered_group": n < 20,
        }
    return out, cbg.median_spread


def main() -> None:
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]]
    modality = np.array([str(x) for x in d["modality"]])
    con, dis = d["concordant_readout"], d["discordant_readout"]
    genflip = np.array([str(a) != str(b) for a, b in zip(d["gen_con"], d["gen_dis"])])
    resid = d["concordant_residual"]  # (n, layers, 5376), concordant stream
    n = len(cids)
    as_logits = bool(d["as_logits"])

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ign = np.array([t.image_ignoring for t in traj])
    n_layers = traj[0].n_layers
    pooled_part = partition_commitment(traj)

    # pooled probe: swap-group-grouped held-out split, seed 0. The old stratified per-case
    # split put every test case's question+option set on the train side too (#325 audit:
    # 128/128 test cases group-compromised), so the probe could key on question identity.
    y = (~ign).astype(int)  # 1 = grounded (the minority, positive class)
    grp_map = swap_group_map()
    # no silent per-case fallback: an unjoined id would stand as its own singleton group, which
    # rebuilds the very per-case split the #325 audit condemned while the summary still claims a
    # leakage-free grouped one (raise, not assert -- python -O must not strip this)
    unmatched = [c for c in cids if c not in grp_map]
    if unmatched:
        raise ValueError(f"{len(unmatched)} cached case_ids have no swap group, "
                         f"e.g. {unmatched[:3]}; the grouped split would silently degrade "
                         "to a per-case one")
    groups = np.array([grp_map[c] for c in cids], dtype=object)
    tr_idx, te_idx = patient_grouped_split(groups, test_fraction=0.3, seed=0)
    test = np.zeros(n, bool)
    test[te_idx] = True
    train = ~test
    X = resid.astype(np.float32)
    probe_ok = int(y[train].sum()) > 0 and int(y[test].sum()) > 0
    probe_pred = np.zeros(n, int)
    best_layer, best_acc = None, None
    if probe_ok:
        # layer selection on an INNER grouped split of TRAIN (#431 review: a max over
        # test-fold scores is not a held-out estimate -- the layer-0-at-0.955 signature)
        in_tr, in_va = patient_grouped_split(groups[tr_idx], test_fraction=0.3, seed=1)
        inner_train, inner_val = tr_idx[in_tr], tr_idx[in_va]
        sel_ok = (y[inner_train].sum() > 0 and (y[inner_train] == 0).sum() > 0
                  and y[inner_val].sum() > 0 and (y[inner_val] == 0).sum() > 0)
        if sel_ok:
            inner_probes = fit_layer_probes(X[inner_train], y[inner_train])
            scores = []
            for L in range(n_layers):
                pr = (inner_probes.probes[L].predict_proba(X[inner_val, L, :]) >= 0.5).astype(int)
                scores.append((_balanced_acc(y[inner_val], pr) or 0.0, L))
            _, best_layer = max(scores)
            probes = fit_layer_probes(X[train], y[train])
            probe_pred = (probes.probes[best_layer].predict_proba(
                X[:, best_layer, :]) >= 0.5).astype(int)
            best_acc = _balanced_acc(y[test], probe_pred[test])
        else:
            # the inner selection fold lost a class: no honest layer choice exists, so no
            # probe number is reported rather than selecting on the outer test fold
            probe_ok = False

    # the pooled cell answers to MIN_GROUNDED exactly like the per-group cells do (#431 review).
    # Scored on n grounded cases, balanced accuracy moves in steps of 1/(2n), so a 3-case fold
    # puts the headline one case away from either neighbour: that is a granularity, not a result.
    n_grounded_test = int(y[test].sum())
    pooled_step = round(1.0 / (2 * n_grounded_test), 3) if n_grounded_test else None
    pooled_underpowered = best_acc is None or n_grounded_test < MIN_GROUNDED

    breakdown = {
        "source_cache": d.source_readouts,
        "source_metadata": d.source_metadata,
        "model": str(d["model"]),
        "readout": "corrected lane-render logit-lens store (#391); GL-03 tuned lens not trained (#50/#190)",
        "readout_is_logits": as_logits,
        "n_pairs": n,
        "n_modalities": len(set(modality)),
        "commitment_convention": "partition_commitment (#241): never-diverged layer-0 sentinels "
                                 "excluded, still-apart mapped to n_layers",
        "pooled": {
            "gen_flip_rate": round(float(genflip.mean()), 4),
            "readout_image_ignoring_rate": round(float(ign.mean()), 4),
            "never_diverged_rate": round(pooled_part.never_diverged_rate, 4),
            "median_commitment_layer_diverged_only": pooled_part.median,
            "probe_best_layer": best_layer,
            "probe_best_test_balanced_acc": None if pooled_underpowered else best_acc,
            "probe_underpowered": pooled_underpowered,
            "probe_unpowered_value": best_acc if pooled_underpowered else None,
            "probe_acc_step_per_case": pooled_step,
            "probe_test_split": {"train": int(train.sum()), "test": int(test.sum()),
                                 "test_grounded": n_grounded_test},
        },
    }
    per_modality, modality_spread = _group(modality, ign, traj, genflip, probe_ok, probe_pred, test)
    breakdown["per_modality"] = per_modality
    # GE-03 #39's headline: how far apart the per-modality commitment medians sit. Under the
    # partition convention still-apart cases enter at n_layers, and their rate differs sharply by
    # modality, which is what moves this number (#241 review).
    breakdown["per_modality_median_spread"] = modality_spread

    qt_map = question_type_map()
    missing = [c for c in cids if c not in qt_map]
    qt = np.array([qt_map.get(c, "UNKNOWN") for c in cids])
    breakdown["question_type_join"] = {"raw_json_files": len(glob.glob(str(QA_DIR / '**' / '*.json'), recursive=True)),
                                       "case_ids_unmatched": len(missing)}
    per_qt, qt_spread = _group(qt, ign, traj, genflip, probe_ok, probe_pred, test)
    breakdown["per_question_type"] = per_qt
    breakdown["per_question_type_median_spread"] = qt_spread

    null_mod = sum(1 for v in per_modality.values() if v["probe_balanced_acc_testfold"] is None)
    null_qt = sum(1 for v in per_qt.values() if v["probe_balanced_acc_testfold"] is None)
    pooled_clause = (
        f" The pooled cell is null under the same rule: its held-out fold carries "
        f"{n_grounded_test} grounded cases (< {MIN_GROUNDED}), so balanced accuracy there moves "
        f"in steps of {pooled_step} and the value it would report ({best_acc}) sits one case from "
        f"either neighbour. It is kept as probe_unpowered_value, not as a probe result."
        if pooled_underpowered else
        f" The pooled cell is scored on {n_grounded_test} grounded held-out cases.")
    breakdown["probe_column_verdict"] = (
        f"{null_mod}/{len(per_modality)} per-modality and {null_qt}/{len(per_qt)} "
        f"per-question-type probe cells are null: under the leakage-free grouped split the "
        f"held-out fold carries too few grounded cases per group (< {MIN_GROUNDED}) to score a "
        f"probe cell. The breakdown's probe column is unpowered on this lane, and that is the "
        f"honest state, not a computation failure; the non-probe columns are split-free."
        + pooled_clause)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(breakdown, indent=2) + "\n")
    per_case = [{"case_id": cids[i], "modality": modality[i], "question_type": qt[i],
                 "gen_flip": bool(genflip[i]), "image_ignoring": bool(ign[i]),
                 "commitment_layer": traj[i].commitment_layer,
                 "never_diverged": bool(traj[i].never_diverged)} for i in range(n)]
    (OUT_DIR / "per_case.json").write_text(json.dumps(per_case) + "\n")
    print(json.dumps(breakdown, indent=2))


if __name__ == "__main__":
    main()
