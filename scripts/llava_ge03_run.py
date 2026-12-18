#!/usr/bin/env python3
"""GE-01 #37 cross-model probe: LLaVA-1.5-7b on the OmniMedVQA counterfactual pool.

Same 427 pairs as the MedGemma-27B lane (build_pairs_for_omnimedvqa, seed 0), same readout
path (MedGemmaLogitLens is model-agnostic — it unwraps `.language_model` and logit-lenses
through the inner decoder's norm + lm_head), so LLaVA drops in with just a different model_name.
A non-medical architecture (CLIP + Vicuna) showing the same failure mode broadens the claim
beyond MedGemma; it is not a stand-in for a medical VLM check.

Methodology (per #235 review):
- probe uses 5-fold PATIENT-GROUPED cross-validation (patient_id = swap-group id), so a pair
  and its counterfactual partner never straddle a fold and leak the shared question+option set.
  With only 22 grounded cases a single grouped test fold holds ~0 of them, so we report the
  whole out-of-fold per-layer balanced-accuracy curve (min/median/max) rather than a layer
  chosen by its own test score — the earlier "0.929 at layer 10" was an argmax over 32 test
  scores, an optimistic max, not a held-out estimate. A shuffled-label null runs the identical CV.
- commitment via partition_commitment: never-diverged (layer-0) cases are excluded from the
  median and their rate reported on its own (#241).
"""
import json
from pathlib import Path

import numpy as np

from modalens.cache import cache_readouts
from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.probe import fit_layer_probes
from modalens.render import MedGemmaLogitLens
from modalens.trajectory import analyze_case, partition_commitment

OUT = Path("outputs/llava_ge03")
MODEL = "llava-hf/llava-1.5-7b-hf"
REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"  # pinned resolved hash (CONTRIBUTING §8)


def bacc(y, pr):
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None  # one class absent -> undefined, don't fake it
    return round(float(((pr[y == 1] == 1).mean() + (pr[y == 0] == 0).mean()) / 2), 3)


def _pred(probes, L, idx, resid):
    return (probes.probes[L].predict_proba(resid[idx, L, :]) >= 0.5).astype(int)


def main():
    cases = load_cases(str(OUT / "omnimedvqa_manifest.csv"))
    pairs, _ = O.build_pairs_for_omnimedvqa(cases, seed=0)
    ans = {p.case_id: p.answer for p in pairs}
    modality = {p.case_id: p.label for p in pairs}
    cid2pid = {c.case_id: c.patient_id for c in cases}  # patient_id = swap-group id

    lens = MedGemmaLogitLens.load(["A", "B", "C", "D"], model_name=MODEL,
                                  revision=REVISION, device_map="cuda:0")
    store = cache_readouts(pairs, lens, keep_residuals=True, answer_labels=["A", "B", "C", "D"],
                           readout_method="logit_lens", model_name=MODEL, model_revision=REVISION)

    cids = [str(c) for c in store.case_ids]
    con = np.asarray(store.concordant)
    dis = np.asarray(store.discordant)
    resid = np.asarray(store.all_layer_residual).astype(np.float32)
    n = len(cids)
    np.savez_compressed(OUT / "llava_cache.npz", case_ids=np.array(cids),
                        modality=np.array([modality[c] for c in cids]),
                        concordant=con.astype(np.float16), discordant=dis.astype(np.float16),
                        concordant_residual=resid.astype(np.float16))

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=True) for i in range(n)]
    ign = np.array([t.image_ignoring for t in traj])
    nl = traj[0].n_layers
    part = partition_commitment(traj)  # #241: exclude never-diverged layer-0 sentinels

    gt = np.array([ans[c] for c in cids])
    con_pred = np.array(["ABCD"[int(np.argmax(con[i, -1]))] for i in range(n)])
    dis_pred = np.array(["ABCD"[int(np.argmax(dis[i, -1]))] for i in range(n)])

    # Probe: 5-fold PATIENT-GROUPED cross-validation, not a single held-out split. With only
    # 22 grounded cases, one grouped test fold holds ~0 of them (seed 0: literally 0), so no
    # honest single-split test estimate exists. CV predicts every case out-of-fold exactly once,
    # grouped on patient_id (= swap-group id) so a pair and its counterfactual partner never
    # straddle a fold and leak the shared question+option set. We report the WHOLE per-layer
    # out-of-fold curve (min/median/max), never a layer picked by its own test score, and run a
    # shuffled-label null through the identical CV so the two arms are matched.
    pid = np.array([cid2pid[c] for c in cids])
    y = (~ign).astype(int)  # 1 = grounded (minority)

    def grouped_kfold_oof(labels, k=5, seed=0):
        uniq = np.array(sorted(set(pid.tolist())))
        np.random.default_rng(seed).shuffle(uniq)
        fold_of = {g: i % k for i, g in enumerate(uniq)}
        fold = np.array([fold_of[g] for g in pid])
        oof = np.zeros((n, nl), int)
        for f in range(k):
            tr_m = fold != f
            te_i = np.where(fold == f)[0]
            probes = fit_layer_probes(resid[tr_m], labels[tr_m])
            for L in range(nl):
                oof[te_i, L] = _pred(probes, L, te_i, resid)
        return oof

    oof_curve = [bacc(y, grouped_kfold_oof(y)[:, L]) for L in range(nl)]
    null_labels = np.random.default_rng(0).permutation(y)
    null_curve = [bacc(y, grouped_kfold_oof(null_labels)[:, L]) for L in range(nl)]
    real = [c for c in oof_curve if c is not None]
    nul = [c for c in null_curve if c is not None]
    probe = {
        "method": "5-fold patient-grouped CV; out-of-fold per-layer balanced accuracy; no layer "
                  "selected on its own test score",
        "n_grounded": int(y.sum()),
        "oof_balanced_acc_min": min(real), "oof_balanced_acc_median": round(float(np.median(real)), 3),
        "oof_balanced_acc_max": max(real),
        "matched_null_balanced_acc_median": round(float(np.median(nul)), 3) if nul else None,
        "oof_balanced_acc_by_layer": oof_curve,
        "matched_null_by_layer": null_curve,
    }

    res = {
        "model": MODEL,
        "revision": REVISION,
        "n_pairs": n,
        "n_layers": nl,
        "readout": "logit-lens (answer-token logits over A/B/C/D)",
        "concordant_accuracy": round(float((con_pred == gt).mean()), 4),
        "readout_flip_rate": round(float((con_pred != dis_pred).mean()), 4),
        "image_ignoring_rate": round(float(ign.mean()), 4),
        "n_grounded": int((~ign).sum()),
        "commitment": {
            "median_commitment_layer_diverged_only": part.median,
            "never_diverged_rate": round(part.never_diverged_rate, 4),
            "n_never_diverged": len(part.never_diverged),
            "n_still_apart": len(part.still_apart),
            "n_reconverged": len(part.reconverged),
        },
        "probe": probe,
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
