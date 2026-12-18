#!/usr/bin/env python3
"""EXP-M40 #95: attention-mass and input-gradient saliency baselines vs the probe, on MIMIC-CXR.

Block RB. Does the layer-20 probe earn its complexity, or does a reviewer's first two obvious
questions -- "does it just attend less to the image?" and "what does raw input-gradient
saliency say?" -- already answer as well? Three deferral signals, the SAME cases, the SAME
correctness label, one risk-coverage axis (``modalens.eval.risk_coverage_curve``, imported
directly rather than reimplemented):

  * attention_image_mass -- attention weight from the last (answer) token to the 256
    image-token key positions (``config.image_token_id``), summed over image tokens, averaged
    over heads then over all TEXT-DECODER layers. Eager attention + ``output_attentions=True``.
    The cheapest "is it even looking at the image" proxy the issue itself names.
  * input_gradient -- L2 norm of d(predicted answer logit)/d(pixel_values), one backward pass
    per case. Needs grad, so that pass is deliberately NOT under ``inference_mode``.
  * probe_p_grounded -- the frozen recipe's out-of-sample P(grounded) at layer 20: refit on the
    SAME held-out test patients as ``scripts/run_frozen_protocol_stats.py``/#161's probe (the
    4-finding pool -- atelectasis, cardiomegaly, pleural_effusion, support_devices -- patient-
    grouped 0.3 test split, seed 0), by importing ``fit_probe_pool`` from that script rather than
    re-deriving the split. This is the exact recipe this project has already committed to; not a
    fresh probe trained just for this comparison.

All three are keep-confidence: higher = answer, lower = defer. Correctness is the model's OWN
fresh greedy yes/no readout on the concordant condition vs the pair's ground-truth answer, so the
probe and the two baselines are scored against the identical target and the identical forward
pass that produced ``attention_image_mass`` (the same ``out.logits`` call). AURC is
``modalens.eval.risk_coverage_curve`` itself, imported and called directly (never reimplemented),
so every number here sits on the exact same axis as the probe's own AURC elsewhere in this
project (``run_frozen_protocol_stats.py``'s statistic 5). Every AURC carries a patient-clustered
bootstrap 95% CI, as does the paired probe-minus-baseline delta (mirrors this project's own
convention in ``run_attention_knockout_sweep.py`` / ``run_frozen_protocol_stats.py``, and the
VQA-RAD sibling driver ``scripts/vqarad_saliency_baselines.py`` from #386).

WHY EAGER ATTENTION, SCOPED TO THE TEXT DECODER ONLY. Two independent facts, both load-bearing:

1. Under SDPA, transformers passes ``attention_mask=None`` into the attention module and lets
   SDPA build its own causal mask internally, so there is nothing for ``output_attentions`` to
   read out either -- SDPA does not materialize an attention-weights tensor at all (see
   ``run_attention_knockout_sweep.py``'s docstring, which independently measured this on the same
   transformers version). Only ``attn_implementation="eager"`` produces real per-head attention
   weights this driver can read.
2. Forcing eager GLOBALLY also puts the SigLIP vision tower on eager, which materializes a
   (heads x patches x patches) softmax per vision layer and can OOM before the language model is
   even reached. Verified in the checked-out PR #386 (commit e68f2a4, "fix(vqa-rad): scope eager
   attention to the text decoder"): the actual fix scopes eager to ``text_config`` only, passing
   ``attn_implementation={"text_config": "eager", "vision_config": "sdpa"}`` to
   ``from_pretrained``, and this driver reuses that exact composite-dict pattern.

WHY MAX_MEMORY IS SIZED FROM FREE, NOT TOTAL, GPU MEMORY. ``device_map="auto"`` alone sizes
shards from each card's TOTAL memory, which on a shared multi-user box can pack the model onto a
card another user's job already has 30+GB resident on. ``_free_max_memory`` (also ported from
PR #386) sizes from ``torch.cuda.mem_get_info``'s free figure instead, keeping ``headroom`` of it
free for activations and the backward graph the gradient arm needs.

CASE SET. The frozen probe's own held-out test fold on the 4-finding pool: pooling
``perfinding_{finding}_test_n3199_27b_resid.npz`` for the 4 findings (12,796 cases, 293 patients
total) through ``modalens.probe.patient_grouped_split(test_fraction=0.3, seed=0)`` gives a
4,036-case test fold (88 patients) -- verified directly against the real stores/pairs files
before writing this driver, not assumed. This driver evaluates the identical test-fold cases the
probe is scored on (not a separately-limited subsample of it), so the comparison is apples to
apples; ``--limit`` only truncates for a smoke test, spread across patients like the knockout
sweep's ``patient_spread_subsample``, and is not the default full run.

PHI: no report text, dicom id, or study id is written. Case ids (dicom ids) are hashed in the
per-case output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_frozen_protocol_stats import (  # noqa: E402
    PROBE_FINDINGS,
    PROBE_LAYER,
    _resolve_patients,
    fit_probe_pool,
    patient_cluster_bootstrap,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modalens.eval import risk_coverage_curve  # noqa: E402
from modalens.render import messages_for, question_for  # noqa: E402
from modalens.schema import Pair  # noqa: E402

IMAGE_TOKEN_ID = 262144  # Gemma3 / MedGemma image placeholder, config.image_token_id
MM_TOKENS_PER_IMAGE = 256  # config.mm_tokens_per_image
DEFAULT_MODEL = "google/medgemma-27b-it"
DEFAULT_REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
SEED = 0
TEST_FRACTION = 0.3


def _hash_case(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def _free_max_memory(headroom: float = 0.75) -> dict[int, str]:
    """Per-GPU caps from ACTUAL free memory, for accelerate's ``max_memory`` (PR #386's fix).

    ``device_map="auto"`` alone sizes from each card's TOTAL memory, so on a shared box it packs
    the model onto the first GPUs and collides with whatever else is resident there -- exactly
    how the VQA-RAD sibling arm OOMed at ~45GB on a card another user's 33GB job already held.
    Sizing from ``mem_get_info``'s free figure (keeping ``headroom`` of it for activations and the
    backward graph the gradient arm needs) spreads the shards across every visible card instead.
    """
    import torch

    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


def _load(model_id: str, revision: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id, revision=revision)
    # eager ONLY in the text decoder, where the image-token attention mass is read; the vision
    # tower stays on sdpa (verified present in PR #386's merged diff, commit e68f2a4 -- forcing
    # eager globally also puts SigLIP on eager, which materializes a full patches x patches
    # softmax per vision layer and can OOM before the language model is even reached).
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map="auto",
        max_memory=_free_max_memory(),
        attn_implementation={"text_config": "eager", "vision_config": "sdpa"},
    )
    model.eval()
    model.requires_grad_(False)  # only pixel_values carries grad; keeps the backward pass cheap
    impl = getattr(model.config.text_config, "_attn_implementation", None)
    if impl != "eager":
        raise SystemExit(
            f"text decoder attention implementation is {impl!r}, not 'eager'; the "
            f"attention-mass arm needs real per-head weights, which only the eager path produces."
        )
    return model, proc


def _answer_ids(proc, answers: tuple[str, str] = ("yes", "no")) -> list[int]:
    ids = []
    for a in answers:
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise SystemExit(f"answer {a!r} is multi-token in this tokenizer: {t}")
        ids.append(int(t[0]))
    return ids


def _inputs(model, proc, pair: Pair):
    from modalens.render import default_image_loader

    image = default_image_loader(pair.concordant_image_id)
    return proc.apply_chat_template(
        messages_for(image, question_for(pair)), add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device)


def attention_mass_and_pred(model, proc, pair: Pair, answer_ids: list[int]):
    """Last-token attention mass on the image tokens, averaged over heads and layers.

    One forward pass produces both this arm's confidence signal AND the model's own greedy
    yes/no prediction (from ``out.logits``, never a re-projected hidden state -- the VQA-RAD
    sibling's #382 defect was exactly a double-normed re-projection of ``hidden_states[-1]``).
    """
    import torch

    inputs = _inputs(model, proc, pair)
    with torch.inference_mode():
        out = model(**inputs, output_attentions=True, use_cache=False, logits_to_keep=1)
    img = inputs["input_ids"][0] == IMAGE_TOKEN_ID
    n_img = int(img.sum())
    if n_img != MM_TOKENS_PER_IMAGE:
        raise RuntimeError(
            f"{pair.case_id}: expected {MM_TOKENS_PER_IMAGE} image tokens, found {n_img}"
        )
    per_layer = [float(a[0, :, -1, :].float()[:, img].sum(-1).mean()) for a in out.attentions]
    mass = float(np.mean(per_layer))
    pred = int(out.logits[0, -1][answer_ids].argmax())
    return mass, pred, n_img


def input_gradient(model, proc, pair: Pair, answer_ids: list[int], pred: int) -> float:
    """L2 norm of the predicted answer logit's gradient w.r.t. the raw image pixels."""
    import torch

    inputs = _inputs(model, proc, pair)
    px = inputs["pixel_values"].detach().requires_grad_(True)
    inputs["pixel_values"] = px
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    logit = out.logits[0, -1, answer_ids[pred]]
    (g,) = torch.autograd.grad(logit, px)
    return float(g.float().pow(2).sum().sqrt())


def aurc_of(conf: np.ndarray, correct: np.ndarray) -> float:
    """AURC via ``modalens.eval.risk_coverage_curve`` directly (never reimplemented), so this
    driver's numbers sit on the identical axis as the probe's own AURC elsewhere in this project.
    """
    return float(risk_coverage_curve(conf, correct).aurc)


def patient_spread_subsample(pairs: list, patients: np.ndarray, limit: int, seed: int = 0):
    """Round-robin subsample across patients, mirroring
    ``run_attention_knockout_sweep.patient_spread_subsample`` -- a head-of-file slice of a
    patient-grouped test fold would concentrate on a handful of patients and understate the
    patient-clustered bootstrap's width while still looking like a healthy case count.
    """
    if not limit or limit >= len(pairs):
        return list(range(len(pairs)))
    by_patient: dict[str, list[int]] = {}
    for i, p in enumerate(patients):
        by_patient.setdefault(str(p), []).append(i)
    rng = np.random.default_rng(seed)
    groups = sorted(by_patient)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(by_patient[g])
    picked: list[int] = []
    depth = 0
    while len(picked) < limit:
        added = False
        for g in groups:
            if depth < len(by_patient[g]):
                picked.append(by_patient[g][depth])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        depth += 1
    return sorted(picked)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores-dir", type=Path,
                    default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--pairs-dir", type=Path,
                    default=Path("/orcd/pool/005/sebasmos/modalens-runs/pairs"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--test-fraction", type=float, default=TEST_FRACTION)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke-test knob: cases spread across patients from the probe's own "
                         "test fold; 0 (default) runs the full fold")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pairs_by_finding: dict[str, list[dict]] = {}
    for finding in PROBE_FINDINGS:
        p = args.pairs_dir / f"mimic_test_{finding}.json"
        if not p.is_file():
            raise SystemExit(f"missing pairs file for the probe pool: {p}")
        pairs_by_finding[finding] = json.loads(p.read_text())

    resid_stores = [
        args.stores_dir / f"perfinding_{finding}_test_n3199_27b_resid.npz"
        for finding in PROBE_FINDINGS
    ]
    for s in resid_stores:
        if not s.is_file():
            raise SystemExit(f"missing residual store: {s}")

    # The EXACT recipe #161/#273 already committed to: pool the 4-finding stores, patient-grouped
    # split (test_fraction, seed), fit ONLY at PROBE_LAYER. Reused via import, not re-derived, so
    # this driver's test fold is provably the same fold the probe's own AUROC/AURC numbers use.
    X_test, y_test, patients_test, probe = fit_probe_pool(
        resid_stores, pairs_by_finding, threshold=0.05, seed=args.seed,
        test_fraction=args.test_fraction, layer=PROBE_LAYER,
    )
    probe_conf_all = 1.0 - probe.predict_proba(X_test)  # keep-confidence = P(grounded)
    print(f"probe test fold: {len(y_test)} cases, {len(set(patients_test.tolist()))} patients",
          flush=True)

    # Rebuild the SAME test-fold case_ids/Pair objects (fit_probe_pool returns only X/y/patients,
    # concatenated in PROBE_FINDINGS order over each store's own case_ids) so this driver's fresh
    # forward passes are keyed to the identical cases the probe was scored on.
    case_ids_all, patients_all = [], []
    for finding, store_path in zip(PROBE_FINDINGS, resid_stores):
        data = np.load(store_path, allow_pickle=True)
        cids = [str(c) for c in data["case_ids"]]
        case_ids_all.extend(cids)
        patients_all.extend(_resolve_patients(cids, pairs_by_finding[finding]).tolist())
    case_ids_all = np.array(case_ids_all, dtype=object)
    patients_all = np.array(patients_all, dtype=object)

    # fit_probe_pool's train/test split is over the SAME concatenation order; recompute the same
    # patient_grouped_split to recover which global rows are the test rows (rather than assuming
    # positional alignment, which the probe module also asserts internally).
    from modalens.probe import patient_grouped_split

    _, test_idx = patient_grouped_split(patients_all, test_fraction=args.test_fraction,
                                         seed=args.seed)
    assert len(test_idx) == len(y_test), "test-fold recompute size mismatch vs fit_probe_pool"
    assert np.array_equal(patients_all[test_idx], patients_test), (
        "recomputed test fold does not match fit_probe_pool's own test fold; the split must be "
        "byte-identical for the probe/baseline comparison to be apples-to-apples"
    )
    test_case_ids = case_ids_all[test_idx]
    test_patients = patients_all[test_idx]

    by_case = {r["case_id"]: r for f in PROBE_FINDINGS for r in pairs_by_finding[f]}
    pairs = [Pair(**by_case[c]) for c in test_case_ids]

    keep = patient_spread_subsample(pairs, test_patients, args.limit, seed=args.seed)
    if args.limit:
        pairs = [pairs[i] for i in keep]
        test_patients = test_patients[keep]
        probe_conf_all = probe_conf_all[keep]
    n = len(pairs)
    print(f"evaluating {n}/{len(test_case_ids)} test-fold cases, "
          f"{len(set(test_patients.tolist()))} patients", flush=True)

    model, proc = _load(args.model, args.revision)
    answer_ids = _answer_ids(proc)
    label_of = {0: "yes", 1: "no"}

    att, grad, n_img = np.empty(n), np.empty(n), np.empty(n, int)
    fwd_pred = []
    for i, pair in enumerate(pairs):
        att[i], p_fwd, n_img[i] = attention_mass_and_pred(model, proc, pair, answer_ids)
        grad[i] = input_gradient(model, proc, pair, answer_ids, p_fwd)
        fwd_pred.append(label_of[p_fwd])
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}", flush=True)

    gt = np.array([str(p.answer).strip().lower() for p in pairs])
    correct = (np.array(fwd_pred) == gt).astype(int)

    signals = {
        "attention_image_mass": att,
        "input_gradient": grad,
        "probe_p_grounded": probe_conf_all,
    }

    results = {}
    for name, conf in signals.items():
        point, ci = patient_cluster_bootstrap(aurc_of, test_patients, args.n_boot, args.seed,
                                               conf, correct)
        results[name] = {"aurc": round(point, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}

    def delta_fn(other, probe_c, corr):
        return aurc_of(probe_c, corr) - aurc_of(other, corr)

    deltas = {}
    for name in ("attention_image_mass", "input_gradient"):
        point, ci = patient_cluster_bootstrap(
            delta_fn, test_patients, args.n_boot, args.seed, signals[name], probe_conf_all, correct
        )
        deltas[name] = {"aurc_gain_over_baseline": round(point, 4),
                        "ci95": [round(ci[0], 4), round(ci[1], 4)]}

    beats = all(results["probe_p_grounded"]["aurc"] < results[k]["aurc"] for k in deltas)
    beats_ci = all(v["ci95"][0] > 0 for v in deltas.values())
    verdict = "probe beats both cheap baselines" if beats else "probe does NOT beat both baselines"
    verdict += (" and the paired 95% CIs exclude zero (a real margin)" if beats_ci else
                f"; the paired 95% CIs include zero, so the n={n} lane cannot separate them "
                f"from the probe, honest negative reported as such")

    out = {
        "issue": 95,
        "task": "MIMIC-CXR attention-mass + input-gradient saliency baselines vs the probe "
                 "(EXP-M40 #95; mirrors VQA-RAD #346/PR #386)",
        "model": args.model, "revision": args.revision,
        "probe_layer": PROBE_LAYER, "probe_findings": list(PROBE_FINDINGS),
        "seed": args.seed, "test_fraction": args.test_fraction,
        "n": n, "n_patients": len(set(test_patients.tolist())),
        "concordant_accuracy": round(float(correct.mean()), 4),
        "mean_image_tokens": int(n_img.mean()),
        "aurc": results, "probe_vs_baseline": deltas,
        "probe_beats_baselines": bool(beats), "probe_beats_baselines_95ci": bool(beats_ci),
        "verdict": verdict,
        "note": "lower AURC is better; AURC is modalens.eval.risk_coverage_curve, called "
                "directly, never reimplemented, and every interval is a percentile bootstrap "
                "over PATIENTS (not cases). Probe confidence = P(grounded) at the "
                "frozen recipe's layer 20, on its own held-out test-fold patients, never "
                "layer-selected on this data. attention_image_mass and input_gradient come from "
                "fresh eager-attention forward/backward passes on the identical cases and "
                "correctness label.",
    }

    rows = [
        {
            "case_id": _hash_case(test_case_ids_i),
            "gt": gt[i], "forward_pred": fwd_pred[i], "correct": int(correct[i]),
            "n_image_tokens": int(n_img[i]),
            "attention_image_mass": round(float(att[i]), 6),
            "input_gradient": round(float(grad[i]), 6),
            "probe_p_grounded": round(float(probe_conf_all[i]), 6),
        }
        for i, test_case_ids_i in enumerate(test_case_ids[keep] if args.limit else test_case_ids)
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    per_case_path = args.out.with_name(args.out.stem + "_per_case.json")
    per_case_path.write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
