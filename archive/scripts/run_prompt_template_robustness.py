#!/usr/bin/env python3
"""EXP-M53 #163: prompt-template robustness of the MIMIC Report/Question format.

Every MIMIC number in this project flows through one specific rendering, introduced in #131/#134:
``Report: {FINDINGS+IMPRESSION}\\n\\nQuestion: Does this chest X-ray show {finding}?``. That
template was a judgment call made to fix a blocker (EXP-M00) and has never been varied. This
driver re-caches a fixed subsample under four container templates, holding the pair set, seed,
and question phrasing fixed, and reports the flip rate and commitment layer side by side.

THE FOUR TEMPLATES (``modalens.render.question_for``'s ``container_template``):

* ``baseline``              the original #131 format, the anchor every other number in this
                            project is quoted against.
* ``question_first``        question then report, swapped order, checks the headline result is
                            not an artifact of which comes first in context.
* ``explicit_instruction``  appends "Answer yes or no based on the image.", checks whether merely
                            instructing the model to look at the image moves the flip rate.
* ``untrusted_report``      reframes the report as "A prior report states: ... (this may be
                            inaccurate)". THE INTERESTING ARM: if flagging the report as possibly
                            wrong recovers image sensitivity, that is a cheap, deployment-relevant
                            mitigation and a result in its own right, not just a sensitivity check.

WHAT THIS DELIBERATELY DOES NOT SWEEP. The issue's own draft listed a fifth variant, paraphrasing
the question itself ("Is <finding> present...?"). That axis already belongs to EXP-M42 #97's
``question_for_finding(template=...)`` (three phrasings: direct/clinical/impression), and #163's
own text asks to coordinate with #97 rather than duplicate it. This driver only varies how the
FIXED report and question are packaged into the prompt, never the question's own wording.

ONE THING AT A TIME. Each template is applied to the identical pair set at the identical seed, so
a template effect and a sampling effect cannot become indistinguishable (the issue's own caveat).

THE SENTINEL TRAP. Commitment statistics route through ``partition_commitment``, never a raw
``commitment_layer`` median: that field returns integer 0 for a never-diverged case, which is a
finite int and survives both ``is not None`` and ``np.isfinite``, so a raw median silently mixes
never-diverged sentinels into diverged-case depths (the #241-class defect, already reintroduced
once in this project's own new code).

PHI: no report text, dicom id, or study id in the output; only aggregate rates and case ids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    QUESTION_CONTAINER_TEMPLATES,
    default_image_loader,
)
from modalens.schema import Pair
from modalens.trajectory import analyze_case, partition_commitment


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--template", required=True,
                     choices=[*QUESTION_CONTAINER_TEMPLATES, "all"])
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import (
        answer_position_residuals,  # noqa: PLC2701
        decoder_shape,
        logit_lens_rows,
        messages_for,
        prompt_context_for,
        question_for,
    )

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if pairs and pairs[0].question is None:
        raise SystemExit(
            "this pairs file has no explicit question, so container_template has nothing to "
            "vary; #163 is a MIMIC-CXR-only experiment"
        )
    rng = np.random.default_rng(args.seed)
    # Same fixed subsample across every template, so a template effect and a sampling effect
    # never become indistinguishable (the issue's own caveat).
    if args.limit and args.limit < len(pairs):
        idx = rng.choice(len(pairs), size=args.limit, replace=False)
        pairs = [pairs[i] for i in sorted(idx)]
    templates = (
        list(QUESTION_CONTAINER_TEMPLATES) if args.template == "all" else [args.template]
    )

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    print(f"=== EXP-M53 #163 prompt-template robustness: {len(pairs)} pairs, "
          f"templates={templates} ===", flush=True)

    def readout(pair: Pair, image_id: str, template: str) -> np.ndarray:
        image = default_image_loader(image_id)
        text = question_for(pair, container_template=template)
        inputs = processor.apply_chat_template(
            messages_for(image, text), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        if "pixel_values" not in inputs:
            raise ValueError("no pixel_values; every template still sends a real image")
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        with torch.inference_mode():
            out = model(**moved, output_hidden_states=True, use_cache=False,
                        return_dict=True, logits_to_keep=1)
            residuals = answer_position_residuals(
                out.hidden_states, moved.get("attention_mask"), decoder_shape(model)
            )
            return logit_lens_rows(model, residuals, answer_ids, final_logits=out.logits)

    per_template = {}
    for template in templates:
        con_preds, dis_preds = [], []
        trajectories = []
        flips = correct = 0
        for i, pair in enumerate(pairs):
            con = readout(pair, pair.concordant_image_id, template)
            dis = readout(pair, pair.discordant_image_id, template)
            con_pred = args.answers[int(np.argmax(con[-1]))]
            dis_pred = args.answers[int(np.argmax(dis[-1]))]
            con_preds.append(con_pred)
            dis_preds.append(dis_pred)
            if con_pred != dis_pred:
                flips += 1
            if pair.answer is not None and con_pred == pair.answer:
                correct += 1
            trajectories.append(analyze_case(pair.case_id, con, dis, threshold=args.threshold))
            if (i + 1) % 100 == 0:
                print(f"  {template}: {i + 1}/{len(pairs)}", flush=True)

        scorable = [p for p in pairs if p.answer is not None]
        part = partition_commitment(trajectories)
        row = {
            "template": template,
            "n_cases": len(pairs),
            "n_scorable": len(scorable),
            "concordant_accuracy": correct / len(scorable) if scorable else None,
            "answer_flip_rate": flips / len(pairs),
            "n_flips": flips,
            "commitment": {
                "median_via_partition": part.median,
                "never_diverged_rate": part.never_diverged_rate,
                "n_never_diverged": len(part.never_diverged),
                "n_still_apart": len(part.still_apart),
                "n_reconverged": len(part.reconverged),
            },
        }
        per_template[template] = row
        print(f"{template:22s} acc={row['concordant_accuracy']} "
              f"flip_rate={row['answer_flip_rate']:.4f} "
              f"never_div={part.never_diverged_rate:.4f} "
              f"median={part.median}", flush=True)

    baseline = per_template.get("baseline")
    verdict = None
    if baseline is not None and len(per_template) > 1:
        deltas = {
            t: r["answer_flip_rate"] - baseline["answer_flip_rate"]
            for t, r in per_template.items() if t != "baseline"
        }
        max_delta_template = max(deltas, key=lambda t: abs(deltas[t]))
        verdict = {
            "baseline_flip_rate": baseline["answer_flip_rate"],
            "flip_rate_delta_vs_baseline": deltas,
            "largest_delta_template": max_delta_template,
            "largest_delta": deltas[max_delta_template],
            "untrusted_report_recovers_grounding": (
                bool(deltas.get("untrusted_report", 0.0) > 0.0)
                if "untrusted_report" in deltas else None
            ),
            "note": (
                "largest_delta_template names whichever variant moved the flip rate most "
                "relative to baseline; untrusted_report_recovers_grounding is the issue's own "
                "explicit call, true only if flagging the report as possibly wrong actually "
                "raised the flip rate versus baseline"
            ),
        }
        print(f"VERDICT: {json.dumps(verdict, indent=2)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#163",
        "experiment": "EXP-M53 prompt-template robustness",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256_file(args.pairs),
        "model": args.model,
        "revision": args.revision,
        "seed": args.seed,
        "threshold": args.threshold,
        "n_cases": len(pairs),
        "templates_run": templates,
        "per_template": per_template,
        "verdict": verdict,
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
