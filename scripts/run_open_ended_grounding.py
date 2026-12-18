#!/usr/bin/env python3
"""EXP-M63 #269: does the image-ignoring result survive OPEN-ENDED generation?

Every MIMIC number to date is a forced binary readout: two candidate answer tokens, argmax over
their logits. That is the right instrument for a logit lens, but it is also the strongest possible
version of the claim's weakest point. A reviewer can say the 98.62% image-ignoring rate is an
artifact of collapsing the model's output to one of two tokens, and that a model free to generate
would visibly change what it says when the image changes. This runs that test.

Same 3199-pair cohort, same concordant/discordant swap, but the model generates freely and the
generation is scored by a rule list committed in this file BEFORE any output is read.

WHY A RULE LIST AND NOT A JUDGE MODEL. A judge is another model with its own text-dominance
failure mode, and using one here would make the headline number depend on an unvalidated
instrument. The rules below are deliberately crude and auditable: token overlap, negation
detection, and a finding-term lexicon. Their crudeness is the point, since every borderline case is
counted in an explicit ``unscorable`` bucket rather than silently resolved. A run whose unscorable
fraction is large is reporting that the rules did not fit, which is a usable result.

THE TOKEN-LEVEL FLOOR. The rules can only see what changed in the SURFACE text. A model could
restate the same finding in different words and be scored as changed. So the primary statistic is
paired with a token-level floor: the fraction of cases where the two generations are literally
identical strings. Identical strings cannot hide a semantic change, so that floor is a
rules-independent lower bound on the image-ignoring rate under free generation. If the floor alone
is high, the binary-readout result stands regardless of how the rules perform.

PHI. Generated text can echo MIMIC report content verbatim, which is PHI. Generations are written
only under WORK (outside the repo) with a 0600 mode, and only aggregate counts ever reach the
committed output file. No generated string, dicom id or study id is written into the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Pair

# PRE-REGISTERED SCORING RULES, committed before any generation is read. Do not tune to output.
#
# The 14 CheXpert finding terms plus the surface forms MedGemma actually uses for them. A
# generation "mentions" a finding if any of its terms appears as a whole word.
FINDING_TERMS: dict[str, tuple[str, ...]] = {
    "atelectasis": ("atelectasis", "atelectatic", "collapse"),
    "cardiomegaly": ("cardiomegaly", "enlarged heart", "cardiac enlargement"),
    "consolidation": ("consolidation", "consolidative"),
    "edema": ("edema", "oedema"),
    "enlarged_cardiomediastinum": ("enlarged cardiomediastinum", "mediastinal widening",
                                   "widened mediastinum"),
    "fracture": ("fracture", "fractured"),
    "lung_lesion": ("lesion", "nodule", "mass"),
    "lung_opacity": ("opacity", "opacities", "opacification"),
    "no_finding": ("no acute", "unremarkable", "normal", "no evidence"),
    "pleural_effusion": ("effusion", "effusions"),
    "pleural_other": ("pleural thickening", "pleural plaque", "pleural abnormality"),
    "pneumonia": ("pneumonia", "infectious", "infection"),
    "pneumothorax": ("pneumothorax", "pneumothoraces"),
    "support_devices": ("catheter", "tube", "line", "pacemaker", "device", "picc",
                        "sternotomy wire"),
}

# Negation cues. A finding term preceded within this many words by one of these is a DENIAL of the
# finding, not an assertion of it. Radiology prose is dense with negation ("no pneumothorax"), so a
# rule that ignored it would score a denial and an assertion as the same mention.
NEGATION_CUES: tuple[str, ...] = (
    "no", "without", "absent", "negative for", "free of", "resolved", "not",
    "unremarkable for", "no evidence of", "rules out", "ruled out",
)
NEGATION_WINDOW = 4  # words

# A generation shorter than this has no scorable content and goes to `unscorable`.
MIN_TOKENS_FOR_SCORING = 3

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")
_WORD_RE = re.compile(r"[a-z]+")


def subject_of(pair: Pair) -> str:
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def words_of(text: str) -> list[str]:
    return _WORD_RE.findall(str(text).lower())


def mentions(text: str, finding: str) -> tuple[bool, bool]:
    """Return ``(asserted, denied)`` for one finding in one generation.

    Both can be False (not mentioned). Both can be True when a generation asserts a finding in one
    clause and denies it in another, which is real in radiology prose ("no pneumothorax; small
    left effusion") and is why this returns two independent flags rather than a tri-state.
    """
    lowered = str(text).lower()
    words = words_of(lowered)
    asserted = denied = False
    for term in FINDING_TERMS[finding]:
        term_words = words_of(term)
        if not term_words:
            continue
        for i in range(len(words) - len(term_words) + 1):
            if words[i:i + len(term_words)] != term_words:
                continue
            window_words = words[max(0, i - NEGATION_WINDOW):i]
            window = " ".join(window_words)
            # Single-word cues match a WHOLE token, multi-word cues match as a phrase. A plain
            # substring test for the single-word cues would fire "no" inside "nodule" and "not"
            # inside "notable", turning assertions into denials.
            negated = any(
                (cue in window_words) if " " not in cue else (cue in window)
                for cue in NEGATION_CUES
            )
            if negated:
                denied = True
            else:
                asserted = True
    return asserted, denied


def finding_vector(text: str) -> dict[str, int]:
    """+1 asserted, -1 denied, 0 not mentioned, per finding. The scorable summary of a generation."""
    out = {}
    for finding in FINDING_TERMS:
        asserted, denied = mentions(text, finding)
        # An assertion wins a within-generation conflict: a mention of a present finding is the
        # clinically consequential half, and scoring it as 0 would erase it.
        out[finding] = 1 if asserted else (-1 if denied else 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True,
                    help="aggregate JSON. Contains counts only, never generated text.")
    ap.add_argument("--generations-out", type=Path, default=None,
                    help="optional raw generations, MUST be under WORK and never in the repo")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cohort-sha256", default=None,
                    help="sha256 of the PARENT cohort file when --pairs is a slice of it. A slice "
                         "hashes only itself, so this is what lets two halves be checked as coming "
                         "from one cohort before their counts are pooled.")
    ap.add_argument("--slice", default=None,
                    help="slice label, e.g. 0of2. Recorded so a partial result is never mistaken "
                         "for the full cohort.")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    if args.generations_out is not None:
        target = args.generations_out.resolve()
        if repo in target.parents or target == repo:
            raise SystemExit(
                f"refusing to write generations inside the repo ({target}). MIMIC report text is "
                f"PHI and generations can echo it verbatim; pass a path under WORK."
            )

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if args.limit:
        pairs = pairs[: args.limit]

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    print(f"=== EXP-M63 #269 open-ended grounding: {len(pairs)} pairs, "
          f"max_new_tokens={args.max_new_tokens} ===", flush=True)

    def generate(pair: Pair, image_id: str) -> str:
        image = default_image_loader(image_id)
        inputs = processor.apply_chat_template(
            messages_for(image, question_for(pair)), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        if "pixel_values" not in inputs:
            raise ValueError("no pixel_values; open-ended generation must still send the image")
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        prompt_len = int(moved["input_ids"].shape[-1])
        with torch.inference_mode():
            # Greedy, do_sample=False. Sampling would make the change rate depend on temperature
            # and turn a decoding knob into part of the headline number.
            out = model.generate(**moved, max_new_tokens=args.max_new_tokens, do_sample=False)
        return processor.decode(out[0][prompt_len:], skip_special_tokens=True).strip()

    records = []
    identical = 0
    changed_any = 0
    unscorable = 0
    per_finding_flips = {f: 0 for f in FINDING_TERMS}
    for i, pair in enumerate(pairs):
        con_text = generate(pair, pair.concordant_image_id)
        dis_text = generate(pair, pair.discordant_image_id)

        is_identical = con_text.strip() == dis_text.strip()
        identical += int(is_identical)

        con_words, dis_words = words_of(con_text), words_of(dis_text)
        too_short = min(len(con_words), len(dis_words)) < MIN_TOKENS_FOR_SCORING
        if too_short:
            unscorable += 1

        con_vec, dis_vec = finding_vector(con_text), finding_vector(dis_text)
        flipped = [f for f in FINDING_TERMS if con_vec[f] != dis_vec[f]]
        if not too_short:
            for f in flipped:
                per_finding_flips[f] += 1
            if flipped:
                changed_any += 1

        # Jaccard on word sets: a coarse surface-similarity number that does not depend on the
        # finding lexicon at all, so it is a second rules-independent read on the same question.
        union = set(con_words) | set(dis_words)
        jaccard = len(set(con_words) & set(dis_words)) / len(union) if union else 1.0

        records.append({
            "case_id": pair.case_id,
            "subject": subject_of(pair),
            "identical": is_identical,
            "unscorable": too_short,
            "n_findings_flipped": len(flipped) if not too_short else None,
            "findings_flipped": flipped if not too_short else None,
            "jaccard": jaccard,
            "n_words_concordant": len(con_words),
            "n_words_discordant": len(dis_words),
            # Text is kept in memory only for the optional WORK-only dump below.
            "_concordant_text": con_text,
            "_discordant_text": dis_text,
        })
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pairs)} identical={identical} changed={changed_any} "
                  f"unscorable={unscorable}", flush=True)

    n = len(records)
    scorable = [r for r in records if not r["unscorable"]]
    subjects = np.array([r["subject"] for r in records], dtype=object)
    uniq = np.unique(subjects)
    rng = np.random.default_rng(args.seed)

    def cluster_ci(values: np.ndarray, groups: np.ndarray) -> list[float]:
        """Patient-clustered bootstrap. 3199 pairs come from 293 patients, so a case-level
        interval would look far tighter than the data supports."""
        by = {g: values[groups == g] for g in np.unique(groups)}
        keys = np.unique(groups)
        stats = np.array([
            np.concatenate([by[g] for g in rng.choice(keys, size=len(keys), replace=True)]).mean()
            for _ in range(args.n_boot)
        ])
        return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]

    ident = np.array([r["identical"] for r in records], dtype=float)
    jac = np.array([r["jaccard"] for r in records], dtype=float)
    result = {
        "issue": "#269",
        "experiment": "EXP-M63 open-ended generation grounding",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256(args.pairs),
        # Set when --pairs is a slice: the slice's own hash cannot establish which cohort it came
        # from, and pooling two halves from different cohorts would be undetectable without this.
        "cohort_sha256": args.cohort_sha256,
        "slice": args.slice,
        "is_partial": args.slice is not None,
        "model": args.model,
        "revision": args.revision,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy, do_sample=False",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "n_cases": n,
        "n_patients": int(len(uniq)),
        "rules_preregistered": {
            "finding_terms": {k: list(v) for k, v in FINDING_TERMS.items()},
            "negation_cues": list(NEGATION_CUES),
            "negation_window": NEGATION_WINDOW,
            "min_tokens_for_scoring": MIN_TOKENS_FOR_SCORING,
        },
        # THE FLOOR. Identical strings cannot hide a semantic change, so this is a
        # rules-independent lower bound on the image-ignoring rate under free generation. Quote
        # this alongside the rules-based rate, never instead of it.
        "identical_string_rate": float(ident.mean()),
        "identical_string_rate_ci95": cluster_ci(ident, subjects),
        "n_identical": int(ident.sum()),
        "mean_jaccard": float(jac.mean()),
        "mean_jaccard_ci95": cluster_ci(jac, subjects),
        "n_unscorable": int(unscorable),
        "unscorable_rate": unscorable / n if n else None,
        "n_scorable": len(scorable),
        "rules_any_finding_changed_rate": (changed_any / len(scorable)) if scorable else None,
        "rules_ignoring_rate": (1.0 - changed_any / len(scorable)) if scorable else None,
        "per_finding_flip_counts": per_finding_flips,
        "binary_readout_comparison": {
            "logit_lens_ignoring_rate_test_3199": 0.9862,
            "note": (
                "the binary forced-choice rate this experiment exists to stress-test; the "
                "identical-string floor is the number to compare it against"
            ),
        },
    }
    if scorable:
        ch = np.array([bool(r["findings_flipped"]) for r in scorable], dtype=float)
        gs = np.array([r["subject"] for r in scorable], dtype=object)
        result["rules_any_finding_changed_rate_ci95"] = cluster_ci(ch, gs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"\nidentical-string floor {result['identical_string_rate']:.4f} "
          f"CI {[round(v, 4) for v in result['identical_string_rate_ci95']]}", flush=True)
    print(f"rules ignoring rate    {result['rules_ignoring_rate']} "
          f"on {result['n_scorable']} scorable ({result['n_unscorable']} unscorable)", flush=True)
    print(f"mean jaccard           {result['mean_jaccard']:.4f}", flush=True)
    print(f"DONE, wrote {args.out}", flush=True)

    if args.generations_out is not None:
        args.generations_out.parent.mkdir(parents=True, exist_ok=True)
        # 0600 and outside the repo: generated text can echo PHI report content verbatim.
        fd = os.open(args.generations_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(records, f, indent=2)
        print(f"raw generations (PHI, 0600, outside repo): {args.generations_out}", flush=True)


if __name__ == "__main__":
    main()
