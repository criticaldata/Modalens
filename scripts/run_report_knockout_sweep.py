#!/usr/bin/env python3
"""Report-token attention knockout, layer swept: at which depth does the report override the image?

THE QUESTION. On the MIMIC-CXR one-question design the model's answer barely moves when the image
is swapped while the report is held fixed (flip rate 1.4%), but it moves 7x more when the same
cases are asked without a report (10.3%). That contrast is behavioural. It says the report
suppresses image sensitivity; it says nothing about WHERE in the decoder that happens, or whether
there is a "where" at all. This driver is the causal version: cut the answer stream's access to the
REPORT tokens at a chosen depth and measure whether image sensitivity comes back.

READOUT. The paper's own statistic, not a projection: the flip rate BETWEEN THE TWO IMAGES, i.e.
the fraction of cases whose predicted answer differs between the concordant and the substituted
image, read off the model's own final logits restricted to {yes, no}. A restoration curve is
therefore bounded below by the report-present baseline (about 1.4%) and above by the report-absent
baseline (about 10.3%), and BOTH endpoints are measured in-run on the same subsample rather than
quoted from the paper, because an oversampled subsample has its own endpoints.

INTERVENTION. At decoder layer L, rewrite the additive attention mask so that chosen QUERY rows
cannot attend to the report's KEY columns. Two variants:

* ``single``      block at L only.
* ``cumulative``  block at every layer from L upward. This is the variant with a defined positive
                  control: at L=0 nothing downstream of the report may ever read it, so the flip
                  rate must approach the report-absent baseline. If it does not, the mask is not
                  doing what this file claims and no per-layer number here may be reported.

Two query scopes, because they answer different questions and the weaker one alone cannot support
a null:

* ``answer``  only the final answer-position query row is blocked. This is the literal "the answer
              position cannot read the report" intervention. It LEAKS: report content that reached
              the question tokens at any layer still arrives at the answer position through them.
* ``text``    every non-image position outside the blocked span is blocked. Report tokens keep
              attending to each other (so the report's own representation is not mangled), but no
              question or template position may read the report at layer L or above. This is the
              scope whose L=0 cumulative arm is a true "report never read" control.

ARMS. The intervention and its controls, all mandatory:

* ``report``          the full report token span. The measurement. Measured at 42 to 113 tokens on
                      the real test prompts.
* ``image_matched``   k contiguous IMAGE tokens at a seeded random offset, k = THIS case's report
                      span size. Control (a) in its only form the prompt actually admits: the same
                      number of contiguous keys, cut from the other modality, at the same layers.
* ``text_all``        every non-report, non-image text token except BOS and the answer position
                      (measured: 24 to 28 tokens, essentially the question plus template glue).
                      The complementary TEXT control.
* ``report_matched``  the SAME number of contiguous report tokens as ``text_all`` has, at a seeded
                      random offset. Exactly magnitude matched to ``text_all``, so the pair
                      ``report_matched`` vs ``text_all`` isolates report-ness from block size.
* ``image``           the full 256-token image span. Control (b), the complementary curve.
* ``noop``            nothing masked, through the identical hook path. Must be bit-identical to the
                      unhooked baseline or nothing else in the file is attributable.

WHY MAGNITUDE MATCHING RUNS THIS WAY. The literal control the design asks for, "an equal number of
contiguous NON-report text tokens", does not exist: measured on the real prompts the report is 42 to
113 tokens while the entire non-report, non-image text is 24 to 28. Rather than pretend otherwise,
matching is done in both directions and both are reported: the report arm is matched DOWN to the
available text (``report_matched`` vs ``text_all``), and the full report arm is matched against an
equally sized contiguous block of the other modality (``report`` vs ``image_matched``).

WHY EAGER. Under SDPA transformers passes ``attention_mask=None`` and builds its own causal mask
internally, so the hook has nothing to rewrite and silently reports a flat curve that reads exactly
like a null. Pinned to eager; the hook raises on a None mask. (Inherited verbatim from
``run_attention_knockout_sweep.py``, whose ``KnockoutHook`` this file reuses rather than reimplements.)

BATCHING. The concordant and substituted prompts of one case are token-identical (same report, same
question, 256 image tokens either way) and differ only in ``pixel_values``, which is asserted per
case. They are therefore run as one batch of 2, halving the number of forward calls, and the two
predictions the flip rate compares come from the same call.

PHI: no report text, dicom id or study id is written. Case ids are hashed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_attention_knockout_sweep import (  # noqa: E402
    IMAGE_TOKEN_ID,
    MM_TOKENS_PER_IMAGE,
    KnockoutHook,
    patient_of,
    patient_spread_subsample,
)
from run_frozen_protocol_stats import patient_cluster_bootstrap  # noqa: E402

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION  # noqa: E402
from modalens.schema import Condition, Pair  # noqa: E402

ARMS = ("noop", "report", "report_matched", "image_matched", "text_all", "image")
BLOCKING_ARMS = ("report", "report_matched", "image_matched", "text_all", "image")
VARIANTS = ("single", "cumulative")
QSCOPES = ("answer", "text")
_WS = re.compile(r"\s+")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_case(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def _collapse(text: str) -> str:
    return _WS.sub(" ", text).strip()


def token_char_offsets(tokenizer, ids: list[int], blank: set[int]) -> tuple[str, list[int], list[int]]:
    """Reconstruct the prompt text token by token and return per-token character spans.

    ``blank`` are positions rendered as zero-length (the image placeholders), so the image block
    cannot contribute characters that a marker search might land inside. Single-token
    ``batch_decode`` is used rather than ``convert_ids_to_tokens`` because Gemma encodes newlines
    and punctuation as byte-level pieces that only the decoder renders back to real characters, and
    the markers this function searches for contain newlines.
    """
    pieces = tokenizer.batch_decode([[i] for i in ids])
    starts, ends, buf = [], [], []
    pos = 0
    for i, piece in enumerate(pieces):
        text = "" if i in blank else piece
        starts.append(pos)
        pos += len(text)
        ends.append(pos)
        buf.append(text)
    return "".join(buf), starts, ends


def report_token_span(
    tokenizer, ids: list[int], image_positions: np.ndarray, report_text: str
) -> np.ndarray:
    """Positions of the report's own tokens, located by its delimiters and then VERIFIED.

    The span is taken strictly between the ``Report:`` marker and the LAST ``Question:`` marker, so
    neither delimiter, the question, nor the template is blocked. Verification is not optional: the
    decoded span, whitespace collapsed, must equal the pair's report, whitespace collapsed. A
    knockout of the wrong columns would still produce a smooth, plausible depth curve, so a
    mislocated span has to be fatal rather than logged.
    """
    blank = set(int(p) for p in image_positions)
    full, starts, ends = token_char_offsets(tokenizer, ids, blank)
    open_marker = full.find("Report:")
    close_marker = full.rfind("Question:")
    if open_marker < 0 or close_marker < 0 or close_marker <= open_marker:
        raise RuntimeError(
            f"could not delimit the report: Report: at {open_marker}, Question: at {close_marker}"
        )
    lo = open_marker + len("Report:")
    hi = close_marker
    span = [
        i
        for i in range(len(ids))
        if i not in blank and starts[i] >= lo and ends[i] <= hi and ends[i] > starts[i]
    ]
    # trim tokens that are pure whitespace at either edge, so the span is report content only
    while span and not full[starts[span[0]] : ends[span[0]]].strip():
        span.pop(0)
    while span and not full[starts[span[-1]] : ends[span[-1]]].strip():
        span.pop()
    if not span:
        raise RuntimeError("report span came out empty after trimming whitespace tokens")
    decoded = "".join(full[starts[i] : ends[i]] for i in span)
    if _collapse(decoded) != _collapse(report_text):
        raise RuntimeError(
            "located report span does not decode back to the pair's report. "
            f"span {len(span)} tokens, decoded {_collapse(decoded)[:120]!r} vs "
            f"report {_collapse(report_text)[:120]!r}"
        )
    arr = np.asarray(span, dtype=np.int64)
    if np.intersect1d(arr, image_positions).size:
        raise RuntimeError("report span overlaps the image token span")
    return arr


def contiguous_runs(positions: np.ndarray) -> list[np.ndarray]:
    if positions.size == 0:
        return []
    order = np.sort(positions)
    breaks = np.flatnonzero(np.diff(order) != 1) + 1
    return [r for r in np.split(order, breaks) if r.size]


def image_token_positions_row(input_ids_row, token_type_row) -> np.ndarray:
    """Same two-signal cross-check as ``run_attention_knockout_sweep.image_token_positions``,
    lifted to one row of a batch rather than a whole batch-1 input dict."""
    ids = np.asarray(input_ids_row)
    by_id = np.flatnonzero(ids == IMAGE_TOKEN_ID)
    if token_type_row is not None:
        by_type = np.flatnonzero(np.asarray(token_type_row) == 1)
        if not np.array_equal(by_id, by_type):
            raise RuntimeError(
                f"image token signals disagree: {len(by_id)} by input_ids vs {len(by_type)} "
                f"by token_type_ids; masking the wrong columns would still look plausible"
            )
    if len(by_id) != MM_TOKENS_PER_IMAGE:
        raise RuntimeError(f"expected {MM_TOKENS_PER_IMAGE} image tokens, found {len(by_id)}")
    return by_id


def stratified_subsample(pairs: list[Pair], limit: int, seed: int, decisive_share: float):
    """Patient-spread subsample that OVERSAMPLES the cases an override can be observed on.

    A case whose asked-finding label is the SAME under both images cannot show an image-driven flip
    no matter what the intervention does, so a uniform subsample spends most of its budget on cases
    that are uninformative for this question. The decisive stratum is ``answer != discordant_answer``
    (2,321 of 3,199 on the test pairs file). Within each stratum the existing round-robin
    across-patients rule is reused unchanged, so the patient-clustered bootstrap still resamples the
    full patient set rather than a head-of-file slice.

    "Cases that flip without the report" cannot be used as a stratum because that is only knowable
    after the report-absent baseline has been run; it is measured in-run instead and reported.
    """
    decisive = [p for p in pairs if p.discordant_answer is not None and p.discordant_answer != p.answer]
    rest = [p for p in pairs if not (p.discordant_answer is not None and p.discordant_answer != p.answer)]
    if not limit or limit >= len(pairs):
        return list(pairs), {"n_decisive": len(decisive), "n_other": len(rest), "rule": "full cohort"}
    n_dec = min(len(decisive), int(round(limit * decisive_share)))
    n_rest = min(len(rest), limit - n_dec)
    n_dec = min(len(decisive), limit - n_rest)
    picked = patient_spread_subsample(decisive, n_dec, seed=seed) + patient_spread_subsample(
        rest, n_rest, seed=seed + 1
    )
    index = {id(p): i for i, p in enumerate(pairs)}
    picked.sort(key=lambda p: index[id(p)])
    return picked, {
        "n_decisive": n_dec,
        "n_other": n_rest,
        "decisive_share_requested": decisive_share,
        "rule": (
            "two strata (asked-finding label changes between the two images vs not), each "
            "subsampled by the round-robin-across-patients rule reused from "
            "run_attention_knockout_sweep.patient_spread_subsample"
        ),
    }


def parse_layers(text: str, n_layers: int) -> list[int]:
    """``a:b:step`` is a slice, a comma list is a LIST, and the two never overlap.

    The inherited parser in ``run_attention_knockout_sweep`` normalises ``:`` to ``,`` first and
    then treats ANY three comma-separated integers as a slice, so the perfectly ordinary layer list
    ``0,30,61`` silently becomes ``range(0, 30, 61)`` and one layer is swept instead of three. Caught
    on this experiment's own 5-case smoke, where the run reported 20 sweep rows instead of 60 and
    every row said ``L00``. A three-element list is the natural thing to type for a spot check, so
    the ambiguity is removed rather than documented.
    """
    if not text:
        return list(range(n_layers))
    if ":" in text:
        parts = [t.strip() for t in text.split(":")]
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            raise ValueError(f"a slice must be a:b:step with three integers, got {text!r}")
        a, b, step = (int(p) for p in parts)
        return list(range(a, min(b, n_layers), step))
    return [int(t) for t in text.split(",") if t.strip()]


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--qscopes", nargs="+", default=list(QSCOPES), choices=list(QSCOPES))
    ap.add_argument("--conditions", default="",
                    help="explicit arm:variant:qscope triples, comma separated, overriding the "
                         "cross product of --arms/--variants/--qscopes")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import (
        default_image_loader,
        messages_for,
        prompt_context_for,
        question_for,
    )

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, strata = stratified_subsample(all_pairs, args.limit, args.seed, args.decisive_share)
    n_patients_total = len({patient_of(p) for p in all_pairs})
    n_patients_used = len({patient_of(p) for p in pairs})
    print(
        f"cohort: {len(pairs)}/{len(all_pairs)} cases, {n_patients_used}/{n_patients_total} "
        f"patients, strata={strata}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        device_map=args.device_map,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device
    if device.type != "cuda":
        raise SystemExit(
            f"model landed on {device}, not cuda. A 27B on CPU runs for hours and produces the "
            f"same numbers far too late to be useful; pass --device-map cuda."
        )
    impl = getattr(model.config, "_attn_implementation", None)
    if impl != "eager":
        raise SystemExit(f"attention implementation is {impl!r}, not 'eager'")

    from modalens.lens import TunedLensReadout

    decoder = TunedLensReadout.unwrap_text_decoder(model)  # noqa: SLF001
    decoder_core = getattr(decoder, "model", decoder)
    layer_modules = decoder_core.layers
    n_layers = len(layer_modules)
    layer_types = list(getattr(model.config.text_config, "layer_types", []) or [])
    sliding_window = getattr(model.config.text_config, "sliding_window", None)

    swept = parse_layers(args.layers, n_layers)
    bad = [layer for layer in swept if not 0 <= layer < n_layers]
    if bad:
        raise SystemExit(f"layers out of range for a {n_layers}-layer model: {bad}")

    hooks = [KnockoutHook(i) for i in range(n_layers)]
    handles = [
        layer_modules[i].self_attn.register_forward_pre_hook(hooks[i], with_kwargs=True)
        for i in range(n_layers)
    ]

    def clear() -> None:
        for h in hooks:
            h.enabled = False
            h.key_positions = None
            h.query_positions = None

    def to_device(inputs):
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        return moved

    def load_images(pair: Pair):
        """Decode this case's two radiographs ONCE, concurrently.

        MIMIC-CXR-JPG files are multi-megabyte full-resolution radiographs and Pillow's decode is
        the single most expensive step in preparation: measured at about 6.7 s per case when the
        report-present and report-absent renders each loaded their own copies, against 0.66 s of
        GPU time for the same case's two baseline passes. Decoding once per case and handing the
        same PIL objects to both renders removes half of that, and the two decodes run in parallel
        because Pillow releases the GIL. Preparation is paid once per SHARD, so on a 16-shard sweep
        this is hours of otherwise idle GPU.
        """
        from concurrent.futures import ThreadPoolExecutor

        paths = [pair.image_for(c) for c in (Condition.CONCORDANT, Condition.DISCORDANT)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(default_image_loader, paths))

    def render(pair: Pair, drop_report: bool, images=None):
        """Batch of 2: the concordant and the substituted image under one identical text."""
        text = f"Question: {pair.question}" if drop_report else question_for(pair)
        if images is None:
            images = load_images(pair)
        singles = []
        for image in images:
            singles.append(
                processor.apply_chat_template(
                    messages_for(image, text),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            )
        if not torch.equal(singles[0]["input_ids"], singles[1]["input_ids"]):
            return None
        if torch.equal(singles[0]["pixel_values"], singles[1]["pixel_values"]):
            return None
        batched = {}
        for key, value in singles[0].items():
            other = singles[1][key]
            batched[key] = (
                torch.cat([value, other], dim=0) if torch.is_tensor(value) else value
            )
        return batched

    def predict(inputs) -> tuple[list[str], np.ndarray]:
        with torch.inference_mode():
            out = model(**to_device(inputs), use_cache=False, return_dict=True, logits_to_keep=1)
        rows = out.logits[:, -1, :][:, answer_ids].float()
        preds = [args.answers[int(i)] for i in rows.argmax(dim=-1).tolist()]
        return preds, rows.detach().cpu().numpy()

    # ---------------------------------------------------------------- per-case preparation
    rng = np.random.default_rng(args.seed)
    prepared = []
    n_skipped = 0
    clear()
    t0 = time.time()
    for i, pair in enumerate(pairs):
        images = load_images(pair)
        present = render(pair, drop_report=False, images=images)
        if present is None:
            n_skipped += 1
            continue
        ids = present["input_ids"][0].numpy()
        seq_len = int(ids.shape[0])
        if sliding_window and seq_len > sliding_window:
            raise RuntimeError(
                f"{_hash_case(pair.case_id)} is {seq_len} tokens, past the "
                f"{sliding_window}-token sliding window, so sliding layers would truncate"
            )
        tt = present["token_type_ids"][0].numpy() if "token_type_ids" in present else None
        img_pos = image_token_positions_row(ids, tt)
        rep_pos = report_token_span(tokenizer, [int(x) for x in ids], img_pos, pair.report)
        answer_pos = seq_len - 1
        blocked = set(int(p) for p in img_pos) | set(int(p) for p in rep_pos)
        other_text = np.asarray(
            [p for p in range(1, seq_len - 1) if p not in blocked], dtype=np.int64
        )
        if other_text.size == 0 or rep_pos.size == 0:
            n_skipped += 1
            continue
        # report_matched: as many contiguous report tokens as the whole non-report text has.
        k_text = int(other_text.size)
        rep_start = int(rng.integers(0, max(1, rep_pos.size - k_text + 1)))
        report_matched = rep_pos[rep_start : rep_start + min(k_text, rep_pos.size)]
        # image_matched: as many contiguous image tokens as THIS case's report span has.
        k_rep = int(min(rep_pos.size, img_pos.size))
        img_start = int(rng.integers(0, img_pos.size - k_rep + 1))
        image_matched = img_pos[img_start : img_start + k_rep]

        preds_present, logits_present = predict(present)
        absent = render(pair, drop_report=True, images=images)
        preds_absent = None
        if absent is not None:
            preds_absent, _ = predict(absent)

        prepared.append(
            {
                "pair": pair,
                "inputs": present,
                "seq_len": seq_len,
                "answer_pos": answer_pos,
                "spans": {
                    "report": rep_pos,
                    "report_matched": report_matched,
                    "image_matched": image_matched,
                    "text_all": other_text,
                    "image": img_pos,
                },
                "baseline_preds": preds_present,
                "baseline_logits": logits_present,
                "absent_preds": preds_absent,
                "decisive": bool(
                    pair.discordant_answer is not None and pair.discordant_answer != pair.answer
                ),
            }
        )
        if (i + 1) % 25 == 0:
            print(
                f"  prepared {i + 1}/{len(pairs)} ({time.time() - t0:.0f}s elapsed)", flush=True
            )
    if not prepared:
        raise SystemExit("no usable cases")
    if any(h.saw_none_mask for h in hooks):
        raise SystemExit("a hook saw attention_mask=None during baseline; refusing to continue")
    print(
        f"prepared {len(prepared)} cases ({n_skipped} skipped) in {time.time() - t0:.0f}s",
        flush=True,
    )

    patients = np.asarray([patient_of(item["pair"]) for item in prepared], dtype=object)
    decisive_mask = np.asarray([item["decisive"] for item in prepared], dtype=bool)

    def _mean(arr: np.ndarray) -> float | None:
        return float(arr.mean()) if arr.size else None

    def summarise(flips: np.ndarray, agree_c: np.ndarray, agree_d: np.ndarray) -> dict:
        point, ci = patient_cluster_bootstrap(_mean, patients, args.n_boot, args.seed, flips)
        row = {
            "flip_rate": point,
            "flip_rate_ci95": ci,
            "n_cases": int(flips.size),
            "n_flipped": int(flips.sum()),
            "agreement_report_label_concordant": float(agree_c.mean()),
            "agreement_report_label_substituted": float(agree_d.mean()),
        }
        if decisive_mask.any():
            dpoint, dci = patient_cluster_bootstrap(
                _mean, patients[decisive_mask], args.n_boot, args.seed, flips[decisive_mask]
            )
            row["flip_rate_decisive"] = dpoint
            row["flip_rate_decisive_ci95"] = dci
            row["n_decisive"] = int(decisive_mask.sum())
        return row

    def flips_from(preds: list[list[str]]) -> np.ndarray:
        return np.asarray([float(p[0] != p[1]) for p in preds])

    def agreement(preds: list[list[str]], side: int) -> np.ndarray:
        return np.asarray(
            [
                float(p[side] == item["pair"].answer)
                for p, item in zip(preds, prepared, strict=True)
            ]
        )

    baseline_present = [item["baseline_preds"] for item in prepared]
    baselines = {
        "report_present": summarise(
            flips_from(baseline_present),
            agreement(baseline_present, 0),
            agreement(baseline_present, 1),
        )
    }
    have_absent = [item for item in prepared if item["absent_preds"] is not None]
    if len(have_absent) == len(prepared):
        baseline_absent = [item["absent_preds"] for item in prepared]
        baselines["report_absent"] = summarise(
            flips_from(baseline_absent),
            agreement(baseline_absent, 0),
            agreement(baseline_absent, 1),
        )
    print(
        f"BASELINE report_present flip={baselines['report_present']['flip_rate']:.4f} "
        f"{baselines['report_present']['flip_rate_ci95']}",
        flush=True,
    )
    if "report_absent" in baselines:
        print(
            f"BASELINE report_absent  flip={baselines['report_absent']['flip_rate']:.4f} "
            f"{baselines['report_absent']['flip_rate_ci95']}",
            flush=True,
        )

    # ---------------------------------------------------------------- conditions
    if args.conditions:
        conditions = []
        for triple in args.conditions.split(","):
            arm, variant, qscope = triple.strip().split(":")
            conditions.append((arm, variant, qscope))
    else:
        conditions = [
            (arm, variant, qscope)
            for arm in args.arms
            if arm != "noop"
            for variant in args.variants
            for qscope in args.qscopes
        ]

    def apply_block(item, arm: str, variant: str, qscope: str, layer: int) -> None:
        keys = item["spans"][arm]
        if qscope == "answer":
            queries = np.asarray([item["answer_pos"]], dtype=np.int64)
        else:
            queries = np.setdiff1d(
                np.setdiff1d(np.arange(item["seq_len"]), item["spans"]["image"]), keys
            )
        targets = [layer] if variant == "single" else list(range(layer, n_layers))
        for li in targets:
            hooks[li].enabled = True
            hooks[li].key_positions = keys
            hooks[li].query_positions = queries

    sweep = []
    per_case_flips: dict[str, str] = {}

    # CONTROL: no-op through the identical hook path.
    if "noop" in args.arms:
        clear()
        identical = 0
        preds_noop = []
        for item in prepared:
            preds, logits = predict(item["inputs"])
            preds_noop.append(preds)
            identical += int(np.array_equal(logits, item["baseline_logits"]))
        rate = identical / len(prepared)
        print(f"noop: identical_logit_rate={rate:.4f}", flush=True)
        if rate != 1.0:
            raise SystemExit(
                f"no-op control is not bit-identical to baseline (identical_logit_rate={rate}). "
                f"The hook path perturbs the forward pass with nothing masked, so no knockout "
                f"number from this run is attributable to the knockout. Refusing to write."
            )
        baselines["noop"] = {"identical_logit_rate": rate}

    total = len(conditions) * len(swept)
    done = 0
    t0 = time.time()
    for arm, variant, qscope in conditions:
        for layer in swept:
            preds_all = []
            identical = 0
            for item in prepared:
                clear()
                apply_block(item, arm, variant, qscope, layer)
                preds, logits = predict(item["inputs"])
                preds_all.append(preds)
                identical += int(np.array_equal(logits, item["baseline_logits"]))
            clear()
            flips = flips_from(preds_all)
            row = summarise(flips, agreement(preds_all, 0), agreement(preds_all, 1))
            row.update(
                {
                    "arm": arm,
                    "variant": variant,
                    "query_scope": qscope,
                    "layer": layer,
                    "layer_type": layer_types[layer] if layer_types else None,
                    "identical_logit_rate": identical / len(prepared),
                }
            )
            sweep.append(row)
            per_case_flips[f"{arm}:{variant}:{qscope}:{layer}"] = "".join(
                str(int(f)) for f in flips
            )
            done += 1
            eta = (time.time() - t0) / done * (total - done)
            print(
                f"[{done}/{total}] {arm:14s} {variant:10s} q={qscope:6s} L{layer:02d} "
                f"flip={row['flip_rate']:.4f} {row['flip_rate_ci95']} "
                f"id_logits={row['identical_logit_rate']:.3f} eta={eta / 60:.0f}m",
                flush=True,
            )

    for handle in handles:
        handle.remove()

    # ---------------------------------------------------------------- verdict
    present_rate = baselines["report_present"]["flip_rate"]
    absent_rate = baselines.get("report_absent", {}).get("flip_rate")
    by_key = {(r["arm"], r["variant"], r["query_scope"], r["layer"]): r for r in sweep}

    # INSTRUMENT CHECK, not a result. The cumulative report knockout at layer 0 under the text
    # query scope means no non-report position may read the report at ANY layer, so the run should
    # behave like the report-absent run: its flip rate should approach the report-absent baseline
    # and its agreement with the report-derived label should fall away from the report-present
    # baseline. If neither moves, the mask is not reaching report keys and every report row in the
    # sweep is an artefact rather than a null. Reported rather than asserted, because 0 may not be
    # on a sharded task's layer grid.
    instrument = None
    floor = by_key.get(("report", "cumulative", "text", 0))
    if floor is not None:
        instrument = {
            "point": "report / cumulative / text / L0 (no non-report position may read the report "
                     "at any layer)",
            "flip_rate": floor["flip_rate"],
            "flip_rate_ci95": floor["flip_rate_ci95"],
            "report_present_baseline": present_rate,
            "report_absent_baseline": absent_rate,
            "agreement_report_label_concordant": floor["agreement_report_label_concordant"],
            "baseline_agreement_report_label_concordant": baselines["report_present"][
                "agreement_report_label_concordant"
            ],
            "absent_agreement_report_label_concordant": baselines.get("report_absent", {}).get(
                "agreement_report_label_concordant"
            ),
            "identical_logit_rate": floor["identical_logit_rate"],
        }
        print(f"INSTRUMENT CHECK: {json.dumps(instrument)}", flush=True)

    def restoration(rate: float) -> float | None:
        if absent_rate is None or absent_rate <= present_rate:
            return None
        return (rate - present_rate) / (absent_rate - present_rate)

    for row in sweep:
        row["restoration_fraction"] = restoration(row["flip_rate"])

    # A point counts as separating only if the report arm's interval clears BOTH the
    # report-present baseline and the magnitude-matched control's interval. One or the other is
    # not enough: clearing only the baseline is consistent with "any mask raises the flip rate",
    # and clearing only the control is consistent with "nothing moved at all".
    separated = []
    pairings = {"report": "image_matched", "report_matched": "text_all"}
    for row in sweep:
        control_arm = pairings.get(row["arm"])
        if control_arm is None:
            continue
        ctrl = by_key.get((control_arm, row["variant"], row["query_scope"], row["layer"]))
        lo = row["flip_rate_ci95"][0]
        if lo > present_rate and ctrl is not None and lo > ctrl["flip_rate_ci95"][1]:
            separated.append(
                {
                    "arm": row["arm"],
                    "control_arm": control_arm,
                    "layer": row["layer"],
                    "variant": row["variant"],
                    "query_scope": row["query_scope"],
                    "flip_rate": row["flip_rate"],
                    "flip_rate_ci95": row["flip_rate_ci95"],
                    "control_flip_rate": ctrl["flip_rate"],
                    "control_flip_rate_ci95": ctrl["flip_rate_ci95"],
                    "restoration_fraction": row["restoration_fraction"],
                }
            )
    if separated:
        best = max(separated, key=lambda r: r["flip_rate"])
        verdict = (
            f"report knockout separates from BOTH the report-present baseline and its "
            f"magnitude-matched control at {len(separated)} swept point(s); the largest is "
            f"{best['arm']}/{best['variant']}/{best['query_scope']} at L{best['layer']}, flip "
            f"{best['flip_rate']:.4f} {best['flip_rate_ci95']} against baseline "
            f"{present_rate:.4f} and control {best['control_arm']} {best['control_flip_rate']:.4f} "
            f"{best['control_flip_rate_ci95']}"
        )
    else:
        verdict = (
            f"NO swept point shows a report knockout separating from both the report-present "
            f"baseline ({present_rate:.4f}) and its magnitude-matched control. On this grid there "
            f"is no depth at which cutting the answer stream's access to the report restores image "
            f"sensitivity beyond what an equally sized block of other tokens does."
        )
    print(f"VERDICT: {verdict}", flush=True)

    span_sizes = {
        arm: [int(item["spans"][arm].size) for item in prepared] for arm in BLOCKING_ARMS
    }
    out = {
        "experiment": "report-token attention knockout, layer swept (MIMIC-CXR one-question design)",
        "question": "at which depth does the report override the image, if any",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256_file(args.pairs),
        "n_cases": len(prepared),
        "n_cases_available": len(all_pairs),
        "n_skipped": n_skipped,
        "n_patients": n_patients_used,
        "n_patients_available": n_patients_total,
        "strata": strata,
        "condition": "report present, both image sides (concordant and substituted)",
        "readout": (
            "the model's own final-logit argmax over {yes, no}; flip rate is the fraction of cases "
            "whose prediction differs between the two images, never a lens projection"
        ),
        "model": args.model,
        "revision": args.revision,
        "attn_implementation": impl,
        "device": str(device),
        "n_layers": n_layers,
        "layers_swept": swept,
        "layer_types": layer_types,
        "sliding_window": sliding_window,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "conditions": [
            {"arm": a, "variant": v, "query_scope": q} for a, v, q in conditions
        ],
        "span_sizes": {
            arm: {
                "median": float(np.median(sizes)),
                "min": int(min(sizes)),
                "max": int(max(sizes)),
            }
            for arm, sizes in span_sizes.items()
        },
        "magnitude_matching_note": (
            "an equal-size contiguous NON-report text span does not exist: measured on the real "
            "prompts the report is 42 to 113 tokens while the whole non-report, non-image text is "
            "24 to 28. Matching therefore runs in both directions and both are reported. "
            "report_matched blocks exactly as many contiguous report tokens as text_all has, so "
            "that pair isolates report-ness from block size; image_matched blocks exactly as many "
            "contiguous image tokens as this case's report span has, so the full report arm has an "
            "equally sized control cut from the other modality."
        ),
        "baselines": baselines,
        "instrument_check": instrument,
        "baseline_report_present_flip_rate": present_rate,
        "baseline_report_absent_flip_rate": absent_rate,
        "sweep": sweep,
        "separating_points": separated,
        "verdict": verdict,
        "case_ids_hashed": [_hash_case(item["pair"].case_id) for item in prepared],
        "patients_hashed": [_hash_case(p) for p in patients.tolist()],
        "decisive_bits": "".join(str(int(v)) for v in decisive_mask),
        "per_case_flip_bits": per_case_flips,
        "phi_note": "case ids are hashed; no report text, dicom id or study id in this file",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
