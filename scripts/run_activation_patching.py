#!/usr/bin/env python3
"""EXP-M35 #90: activation patching across conditions (per-layer causal localization).

The image swap (this project's core manipulation) shows the model's ANSWER is or is not
sensitive to the image; it says nothing about WHERE that sensitivity lives in the decoder
stack. This drives the causal, standard mech-interp instrument the issue asks for: run the
model on the CONCORDANT input, and at a chosen layer L replace the decoder's residual at the
answer-token position with the residual the DISCORDANT run produced at that same layer (and
the reverse, discordant patched with concordant), then read the final answer off the patched
forward pass's own logits. Sweep L across every one of the 62 decoder layers.

METHOD: swap-and-continue activation patching, not a truncated/resumed forward pass. Each
patched prediction is a FULL fresh forward pass with a ``register_forward_hook`` on layer L
that overwrites the layer's OUTPUT hidden state at the answer position; every layer after L
runs on the substituted activation exactly as if the model itself had produced it. This
mirrors ``run_mimic_steering.py``'s ``_AddDirectionHook`` (same hook point, same position
convention) except it SETS the activation to a captured OTHER-CONDITION vector rather than
ADDING a steering direction, and ``run_attention_knockout_sweep.py``'s per-layer sweep
architecture (one hook per layer, only the swept layer's hook enabled per call, a noop
control that must be bit-identical to the unhooked baseline).

ELIGIBILITY. A patch can only be judged by whether it moved the answer toward the OTHER
condition's own baseline prediction, so only cases where the two conditions' FRESH baseline
predictions actually differ (the model is "grounded": ``pred_c != pred_d`` on these same
fresh logits, never re-derived from a stale cached readout, the same semantics as
``trajectory.label_image_ignoring`` inverted) are eligible for the flip-rate statistic.
Image-ignoring cases have nothing to distinguish a successful patch from a failed one, since
both conditions already agree.

WHY BOTH CONDITIONS NEED A FRESH FORWARD PASS, not the already-cached
``all_layer_residual`` store. Every cached ``_resid`` store keeps the CONCORDANT residual
only (see ``modalens/cache.py``'s data contract); patching needs BOTH conditions' per-layer
residuals for the SAME case, so this driver captures them itself.

WHY CAPTURE GOES THROUGH THE SAME PATCH HOOK, not ``output_hidden_states=True`` +
``answer_position_residuals``. An earlier version of this driver captured baseline residuals
via ``output_hidden_states=True`` and read them off ``hidden_states[-1]``. HF's
``capture_outputs`` decorator TIES ``hidden_states[-1]`` to ``last_hidden_state``, the
POST-final-norm output, but this driver's patch hook fires PRE-norm, on the raw decoder
layer's own output -- a different tensor at the last layer. Patching with the wrong one is
exactly what the noop control (source = the run's own captured residual) is supposed to
catch, and it did: an early version of this driver's own noop control failed at the last
swept layer with a max abs logit diff of 73.6, while earlier layers were bit-exact. The fix
is to put every hook into ``capture=True`` mode for one extra baseline pass per condition;
capture reads the identical tensor the later patch will write to, at the identical hook
point, so there is no way for the two to disagree.

TWO COMMITMENT-LAYER NUMBERS, compared per the issue's own DoD ("agreement or disagreement
stated plainly either way"):
  * trajectory-derived: ``modalens.trajectory.partition_commitment`` median over this
    cohort's cached logit-lens readout store (the existing, cheap, observational measure).
  * patch-derived: ``modalens.trajectory.commitment_layer`` (the SAME function, reused, not
    reimplemented) applied to the pooled per-layer patch flip-rate curve -- flip rate is
    already a [0,1] quantity on the identical semantic axis as trajectory divergence (high
    early = image still causally movable, low late = the answer has locked onto one
    condition's path), so the SAME default threshold (0.05) reads the same way: "the layer
    after which patching stops moving the answer."

CONTROLS. A spot-check noop patch (source = the run's OWN captured residual at that layer,
not the other condition's) at three representative layers must reproduce the exact baseline
logits; if it does not, the hook perturbs the forward pass by itself and no patched number
from this run is attributable to the intervention.

Compute: mit_preemptable h100, 48h (the issue's own compute line). Two heavier baseline
passes (``output_hidden_states=True``) plus two lighter patched passes per swept layer, per
case; see the sbatch header for the cost accounting behind the default ``--limit``.

PHI: no report text, dicom id or study id is written. Case ids (dicom ids) are hashed in the
per-case output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_frozen_protocol_stats import PROBE_FINDINGS, patient_cluster_bootstrap  # noqa: E402

from modalens.render import (  # noqa: E402,PLC2701
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    decoder_shape,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Condition, Pair  # noqa: E402
from modalens.trajectory import (  # noqa: E402
    analyze_case,
    commitment_layer,
    partition_commitment,
)

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def patient_of(pair: Pair) -> str:
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def _hash_case(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def patient_spread_subsample(pairs: list[Pair], limit: int, seed: int = 0) -> list[Pair]:
    """Round-robin across patients (identical rule to ``run_attention_knockout_sweep``'s
    helper of the same name): a head-of-file slice of a patient-grouped pairs file
    concentrates on a handful of patients and understates the patient-clustered bootstrap's
    width while the case count still looks healthy.
    """
    if not limit or limit >= len(pairs):
        return list(pairs)
    by_patient: dict[str, list[int]] = {}
    for i, pair in enumerate(pairs):
        by_patient.setdefault(patient_of(pair), []).append(i)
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
    return [pairs[i] for i in sorted(picked)]


def _free_max_memory(headroom: float = 0.75) -> dict[int, str]:
    """Per-GPU caps from ACTUAL free memory (PR #386's fix, ported here rather than
    re-derived): ``device_map="auto"`` alone sizes from each card's TOTAL memory, packing
    onto whatever another user's job already has resident on a shared box.
    """
    import torch

    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


class _PatchResidualHook:
    """Reads AND overwrites one decoder layer's OUTPUT hidden state at a fixed position --
    swap-and-continue activation patching. Every layer after this one runs on the substituted
    activation, exactly as it would on one the model itself produced.

    CAPTURE MODE (``capture=True``, ``source=None``) records the exact tensor this hook sees
    at this layer into ``captured`` and passes ``output`` through unchanged. This is what the
    baseline pass uses instead of ``output_hidden_states=True`` + ``hidden_states[-1]``: HF's
    ``capture_outputs`` decorator TIES ``hidden_states[-1]`` to ``last_hidden_state``, the
    POST-final-norm output (see ``transformers.utils.output_capturing.capture_outputs``,
    ``tie_last_hidden_states=True`` by default), which is NOT the same tensor this hook reads
    at the last decoder layer (this hook fires PRE-norm, on the raw decoder output). Patching
    with the post-norm vector at the pre-norm hook point is why the first version of this
    driver's own noop control failed at the last layer (max abs logit diff 73.6, while L0/L31
    were bit-exact) -- caught by the noop control before any patched number was reported.
    Capturing through this SAME hook eliminates the mismatch by construction: the captured
    tensor and the later patch source are read from and written to the identical hook point.

    PATCH MODE (``enabled=True``, ``source`` set) overwrites the position with ``source``.
    ``source=None`` or ``enabled=False`` and not capturing is a true no-op (returns ``output``
    untouched), the path the noop control exercises.
    """

    def __init__(self, layer_index: int):
        self.layer_index = layer_index
        self.enabled = False
        self.capture = False
        self.position = 0
        self.source = None  # torch.Tensor, shape (dim,)
        self.captured = None  # torch.Tensor, shape (dim,), set when capture=True

    def __call__(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.capture:
            self.captured = hidden[:, self.position, :].detach().clone()
        if not self.enabled or self.source is None:
            return output
        hidden[:, self.position, :] = self.source.to(dtype=hidden.dtype, device=hidden.device)
        return output


def _answer_position(attention_mask) -> int:
    valid = attention_mask[0].nonzero(as_tuple=False).reshape(-1)
    return int(valid[-1].item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/pairs"))
    ap.add_argument("--stores-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--findings", nargs="+", default=list(PROBE_FINDINGS),
                     help="finding pool to draw the patching cohort from; defaults to the "
                          "project's established 4-finding probe pool")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200,
                     help="cases spread across patients; a full-cohort sweep over all 62 "
                          "layers is not the default, see the sbatch header's cost note")
    ap.add_argument("--layers", default="",
                     help="comma/colon list or a:b:step slice of layers; default sweeps all")
    ap.add_argument("--commit-threshold", type=float, default=0.05,
                     help="reuses trajectory.commitment_layer's own default; flip rate and "
                          "TV-divergence are both [0,1] quantities, so the same threshold "
                          "reads the same way on either curve")
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import prompt_context_for

    all_pairs: list[Pair] = []
    # case_id is the SAME dicom study across EVERY finding's pairs file (the #162
    # fixed-question-per-finding design asks every question about every study, confirmed
    # directly: atelectasis and cardiomegaly share all 3199 case_ids). A dict keyed by
    # case_id would therefore collapse to whichever finding loaded last. Object identity
    # (id(pair)) is unambiguous instead, since each finding's Pair instances are constructed
    # fresh even when their case_id string repeats.
    pair_finding: dict[int, str] = {}  # id(pair) -> the ONE finding this pair was drawn under
    trajectory_stores: dict[str, Path] = {}
    for finding in args.findings:
        pairs_path = args.pairs_dir / f"mimic_{args.split}_{finding}.json"
        if not pairs_path.is_file():
            raise SystemExit(f"missing pairs file: {pairs_path}")
        finding_pairs = [Pair(**r) for r in json.loads(pairs_path.read_text())]
        all_pairs.extend(finding_pairs)
        for p in finding_pairs:
            pair_finding[id(p)] = finding
        store_path = args.stores_dir / f"perfinding_{finding}_{args.split}_n3199_{args.variant}.npz"
        if not store_path.is_file():
            raise SystemExit(f"missing readout store: {store_path}")
        trajectory_stores[finding] = store_path

    pairs = patient_spread_subsample(all_pairs, args.limit, seed=args.seed)
    n_patients_total = len({patient_of(p) for p in all_pairs})
    n_patients_used = len({patient_of(p) for p in pairs})
    print(f"cohort: {len(pairs)}/{len(all_pairs)} cases, "
          f"{n_patients_used}/{n_patients_total} patients, findings={args.findings}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        max_memory=_free_max_memory(), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device
    n_layers, _dim = decoder_shape(model)

    from modalens.lens import TunedLensReadout

    decoder = TunedLensReadout.unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    layer_modules = decoder_core.layers
    if len(layer_modules) != n_layers:
        raise SystemExit(f"decoder module count {len(layer_modules)} != config n_layers {n_layers}")

    if args.layers:
        text = args.layers.replace(":", ",")
        if text.count(",") == 2 and all(t.strip().isdigit() for t in text.split(",")):
            a, b, step = (int(t) for t in text.split(","))
            swept = list(range(a, min(b, n_layers), step))
        else:
            swept = [int(t) for t in text.split(",") if t.strip()]
    else:
        swept = list(range(n_layers))
    bad = [layer for layer in swept if not 0 <= layer < n_layers]
    if bad:
        raise SystemExit(f"layers out of range for a {n_layers}-layer model: {bad}")

    hooks = [_PatchResidualHook(i) for i in range(n_layers)]
    handles = [layer_modules[i].register_forward_hook(hooks[i]) for i in range(n_layers)]

    def clear() -> None:
        for h in hooks:
            h.enabled = False
            h.capture = False
            h.source = None
            h.captured = None

    def build_inputs(pair: Pair, condition: Condition):
        """Tokenize/preprocess on CPU; nothing here is moved to the GPU. Keeping ~300 cases'
        worth of pixel_values resident on-device (rather than the ~54-59GB 27B model alone)
        is what OOMs an h100 -- moving to device happens per forward call, in ``to_device``.
        """
        image = default_image_loader(pair.image_for(condition))
        return processor.apply_chat_template(
            messages_for(image, question_for(pair)),
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )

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

    def predict(inputs) -> tuple[str, np.ndarray]:
        with torch.inference_mode():
            out = model(**to_device(inputs), use_cache=False, return_dict=True, logits_to_keep=1)
        row = out.logits.reshape(-1, out.logits.shape[-1])[-1, answer_ids].float()
        return args.answers[int(row.argmax().item())], row.detach().cpu().numpy()

    def predict_and_capture(inputs, position: int) -> tuple[str, np.ndarray, list]:
        """One forward pass with EVERY hook in capture mode: returns the prediction plus the
        per-layer answer-position residual AT THE EXACT HOOK POINT the patch step later
        writes to, so a captured vector is always a valid patch source for its own layer by
        construction (see ``_PatchResidualHook``'s docstring for why ``output_hidden_states``
        cannot give the same guarantee at the last layer).
        """
        for h in hooks:
            h.capture = True
            h.position = position
        with torch.inference_mode():
            out = model(**to_device(inputs), use_cache=False, return_dict=True, logits_to_keep=1)
        row = out.logits.reshape(-1, out.logits.shape[-1])[-1, answer_ids].float()
        pred = args.answers[int(row.argmax().item())]
        resid = [h.captured[0].detach().cpu() for h in hooks]
        clear()
        return pred, row.detach().cpu().numpy(), resid

    print(f"=== EXP-M35 #90 activation patching: {len(pairs)} cases, {n_layers} layers, "
          f"sweep={swept[:6]}{'...' if len(swept) > 6 else ''} ===", flush=True)

    # Baseline pass per condition per case, capturing both the fresh prediction (never a
    # cached/stale readout) and the per-layer answer-position residual this driver reuses as
    # every swept layer's patch source -- one pair of capture passes per case, not one per
    # layer, and captured through the SAME hook the patch step uses (see
    # ``predict_and_capture``'s docstring).
    prepared = []
    n_skipped_seqlen = 0
    clear()
    for i, pair in enumerate(pairs):
        moved_c = build_inputs(pair, Condition.CONCORDANT)
        moved_d = build_inputs(pair, Condition.DISCORDANT)
        len_c = int(moved_c["attention_mask"].shape[1])
        len_d = int(moved_d["attention_mask"].shape[1])
        if len_c != len_d:
            # The patch is only well-defined when the SAME token position denotes "the
            # answer slot" in both sequences; a length mismatch (a truncated/corrupt image
            # render) breaks that correspondence, so the case is dropped rather than patched
            # at a position that means something different in each condition.
            n_skipped_seqlen += 1
            continue
        pos_c = _answer_position(moved_c["attention_mask"])
        pos_d = _answer_position(moved_d["attention_mask"])
        if pos_c != pos_d:
            n_skipped_seqlen += 1
            continue
        pred_c, _row_c, resid_c = predict_and_capture(moved_c, pos_c)
        pred_d, _row_d, resid_d = predict_and_capture(moved_d, pos_d)
        grounded = pred_c != pred_d
        prepared.append({
            "pair": pair, "moved_c": moved_c, "moved_d": moved_d, "position": pos_c,
            "resid_c": resid_c, "resid_d": resid_d, "pred_c": pred_c, "pred_d": pred_d,
            "grounded": grounded,
        })
        if (i + 1) % 50 == 0:
            print(f"  baseline {i + 1}/{len(pairs)}", flush=True)
    if n_skipped_seqlen:
        print(f"skipped {n_skipped_seqlen} case(s) with a concordant/discordant answer-"
              f"position mismatch (patch undefined for these)", flush=True)

    n_grounded = sum(1 for p in prepared if p["grounded"])
    print(f"baseline done: {len(prepared)} usable cases, {n_grounded} grounded "
          f"(concordant/discordant baseline predictions differ, the only cases a patch "
          f"flip is measurable on)", flush=True)
    if n_grounded == 0:
        raise SystemExit(
            "zero grounded cases in this cohort; every case's two baseline predictions "
            "already agree, so no patch can be judged to have moved anything"
        )

    # CONTROL: noop patch (source = the run's OWN captured residual) at three representative
    # layers must reproduce the unhooked forward pass within numerical tolerance, or the hook
    # perturbs the forward pass by itself and no patched number below is attributable to the
    # intervention. Compared against each case's own freshly recomputed unhooked logits (not
    # the earlier hidden-states baseline pass), so this is forward-pass to forward-pass under
    # an identical call signature.
    noop_layers = sorted({swept[0], swept[len(swept) // 2], swept[-1]})
    clear()
    noop_results = []
    for layer in noop_layers:
        max_abs_diff = 0.0
        n_checked = 0
        for item in prepared[: min(20, len(prepared))]:
            clear()
            with torch.inference_mode():
                unhooked = model(**to_device(item["moved_c"]), use_cache=False, return_dict=True,
                                 logits_to_keep=1)
            unhooked_row = unhooked.logits.reshape(-1, unhooked.logits.shape[-1])[
                -1, answer_ids
            ].float()
            hooks[layer].enabled = True
            hooks[layer].position = item["position"]
            hooks[layer].source = item["resid_c"][layer]
            with torch.inference_mode():
                hooked = model(**to_device(item["moved_c"]), use_cache=False, return_dict=True,
                               logits_to_keep=1)
            hooked_row = hooked.logits.reshape(-1, hooked.logits.shape[-1])[
                -1, answer_ids
            ].float()
            diff = float((unhooked_row - hooked_row).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff)
            n_checked += 1
        clear()
        noop_results.append({"layer": layer, "n_checked": n_checked, "max_abs_logit_diff": max_abs_diff})
        print(f"  noop control L{layer}: max |logit diff| over {n_checked} cases = "
              f"{max_abs_diff:.6f}", flush=True)

    noop_tolerance = 1e-2  # bfloat16 forward passes are not bit-identical run to run; this
    # bounds "the hook is inert" against real numerical noise, not exact equality
    if any(r["max_abs_logit_diff"] > noop_tolerance for r in noop_results):
        raise SystemExit(
            f"noop patch control exceeded tolerance {noop_tolerance} at one or more layers: "
            f"{noop_results}. The hook path perturbs the forward pass even when the source is "
            f"the run's own residual, so no patched number from this run is attributable to "
            f"the intervention. Refusing to write a result."
        )

    # THE SWEEP. Per layer, per grounded case: patch the concordant run with the discordant
    # baseline's residual (does the answer move to what discordant would say), and the
    # reverse. flip_rate is the fraction that moved TO THE OTHER CONDITION'S OWN BASELINE, the
    # same target-based definition ``modalens.steer.flip_rate`` uses project-wide.
    grounded_items = [p for p in prepared if p["grounded"]]
    per_layer_flip_a = np.zeros((len(swept), len(grounded_items)))
    per_layer_flip_b = np.zeros((len(swept), len(grounded_items)))
    per_case_predictions: dict[int, dict[str, list[str]]] = {}

    for li, layer in enumerate(swept):
        preds_a, preds_b = [], []
        for item in grounded_items:
            clear()
            hooks[layer].enabled = True
            hooks[layer].position = item["position"]
            hooks[layer].source = item["resid_d"][layer]
            with torch.inference_mode():
                out_a = model(**to_device(item["moved_c"]), use_cache=False, return_dict=True,
                              logits_to_keep=1)
            row_a = out_a.logits.reshape(-1, out_a.logits.shape[-1])[-1, answer_ids].float()
            pred_a = args.answers[int(row_a.argmax().item())]

            clear()
            hooks[layer].enabled = True
            hooks[layer].position = item["position"]
            hooks[layer].source = item["resid_c"][layer]
            with torch.inference_mode():
                out_b = model(**to_device(item["moved_d"]), use_cache=False, return_dict=True,
                              logits_to_keep=1)
            row_b = out_b.logits.reshape(-1, out_b.logits.shape[-1])[-1, answer_ids].float()
            pred_b = args.answers[int(row_b.argmax().item())]

            preds_a.append(pred_a)
            preds_b.append(pred_b)
        clear()
        per_case_predictions[layer] = {"patched_concordant": preds_a, "patched_discordant": preds_b}
        for j, item in enumerate(grounded_items):
            per_layer_flip_a[li, j] = float(preds_a[j] == item["pred_d"])
            per_layer_flip_b[li, j] = float(preds_b[j] == item["pred_c"])
        flip_a_mean = float(per_layer_flip_a[li].mean())
        flip_b_mean = float(per_layer_flip_b[li].mean())
        print(f"L{layer:02d} flip_a(c->d)={flip_a_mean:.4f} flip_b(d->c)={flip_b_mean:.4f} "
              f"pooled={0.5 * (flip_a_mean + flip_b_mean):.4f}", flush=True)

    for handle in handles:
        handle.remove()

    patients_grounded = np.array([patient_of(item["pair"]) for item in grounded_items], dtype=object)
    pooled_flip = 0.5 * (per_layer_flip_a + per_layer_flip_b)  # (n_swept, n_grounded)

    def _mean_fn(arr_1d: np.ndarray) -> float:
        return float(arr_1d.mean())

    sweep_rows = []
    for li, layer in enumerate(swept):
        point, ci = patient_cluster_bootstrap(
            _mean_fn, patients_grounded, args.n_boot, args.seed, pooled_flip[li]
        )
        sweep_rows.append({
            "layer": layer,
            "flip_rate_a_concordant_to_discordant": float(per_layer_flip_a[li].mean()),
            "flip_rate_b_discordant_to_concordant": float(per_layer_flip_b[li].mean()),
            "flip_rate_pooled": point,
            "flip_rate_pooled_ci95": [float(ci[0]), float(ci[1])],
        })

    pooled_curve = np.array([r["flip_rate_pooled"] for r in sweep_rows])
    # trajectory.commitment_layer expects a curve shaped like DIVERGENCE: high early, dropping
    # to and STAYING low late (image-ignoring cases settle). Patch flip rate is shaped the
    # OPPOSITE way -- low early (an early-layer patch gets overwritten/reprocessed by everything
    # downstream), rising to and staying high late (a late-layer patch overrides the near-final
    # decision directly) -- confirmed on this smoke test's own curve (0.0 at L0/L10/L20, 1.0 at
    # L40/L50/L60). Feeding the raw curve in returns None almost always, since the LAST layer is
    # exactly where flip rate is highest. Inverting (1 - flip) recovers the same "settles low and
    # stays low" shape commitment_layer expects, reused rather than reimplemented.
    inverted_curve = 1.0 - pooled_curve
    # commitment_layer returns an INDEX into the array it is given, not a layer number; only
    # identical when ``swept`` is contiguous from 0 (the real run's default). Map back through
    # ``swept`` so a sparse/offset --layers sweep (as this smoke test used) reports the actual
    # layer, not the position in the swept list.
    patch_commitment_idx = commitment_layer(inverted_curve, threshold=args.commit_threshold)
    patch_commitment_layer = swept[patch_commitment_idx] if patch_commitment_idx is not None else None
    patch_never_committed = patch_commitment_layer is None
    # index 0 here means (1 - flip) never rose above threshold at ANY swept layer, i.e. flip
    # stayed >= (1 - threshold) at EVERY swept layer including the first: patching succeeds
    # immediately at the shallowest depth tested, not a degenerate sentinel the way
    # trajectory's own 0 is (that 0 means "never diverged", i.e. no effect anywhere; this
    # means the opposite, an effect everywhere) -- reported as its own real finding.
    patch_succeeds_from_first_swept_layer = (
        patch_commitment_idx == 0 and float(inverted_curve.max()) <= args.commit_threshold
    )

    # Trajectory-derived commitment layer over the SAME 4-finding cohort's baseline-validated
    # cases (``prepared``, not ``grounded_items``): trajectory.commitment_layer is defined ONLY
    # for image-ignoring cases (trajectories that converge and stay converged), while patching's
    # flip rate is measurable ONLY on grounded cases (pred_c != pred_d) -- the two eligibility
    # criteria are complementary by construction, not an oversight, so no single case can
    # contribute to both numbers. Computing the trajectory side on ``grounded_items`` (an
    # earlier draft's bug) forces every one of those cases into partition_commitment's
    # "still_apart" bucket (mapped to n_layers, a degenerate sentinel, not a real depth) since a
    # grounded case's trajectories never converge -- confirmed on this smoke test's own output
    # (median printed as exactly 62.0, i.e. n_layers, not a real commitment depth).
    #
    # ONE trajectory per case, from the ONE finding it was actually drawn under (via
    # ``pair_finding``), NOT one per finding whose store happens to also contain this
    # case_id. case_id is the SAME dicom study across every finding's pairs file (confirmed:
    # atelectasis and cardiomegaly share all 3199 case_ids), so a naive "does this case_id
    # appear in this finding's store" lookup, run once per finding, matches every case in
    # EVERY finding's store and pools len(findings)x too many trajectories, each keyed to a
    # DIFFERENT question's divergence curve -- confirmed on this bug's own output
    # (n_trajectories_pooled printed as exactly 300 * 4 = 1200 on a 300-case cohort).
    trajectory_data = {
        finding: np.load(store_path, allow_pickle=True)
        for finding, store_path in trajectory_stores.items()
    }
    trajectory_by_id = {
        finding: {str(c): i for i, c in enumerate(data["case_ids"])}
        for finding, data in trajectory_data.items()
    }
    trajectories = []
    n_trajectory_lookup_misses = 0
    for item in prepared:
        pair = item["pair"]
        finding = pair_finding[id(pair)]
        by_id = trajectory_by_id[finding]
        cid = pair.case_id
        if cid not in by_id:
            n_trajectory_lookup_misses += 1
            continue
        idx = by_id[cid]
        data = trajectory_data[finding]
        trajectories.append(
            analyze_case(cid, data["concordant"][idx], data["discordant"][idx])
        )
    if n_trajectory_lookup_misses:
        print(f"note: {n_trajectory_lookup_misses} prepared case(s) not found in their own "
              f"finding's trajectory store", flush=True)
    partition = partition_commitment(trajectories)
    trajectory_median = partition.median
    trajectory_never_diverged_rate = partition.never_diverged_rate

    if patch_never_committed or trajectory_median is None:
        agreement_statement = (
            "one or both commitment-layer numbers are undefined on this cohort "
            f"(patch: {patch_commitment_layer}, trajectory median: {trajectory_median}), so "
            "no agreement/disagreement call can be made; reported as-is per the DoD's "
            "'stated plainly either way'"
        )
    else:
        gap = int(patch_commitment_layer) - int(trajectory_median)
        close = abs(gap) <= max(3, int(0.05 * n_layers))
        agreement_statement = (
            f"patch-derived commitment layer {patch_commitment_layer} (from grounded cases' "
            f"flip curve) vs trajectory-derived median {trajectory_median:.1f} (from the SAME "
            f"cohort's image-ignoring cases -- a necessarily different, complementary "
            f"sub-population, not a matched one) over {n_layers} layers: "
            + ("the two independent measures, despite coming from complementary "
               "sub-populations, AGREE on roughly where the image stops being causally "
               "load-bearing, which validates the observational trajectory measure with a "
               "causal one" if close else
               "the two measures DISAGREE by more than a small margin; the causal patching "
               "result should be treated as the more direct measure of where image evidence "
               "is actually load-bearing, and the trajectory-based commitment layer used "
               "elsewhere in this project should be read as a correlate, not a causal proof")
        )
    print(f"\n{agreement_statement}", flush=True)

    peak = max(sweep_rows, key=lambda r: r["flip_rate_pooled"])
    if peak["flip_rate_pooled"] < 0.01:
        verdict = (
            f"no layer reached a 1% pooled patch flip rate (peak "
            f"{peak['flip_rate_pooled']:.4f} at L{peak['layer']}); activation patching finds "
            f"no causally load-bearing image information at any single swept layer on this "
            f"cohort, even though {n_grounded}/{len(prepared)} cases are grounded by the "
            f"image-swap test itself -- the image's causal effect on these cases is "
            f"distributed rather than localized to one layer's residual"
        )
    else:
        verdict = (
            f"peak pooled patch flip rate {peak['flip_rate_pooled']:.4f} at L{peak['layer']} "
            f"(95% CI {peak['flip_rate_pooled_ci95']})"
        )
    print(f"VERDICT: {verdict}", flush=True)

    out = {
        "issue": 90,
        "task": "activation patching across conditions (per-layer causal localization)",
        "model": args.model, "revision": args.revision,
        "findings": args.findings, "split": args.split, "variant": args.variant,
        "n_cases_available": len(all_pairs), "n_patients_available": n_patients_total,
        "n_cases_used": len(prepared), "n_patients_used": n_patients_used,
        "n_skipped_answer_position_mismatch": n_skipped_seqlen,
        "n_grounded": n_grounded,
        "grounded_note": (
            "flip rate is only measurable on cases whose fresh concordant/discordant "
            "baseline predictions differ (label_image_ignoring == False on THIS run's own "
            "logits, never a cached readout); image-ignoring cases have no distinguishable "
            "target to patch toward"
        ),
        "n_layers": n_layers,
        "layers_swept": swept,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "commit_threshold": args.commit_threshold,
        "noop_control": {
            "layers_checked": noop_layers,
            "results": noop_results,
            "tolerance": noop_tolerance,
            "note": "source = the run's OWN captured residual at that layer; must reproduce "
                    "the unhooked forward pass within numerical tolerance or the hook itself "
                    "is perturbing the run",
        },
        "sweep": sweep_rows,
        "commitment_layer_comparison": {
            "patch_derived_commitment_layer": patch_commitment_layer,
            "patch_succeeds_from_first_swept_layer": patch_succeeds_from_first_swept_layer,
            "trajectory_derived_commitment_layer_median": trajectory_median,
            "trajectory_never_diverged_rate": trajectory_never_diverged_rate,
            "n_trajectories_pooled": len(trajectories),
            "note": "patch curve inverted (1 - flip_rate) before commitment_layer(), since flip "
                    "rate rises with depth while commitment_layer expects a curve that settles "
                    "low; trajectory side computed over the SAME cohort's image-ignoring cases, "
                    "a necessarily different sub-population from the grounded cases the patch "
                    "curve itself is measured on -- the two eligibility criteria are "
                    "complementary by construction",
            "statement": agreement_statement,
        },
        "verdict": verdict,
        "phi_note": "case ids are hashed in the per-case predictions; no report text, dicom "
                     "id or study id in this file",
        "per_case_predictions_by_layer_hashed": {
            str(layer): {
                "patched_concordant": [
                    _hash_case(grounded_items[j]["pair"].case_id) + ":" + p
                    for j, p in enumerate(preds["patched_concordant"])
                ],
                "patched_discordant": [
                    _hash_case(grounded_items[j]["pair"].case_id) + ":" + p
                    for j, p in enumerate(preds["patched_discordant"])
                ],
            }
            for layer, preds in per_case_predictions.items()
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
