#!/usr/bin/env python3
"""GL-05 #65: verify the multimodal loader's inner-decoder unwrap + residual convention.

Three things, on a real forward pass of the real pinned checkpoint, never assumed:

1. ``TunedLensReadout._unwrap_text_decoder`` returns the right module: 62 layers, d_model
   5376 for MedGemma-27B, not the multimodal wrapper and not a silent fallback to the
   text-only ``-text-it`` checkpoint.
2. ``output_hidden_states`` on the WRAPPER gives the same per-layer residual a forward hook
   on the UNWRAPPED decoder's own layers would capture -- checked by comparing, layer by
   layer, ``hidden_states[i+1]`` against a live hook's capture of decoder layer ``i``'s own
   output, for every layer, on the SAME forward pass.
3. The off-by-one trap the issue names by name, found for real while building #90's
   activation-patching driver: HF's ``capture_outputs`` decorator (see
   ``transformers.utils.output_capturing.capture_outputs``, ``tie_last_hidden_states=True``
   by default) TIES ``hidden_states[-1]`` to ``last_hidden_state``, the POST-final-norm
   output -- NOT the same tensor a hook on the last decoder layer sees, which is PRE-norm.
   #90's own noop control caught this indirectly (a 73.6 logit diff at the last layer only,
   bit-exact everywhere else); this driver checks it DIRECTLY, comparing the two tensors at
   every layer including the last, so the exact layer where the convention breaks is
   asserted and documented rather than inferred from a downstream symptom.

Any caller decoding ``hidden_states[i]`` as "layer i's own residual" (the tuned lens's own
apparent assumption) is silently wrong at exactly one index unless this driver's finding is
accounted for: the LAST entry is not what naive indexing implies.

Compute: mit_preemptable h100, one real forward pass, minutes not hours.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--revision", default="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--expected-n-layers", type=int, default=62)
    ap.add_argument("--expected-d-model", type=int, default=5376)
    ap.add_argument(
        "--image",
        default="/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/"
                "files/p10/p_000003/s_000025/img_000059.jpg",
        help="one real MIMIC-CXR image, read in place under the PhysioNet DUA",
    )
    ap.add_argument("--question", default="Does this chest X-ray show cardiomegaly?")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import TunedLensReadout
    from modalens.render import default_image_loader, messages_for

    if args.model.endswith("-text-it"):
        raise SystemExit(
            f"refusing to run: {args.model!r} is the text-only checkpoint, exactly the "
            f"silent fallback this issue forbids"
        )

    print(f"=== GL-05 #65: loading {args.model}@{args.revision} ===", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    # CHECK 1: the unwrap resolves to a real decoder, not the multimodal wrapper.
    decoder = TunedLensReadout.unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    layer_modules = decoder_core.layers
    n_layers = len(layer_modules)
    d_model = int(model.config.text_config.hidden_size)
    unwrap_ok = n_layers == args.expected_n_layers and d_model == args.expected_d_model
    print(f"unwrap: {n_layers} layers, d_model={d_model} "
          f"(expected {args.expected_n_layers}/{args.expected_d_model}): "
          f"{'OK' if unwrap_ok else 'MISMATCH'}", flush=True)
    if not unwrap_ok:
        raise SystemExit(
            f"unwrap mismatch: got {n_layers} layers / d_model={d_model}, expected "
            f"{args.expected_n_layers}/{args.expected_d_model}. Refusing to report the "
            f"residual-convention check against the wrong module."
        )

    # A real image+question forward pass, not a synthetic tensor -- the multimodal fusion
    # path (image token embedding) is exactly what a synthetic input would skip over.
    image = default_image_loader(args.image)
    inputs = processor.apply_chat_template(
        messages_for(image, args.question),
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    )
    moved = {}
    for k, v in inputs.items():
        if not hasattr(v, "to"):
            moved[k] = v
        elif torch.is_floating_point(v):
            moved[k] = v.to(device=device, dtype=model.dtype)
        else:
            moved[k] = v.to(device=device)

    # CHECK 2/3: a forward hook on EVERY decoder layer captures that layer's own raw output;
    # compare against output_hidden_states' corresponding entry, layer by layer, at the SAME
    # forward pass (one call, hooks fire during the same execution output_hidden_states is
    # collected from -- no risk of the two disagreeing just from run-to-run nondeterminism).
    captured: dict[int, "torch.Tensor"] = {}

    def make_hook(i):
        def hook(module, hook_inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[i] = hidden.detach().clone()
            return output
        return hook

    handles = [layer_modules[i].register_forward_hook(make_hook(i)) for i in range(n_layers)]
    with torch.inference_mode():
        out = model(**moved, output_hidden_states=True, use_cache=False, return_dict=True,
                    logits_to_keep=1)
    for h in handles:
        h.remove()

    hidden_states = out.hidden_states
    if len(hidden_states) != n_layers + 1:
        raise SystemExit(
            f"expected {n_layers + 1} hidden_states (embeddings + {n_layers} layers), "
            f"got {len(hidden_states)}"
        )

    per_layer = []
    n_match = 0
    for i in range(n_layers):
        hs_entry = hidden_states[i + 1]
        hook_entry = captured[i]
        matches = bool(torch.equal(hs_entry.float(), hook_entry.float()))
        max_abs_diff = float((hs_entry.float() - hook_entry.float()).abs().max().item())
        per_layer.append({"layer": i, "matches": matches, "max_abs_diff": max_abs_diff})
        n_match += int(matches)
        tag = "match" if matches else f"MISMATCH (max abs diff {max_abs_diff:.4f})"
        print(f"  layer {i:2d}: hidden_states[{i + 1}] vs hook capture -> {tag}", flush=True)

    # CHECK 3b: the last entry is exactly the final norm of the last layer's own output, not
    # some other tensor. Measured on the same forward pass, not inferred from the library's
    # docstring: the same norm module is applied to the hook's capture and compared.
    final_norm = getattr(decoder_core, "norm")
    with torch.inference_mode():
        post_norm_last = final_norm(captured[n_layers - 1])
    last_vs_post_norm = float(
        (hidden_states[-1].float() - post_norm_last.float()).abs().max().item()
    )
    last_is_post_norm = bool(torch.equal(hidden_states[-1].float(), post_norm_last.float()))
    print(f"  hidden_states[{n_layers}] vs norm(hook capture of layer {n_layers - 1}) -> "
          f"{'bit-identical' if last_is_post_norm else f'max abs diff {last_vs_post_norm:.4f}'}",
          flush=True)

    last_layer_mismatch = not per_layer[-1]["matches"]
    others_match = all(p["matches"] for p in per_layer[:-1])
    exactly_the_known_trap = last_layer_mismatch and others_match and last_is_post_norm

    if exactly_the_known_trap:
        verdict = (
            f"CONFIRMED: hidden_states[i] matches a live hook's own capture of decoder "
            f"layer i-1's output for every layer EXCEPT the last (layer {n_layers - 1}), "
            f"which differs by {per_layer[-1]['max_abs_diff']:.4f} max abs and is "
            f"bit-identical to the final norm of that layer's output. This is HF's "
            f"capture_outputs tying hidden_states[-1] to the POST-final-norm "
            f"last_hidden_state rather than the raw last-layer output, the exact "
            f"off-by-one-style trap this issue warned about, now directly demonstrated "
            f"(previously only inferred from #90's noop-control symptom). Any code "
            f"treating hidden_states[-1] as 'layer {n_layers - 1}'s own residual' (as the "
            f"tuned lens's naive per-layer indexing would) is reading the POST-norm state "
            f"at that one index, not the raw residual every other index gives."
        )
    elif last_layer_mismatch and others_match:
        verdict = (
            f"UNEXPECTED: only the last layer mismatches (by "
            f"{per_layer[-1]['max_abs_diff']:.4f} max abs) but hidden_states[-1] is NOT the "
            f"final norm of the last layer's output (max abs diff {last_vs_post_norm:.4f} "
            f"against it). The known post-norm explanation does not hold on this model/"
            f"transformers version; investigate before trusting any last-layer readout."
        )
    elif n_match == n_layers:
        verdict = (
            "hidden_states[i] matches a live hook's own capture of decoder layer i-1's "
            "output at EVERY layer including the last; no discrepancy found on this model/"
            "transformers version. (#90's driver observed a mismatch specifically at the "
            "last layer on this same checkpoint; if that does not reproduce here, the "
            "transformers version pinned for this run differs from the one #90 ran under, "
            "and that should be checked before trusting this as a general finding.)"
        )
    else:
        mismatched = [p["layer"] for p in per_layer if not p["matches"]]
        verdict = (
            f"UNEXPECTED: {len(mismatched)} layer(s) mismatch, not only the last "
            f"({mismatched}). This does not match the known last-layer-only trap and needs "
            f"its own investigation before the tuned lens's per-layer indexing is trusted."
        )
    print(f"\nVERDICT: {verdict}", flush=True)

    out_payload = {
        "issue": 65,
        "task": "verify inner-decoder unwrap + residual convention",
        "model": args.model,
        "revision": args.revision,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": str(model.dtype),
        "image": args.image,
        "question": args.question,
        "unwrap_check": {
            "n_layers": n_layers, "d_model": d_model,
            "expected_n_layers": args.expected_n_layers,
            "expected_d_model": args.expected_d_model,
            "decoder_module": type(decoder).__name__,
            "ok": unwrap_ok,
        },
        "per_layer_hidden_states_vs_hook": per_layer,
        "n_layers_match": n_match,
        "n_layers_total": n_layers,
        "last_entry_vs_post_norm_max_abs_diff": last_vs_post_norm,
        "last_entry_is_post_final_norm": last_is_post_norm,
        "exactly_the_known_last_layer_trap": exactly_the_known_trap,
        "verdict": verdict,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nDONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
