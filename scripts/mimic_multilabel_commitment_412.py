#!/usr/bin/env python3
"""Multi-label commitment via the open-ended lexicon readout: which framing predicts flips? (#412)

#86 compared binary and multi-label framings and found a per-finding Pearson r = -0.02 across
14 findings between binary flip-RATE and multi-label flip-RATE, pooled over the full test
cohort -- the two framings' AGGREGATE flip rates do not track each other, but that comparison
never looked inside a case: it never extracted a per-case, per-finding label, and never asked
whether either framing's grounding label actually predicts the REAL behavioral flip a case
shows under free generation. This closes that gap.

WHY A NEW GPU RUN. #269's open-ended generation already scores every free-text generation
against all 14 CheXpert finding terms, but only AGGREGATE counts were ever kept (raw
generations are PHI and were never written to the repo, so no per-case label survives from
that run). And even the per-case label #86 could have salvaged would still be a FINAL-TEXT
label, not a per-layer trajectory: #412's own gap is that "multi-label commitment depth" has
never existed as a measured quantity. Both require regenerating.

DESIGN. For each of 600 real MIMIC cases, both conditions (concordant/discordant image):
  1. Generate freely, exactly as #269 does (greedy, do_sample=False, max_new_tokens=96,
     the SAME open-ended question, the report held in context per this project's own
     ``question_for`` design so the swap has real text to be dominant over), with
     ``output_hidden_states=True, return_dict_in_generate=True``. This is the one thing #269
     never captured, and it costs nothing extra: it is the SAME cached forward pass that
     produced the real tokens, not a second recompute. An earlier version of this driver did
     recompute via a separate teacher-forced pass; that version's final-layer reconstruction
     occasionally disagreed with the real generation (bf16 drift between the cached
     incremental path and a fresh full-sequence one), which showed up as case skips in a
     smoke test. Reading the projection straight off ``generate()``'s own per-step hidden
     states removes that disagreement by construction, not just in practice: turning each
     layer's hidden state into a token is a single matmul against the model's OWN
     unembedding (the standard, uncalibrated logit lens this project uses everywhere else),
     applied per layer to the exact position that produced each real generated token.
  2. Decode each layer's implied tokens over the generated span, and run them through the
     EXACT SAME pre-registered ``FINDING_TERMS`` lexicon #269 committed before any output was
     read (imported, not reimplemented, so the scoring rule cannot silently drift between the
     two experiments that are meant to be compared).
  3. For each of the 14 findings, that gives a per-layer 0/1 "does layer L's implied text
     mention this finding" sequence for BOTH conditions. Layer-by-layer disagreement between
     the two sequences is a genuine divergence trajectory, fed through this project's own
     ``commitment_layer``/``partition_commitment`` (the SAME functions and the SAME
     never-diverged / still-apart / reconverged convention #241 established for the binary
     readout), so the multi-label depth is comparable by construction, not just by analogy.

GROUND TRUTH FOR THE PREDICTIVE-AUROC ENDPOINT. #412 asks which framing's image-ignoring
LABEL better predicts "the actual swap-induced answer flip, the behavioral ground truth both
framings are proxies for." The behavioral ground truth is what the model ACTUALLY generates
freely -- not the forced binary answer, and not the multi-label readout's own final layer
(which is definitionally identical to the real generation, since generation IS greedy argmax
at the final layer; this is verified, not assumed -- see the assertion in ``score_case``).
So the flip label used to grade BOTH framings is read straight off the real generated text.

BINARY COMPARATOR, ZERO NEW GPU COST. All 14 CheXpert findings already have a cached,
committed per-finding forced-choice readout store for this exact 3199-case test cohort. The
same 600 sampled case_ids are looked up in those stores directly; the binary side of this
comparison needs no new model run at all.

CONTINUOUS SCORE, SAME FORMULA BOTH FRAMINGS, FINAL LAYER EXCLUDED. The mean per-layer
divergence (fraction of layers where the two conditions' readouts disagree) is used as the
continuous predictor for BOTH framings: for the binary store this is the mean of the real
per-layer TV-distance trajectory; for the multi-label readout it is the mean of the 0/1
disagreement trajectory. Same units, same formula, so an AUROC comparison between them is not
comparing two differently-defined scores. The MULTI-LABEL mean explicitly excludes the final
layer: that layer's disagreement is, by the ``score_case`` assertion above, definitionally the
same "flipped" label the AUROC is grading against, so including it would make the predictor
circular. The binary store's final layer is a different quantity (the binary framing's own
forced-choice flip, not the open-ended real flip used as ground truth here) and carries no such
leakage, so it is not excluded on that side.

LEAKAGE SWEEP, BECAUSE ONE LAYER IS NOT OBVIOUSLY ENOUGH. Excluding the final layer removes
the identity but not the NEAR-identities: the logit-lens projection converges on the final
decode some layers before the last one, so layers n-1 and n-2 are near-copies of the very
generated text the flip label is read from. A one-layer exclusion would leave those in, and
an AUROC of 1.000 predicting a behavioural flip is a shape this repo has been bitten by
before. So every finding's AUROC is reported as a function of how many trailing layers the
predictor is denied (``LEAKAGE_SWEEP_EXCLUSIONS``, currently 1/3/5/10), against the same
cases and the same binary comparator at every cell. Roughly flat across the sweep means the
signal is a real trajectory; a collapse toward the binary arm means the exclusion was one
layer deep and the headline has to be restated. ``leakage_sweep_signal_holds`` in the summary
records which of the two happened, and the verdict string says it in words. Raised by
@duckyquang in review on #440.

PER-CASE TRAJECTORIES ARE KEPT. The first version of this driver wrote only aggregates, which
meant the sweep above could not be computed without another 600-case GPU run. It now writes
``<out>_per_case.json`` alongside the summary: case id, flip label and the 0/1 divergence
vector per finding. No PHI (no generated text, no image), and any future re-analysis is a CPU
job on the committed artifact.

Readout is the uncalibrated logit lens (this project's default everywhere) -- the model's OWN
final_norm + unembedding, not a trained tuned lens.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from modalens.render import default_image_loader, messages_for, question_for
from modalens.schema import Pair
from modalens.trajectory import (
    CaseTrajectory,
    commitment_layer,
    label_image_ignoring,
    partition_commitment,
    trajectory_divergence,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_open_ended_grounding import FINDING_TERMS, finding_vector  # noqa: E402

ALL_FINDINGS = tuple(FINDING_TERMS)
MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"


def sample_pairs(pairs: list[Pair], n: int, seed: int) -> list[Pair]:
    rng = np.random.default_rng(seed)
    if n >= len(pairs):
        return list(pairs)
    idx = rng.choice(len(pairs), size=n, replace=False)
    return [pairs[i] for i in sorted(idx)]


def build_unembed(model):
    """The model's own final_norm + unembedding (uncalibrated logit lens, not a tuned one)."""
    import torch.nn as nn

    from modalens.lens import TunedLensReadout

    decoder = TunedLensReadout.unwrap_text_decoder(model)
    core = getattr(decoder, "model", decoder)
    final_norm = getattr(core, "norm", None)
    unembedding = model.get_output_embeddings()
    if unembedding is None and hasattr(decoder, "get_output_embeddings"):
        unembedding = decoder.get_output_embeddings()
    if final_norm is None or unembedding is None:
        raise ValueError("could not locate MedGemma final norm / output embeddings")
    if not isinstance(unembedding, nn.Linear):
        raise ValueError(f"expected Linear unembedding, got {type(unembedding)}")
    return final_norm, unembedding


def layerwise_text(step_hidden_states, final_norm, unembedding, tokenizer) -> list[str]:
    """Decode what each transformer layer's residual implies over the full generated span.

    ``step_hidden_states`` is ``generate()``'s own ``.hidden_states``: one tuple per
    generation step, each holding one tensor per layer (an embedding-layer entry plus one
    per transformer layer, matching this project's usual ``hidden_states[1:]`` convention --
    see ``modalens/render.py``). Step 0 covers the whole prompt (its LAST position is what
    predicted the first generated token); every later step covers exactly the single
    newly-generated position.

    The LAST layer entry is special: transformers' ``@capture_outputs`` (the default
    ``tie_last_hidden_states=True``) overwrites ``hidden_states[-1]`` with the model's own
    post-final-norm ``last_hidden_state``, exactly the convention ``render.py``'s
    ``_logit_lens_rows`` already codes around (``final_norm`` applied to ``residuals[:-1]``
    only). Applying ``final_norm`` to that entry a second time here previously
    double-normalized the final layer and was the actual cause of the reconstruction
    mismatch this rewrite was meant to fix, not cache/dtype drift as first suspected.
    """
    import torch

    n_layers = len(step_hidden_states[0]) - 1          # drop the embedding-layer entry
    texts = []
    with torch.inference_mode():
        for layer in range(1, n_layers + 1):
            per_step = torch.cat(
                [step[layer][:, -1:, :] for step in step_hidden_states], dim=1)
            normed = per_step if layer == n_layers else final_norm(per_step)
            logits = unembedding(normed)
            token_ids = logits[0].argmax(dim=-1).detach().cpu().tolist()
            del logits, normed
            texts.append(tokenizer.decode(token_ids, skip_special_tokens=True))
    return texts


def score_case(model, processor, tokenizer, unembed, pair: Pair, image_id: str,
              max_new_tokens: int) -> tuple[dict[str, int], list[dict[str, int]]]:
    """Generate freely, then read every layer's implied finding-mention vector.

    Returns (final_vector, per_layer_vectors). Every layer's projection, including the
    final one, is read off ``generate()``'s own per-step hidden states -- the same cached
    pass that produced the real tokens, not a recompute -- so ``final_vector`` is
    definitionally what the model's own greedy choice implies; this is still asserted,
    not merely assumed, by comparing against the real decoded generation directly.
    """
    import torch

    final_norm, unembedding = unembed
    image = default_image_loader(image_id)
    inputs = processor.apply_chat_template(
        messages_for(image, question_for(pair)), add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors="pt")
    device = getattr(model, "device", None) or next(model.parameters()).device
    moved = {k: (v.to(device=device, dtype=model.dtype) if torch.is_floating_point(v)
                else v.to(device=device)) for k, v in inputs.items()}
    prompt_len = int(moved["input_ids"].shape[-1])

    with torch.inference_mode():
        out = model.generate(**moved, max_new_tokens=max_new_tokens, do_sample=False,
                             output_hidden_states=True, return_dict_in_generate=True)
    gen_ids = out.sequences[0][prompt_len:]
    real_text = processor.decode(gen_ids, skip_special_tokens=True).strip()

    per_layer_texts = layerwise_text(out.hidden_states, final_norm, unembedding, tokenizer)

    real_vector = finding_vector(real_text)
    final_layer_vector = finding_vector(per_layer_texts[-1])
    mismatched = [f for f in ALL_FINDINGS if real_vector[f] != final_layer_vector[f]]
    if mismatched:
        raise AssertionError(
            f"final-layer logit-lens reconstruction diverges from the real generation on "
            f"{mismatched}; the projection does not match the model's own head, refusing to "
            f"trust any layer's readout until this is fixed")

    per_layer_vectors = [finding_vector(t) for t in per_layer_texts]
    return real_vector, per_layer_vectors


def multilabel_trajectory(case_id: str, finding: str, con_layers: list[dict[str, int]],
                          dis_layers: list[dict[str, int]]) -> CaseTrajectory:
    """A CaseTrajectory for one (case, finding) under the multi-label framing.

    Reuses commitment_layer() unchanged: it is generic over any per-layer scalar in [0, 1]
    and a threshold, so a 0/1 disagreement sequence with threshold 0.5 gets exactly the same
    never-diverged / still-apart / reconverged treatment the binary framing gets.
    """
    n_layers = len(con_layers)
    div = np.array([float(con_layers[layer][finding] != dis_layers[layer][finding])
                    for layer in range(n_layers)])
    return CaseTrajectory(
        case_id=f"{case_id}::{finding}",
        divergence=div,
        image_ignoring=bool(con_layers[-1][finding] == dis_layers[-1][finding]),
        commitment_layer=commitment_layer(div, threshold=0.5),
        n_layers=n_layers,
        threshold=0.5,
    )


LEAKAGE_SWEEP_EXCLUSIONS = (1, 3, 5, 10)

# The exclusion depth the headline is quoted at. One trailing layer removes the identity
# layer only; five removes the near-identity band, which is what the leakage objection was
# actually about. Quoting the one-layer count as the headline is what @maximinl caught on
# #440: the artifact recorded wins going 10, 9, 8, 8 while the verdict opened on 10.
HEADLINE_EXCLUSION = 5
"""How many trailing layers to drop, for the leakage sweep. 1 is the headline definition."""


def predictive_score(traj: CaseTrajectory, exclude_trailing: int = 1) -> float:
    """Mean divergence over every layer except the last ``exclude_trailing``.

    The final layer's disagreement is, by ``score_case``'s own assertion, definitionally the
    same "flipped" label this score is used to predict (see the module docstring's GROUND
    TRUTH section), so including it would make the predictor circular. Excluded only here,
    not from ``traj.divergence`` itself: ``commitment_layer``/``image_ignoring`` legitimately
    need the full trajectory including the final layer.

    ``exclude_trailing`` exists because removing the identity does not by itself remove the
    NEAR-identities. The logit-lens projection converges on the final decode some layers
    before the last one, so layers n-1, n-2 are near-copies of the very text the flip label
    is read from, and dropping exactly one layer leaves them in. The sweep over
    ``LEAKAGE_SWEEP_EXCLUSIONS`` is what distinguishes a real trajectory signal (AUROC
    degrading gradually as more trailing layers go) from leakage (AUROC collapsing toward
    the binary arm as soon as the near-identities are removed). Measured: the deepest cell
    sits 0.073 below the headline, against the 0.10 bar, so the cushion is 0.027 and not the
    "roughly flat" the earlier wording implied. Raised by @duckyquang on #440.
    """
    n = int(traj.divergence.size)
    keep = n - int(exclude_trailing)
    if keep < 1:
        # Fail rather than fall back to the full trajectory. The fallback silently turned the
        # MOST conservative cell into the LEAST conservative one, restoring exactly the final
        # layer this function exists to exclude, and the sweep would have reported it as a
        # deeper exclusion holding up. Unreachable at 62 layers against a max exclusion of 10,
        # but the sweep grid is data, not a constant. Raised by @duckyquang on #440.
        raise ValueError(
            f"exclude_trailing={exclude_trailing} leaves {keep} layers of {n}; "
            "a predictive score needs at least one non-final layer"
        )
    return float(np.mean(traj.divergence[:keep]))


def leakage_sweep_for(y_paired: np.ndarray, ml_trajs: list[CaseTrajectory],
                      bin_paired: np.ndarray, seed: int = 0) -> dict:
    """AUROC as a function of how many trailing layers the predictor is denied.

    Same cases, same binary comparator, at every exclusion, so the only thing moving between
    cells is how much of the tail the multi-label score can see. A signal that is really a
    trajectory is roughly flat across the sweep; a signal that is the readout converging on
    its own output falls toward the binary arm as soon as the near-identity layers go.
    """
    out = {}
    for k_excl in LEAKAGE_SWEEP_EXCLUSIONS:
        ml_k = np.array([predictive_score(t, exclude_trailing=k_excl) for t in ml_trajs])
        point, lo, hi = paired_bootstrap_auroc_diff(y_paired, ml_k, bin_paired, seed=seed)
        out[f"exclude_trailing_{k_excl}"] = {
            "auroc_multilabel": round(_auroc(y_paired, ml_k), 4),
            "diff_multilabel_minus_binary": round(point, 4),
            "diff_ci95": [round(lo, 4), round(hi, 4)],
            "wins": bool(lo > 0),
        }
    return out


def summarize_leakage_sweep(per_finding: dict) -> tuple[dict, bool]:
    """Pool the per-finding sweeps, and decide whether the signal survives the deepest cell.

    Returns (summary, holds). ``holds`` is False whenever the median multi-label AUROC at the
    deepest exclusion has fallen more than 0.10 below the headline one-layer cell, which is
    the case where the headline claim has to be restated rather than merely caveated.

    On this run the deepest cell (10 trailing layers) is 0.073 below the headline, so it
    passes with 0.027 of cushion. That is graceful degradation rather than the collapse
    leakage produces, but it is not "flat" and should not be described as flat: 0.9171
    against 0.9899 is a real drop, and the claim it supports is that the signal survives,
    not that the trailing layers contribute nothing.
    """
    summary = {}
    for k_excl in LEAKAGE_SWEEP_EXCLUSIONS:
        key = f"exclude_trailing_{k_excl}"
        cells = [v["leakage_sweep"][key] for v in per_finding.values()
                 if v.get("leakage_sweep")]
        if cells:
            summary[key] = {
                "n_findings": len(cells),
                "wins": sum(1 for c in cells if c["wins"]),
                "median_auroc_multilabel": round(
                    float(np.median([c["auroc_multilabel"] for c in cells])), 4),
            }
    headline = summary.get("exclude_trailing_1")
    deepest = summary.get(f"exclude_trailing_{LEAKAGE_SWEEP_EXCLUSIONS[-1]}")
    holds = bool(headline and deepest
                 and deepest["median_auroc_multilabel"]
                 >= headline["median_auroc_multilabel"] - 0.10)
    return summary, holds


def classify_non_winners(per_finding: dict, k_excl: int) -> tuple[list[str], list[str]]:
    """Split the findings that do not win at ``k_excl`` into untestable and real negatives.

    Six of fourteen do not win at the headline depth, and reading that as six failures is the
    mirror of the error of quoting ten wins. Three of them carry the largest point estimates
    in the table (AUROC 0.98 to 0.998, diff +0.70 to +0.77) with a CI lower bound of exactly
    0.0, which is the bootstrap floor at one or two positive flips rather than evidence
    against the effect. Those cannot be tested at this cohort size.

    The split is data-derived rather than a threshold someone picked: a non-winner counts as
    untestable when its CI lower bound sits exactly on the bootstrap floor, or when it has
    fewer positive flips than the least-powered finding that DOES win. Everything else is a
    finding with enough positives to have shown the effect and no effect to show, which is
    the only group the headline should call a negative.
    """
    key = f"exclude_trailing_{k_excl}"
    winners = [f for f, v in per_finding.items()
               if ((v.get("leakage_sweep") or {}).get(key) or {}).get("wins")]
    if not winners:
        return sorted(per_finding), []
    min_powered = min(per_finding[f]["n_positive_flips"] for f in winners)

    untestable, negatives = [], []
    for finding, value in per_finding.items():
        cell = (value.get("leakage_sweep") or {}).get(key)
        if not cell or cell.get("wins"):
            continue
        low = (cell.get("diff_ci95") or [None])[0]
        positives = value.get("n_positive_flips") or 0
        if low == 0.0 or positives < min_powered:
            untestable.append(finding)
        else:
            negatives.append(finding)
    return sorted(untestable), sorted(negatives)


def binary_trajectory(store_dir: Path, finding: str, case_id: str, split: str, variant: str
                      ) -> CaseTrajectory | None:
    """Look up the EXISTING cached binary readout for one case (zero new GPU cost)."""
    path = store_dir / f"perfinding_{finding}_{split}_n3199_{variant}.npz"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=True)
    ids = list(data["case_ids"])
    if case_id not in ids:
        return None
    i = ids.index(case_id)
    con, dis = data["concordant"][i], data["discordant"][i]
    div = trajectory_divergence(con, dis)
    return CaseTrajectory(
        case_id=case_id, divergence=div,
        image_ignoring=label_image_ignoring(con, dis),
        commitment_layer=commitment_layer(div), n_layers=int(div.size),
    )


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_bootstrap_auroc_diff(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                                seed: int = 0, n_boot: int = 2000) -> tuple[float, float, float]:
    """Point estimate and 95% CI of AUROC(score_a) - AUROC(score_b), same resampled rows."""
    point = _auroc(y, score_a) - _auroc(y, score_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = _auroc(y[idx], score_a[idx]) - _auroc(y[idx], score_b[idx])
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def shard_of(items: list, shard: int, num_shards: int) -> list:
    """Every ``num_shards``-th item starting at ``shard``.

    A stride rather than a contiguous block on purpose: the sampled cohort is ordered by the
    sampler, so a block gives one shard a correlated slice of it, and losing a preempted shard
    would then remove a contiguous region of the cohort rather than a thin sample of it. Every
    case lands in exactly one shard, and the union over shards is the cohort in a different
    order, which is why the merge re-aggregates rather than averaging shard results.
    """
    return items[shard::num_shards]


def write_shard(args, real_flips: dict[str, list[dict]], *, n_sampled: int,
                n_skipped: int) -> None:
    """A shard writes per-case records and its own counts, never a summary.

    A per-shard summary would be a statistic over a fraction of the cohort that reads like the
    real one, which is the shape of mistake this project keeps catching. The aggregate exists
    once, from --from-per-case, over the union.
    """
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = f"{dest.stem}_shard{args.shard}of{args.num_shards}"
    (dest.parent / f"{stem}_per_case.json").write_text(json.dumps(real_flips, indent=2) + "\n")
    (dest.parent / f"{stem}_meta.json").write_text(json.dumps({
        "shard": args.shard, "num_shards": args.num_shards,
        "n_sampled": n_sampled, "n_scored": n_sampled - n_skipped, "n_skipped": n_skipped,
        "sample": args.sample, "seed": args.seed, "limit": args.limit,
        "model": args.model, "revision": args.revision,
        "max_new_tokens": args.max_new_tokens,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }, indent=2) + "\n")
    print(f"wrote {dest.parent / stem}_per_case.json ({n_sampled - n_skipped} scored, "
          f"{n_skipped} skipped)")


def trajectories_from_per_case(records: dict[str, list[dict]]
                               ) -> dict[str, list[CaseTrajectory]]:
    """Rebuild the trajectories the aggregate needs from the committed 0/1 vectors.

    Everything ``CaseTrajectory`` carries is derivable from the divergence vector: the
    commitment layer through the same ``commitment_layer`` call the GPU path uses, and
    ``image_ignoring`` from whether the last layer still disagrees. So a re-analysis is exact
    rather than approximate, and it needs no model.
    """
    out: dict[str, list[CaseTrajectory]] = {f: [] for f in ALL_FINDINGS}
    for finding, rows in records.items():
        if finding not in out:
            raise SystemExit(f"per-case dump carries an unknown finding: {finding!r}")
        for r in rows:
            if "divergence" not in r:
                raise SystemExit(
                    f"per-case record for {r.get('case_id')!r} predates the trajectory dump "
                    "(commit 4c0e2e4) and cannot be re-aggregated; re-run that shard")
            div = np.asarray(r["divergence"], dtype=float)
            out[finding].append(CaseTrajectory(
                case_id=f"{r['case_id']}::{finding}",
                divergence=div,
                image_ignoring=bool(div[-1] == 0.0) if div.size else True,
                commitment_layer=commitment_layer(div, threshold=0.5),
                n_layers=int(div.size),
                threshold=0.5,
            ))
    return out


def merge_shards(args) -> None:
    """Aggregate once over the union of the shards' per-case records.

    Refuses on a duplicated case rather than silently double-counting it, which is what a
    requeued shard writing over a finished one would otherwise produce.
    """
    real_flips: dict[str, list[dict]] = {f: [] for f in ALL_FINDINGS}
    seen: set[tuple[str, str]] = set()
    n_sampled = n_skipped = 0
    for path in args.from_per_case:
        records = json.loads(Path(path).read_text())
        for finding, rows in records.items():
            if finding not in real_flips:
                raise SystemExit(f"{path}: unknown finding {finding!r}")
            for r in rows:
                key = (finding, r["case_id"])
                if key in seen:
                    raise SystemExit(
                        f"{path}: case {r['case_id']} for {finding} already came from another "
                        "shard. Shards must be disjoint; do not merge a re-run over its own "
                        "earlier output")
                seen.add(key)
                real_flips[finding].append(r)
        meta_path = Path(str(path).replace("_per_case.json", "_meta.json"))
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            n_sampled += int(meta["n_sampled"])
            n_skipped += int(meta["n_skipped"])
        else:
            counts = {len(v) for v in records.values() if v}
            n_sampled += max(counts) if counts else 0
            print(f"{path}: no _meta.json beside it, skipped-count unknown for this shard",
                  flush=True)

    ml_trajectories = trajectories_from_per_case(real_flips)
    print(f"merged {len(args.from_per_case)} shards: {n_sampled} sampled, {n_skipped} skipped",
          flush=True)
    summary = aggregate(ml_trajectories, real_flips, args, n_sampled, n_skipped)
    summary["merged_from"] = [str(p) for p in args.from_per_case]
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    (dest.parent / (dest.stem + "_per_case.json")).write_text(
        json.dumps(real_flips, indent=2) + "\n")
    print("\n" + summary["verdict"])
    print(f"wrote {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=None,
                    help="mimic_test.json, the general 3199-pair cohort. Required for a run; the "
                         "merge (--from-per-case) reads only the committed per-case records and "
                         "never re-samples, so it does not need the cohort file at all")
    ap.add_argument("--stores-dir", type=Path,
                    default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None, help="cap cases actually run; for smoke tests")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0,
                    help="0-based index of this shard; see --num-shards")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split the sampled cases across this many GPU jobs. Each shard takes "
                         "every num_shards-th case (a stride, not a block), so every shard sees "
                         "the same mix of findings and a lost shard does not remove a contiguous "
                         "region of the cohort. A shard writes ONLY its per-case records and a "
                         "meta file; the aggregate is computed once by --from-per-case.")
    ap.add_argument("--from-per-case", nargs="+", type=Path, default=None,
                    help="skip the GPU entirely and aggregate over these committed per-case "
                         "dumps (one per shard). This is the merge step of a sharded run, and "
                         "also the way to re-analyse a finished run without re-generating it.")
    args = ap.parse_args()

    if args.from_per_case:
        merge_shards(args)
        return
    if args.pairs is None:
        raise SystemExit("--pairs is required unless you are merging with --from-per-case")
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit(f"--shard must be in [0, {args.num_shards}), got {args.shard}")

    pairs = [Pair(**r) for r in json.loads(Path(args.pairs).read_text())]
    sampled = sample_pairs(pairs, args.sample, args.seed)
    if args.limit:
        sampled = sampled[:args.limit]
    n_cohort = len(sampled)
    if args.num_shards > 1:
        sampled = shard_of(sampled, args.shard, args.num_shards)
        print(f"shard {args.shard} of {args.num_shards}: {len(sampled)} of {n_cohort} cases",
              flush=True)
    print(f"{len(sampled)} cases sampled from {len(pairs)} (seed {args.seed})", flush=True)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    unembed = build_unembed(model)
    tokenizer = processor.tokenizer

    ml_trajectories: dict[str, list[CaseTrajectory]] = {f: [] for f in ALL_FINDINGS}
    real_flips: dict[str, list[dict]] = {f: [] for f in ALL_FINDINGS}  # case_id, flipped, div
    skipped = 0

    for k, pair in enumerate(sampled):
        try:
            con_final, con_layers = score_case(model, processor, tokenizer, unembed, pair,
                                               pair.concordant_image_id, args.max_new_tokens)
            dis_final, dis_layers = score_case(model, processor, tokenizer, unembed, pair,
                                               pair.discordant_image_id, args.max_new_tokens)
        except Exception as e:                                   # noqa: BLE001
            print(f"  case {pair.case_id}: skipped ({e})", flush=True)
            skipped += 1
            continue

        for finding in ALL_FINDINGS:
            traj = multilabel_trajectory(pair.case_id, finding, con_layers, dis_layers)
            ml_trajectories[finding].append(traj)
            real_flips[finding].append({
                "case_id": pair.case_id,
                "flipped": bool(con_final[finding] != dis_final[finding]),
                "ml_mean_divergence": predictive_score(traj),
                # The whole 0/1 trajectory, so any future re-analysis (a different trailing
                # exclusion, a different summary statistic) is a CPU job on the committed
                # artifact rather than another 600-case GPU run. This is what the leakage
                # sweep needed and what the first version of this driver failed to keep.
                "divergence": [int(v) for v in traj.divergence],
            })
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(sampled)} cases", flush=True)

    print(f"done generating: {len(sampled) - skipped} scored, {skipped} skipped", flush=True)


    if args.num_shards > 1:
        write_shard(args, real_flips, n_sampled=len(sampled), n_skipped=skipped)
        return

    summary = aggregate(ml_trajectories, real_flips, args, len(sampled), skipped)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    # Per-case trajectories, so re-analysing this run (a different exclusion, a different
    # statistic) never costs another 600-case GPU job. No PHI: case ids and 0/1 vectors only.
    per_case = dest.parent / (dest.stem + "_per_case.json")
    per_case.write_text(json.dumps(real_flips, indent=2) + "\n")
    print("\n" + summary["verdict"])
    print(f"wrote {dest}")


def aggregate(ml_trajectories: dict[str, list[CaseTrajectory]],
              real_flips: dict[str, list[dict]],
              args: argparse.Namespace,
              n_sampled: int,
              n_skipped: int) -> dict:
    """Everything after the GPU: pure CPU, so it also runs over committed per-case dumps.

    Factored out of ``main`` so a sharded run and a single run reach identical numbers.
    The shards contribute per-case records and this runs ONCE over their union, rather
    than each shard aggregating its own slice and someone averaging the averages.
    """
    n_scored = n_sampled - n_skipped
    per_finding = {}
    for finding in ALL_FINDINGS:
        part = partition_commitment(ml_trajectories[finding])
        binary_trajs = [binary_trajectory(args.stores_dir, finding, r["case_id"],
                                          args.split, args.variant)
                       for r in real_flips[finding]]
        binary_present = [t for t in binary_trajs if t is not None]
        binary_part = partition_commitment(binary_present) if binary_present else None

        y = np.array([r["flipped"] for r in real_flips[finding]], dtype=int)
        rows_with_binary = [(r, t, ml) for r, t, ml in
                            zip(real_flips[finding], binary_trajs, ml_trajectories[finding])
                            if t is not None]
        auroc_comparison = None
        if rows_with_binary and len(set(r["flipped"] for r, _, _ in rows_with_binary)) > 1:
            y_paired = np.array([r["flipped"] for r, _, _ in rows_with_binary], dtype=int)
            ml_paired = np.array([r["ml_mean_divergence"] for r, _, _ in rows_with_binary])
            bin_paired = np.array([float(np.mean(t.divergence))
                                   for _, t, _ in rows_with_binary])
            point, lo, hi = paired_bootstrap_auroc_diff(y_paired, ml_paired, bin_paired,
                                                        seed=args.seed)
            auroc_comparison = {
                "n_paired": len(rows_with_binary),
                "auroc_multilabel": round(_auroc(y_paired, ml_paired), 4),
                "auroc_binary": round(_auroc(y_paired, bin_paired), 4),
                "diff_multilabel_minus_binary": round(point, 4),
                "diff_ci95": [round(lo, 4), round(hi, 4)],
            }

        leakage_sweep = None
        if rows_with_binary and len(set(r["flipped"] for r, _, _ in rows_with_binary)) > 1:
            leakage_sweep = leakage_sweep_for(
                np.array([r["flipped"] for r, _, _ in rows_with_binary], dtype=int),
                [ml for _, _, ml in rows_with_binary],
                np.array([float(np.mean(t.divergence)) for _, t, _ in rows_with_binary]),
                seed=args.seed)

        per_finding[finding] = {
            "n_cases": len(ml_trajectories[finding]),
            # Named explicitly because 10-of-14 reads as fourteen comparable tests and it is
            # not: the positives per finding run from 1 to 33 out of 600, so the wins are not
            # equally powered. Raised by @duckyquang on #440.
            "n_positive_flips": int(y.sum()),
            "leakage_sweep": leakage_sweep,
            "multilabel_commitment_median": part.median,
            "multilabel_never_diverged_rate": part.never_diverged_rate,
            "binary_commitment_median": binary_part.median if binary_part else None,
            "binary_never_diverged_rate": (binary_part.never_diverged_rate
                                           if binary_part else None),
            "n_binary_matched": len(binary_present),
            "real_flip_rate": round(float(y.mean()), 4) if len(y) else None,
            "auroc_comparison": auroc_comparison,
        }
        print(f"  {finding:28s} ml_median={part.median} bin_median="
              f"{binary_part.median if binary_part else None} "
              f"flip_rate={per_finding[finding]['real_flip_rate']}", flush=True)

    paired_medians = [(f, per_finding[f]["multilabel_commitment_median"],
                      per_finding[f]["binary_commitment_median"])
                     for f in ALL_FINDINGS
                     if per_finding[f]["multilabel_commitment_median"] is not None
                     and per_finding[f]["binary_commitment_median"] is not None]
    depth_pearson_r = None
    if len(paired_medians) >= 3:
        ml = np.array([m for _, m, _ in paired_medians])
        bi = np.array([b for _, _, b in paired_medians])
        if ml.std() > 0 and bi.std() > 0:
            depth_pearson_r = float(np.corrcoef(ml, bi)[0, 1])

    aurocs = [per_finding[f]["auroc_comparison"] for f in ALL_FINDINGS
             if per_finding[f]["auroc_comparison"] is not None]
    ml_wins = sum(1 for a in aurocs if a["diff_ci95"][0] > 0)
    bin_wins = sum(1 for a in aurocs if a["diff_ci95"][1] < 0)

    if ml_wins > bin_wins and ml_wins > 0:
        winner = "multi-label"
    elif bin_wins > ml_wins and bin_wins > 0:
        winner = "binary"
    else:
        winner = "neither clearly"

    # The binary arm's own absolute level, not just the paired difference. "Multi-label beats
    # binary 10-0" invites the reader to picture a close contest between two predictors; the
    # binary arm is actually AT CHANCE, which is a starker and more defensible claim. Raised
    # by @duckyquang on #440.
    bin_aurocs = np.array([a["auroc_binary"] for a in aurocs]) if aurocs else np.array([])
    binary_at_chance = bool(bin_aurocs.size
                            and abs(float(np.median(bin_aurocs)) - 0.5) < 0.1)

    sweep_summary, leakage_holds = summarize_leakage_sweep(per_finding)
    headline_cell = sweep_summary.get(f"exclude_trailing_{HEADLINE_EXCLUSION}") or {}
    headline_wins = headline_cell.get("wins", ml_wins)
    untestable, real_negatives = classify_non_winners(per_finding, HEADLINE_EXCLUSION)

    parts = [
        f"Per-finding commitment-depth correlation (multi-label vs binary, "
        f"n={len(paired_medians)} findings): r={depth_pearson_r}.",
        f"Predictive AUROC for the real open-ended flip, {len(aurocs)} findings with a paired "
        f"binary comparator: multi-label's continuous divergence score wins with a CI "
        f"excluding zero on {headline_wins} at the headline exclusion depth of "
        f"{HEADLINE_EXCLUSION} trailing layers ({ml_wins} before any exclusion), binary "
        f"wins on {bin_wins}.",
    ]

    # State the binary arm's ABSOLUTE level, not only the paired difference: "10-0" invites
    # the reader to picture a close contest, and a predictor sitting on 0.5 is not a weaker
    # predictor, it is no predictor. Raised by @duckyquang on #440.
    if aurocs:
        bin_median = float(np.median(bin_aurocs))
        if binary_at_chance:
            parts.append(
                f"The binary framing sits AT CHANCE in absolute terms (median AUROC "
                f"{bin_median:.3f} over {len(aurocs)} findings), so this is not one predictor "
                f"outperforming another: the multi-label divergence predicts the open-ended "
                f"flip and the binary framing does not.")
        else:
            parts.append(f"The binary framing's own absolute level is median AUROC "
                         f"{bin_median:.3f} over {len(aurocs)} findings.")

    if sweep_summary:
        curve = ", ".join(f"drop {k.rsplit('_', 1)[1]}: {v['median_auroc_multilabel']}"
                          for k, v in sweep_summary.items())
        if leakage_holds:
            win_curve = ", ".join(f"drop {k.rsplit('_', 1)[1]}: {v['wins']}"
                                   for k, v in sweep_summary.items())
            parts.append(
                f"Leakage sweep over trailing-layer exclusions {LEAKAGE_SWEEP_EXCLUSIONS} "
                f"(median multi-label AUROC; {curve}): the signal SURVIVES removing the "
                f"near-identity layers, not just the identity, so this is a trajectory "
                f"result rather than an artifact of reading the answer off layers that "
                f"already contain it. It survives at a cost that has to be quoted with it: "
                f"the per-finding win count falls over the same sweep ({win_curve}).")
        else:
            parts.append(
                f"Leakage sweep over trailing-layer exclusions {LEAKAGE_SWEEP_EXCLUSIONS} "
                f"(median multi-label AUROC; {curve}): the signal COLLAPSES once the "
                f"near-identity layers are removed, so the one-layer exclusion was too "
                f"shallow and this headline must be restated: it measures the readout "
                f"converging on its own output, not a grounding signal.")

    winner_word = winner.upper() if winner != "neither clearly" else "NEITHER"
    parts.append(f"{winner_word} framing's grounding signal predicts the real behavioral "
                 f"flip better on this evidence.")
    if winner == "neither clearly":
        parts.append("Both framings are then unvalidated proxies and the paper must say so "
                     "explicitly.")
    else:
        parts.append(f"The paper should report commitment depth via the {winner} framing, "
                     f"citing #412.")

    # Power, stated in the record rather than left for a reader to reconstruct.
    pos = [per_finding[f]["n_positive_flips"] for f in ALL_FINDINGS]
    parts.append(f"Per-finding positives run from {min(pos)} to {max(pos)} of "
                 f"{n_scored}, so the per-finding wins are NOT equally powered "
                 f"and the count alone must not be read as that many comparable tests.")
    # Naming the two groups is the difference between a restated headline and a weaker one:
    # the untestable findings carry the largest point estimates in the table and failing to
    # separate them turns a power limit into evidence against the effect.
    if real_negatives:
        detail = ", ".join(
            f"{f} (AUROC "
            f"{per_finding[f]['leakage_sweep'][f'exclude_trailing_{HEADLINE_EXCLUSION}']['auroc_multilabel']:.3f}"
            f", {per_finding[f]['n_positive_flips']} positives)" for f in real_negatives)
        parts.append(f"At the headline depth the effect is ABSENT on adequately powered "
                     f"findings: {detail}.")
    if untestable:
        parts.append(f"A further {len(untestable)} finding(s) cannot be tested at this cohort "
                     f"size and are not evidence either way ({', '.join(untestable)}); their "
                     f"CI lower bound sits on the bootstrap floor at one or two positives.")

    verdict = " ".join(parts)

    summary = {
        "task": "#412: multi-label commitment via the open-ended lexicon readout (#86/#91 follow-up)",
        "model": args.model, "revision": args.revision,
        "n_sampled": n_sampled, "n_scored": n_scored, "n_skipped": n_skipped,
        "seed": args.seed, "max_new_tokens": args.max_new_tokens,
        "findings": ALL_FINDINGS,
        "per_finding": per_finding,
        "depth_pearson_r": depth_pearson_r,
        "n_findings_paired_for_depth": len(paired_medians),
        "auroc_multilabel_wins": ml_wins, "auroc_binary_wins": bin_wins,
        "binary_median_auroc": round(float(np.median(bin_aurocs)), 4) if aurocs else None,
        "binary_at_chance": binary_at_chance,
        "leakage_sweep_summary": sweep_summary,
        "leakage_sweep_signal_holds": leakage_holds,
        "verdict": verdict,
    }
    return summary


if __name__ == "__main__":
    main()
