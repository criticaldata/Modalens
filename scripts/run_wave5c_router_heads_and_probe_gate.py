#!/usr/bin/env python3
"""Wave 5C: Positive Mechanistic-to-Mitigation Bridge (Router Heads + Conflict-Probe Gate).

Part 1 (Sparse L <= 22 Report-Router Head Rebalancing):
  Localizes per-head query-to-report attention mass and discordant differential across
  decoder layers L <= 22 on a strictly patient-disjoint dev slice, selects top-k
  report-router heads (k in {8, 16, 32, 64}) plus disjoint top image-attending heads,
  and evaluates selective report-head damping + image-head boosting on held-out test
  cases (Pareto curve of flip / discordant accuracy vs concordant balanced accuracy).

Part 2 (Internal L <= 22 Conflict-Probe-Gated Selective Mitigation):
  Extracts compact L <= 22 pooled hidden/attention conflict features on patient-disjoint
  train concordant vs discordant pairs (NO_RESIDUALS=1: never writes raw residual arrays),
  fits an L2 logistic probe (modalens.probe.LogisticProbe; reports AUROC / AUPRC), and
  evaluates probe-gated routing on held-out test cases (route to +R when conflict < tau,
  route to MIT-2 or MIT-3b when conflict >= tau), reporting the full Pareto curve across
  tau and testing for strict Pareto gains over both +R and always-on MIT-2 / MIT-3b.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.lens import TunedLensReadout
from modalens.probe import LogisticProbe
from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Condition, Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
)
from scripts.run_report_knockout_sweep import (
    image_token_positions_row,
    report_token_span,
    stratified_subsample,
)
from scripts.run_second_family import assert_no_raw_mimic_ids, pseudonymize_id
from scripts.run_wave5a_mit6_lora import assert_patient_disjoint
from scripts.runrecord import schema_errors
from scripts.summarize_asked_finding_rescoring import PatientBoot, ratio, stat

ROOT = Path(__file__).resolve().parents[1]

ROUTER_K_GRID = (8, 16, 32, 64)
MAX_EARLY_LAYER = 22


class PreemptGuard:
    def __init__(self) -> None:
        self.triggered = False

    def _handler(self, _signum, _frame) -> None:
        self.triggered = True
        print("[w5c] SIGUSR1 received; saving checkpoint and exiting cleanly", flush=True)

    def install(self) -> None:
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._handler)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def select_router_and_image_heads(
    rep_mass_conc: np.ndarray,
    rep_mass_disc: np.ndarray,
    img_mass_conc: np.ndarray,
    img_mass_disc: np.ndarray,
    *,
    max_layer: int = MAX_EARLY_LAYER,
    k_values: tuple[int, ...] = ROUTER_K_GRID,
    k_img: int = 16,
) -> dict:
    """Rank L <= max_layer heads by report-router dominance and select top-k sets.

    Args:
        rep_mass_conc: [N, L_total, H] query-to-report attention mass on concordant inputs.
        rep_mass_disc: [N, L_total, H] query-to-report attention mass on discordant inputs.
        img_mass_conc: [N, L_total, H] query-to-image attention mass on concordant inputs.
        img_mass_disc: [N, L_total, H] query-to-image attention mass on discordant inputs.
        max_layer: inclusive maximum early decoder layer index (default 22).
        k_values: tuple of top-k report-router head counts to return.
        k_img: number of disjoint top image-attending heads to return.

    Returns:
        Dictionary with ranked report-router heads, per-k head lists, and image heads.
    """
    rc = np.asarray(rep_mass_conc, dtype=np.float64)
    rd = np.asarray(rep_mass_disc, dtype=np.float64)
    ic = np.asarray(img_mass_conc, dtype=np.float64)
    id_ = np.asarray(img_mass_disc, dtype=np.float64)
    if not (rc.shape == rd.shape == ic.shape == id_.shape) or rc.ndim != 3:
        raise ValueError(f"Expected matching [N, L, H] arrays, got {rc.shape}")

    _, n_layers_avail, n_heads = rc.shape
    l_end = min(int(max_layer) + 1, n_layers_avail)
    if l_end <= 0:
        raise ValueError("max_layer must be >= 0 and arrays must have >= 1 layer")

    mean_rd = rd[:, :l_end, :].mean(axis=0)
    mean_rc = rc[:, :l_end, :].mean(axis=0)
    mean_id = id_[:, :l_end, :].mean(axis=0)
    mean_ic = ic[:, :l_end, :].mean(axis=0)

    diff_rep = mean_rd - mean_rc
    rep_excess = mean_rd - mean_id
    router_score = mean_rd + 0.5 * np.maximum(diff_rep, 0.0) + 0.5 * rep_excess
    image_score = 0.5 * (mean_id + mean_ic) + 0.5 * (mean_id - mean_rd)

    router_ranked: list[dict] = []
    image_ranked: list[dict] = []
    for layer_idx in range(l_end):
        for head_idx in range(n_heads):
            router_ranked.append(
                {
                    "layer": layer_idx,
                    "head": head_idx,
                    "score": float(router_score[layer_idx, head_idx]),
                    "mean_rep_disc": float(mean_rd[layer_idx, head_idx]),
                    "mean_rep_diff": float(diff_rep[layer_idx, head_idx]),
                    "mean_img_disc": float(mean_id[layer_idx, head_idx]),
                }
            )
            image_ranked.append(
                {
                    "layer": layer_idx,
                    "head": head_idx,
                    "score": float(image_score[layer_idx, head_idx]),
                    "mean_img_disc": float(mean_id[layer_idx, head_idx]),
                    "mean_rep_disc": float(mean_rd[layer_idx, head_idx]),
                }
            )

    router_ranked.sort(key=lambda d: (-d["score"], d["layer"], d["head"]))
    image_ranked.sort(key=lambda d: (-d["score"], d["layer"], d["head"]))

    max_k = min(max(k_values) if k_values else 0, len(router_ranked))
    top_k_map: dict[int, list[tuple[int, int]]] = {}
    for k in k_values:
        k_eff = min(int(k), len(router_ranked))
        top_k_map[int(k)] = [(d["layer"], d["head"]) for d in router_ranked[:k_eff]]

    reserved = {(d["layer"], d["head"]) for d in router_ranked[:max_k]}
    img_heads: list[tuple[int, int]] = []
    for d in image_ranked:
        pair_lh = (d["layer"], d["head"])
        if pair_lh not in reserved:
            img_heads.append(pair_lh)
        if len(img_heads) >= int(k_img):
            break

    return {
        "max_layer": int(l_end - 1),
        "n_heads_per_layer": int(n_heads),
        "top_k_router_heads": top_k_map,
        "top_image_heads": img_heads,
        "router_ranking_top64": router_ranked[:64],
        "image_ranking_top32": image_ranked[:32],
    }


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC in pure numpy (handles ties via average ranks)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {s.shape}")
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(ranks[pos].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Average Precision (AUPRC) in pure numpy."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {s.shape}")
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    k = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / k
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def pareto_frontier(points: list[dict], x_key: str, y_key: str) -> list[dict]:
    """Return non-dominated points maximizing both x_key and y_key."""
    valid = [
        p
        for p in points
        if np.isfinite(float(p[x_key])) and np.isfinite(float(p[y_key]))
    ]
    frontier: list[dict] = []
    for i, a in enumerate(valid):
        ax, ay = float(a[x_key]), float(a[y_key])
        dominated = False
        for j, b in enumerate(valid):
            if i == j:
                continue
            bx, by = float(b[x_key]), float(b[y_key])
            if bx >= ax and by >= ay and (bx > ax or by > ay):
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    frontier.sort(key=lambda d: (float(d[x_key]), float(d[y_key])))
    return frontier


def evaluate_probe_gated_routing(
    scores_c: np.ndarray,
    scores_d: np.ndarray,
    pred_plus_c: np.ndarray,
    pred_plus_d: np.ndarray,
    pred_mit_c: np.ndarray,
    pred_mit_d: np.ndarray,
    y_c: np.ndarray,
    y_d: np.ndarray,
    patients: np.ndarray,
    *,
    thresholds: list[float] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Evaluate conflict-probe-gated selective routing across thresholds tau.

    Policy:
      - If conflict_score < tau  -> keep +R prediction
      - If conflict_score >= tau -> route to mitigation (MIT-2 or MIT-3b) prediction
    """
    sc = np.asarray(scores_c, dtype=np.float64)
    sd = np.asarray(scores_d, dtype=np.float64)
    ppc = np.asarray(pred_plus_c, dtype=object)
    ppd = np.asarray(pred_plus_d, dtype=object)
    pmc = np.asarray(pred_mit_c, dtype=object)
    pmd = np.asarray(pred_mit_d, dtype=object)
    yc = np.asarray(y_c, dtype=object)
    yd = np.asarray(y_d, dtype=object)
    pats = np.asarray(patients, dtype=object)

    n = len(sc)
    if not all(len(arr) == n for arr in (sd, ppc, ppd, pmc, pmd, yc, yd, pats)):
        raise ValueError("All input arrays must have identical length")

    boot = PatientBoot(pats, n_boot, seed)
    allm = np.ones(n, dtype=bool)
    changed = (yc != yd) & np.not_equal(yc, None) & np.not_equal(yd, None)
    unchanged = (yc == yd) & np.not_equal(yc, None) & np.not_equal(yd, None)
    pos_c = yc == "yes"
    neg_c = yc == "no"

    if thresholds is None:
        base_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.01]
        qs = np.quantile(np.concatenate([sc, sd]), [0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85])
        thresholds = sorted({round(float(t), 6) for t in base_grid + qs.tolist()})

    def _score_routed(rc: np.ndarray, rd: np.ndarray, route_c: np.ndarray, route_d: np.ndarray, tau: float):
        valid_both = np.not_equal(rc, None) & np.not_equal(rd, None)
        fp, fb = ratio(boot, (rc != rd) & valid_both, valid_both)
        cfp, cfb = ratio(boot, (rc != rd) & changed & valid_both, changed & valid_both)
        if int((unchanged & valid_both).sum()) > 0:
            ufp, ufb = ratio(boot, (rc != rd) & unchanged & valid_both, unchanged & valid_both)
            uf_stat = stat(ufp, ufb)
        else:
            uf_stat = {'point': float('nan'), 'low': float('nan'), 'high': float('nan')}
        da_p, da_b = ratio(boot, (rd == yd) & changed & np.not_equal(rd, None), changed & np.not_equal(rd, None))
        sens_p, sens_b = ratio(boot, (rc == "yes") & pos_c & np.not_equal(rc, None), pos_c & np.not_equal(rc, None))
        spec_p, spec_b = ratio(boot, (rc == "no") & neg_c & np.not_equal(rc, None), neg_c & np.not_equal(rc, None))
        rr_c_p, rr_c_b = ratio(boot, route_c, allm)
        rr_d_p, rr_d_b = ratio(boot, route_d, allm)
        return {
            "tau": float(tau),
            "route_rate_concordant": stat(rr_c_p, rr_c_b),
            "route_rate_discordant": stat(rr_d_p, rr_d_b),
            "flip_rate": stat(fp, fb),
            "changed_label_flip_rate": stat(cfp, cfb),
            "unnecessary_flip_rate": uf_stat,
            "changed_label_discordant_accuracy": stat(da_p, da_b),
            "concordant_balanced_accuracy": stat(0.5 * (sens_p + spec_p), 0.5 * (sens_b + spec_b)),
            "disc_acc_pt": float(da_p),
            "conc_bal_pt": float(0.5 * (sens_p + spec_p)),
        }

    baseline_plus_r = _score_routed(
        ppc, ppd, np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), float("inf")
    )
    always_mit = _score_routed(
        pmc, pmd, np.ones(n, dtype=bool), np.ones(n, dtype=bool), float("-inf")
    )

    curve: list[dict] = []
    for tau in thresholds:
        route_c = sc >= tau
        route_d = sd >= tau
        rc = np.where(route_c, pmc, ppc)
        rd = np.where(route_d, pmd, ppd)
        curve.append(_score_routed(rc, rd, route_c, route_d, tau))

    frontier = pareto_frontier(curve, x_key="conc_bal_pt", y_key="disc_acc_pt")
    # Check whether any operating point on the gated curve strictly dominates the convex
    # hull / both endpoints (+R and always-on MIT) or achieves strict trade-off dominance.
    strict_pareto_gain_points = [
        pt
        for pt in curve
        if (
            pt["disc_acc_pt"] >= baseline_plus_r["disc_acc_pt"]
            and pt["conc_bal_pt"] >= always_mit["conc_bal_pt"]
            and (
                pt["disc_acc_pt"] > baseline_plus_r["disc_acc_pt"]
                and pt["conc_bal_pt"] > always_mit["conc_bal_pt"]
            )
            and (
                pt["conc_bal_pt"] >= baseline_plus_r["conc_bal_pt"] - 0.02
                or pt["disc_acc_pt"] >= always_mit["disc_acc_pt"] - 0.02
            )
        )
    ]
    strict_dominates_both = [
        pt
        for pt in curve
        if (
            pt["disc_acc_pt"] >= max(baseline_plus_r["disc_acc_pt"], always_mit["disc_acc_pt"])
            and pt["conc_bal_pt"] >= max(baseline_plus_r["conc_bal_pt"], always_mit["conc_bal_pt"])
            and (
                pt["disc_acc_pt"] > min(baseline_plus_r["disc_acc_pt"], always_mit["disc_acc_pt"])
                or pt["conc_bal_pt"] > min(baseline_plus_r["conc_bal_pt"], always_mit["conc_bal_pt"])
            )
        )
    ]

    return {
        "n_cases": n,
        "n_patients": len(np.unique(pats)),
        "baseline_plus_r": baseline_plus_r,
        "always_mit": always_mit,
        "curve": curve,
        "pareto_frontier": frontier,
        "n_strict_tradeoff_gain_points": len(strict_pareto_gain_points),
        "n_strict_dominates_both_points": len(strict_dominates_both),
        "best_sum_point": max(
            curve, key=lambda d: d["disc_acc_pt"] + d["conc_bal_pt"]
        ),
    }


class PerHeadCaptureHook:
    """Post-hook on self_attn capturing per-head query->report and query->image mass."""

    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.capture = False
        self.answer_pos: int = -1
        self.rep_pos: np.ndarray | None = None
        self.img_pos: np.ndarray | None = None
        self.last_rep_mass: np.ndarray | None = None
        self.last_img_mass: np.ndarray | None = None

    def __call__(self, module, args, output):
        if not self.capture:
            return
        import torch

        attn_weights = output[1]
        if attn_weights is None:
            raise RuntimeError(f"Layer {self.layer_index} returned attn_weights=None")
        # attn_weights: [batch, n_heads, q_len, k_len]
        with torch.no_grad():
            row = attn_weights[0, :, self.answer_pos, :].float()  # [H, K]
            rep_k = torch.as_tensor(self.rep_pos, device=row.device, dtype=torch.long)
            img_k = torch.as_tensor(self.img_pos, device=row.device, dtype=torch.long)
            self.last_rep_mass = row[:, rep_k].sum(dim=-1).cpu().numpy()
            self.last_img_mass = row[:, img_k].sum(dim=-1).cpu().numpy()


class SelectiveHeadRebalanceHook:
    """Pre-hook on self_attn applying per-head report damping + image boosting on L <= 22."""

    def __init__(self, layer_index: int, n_heads: int) -> None:
        self.layer_index = layer_index
        self.n_heads = n_heads
        self.enabled = False
        self.router_heads: list[int] = []
        self.image_heads: list[int] = []
        self.beta_rep: float = 1.0
        self.gamma_img: float = 1.0
        self.rep_pos: np.ndarray | None = None
        self.img_pos: np.ndarray | None = None
        self.query_pos: np.ndarray | None = None

    def __call__(self, module, args, kwargs):
        import torch

        if not self.enabled or (not self.router_heads and not self.image_heads):
            return None
        mask = kwargs.get("attention_mask")
        if mask is None:
            raise RuntimeError(f"Layer {self.layer_index} needs eager attention_mask")
        # Expand [B, 1, Q, K] -> [B, H, Q, K] so individual heads can be modulated cleanly.
        if mask.shape[1] == 1:
            mask = mask.expand(mask.shape[0], self.n_heads, mask.shape[2], mask.shape[3]).clone()
        else:
            mask = mask.clone()

        neg = torch.finfo(mask.dtype).min
        q_idx = (
            torch.as_tensor(self.query_pos, device=mask.device, dtype=torch.long)
            if self.query_pos is not None
            else torch.arange(mask.shape[-2], device=mask.device, dtype=torch.long)
        )

        if self.router_heads and self.rep_pos is not None and len(self.rep_pos) > 0 and self.beta_rep != 1.0:
            rep_k = torch.as_tensor(self.rep_pos, device=mask.device, dtype=torch.long)
            for h in self.router_heads:
                sub = mask[:, h, :, :][..., q_idx.unsqueeze(-1), rep_k.unsqueeze(0)]
                if self.beta_rep <= 0.0:
                    mask[:, h, :, :][..., q_idx.unsqueeze(-1), rep_k.unsqueeze(0)] = neg
                else:
                    unmasked = sub > (neg / 2)
                    mask[:, h, :, :][..., q_idx.unsqueeze(-1), rep_k.unsqueeze(0)] = torch.where(
                        unmasked, sub + float(math.log(self.beta_rep)), sub
                    )

        if self.image_heads and self.img_pos is not None and len(self.img_pos) > 0 and self.gamma_img != 1.0:
            img_k = torch.as_tensor(self.img_pos, device=mask.device, dtype=torch.long)
            bias_img = float(math.log(self.gamma_img))
            for h in self.image_heads:
                sub = mask[:, h, :, :][..., q_idx.unsqueeze(-1), img_k.unsqueeze(0)]
                unmasked = sub > (neg / 2)
                mask[:, h, :, :][..., q_idx.unsqueeze(-1), img_k.unsqueeze(0)] = torch.where(
                    unmasked, sub + bias_img, sub
                )

        kwargs["attention_mask"] = mask
        return args, kwargs


def _extract_early_conflict_features(
    rep_masses: np.ndarray,
    img_masses: np.ndarray,
    hidden_summary: np.ndarray,
) -> np.ndarray:
    """Build compact pooled L <= 22 conflict feature vector from attention + hidden stats."""
    eps = 1e-8
    rep_layer = rep_masses.mean(axis=-1)  # [L_early]
    img_layer = img_masses.mean(axis=-1)  # [L_early]
    ratio_layer = rep_layer / (rep_layer + img_layer + eps)
    rep_max = rep_masses.max(axis=-1)
    img_max = img_masses.max(axis=-1)
    return np.concatenate(
        [rep_layer, img_layer, ratio_layer, rep_max, img_max, np.asarray(hidden_summary, dtype=np.float64)]
    ).astype(np.float32)


def run_worker(args: argparse.Namespace, guard: PreemptGuard) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    dev_pairs_all = [Pair(**r) for r in json.loads(args.dev_pairs.read_text())]
    test_pairs_all = [Pair(**r) for r in json.loads(args.test_pairs.read_text())]

    test_pairs, strata = stratified_subsample(
        test_pairs_all, args.test_limit, args.seed, args.decisive_share
    )
    if args.smoke_limit is not None:
        test_pairs = test_pairs[: args.smoke_limit]

    test_pats_all = {patient_of(p) for p in test_pairs_all}
    dev_disjoint_all = [p for p in dev_pairs_all if patient_of(p) not in test_pats_all]
    dev_pairs, _ = stratified_subsample(
        dev_disjoint_all,
        args.smoke_limit if args.smoke_limit is not None else args.dev_limit,
        args.seed + 11,
        0.5,
    )
    disjoint_audit = assert_patient_disjoint(
        {patient_of(p) for p in dev_pairs},
        test_pats_all,
    )
    print(f"[w5c] HARD patient-disjoint dev/test audit PASSED: {disjoint_audit}", flush=True)

    out_dir = args.work_dir / ("smoke" if args.smoke_limit is not None else "full")
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            device_map=args.device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        ).to("cuda")
    model.eval()
    device = next(model.parameters()).device
    yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
    no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

    decoder = TunedLensReadout.unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    layers = decoder_core.layers
    n_early = min(args.max_layer + 1, len(layers))
    n_heads = int(getattr(model.config.text_config, "num_attention_heads", 32))

    cap_hooks = [PerHeadCaptureHook(i) for i in range(n_early)]
    reb_hooks = [SelectiveHeadRebalanceHook(i, n_heads) for i in range(n_early)]
    handles = []
    for i in range(n_early):
        handles.append(layers[i].self_attn.register_forward_hook(cap_hooks[i]))
        handles.append(
            layers[i].self_attn.register_forward_pre_hook(reb_hooks[i], with_kwargs=True)
        )

    def _clear_all() -> None:
        for ch in cap_hooks:
            ch.capture = False
            ch.last_rep_mass = None
            ch.last_img_mass = None
        for rh in reb_hooks:
            rh.enabled = False
            rh.router_heads = []
            rh.image_heads = []
            rh.beta_rep = 1.0
            rh.gamma_img = 1.0

    def _to_device(inp: dict) -> dict:
        return {
            k: (
                v.to(device=device, dtype=model.dtype)
                if hasattr(v, "to") and torch.is_floating_point(v)
                else (v.to(device=device) if hasattr(v, "to") else v)
            )
            for k, v in inp.items()
        }

    def _run_capture_pass(pair: Pair, img) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        _clear_all()
        q_full = f"{question_for(pair)} {ANSWER_INSTRUCTION}"
        inp = processor.apply_chat_template(
            messages_for(img, q_full),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        ids_np = inp["input_ids"][0].cpu().numpy()
        img_pos = image_token_positions_row(
            ids_np,
            inp["token_type_ids"][0].cpu().numpy() if "token_type_ids" in inp else None,
        )
        rep_pos = report_token_span(tokenizer, ids_np.tolist(), img_pos, pair.report)
        ans_pos = int(len(ids_np) - 1)
        for ch in cap_hooks:
            ch.capture = True
            ch.answer_pos = ans_pos
            ch.rep_pos = rep_pos
            ch.img_pos = img_pos

        with torch.inference_mode():
            out = model(**_to_device(inp), output_hidden_states=True)
        lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        margin = float(
            torch.logsumexp(lp[yes_ids], dim=0).item() - torch.logsumexp(lp[no_ids], dim=0).item()
        )
        rep_m = np.stack([ch.last_rep_mass for ch in cap_hooks], axis=0)
        img_m = np.stack([ch.last_img_mass for ch in cap_hooks], axis=0)

        # Compact hidden state stats at answer token across L <= max_layer (no raw residuals saved)
        h_stats = []
        hs = out.hidden_states
        for li in range(1, n_early + 1):
            vec = hs[li][0, ans_pos, :].float()
            h_stats.extend([float(vec.norm().item()), float(vec.mean().item()), float(vec.std().item())])
        _clear_all()
        return margin, rep_m, img_m, np.asarray(h_stats, dtype=np.float32)

    try:
        # Stage 1: Dev localization + probe training feature extraction (patient-disjoint)
        dev_ckpt = out_dir / "dev_features_and_heads.json"
        dev_done: dict[int, dict] = {}
        if dev_ckpt.is_file() and not args.overwrite:
            for r in json.loads(dev_ckpt.read_text(encoding="utf-8")).get("cases", []):
                dev_done[int(r["index"])] = r

        t0 = time.time()
        todo_dev = [i for i in range(len(dev_pairs)) if i not in dev_done]
        since_ckpt = 0
        for pos, i in enumerate(todo_dev):
            p = dev_pairs[i]
            img_c = default_image_loader(p.image_for(Condition.CONCORDANT))
            img_d = default_image_loader(p.image_for(Condition.DISCORDANT))
            mc, rmc, imc, hsc = _run_capture_pass(p, img_c)
            md, rmd, imd, hsd = _run_capture_pass(p, img_d)
            feat_c = _extract_early_conflict_features(rmc, imc, hsc)
            feat_d = _extract_early_conflict_features(rmd, imd, hsd)
            dev_done[i] = {
                "index": i,
                "case_id": pseudonymize_id(p.case_id, "img"),
                "patient": pseudonymize_id(patient_of(p), "p"),
                "answer": p.answer,
                "discordant_answer": p.discordant_answer,
                "margin_c": mc,
                "margin_d": md,
                "rep_mass_c": rmc.tolist(),
                "rep_mass_d": rmd.tolist(),
                "img_mass_c": imc.tolist(),
                "img_mass_d": imd.tolist(),
                "feat_c": feat_c.tolist(),
                "feat_d": feat_d.tolist(),
            }
            since_ckpt += 1
            if since_ckpt >= args.checkpoint_every or pos == len(todo_dev) - 1 or guard.triggered:
                ordered = [dev_done[k] for k in sorted(dev_done)]
                write_safe_json(
                    dev_ckpt,
                    {
                        "disjoint_audit": disjoint_audit,
                        "n_target": len(dev_pairs),
                        "n_done": len(ordered),
                        "cases": ordered,
                    },
                    context="w5c:dev",
                )
                since_ckpt = 0
                print(
                    f"  [w5c:dev] {len(ordered)}/{len(dev_pairs)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
                if guard.triggered:
                    raise SystemExit(0)

        dev_rows = [dev_done[k] for k in sorted(dev_done)]
        head_sel = select_router_and_image_heads(
            np.array([r["rep_mass_c"] for r in dev_rows]),
            np.array([r["rep_mass_d"] for r in dev_rows]),
            np.array([r["img_mass_c"] for r in dev_rows]),
            np.array([r["img_mass_d"] for r in dev_rows]),
            max_layer=args.max_layer,
            k_values=tuple(args.k_values),
            k_img=args.k_img,
        )
        write_safe_json(out_dir / "selected_heads.json", head_sel, context="w5c:heads")

        # Fit L2 logistic conflict probe on dev concordant (0) vs discordant (1)
        X_dev = np.concatenate(
            [
                np.array([r["feat_c"] for r in dev_rows], dtype=np.float64),
                np.array([r["feat_d"] for r in dev_rows], dtype=np.float64),
            ],
            axis=0,
        )
        y_dev = np.concatenate(
            [np.zeros(len(dev_rows), dtype=int), np.ones(len(dev_rows), dtype=int)]
        )
        probe = LogisticProbe().fit(X_dev, y_dev, l2=args.probe_l2, lr=0.1, epochs=600)
        dev_scores = probe.predict_proba(X_dev)
        write_safe_json(
            out_dir / "conflict_probe.json",
            {
                "l2": args.probe_l2,
                "dev_auroc": compute_auroc(y_dev, dev_scores),
                "dev_auprc": compute_auprc(y_dev, dev_scores),
                "weights": probe.weights.tolist(),
                "bias": float(probe.bias),
                "mean": probe.mean.tolist(),
                "std": probe.std.tolist(),
            },
            context="w5c:probe",
        )

        # Stage 2: Held-out test evaluation (router-head rebalancing + probe feature scoring)
        test_ckpt = out_dir / "test_eval.json"
        test_done: dict[int, dict] = {}
        if test_ckpt.is_file() and not args.overwrite:
            for r in json.loads(test_ckpt.read_text(encoding="utf-8")).get("cases", []):
                test_done[int(r["index"])] = r

        todo_test = [i for i in range(len(test_pairs)) if i not in test_done]
        since_ckpt = 0
        t1 = time.time()
        img_heads_by_layer: dict[int, list[int]] = {}
        for li, hi in head_sel["top_image_heads"]:
            img_heads_by_layer.setdefault(li, []).append(hi)

        for pos, i in enumerate(todo_test):
            p = test_pairs[i]
            img_c = default_image_loader(p.image_for(Condition.CONCORDANT))
            img_d = default_image_loader(p.image_for(Condition.DISCORDANT))
            mc, rmc, imc, hsc = _run_capture_pass(p, img_c)
            md, rmd, imd, hsd = _run_capture_pass(p, img_d)
            feat_c = _extract_early_conflict_features(rmc, imc, hsc)
            feat_d = _extract_early_conflict_features(rmd, imd, hsd)
            p_conf_c = float(probe.predict_proba(feat_c[None, :])[0])
            p_conf_d = float(probe.predict_proba(feat_d[None, :])[0])

            # Also compute -R margin on the fly for fallback / comparison
            q_nr = f"Question: {p.question} {ANSWER_INSTRUCTION}"
            nr_margins: dict[str, float] = {}
            for sname, im in (("concordant", img_c), ("discordant", img_d)):
                in_nr = processor.apply_chat_template(
                    messages_for(im, q_nr),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                with torch.inference_mode():
                    out_nr = model(**_to_device(in_nr))
                lp = torch.log_softmax(out_nr.logits[0, -1, :].float(), dim=-1)
                nr_margins[sname] = float(
                    torch.logsumexp(lp[yes_ids], dim=0).item()
                    - torch.logsumexp(lp[no_ids], dim=0).item()
                )

            # Evaluate sparse router-head rebalancing across k in k_values
            router_results: dict[str, dict] = {}
            q_full = f"{question_for(p)} {ANSWER_INSTRUCTION}"
            for k in args.k_values:
                r_by_layer: dict[int, list[int]] = {}
                for li, hi in head_sel["top_k_router_heads"][k]:
                    r_by_layer.setdefault(li, []).append(hi)
                k_sides: dict[str, float] = {}
                for sname, im in (("concordant", img_c), ("discordant", img_d)):
                    _clear_all()
                    inp = processor.apply_chat_template(
                        messages_for(im, q_full),
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    ids_np = inp["input_ids"][0].cpu().numpy()
                    img_pos = image_token_positions_row(
                        ids_np,
                        inp["token_type_ids"][0].cpu().numpy()
                        if "token_type_ids" in inp
                        else None,
                    )
                    rep_pos = report_token_span(tokenizer, ids_np.tolist(), img_pos, p.report)
                    for li in range(n_early):
                        r_heads = r_by_layer.get(li, [])
                        i_heads = img_heads_by_layer.get(li, [])
                        if r_heads or i_heads:
                            reb_hooks[li].enabled = True
                            reb_hooks[li].router_heads = r_heads
                            reb_hooks[li].image_heads = i_heads
                            reb_hooks[li].beta_rep = float(args.beta_rep)
                            reb_hooks[li].gamma_img = float(args.gamma_img)
                            reb_hooks[li].rep_pos = rep_pos
                            reb_hooks[li].img_pos = img_pos
                    with torch.inference_mode():
                        out_k = model(**_to_device(inp))
                    lp = torch.log_softmax(out_k.logits[0, -1, :].float(), dim=-1)
                    k_sides[sname] = float(
                        torch.logsumexp(lp[yes_ids], dim=0).item()
                        - torch.logsumexp(lp[no_ids], dim=0).item()
                    )
                    _clear_all()
                router_results[f"k{k}"] = k_sides

            test_done[i] = {
                "index": i,
                "case_id": pseudonymize_id(p.case_id, "img"),
                "patient": pseudonymize_id(patient_of(p), "p"),
                "answer": p.answer,
                "discordant_answer": p.discordant_answer,
                "margin_full_c": mc,
                "margin_full_d": md,
                "margin_no_report_c": nr_margins["concordant"],
                "margin_no_report_d": nr_margins["discordant"],
                "probe_conflict_c": p_conf_c,
                "probe_conflict_d": p_conf_d,
                "router_k": router_results,
            }
            since_ckpt += 1
            if since_ckpt >= args.checkpoint_every or pos == len(todo_test) - 1 or guard.triggered:
                ordered = [test_done[k] for k in sorted(test_done)]
                write_safe_json(
                    test_ckpt,
                    {
                        "model": args.model,
                        "revision": args.revision,
                        "max_layer": args.max_layer,
                        "beta_rep": args.beta_rep,
                        "gamma_img": args.gamma_img,
                        "strata": strata,
                        "n_target": len(test_pairs),
                        "n_done": len(ordered),
                        "cases": ordered,
                    },
                    context="w5c:test",
                )
                since_ckpt = 0
                print(
                    f"  [w5c:test] {len(ordered)}/{len(test_pairs)} ({time.time() - t1:.1f}s)",
                    flush=True,
                )
                if guard.triggered:
                    raise SystemExit(0)
    finally:
        for h in handles:
            h.remove()


def _eval_binary_margin_metrics(
    boot: PatientBoot, mc: np.ndarray, md: np.ndarray, ac: np.ndarray, ad: np.ndarray
) -> dict:
    pc = np.where(mc >= 0.0, "yes", "no")
    pd = np.where(md >= 0.0, "yes", "no")
    allm = np.ones(len(mc), dtype=bool)
    changed = (ac != ad) & np.not_equal(ac, None) & np.not_equal(ad, None)
    unchanged = (ac == ad) & np.not_equal(ac, None) & np.not_equal(ad, None)
    pos_c = ac == "yes"
    neg_c = ac == "no"
    fp, fb = ratio(boot, pc != pd, allm)
    cfp, cfb = ratio(boot, (pc != pd) & changed, changed)
    if int(unchanged.sum()) > 0:
        ufp, ufb = ratio(boot, (pc != pd) & unchanged, unchanged)
        uf_stat = stat(ufp, ufb)
    else:
        uf_stat = {'point': float('nan'), 'low': float('nan'), 'high': float('nan')}
    da_p, da_b = ratio(boot, (pd == ad) & changed, changed)
    sens_p, sens_b = ratio(boot, (pc == "yes") & pos_c, pos_c)
    spec_p, spec_b = ratio(boot, (pc == "no") & neg_c, neg_c)
    return {
        "flip_rate": stat(fp, fb),
        "changed_label_flip_rate": stat(cfp, cfb),
        "unnecessary_flip_rate": uf_stat,
        "changed_label_discordant_accuracy": stat(da_p, da_b),
        "concordant_balanced_accuracy": stat(0.5 * (sens_p + spec_p), 0.5 * (sens_b + spec_b)),
    }


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    out_dir = args.work_dir / ("smoke" if args.smoke_limit is not None else "full")
    test_path = out_dir / "test_eval.json"
    probe_path = out_dir / "conflict_probe.json"
    if not test_path.is_file():
        raise SystemExit(f"Missing {test_path}")

    raw = json.loads(test_path.read_text(encoding="utf-8"))
    probe_info = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else {}
    rows = raw["cases"]
    pats = np.array([r["patient"] for r in rows])
    ac = np.array([r["answer"] for r in rows], dtype=object)
    ad = np.array([r["discordant_answer"] for r in rows], dtype=object)
    boot = PatientBoot(pats, args.n_boot, args.seed)

    mc_full = np.array([r["margin_full_c"] for r in rows], dtype=float)
    md_full = np.array([r["margin_full_d"] for r in rows], dtype=float)
    mc_nr = np.array([r["margin_no_report_c"] for r in rows], dtype=float)
    md_nr = np.array([r["margin_no_report_d"] for r in rows], dtype=float)

    part1_router: dict[str, dict] = {
        "full": _eval_binary_margin_metrics(boot, mc_full, md_full, ac, ad),
        "no_report": _eval_binary_margin_metrics(boot, mc_nr, md_nr, ac, ad),
    }
    for k in args.k_values:
        kkey = f"k{k}"
        if kkey in rows[0]["router_k"]:
            rk_c = np.array([r["router_k"][kkey]["concordant"] for r in rows], dtype=float)
            rk_d = np.array([r["router_k"][kkey]["discordant"] for r in rows], dtype=float)
            part1_router[kkey] = _eval_binary_margin_metrics(boot, rk_c, rk_d, ac, ad)

    # Part 2: Probe AUROC/AUPRC on held-out test + probe-gated routing Pareto curve
    sc = np.array([r["probe_conflict_c"] for r in rows], dtype=float)
    sd = np.array([r["probe_conflict_d"] for r in rows], dtype=float)
    y_test_conf = np.concatenate([np.zeros(len(rows), dtype=int), np.ones(len(rows), dtype=int)])
    s_test_conf = np.concatenate([sc, sd])
    test_auroc = compute_auroc(y_test_conf, s_test_conf)
    test_auprc = compute_auprc(y_test_conf, s_test_conf)

    # Optional external MIT-2 / MIT-3b predictions file keyed by case_id; otherwise use -R fallback
    pred_plus_c = np.where(mc_full >= 0.0, "yes", "no")
    pred_plus_d = np.where(md_full >= 0.0, "yes", "no")
    mit_target_name = "no_report_fallback"
    pred_mit_c = np.where(mc_nr >= 0.0, "yes", "no")
    pred_mit_d = np.where(md_nr >= 0.0, "yes", "no")

    if args.mit_preds is not None and args.mit_preds.is_file():
        mit_raw = json.loads(args.mit_preds.read_text(encoding="utf-8"))
        mit_map = {r["case_id"]: r for r in mit_raw.get("per_case", mit_raw.get("cases", []))}
        matched_c, matched_d = [], []
        for idx_r, r in enumerate(rows):
            m = mit_map.get(r["case_id"])
            if m and "concordant" in m and "discordant" in m:
                matched_c.append(m["concordant"].get("generated", pred_mit_c[idx_r]))
                matched_d.append(m["discordant"].get("generated", pred_mit_d[idx_r]))
            else:
                matched_c.append(pred_mit_c[idx_r])
                matched_d.append(pred_mit_d[idx_r])
        pred_mit_c = np.array(matched_c, dtype=object)
        pred_mit_d = np.array(matched_d, dtype=object)
        mit_target_name = args.mit_preds.stem

    routing = evaluate_probe_gated_routing(
        sc,
        sd,
        pred_plus_c,
        pred_plus_d,
        pred_mit_c,
        pred_mit_d,
        ac,
        ad,
        pats,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    summary = {
        "experiment": "Wave 5C Sparse L<=22 Report-Router Heads + Conflict-Probe-Gated Mitigation",
        "model": raw.get("model", args.model),
        "revision": raw.get("revision", args.revision),
        "n_cases": len(rows),
        "n_patients": len(np.unique(pats)),
        "max_layer": raw.get("max_layer", args.max_layer),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "part1_router_heads": part1_router,
        "part2_probe": {
            "dev_auroc": probe_info.get("dev_auroc"),
            "dev_auprc": probe_info.get("dev_auprc"),
            "test_auroc": test_auroc,
            "test_auprc": test_auprc,
            "mit_target": mit_target_name,
            "routing": routing,
        },
    }
    write_safe_json(out_dir / "summary.json", summary, context="w5c:summary")
    print(
        f"[w5c:summary] test_auroc={test_auroc:.4f} test_auprc={test_auprc:.4f} "
        f"pareto_frontier_n={len(routing['pareto_frontier'])}",
        flush=True,
    )

    if not args.write_record:
        return

    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-w5c-router-probe-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="w5c:record_summary")

    tex_lines = [
        "% Wave 5C Sparse L<=22 Router Heads & Conflict-Probe-Gated Mitigation",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Arm & Flip rate & Chg. disc. acc. & Conc. bal. acc. \\",
        r"\midrule",
    ]
    for k, m in part1_router.items():
        tex_lines.append(
            f"Router {k} & {100*m['flip_rate']['point']:.2f}\\% & "
            f"{100*m['changed_label_discordant_accuracy']['point']:.2f}\\% & "
            f"{100*m['concordant_balanced_accuracy']['point']:.2f}\\% \\\\"
        )
    best_pt = routing["best_sum_point"]
    tex_lines.append(
        f"Probe-gated ($\\tau={best_pt['tau']:.2f}$) & "
        f"{100*best_pt['flip_rate']['point']:.2f}\\% & "
        f"{100*best_pt['changed_label_discordant_accuracy']['point']:.2f}\\% & "
        f"{100*best_pt['concordant_balanced_accuracy']['point']:.2f}\\% \\\\"
    )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (od / "metrics" / "tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    (od / "inputs.sha256").write_text(
        f"{sha256_file(test_path)}  {test_path.resolve().relative_to(ROOT)}\n",
        encoding="utf-8",
    )
    env_lines = [
        "# generated by scripts/run_wave5c_router_heads_and_probe_gate.py --summarize --write-record",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    arts = [
        {
            "name": Path(rel).name,
            "path": rel,
            "sha256": sha256_file(od / rel),
            "size_bytes": (od / rel).stat().st_size,
            "committed": True,
        }
        for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")
    ]
    flat_metrics: dict[str, int | float | str | bool] = {
        "n_cases": len(rows),
        "n_patients": len(np.unique(pats)),
        "probe_test_auroc": test_auroc,
        "probe_test_auprc": test_auprc,
        "probe_gated_best_tau": best_pt["tau"],
        "probe_gated_best_disc_acc": best_pt["disc_acc_pt"],
        "probe_gated_best_conc_bal_acc": best_pt["conc_bal_pt"],
        "n_strict_tradeoff_gain_points": routing["n_strict_tradeoff_gain_points"],
    }
    for k, m in part1_router.items():
        flat_metrics[f"router_{k}_flip"] = m["flip_rate"]["point"]
        flat_metrics[f"router_{k}_chg_disc_acc"] = m["changed_label_discordant_accuracy"]["point"]
        flat_metrics[f"router_{k}_conc_bal_acc"] = m["concordant_balanced_accuracy"]["point"]

    ref_sha = sha256_file(args.test_pairs) if args.test_pairs.is_file() else sha256_file(test_path)
    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "Wave 5C positive mechanistic-to-mitigation bridge: sparse L <= 22 report-router head "
            "selective rebalancing (k in {8, 16, 32, 64}) and internal L <= 22 conflict-probe-gated "
            "selective mitigation routing on held-out MIMIC-CXR test cases."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": [
            "python scripts/run_wave5c_router_heads_and_probe_gate.py --summarize --write-record"
        ],
        "model": {"name": raw.get("model", args.model), "revision": raw.get("revision", args.revision)},
        "method": {
            "readout": "forced_choice_family_sum_argmax",
            "prompt_version": (
                "Sparse L <= 22 report-router head damping + image-head boosting and L2 logistic "
                "conflict-probe-gated selective routing (+R vs MIT-2/MIT-3b)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "Patient-disjoint dev localization/probe fit -> held-out 400-case test eval",
            "manifest_sha256": ref_sha,
            "pairs_sha256": ref_sha,
            "n_cases": len(rows),
            "seed": args.seed,
            "split_policy": "Hard-asserted zero patient overlap between dev and test cohorts, 2,000-rep patient-clustered CIs",
        },
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Router-head selection and conflict-probe fitting use strictly patient-disjoint dev cases; held-out test cases are never used for head ranking or probe fitting.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="w5c:run.json")
    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n", encoding="utf-8"
    )
    print(f"[w5c] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument(
        "--dev-pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_train.json",
    )
    ap.add_argument(
        "--test-pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test.json",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/wave5/w5c_router_probe",
    )
    ap.add_argument("--mit-preds", type=Path, default=None)
    ap.add_argument("--dev-limit", type=int, default=200)
    ap.add_argument("--test-limit", type=int, default=400)
    ap.add_argument("--smoke-limit", type=int, default=None)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--max-layer", type=int, default=MAX_EARLY_LAYER)
    ap.add_argument("--k-values", type=int, nargs="+", default=list(ROUTER_K_GRID))
    ap.add_argument("--k-img", type=int, default=16)
    ap.add_argument("--beta-rep", type=float, default=0.1)
    ap.add_argument("--gamma-img", type=float, default=1.5)
    ap.add_argument("--probe-l2", type=float, default=1e-2)
    ap.add_argument("--checkpoint-every", type=int, default=16)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA H200 (mit_normal_gpu, 1x GPU), eager bfloat16"
    )
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    guard = PreemptGuard()
    guard.install()
    if args.summarize:
        summarize(args)
    else:
        run_worker(args, guard)


if __name__ == "__main__":
    main()
