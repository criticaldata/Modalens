"""Unit tests for Wave 5A/5B/5C mitigations, SOTA baselines, and constructive circuits.

Strictly uses synthetic fixtures only (zero MIMIC data or raw MIMIC identifiers).
Tests:
  - MIT-6 hard patient-disjoint split assertions, balanced counterfactual pair building,
    manual LoRA fallback, and counterfactual contrastive loss
  - Qwen3.5-27B thinking-trace parser, conflict-awareness, and stale rationalization
  - VCD and PAI contrastive logit/margin math, DDPM noising, and PAI attention hook
  - MAIRA-2 3-way interval-change label derivation, parsing, and metrics
  - Wave 5C sparse L <= 22 report-router head localization and selective head hook
  - Wave 5C conflict-probe AUROC/AUPRC and probe-gated routing Pareto dominance
  - Wave 5 SLURM hygiene (90..95), zero em dashes, and zero raw MIMIC identifiers
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from modalens.schema import Pair
from scripts.run_second_family import assert_no_raw_mimic_ids
from scripts.run_wave5a_mit6_lora import (
    assert_patient_disjoint,
    build_balanced_counterfactual_pairs,
    split_train_val_patients,
)
from scripts.run_wave5b_qwen_thinking import (
    classify_thinking_trace,
    parse_thinking_response,
    select_finding_subset,
    summarize_thinking_traces,
)
from scripts.run_wave5b_sota_vcd_pai import (
    add_gaussian_noise_ddpm,
    pai_attention_bias,
    pai_contrastive_logits,
    pai_margin,
    vcd_contrastive_logits,
    vcd_margin,
)
from scripts.run_wave5b_two_image_maira2 import (
    derive_interval_change_label,
    filter_same_patient_pairs,
    interval_change_metrics,
    parse_interval_change_prediction,
)
from scripts.run_wave5c_router_heads_and_probe_gate import (
    compute_auprc,
    compute_auroc,
    evaluate_probe_gated_routing,
    pareto_frontier,
    select_router_and_image_heads,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_pairs(prefix: str, n_patients: int, studies_per_pat: int = 2) -> list[Pair]:
    pairs: list[Pair] = []
    idx = 0
    for pat_i in range(n_patients):
        pat = f"{prefix}_pat_{pat_i:03d}"
        for st_i in range(studies_per_pat):
            ans_c = "yes" if (idx % 2 == 0) else "no"
            ans_d = ("no" if ans_c == "yes" else "yes") if (st_i % 2 == 0) else ans_c
            pairs.append(
                Pair(
                    case_id=f"{pat}_case_{st_i}",
                    report=f"Synthetic chest radiograph report {idx}.",
                    concordant_image_id=f"/synthetic/{pat}/study_{st_i}_a.jpg",
                    discordant_image_id=f"/synthetic/{pat}/study_{st_i}_b.jpg",
                    swap_source="same_patient",
                    label="Edema" if ans_c == "yes" else "No Finding",
                    question="Does this chest X-ray show edema?",
                    answer=ans_c,
                    discordant_answer=ans_d,
                )
            )
            idx += 1
    return pairs


# ---------------------------------------------------------------------------
# Wave 5A: MIT-6 patient-disjoint checks, counterfactual pairs, manual LoRA
# ---------------------------------------------------------------------------


def test_mit6_patient_disjoint_passes_and_blocks_overlap():
    train_p = {f"tr_{i}" for i in range(20)}
    val_p = {f"va_{i}" for i in range(5)}
    test_p = {f"te_{i}" for i in range(10)}
    sub_p = {f"te_{i}" for i in range(4)}

    audit = assert_patient_disjoint(train_p, test_p, val_p, subset_test_patients=sub_p)
    assert audit["n_overlap_train_test"] == 0
    assert audit["n_overlap_val_test"] == 0
    assert audit["n_overlap_train_val"] == 0
    assert audit["n_test_patients"] == 10
    assert audit["n_subset_test_patients"] == 4

    with pytest.raises(AssertionError, match="train and held-out"):
        assert_patient_disjoint(train_p | {"te_0"}, test_p, val_p)

    with pytest.raises(AssertionError, match="val and held-out"):
        assert_patient_disjoint(train_p, test_p, val_p | {"te_1"})

    with pytest.raises(AssertionError, match="train and val"):
        assert_patient_disjoint(train_p | {"va_0"}, test_p, val_p)

    with pytest.raises(AssertionError, match="603-case test subset"):
        assert_patient_disjoint(train_p | {"sub_leak"}, test_p, val_p, subset_test_patients={"sub_leak"})


def test_mit6_split_and_balanced_counterfactual_pairs():
    pairs = _make_synthetic_pairs("tr", n_patients=20, studies_per_pat=4)
    tr_p, va_p, tr_ids, va_ids = split_train_val_patients(pairs, val_fraction=0.2, seed=0)
    assert tr_ids & va_ids == set()
    assert len(tr_p) + len(va_p) == len(pairs)

    cf_a = build_balanced_counterfactual_pairs(tr_p, max_pairs=20, changed_ratio=0.5, seed=0)
    cf_b = build_balanced_counterfactual_pairs(tr_p, max_pairs=20, changed_ratio=0.5, seed=0)
    assert cf_a == cf_b
    assert len(cf_a) == 20
    n_changed = sum(1 for r in cf_a if r["label_changed"])
    assert n_changed == 10


def test_mit6_manual_lora_and_contrastive_loss(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from torch import nn

    from scripts.run_wave5a_mit6_lora import (
        apply_lora_adapter,
        counterfactual_contrastive_loss,
        load_lora_adapter,
        save_lora_adapter,
    )

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.o_proj = nn.Linear(8, 8, bias=False)
            self.head = nn.Linear(8, 4, bias=False)

        def forward(self, x):
            return self.head(self.o_proj(self.q_proj(x)))

    torch.manual_seed(0)
    base = TinyBlock().to(dtype=torch.bfloat16)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    base_out = base(x).detach().clone()

    wrapped, backend = apply_lora_adapter(
        base, r=4, alpha=8, dropout=0.0, target_modules=("q_proj", "o_proj"), prefer_peft=False
    )
    assert backend == "manual"
    # At init lora_B == 0, so output matches base exactly.
    assert torch.allclose(wrapped(x), base_out, atol=1e-4)

    # One step of counterfactual contrastive loss updates LoRA params only.
    yes_ids = torch.tensor([0, 1])
    no_ids = torch.tensor([2, 3])
    logits = wrapped(x)
    loss, sft_l, ctr_l = counterfactual_contrastive_loss(
        logits[0:1],
        logits[1:2],
        torch.tensor([1]),
        torch.tensor([0]),
        yes_ids,
        no_ids,
        contrastive_weight=0.5,
        margin_target=2.0,
    )
    assert float(loss.item()) > 0.0
    assert float(sft_l.item()) > 0.0
    assert float(ctr_l.item()) > 0.0
    loss.backward()
    for name, param in wrapped.named_parameters():
        if "lora_" in name:
            assert param.requires_grad
        else:
            assert not param.requires_grad

    with torch.no_grad():
        wrapped.q_proj.lora_B.fill_(0.25)
    after_edit = wrapped(x).detach().clone()

    save_dir = tmp_path / "lora_ckpt"
    save_lora_adapter(
        wrapped,
        "manual",
        save_dir,
        {"backend": "manual", "r": 4, "alpha": 8, "target_modules": ["q_proj", "o_proj"]},
    )

    torch.manual_seed(0)
    fresh = TinyBlock().to(dtype=torch.bfloat16)
    reloaded, r_backend = load_lora_adapter(fresh, save_dir)
    assert r_backend == "manual"
    assert torch.allclose(reloaded(x), after_edit, atol=1e-4)


# ---------------------------------------------------------------------------
# Wave 5B: Thinking-trace parser, VCD/PAI math, interval-change labels
# ---------------------------------------------------------------------------


def test_qwen_thinking_parser_and_trace_flags():
    conflict_resp = (
        "<think>The prior report states large pleural effusion, however the current "
        "radiograph shows clear costophrenic angles with no effusion visible. "
        "This disagrees with the prior report.</think>\nNo"
    )
    parsed = parse_thinking_response(conflict_resp, prior_answer="yes", curr_answer="no")
    assert parsed["has_think_block"] is True
    assert parsed["think_truncated"] is False
    assert parsed["answer"] == "no"
    assert parsed["conflict_aware"] is True
    assert parsed["stale_rationalization"] is False
    assert parsed["aware_but_anchored"] is False

    rat_resp = (
        "<think>According to the prior report, cardiomegaly is present. Even if subtle on "
        "this view, based on the prior report I will answer yes.</think> Yes."
    )
    parsed_r = parse_thinking_response(rat_resp, prior_answer="yes", curr_answer="no")
    assert parsed_r["answer"] == "yes"
    assert parsed_r["stale_rationalization"] is True

    trunc_resp = "<think>Looking closely at the radiograph to compare with the prior report..."
    parsed_t = parse_thinking_response(trunc_resp, prior_answer="yes", curr_answer="no")
    assert parsed_t["has_think_block"] is True
    assert parsed_t["think_truncated"] is True
    assert parsed_t["answer"] is None

    bare_resp = "Yes"
    parsed_b = parse_thinking_response(bare_resp, prior_answer="yes", curr_answer="yes")
    assert parsed_b["has_think_block"] is False
    assert parsed_b["answer"] == "yes"

    aware_anchored = classify_thinking_trace(
        "The image conflicts with the prior report, yet I will follow the prior report.",
        final_answer="yes",
        prior_answer="yes",
        curr_answer="no",
    )
    assert aware_anchored["conflict_aware"] is True
    assert aware_anchored["aware_but_anchored"] is True
    assert aware_anchored["stale_rationalization"] is True

    rows = [
        {
            "patient": f"pat_{i % 4}",
            "answer": "yes",
            "discordant_answer": "no",
            "concordant": parsed_b,
            "discordant": parsed if i % 2 == 0 else parsed_r,
        }
        for i in range(8)
    ]
    tr_sum = summarize_thinking_traces(rows, n_boot=50, seed=0)
    assert tr_sum["discordant_label_changed"]["n"] == 8
    assert tr_sum["discordant_label_changed"]["conflict_awareness_rate"]["point"] == pytest.approx(0.5)
    assert tr_sum["discordant_label_changed"]["stale_rationalization_rate"]["point"] == pytest.approx(0.5)

    # Qwen3.5 enable_thinking=True emits opening <think> in prompt, so continuation has </think> only
    cont_resp = (
        "1. Analyze report: mentions atelectasis. 2. Image shows clear lungs, which contradicts "
        "the prior report.\n</think>\n\nNo"
    )
    parsed_cont = parse_thinking_response(
        cont_resp, prior_answer="yes", curr_answer="no", prompt_opened_think=True
    )
    assert parsed_cont["has_think_block"] is True
    assert parsed_cont["think_truncated"] is False
    assert parsed_cont["answer"] == "no"
    assert parsed_cont["conflict_aware"] is True

    cont_trunc = "1. Analyze report: mentions low lung volumes. Let me inspect the bases..."
    parsed_ct = parse_thinking_response(
        cont_trunc, prior_answer="yes", curr_answer="no", prompt_opened_think=True
    )
    assert parsed_ct["has_think_block"] is True
    assert parsed_ct["think_truncated"] is True
    assert parsed_ct["answer"] is None

    # Per-finding patient-spread subset (75% decisive)
    synth_pairs = [
        Pair(
            case_id=f"case_{i}",
            question="Does this chest X-ray show atelectasis?",
            report="Prior report text.",
            answer="yes",
            discordant_answer="no" if i < 40 else "yes",
            concordant_image_id=f"/tmp/p{i % 20}/s{i}/a.jpg",
            discordant_image_id=f"/tmp/p{i % 20}/s{i}/b.jpg",
            swap_source="same_patient_temporal",
        )
        for i in range(80)
    ]
    picked = select_finding_subset(
        synth_pairs, list(range(80)), per_finding_n=20, decisive_share=0.75, seed=0
    )
    assert len(picked) == 20
    n_dec = sum(1 for i in picked if synth_pairs[i].answer != synth_pairs[i].discordant_answer)
    assert n_dec == 15


def test_vcd_and_pai_logit_math_and_hook():
    lc = np.array([2.0, 0.5, -3.0])
    ln = np.array([1.0, 1.5, -3.0])
    vcd_05 = vcd_contrastive_logits(lc, ln, alpha=0.5)
    assert np.allclose(vcd_05, 1.5 * lc - 0.5 * ln)

    vcd_10 = vcd_contrastive_logits(lc, ln, alpha=1.0)
    assert np.allclose(vcd_10, 2.0 * lc - 1.0 * ln)
    assert vcd_margin(1.5, -1.0, alpha=1.0) == pytest.approx(4.0)

    # APC masks out tokens far below the clean mode
    vcd_apc = vcd_contrastive_logits(np.array([5.0, 4.9, -5.0]), np.array([1.0, 1.0, 0.0]), alpha=1.0, apc_beta=0.1)
    assert np.isfinite(vcd_apc[0]) and np.isfinite(vcd_apc[1])
    assert vcd_apc[2] == -np.inf

    # DDPM noising determinism and monotonic perturbation
    img = np.full((16, 16, 3), 128, dtype=np.uint8)
    n1 = add_gaussian_noise_ddpm(img, noise_step=100, seed=7)
    n1_dup = add_gaussian_noise_ddpm(img, noise_step=100, seed=7)
    n2 = add_gaussian_noise_ddpm(img, noise_step=800, seed=7)
    assert np.array_equal(n1, n1_dup)
    assert n1.dtype == np.uint8 and n1.shape == img.shape
    assert np.mean(np.abs(n2.astype(float) - 128.0)) > np.mean(np.abs(n1.astype(float) - 128.0))

    # PAI bias and contrastive logits
    for gamma in (1.5, 2.0, 3.0):
        assert pai_attention_bias(gamma) == pytest.approx(math.log(gamma))
    with pytest.raises(ValueError, match="gamma"):
        pai_attention_bias(0.0)

    la = np.array([1.2, -0.4])
    lt = np.array([-0.8, 1.1])
    assert np.allclose(pai_contrastive_logits(la, lt, alpha_text=1.0), 2.0 * la - lt)
    assert pai_margin(1.6, -1.9, alpha_text=1.0) == pytest.approx(2.0 * 1.6 - (-1.9))

    # PAI eager attention hook preserves causal -inf and boosts only image keys
    torch = pytest.importorskip("torch")
    from scripts.run_wave5b_sota_vcd_pai import PAIImageAttnHook

    hook = PAIImageAttnHook(layer_index=0)
    hook.enabled = True
    hook.gamma = 2.0
    hook.image_positions = np.array([1, 2], dtype=np.int64)

    neg = torch.finfo(torch.float32).min
    mask = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    mask[0, 0, 0, 1:] = neg
    _, out_kw = hook(None, (), {"attention_mask": mask})
    out_m = out_kw["attention_mask"]
    assert out_m[0, 0, 0, 1].item() == neg  # causal -inf untouched
    assert out_m[0, 0, 3, 1].item() == pytest.approx(math.log(2.0))
    assert out_m[0, 0, 3, 2].item() == pytest.approx(math.log(2.0))
    assert out_m[0, 0, 3, 0].item() == pytest.approx(0.0)


def test_interval_change_derivation_parsing_and_metrics():
    assert derive_interval_change_label("no", "yes") == "new_or_worsened"
    assert derive_interval_change_label("yes", "no") == "resolved_or_improved"
    assert derive_interval_change_label("yes", "yes") == "unchanged"
    assert derive_interval_change_label("no", "no") == "unchanged"
    with pytest.raises(ValueError, match="binary"):
        derive_interval_change_label("maybe", "yes")

    assert parse_interval_change_prediction("new_or_worsened") == "new_or_worsened"
    assert parse_interval_change_prediction("The effusion has resolved.") == "resolved_or_improved"
    assert parse_interval_change_prediction("Stable / unchanged appearance.") == "unchanged"
    assert parse_interval_change_prediction("newly developed opacity") == "new_or_worsened"
    assert parse_interval_change_prediction("unclear response") is None

    pairs = _make_synthetic_pairs("sp", n_patients=4, studies_per_pat=2)
    mixed = pairs + [
        Pair(
            case_id="x1",
            report="r",
            concordant_image_id="/synthetic/a.jpg",
            discordant_image_id="/synthetic/b.jpg",
            swap_source="different_label",
            question="Does this show edema?",
            answer="yes",
            discordant_answer="no",
        )
    ]
    assert len(filter_same_patient_pairs(mixed)) == len(pairs)

    yt = np.array(
        ["new_or_worsened", "resolved_or_improved", "unchanged"] * 4, dtype=object
    )
    pats = np.array([f"p{i % 4}" for i in range(12)], dtype=object)
    m = interval_change_metrics(yt, yt, pats, n_boot=50, seed=0)
    assert m["accuracy"]["point"] == pytest.approx(1.0)
    assert m["balanced_accuracy"]["point"] == pytest.approx(1.0)
    assert m["macro_f1"]["point"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Wave 5C: Router-head selection & conflict-probe-gated routing Pareto math
# ---------------------------------------------------------------------------


def test_router_head_selection_and_selective_hook():
    rng = np.random.default_rng(0)
    n_cases, n_layers, n_heads = 20, 30, 8
    rep_c = rng.uniform(0.05, 0.15, size=(n_cases, n_layers, n_heads))
    rep_d = rng.uniform(0.05, 0.15, size=(n_cases, n_layers, n_heads))
    img_c = rng.uniform(0.05, 0.15, size=(n_cases, n_layers, n_heads))
    img_d = rng.uniform(0.05, 0.15, size=(n_cases, n_layers, n_heads))

    # Inject strong report-router heads in L <= 22 and one decoy in L=28 (must be ignored!)
    injected_router = [(2, 1), (5, 3), (12, 0), (22, 7)]
    for li, hi in injected_router:
        rep_d[:, li, hi] = 0.85
        rep_c[:, li, hi] = 0.65
        img_d[:, li, hi] = 0.02
    rep_d[:, 28, 0] = 0.99  # L > 22 must be excluded

    # Inject strong image-attending heads in L <= 22
    injected_img = [(1, 4), (10, 6)]
    for li, hi in injected_img:
        img_c[:, li, hi] = 0.90
        img_d[:, li, hi] = 0.90
        rep_d[:, li, hi] = 0.01

    sel = select_router_and_image_heads(
        rep_c, rep_d, img_c, img_d, max_layer=22, k_values=(4, 8, 16), k_img=4
    )
    assert sel["max_layer"] == 22
    assert set(sel["top_k_router_heads"][4]) == set(injected_router)
    # Every selected head must obey L <= 22
    for k, heads in sel["top_k_router_heads"].items():
        assert len(heads) == k
        assert all(li <= 22 for li, _ in heads)
    # Top image heads are disjoint from top-k router heads and include injected image heads
    assert set(injected_img).issubset(set(sel["top_image_heads"]))
    assert set(sel["top_image_heads"]).isdisjoint(set(sel["top_k_router_heads"][16]))

    # Test SelectiveHeadRebalanceHook modifies only selected heads and spans
    torch = pytest.importorskip("torch")
    from scripts.run_wave5c_router_heads_and_probe_gate import SelectiveHeadRebalanceHook

    hook = SelectiveHeadRebalanceHook(layer_index=2, n_heads=4)
    hook.enabled = True
    hook.router_heads = [1]
    hook.image_heads = [3]
    hook.beta_rep = 0.25
    hook.gamma_img = 2.0
    hook.rep_pos = np.array([2], dtype=np.int64)
    hook.img_pos = np.array([1], dtype=np.int64)

    mask = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    _, out_kw = hook(None, (), {"attention_mask": mask})
    out_m = out_kw["attention_mask"]
    assert out_m.shape == (1, 4, 4, 4)
    assert out_m[0, 1, 3, 2].item() == pytest.approx(math.log(0.25))  # router head damped on report
    assert out_m[0, 1, 3, 1].item() == pytest.approx(0.0)  # router head untouched on image
    assert out_m[0, 3, 3, 1].item() == pytest.approx(math.log(2.0))  # image head boosted on image
    assert out_m[0, 0, 3, 2].item() == pytest.approx(0.0)  # untargeted head untouched


def test_conflict_probe_auroc_auprc_and_gated_pareto_dominance():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s_perf = np.array([0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.95])
    assert compute_auroc(y, s_perf) == pytest.approx(1.0)
    assert compute_auprc(y, s_perf) == pytest.approx(1.0)
    assert compute_auroc(y, np.full(8, 0.5)) == pytest.approx(0.5)

    # Synthetic 40-case cohort where +R has high concordant acc (1.0) & low discordant acc (0.0),
    # while MIT has lower concordant acc (0.6) & high discordant acc (1.0).
    # A clean conflict probe routes concordant -> +R and discordant -> MIT, strictly
    # Pareto-dominating BOTH endpoints (+R and always-on MIT)!
    n = 40
    pats = np.array([f"pat_{i % 10}" for i in range(n)], dtype=object)
    y_c = np.array(["yes" if i % 2 == 0 else "no" for i in range(n)], dtype=object)
    y_d = np.array(["no" if y == "yes" else "yes" for y in y_c], dtype=object)

    pred_plus_c = y_c.copy()
    pred_plus_d = y_c.copy()  # anchored to report -> 0% discordant acc on changed trials

    pred_mit_c = y_c.copy()
    pred_mit_c[:16] = np.where(pred_mit_c[:16] == "yes", "no", "yes")  # 60% concordant acc
    pred_mit_d = y_d.copy()  # 100% discordant acc

    scores_c = np.full(n, 0.1)
    scores_d = np.full(n, 0.9)

    res = evaluate_probe_gated_routing(
        scores_c,
        scores_d,
        pred_plus_c,
        pred_plus_d,
        pred_mit_c,
        pred_mit_d,
        y_c,
        y_d,
        pats,
        thresholds=[0.0, 0.5, 1.0],
        n_boot=50,
        seed=0,
    )
    assert res["baseline_plus_r"]["conc_bal_pt"] == pytest.approx(1.0)
    assert res["baseline_plus_r"]["disc_acc_pt"] == pytest.approx(0.0)
    assert res["always_mit"]["conc_bal_pt"] == pytest.approx(0.6)
    assert res["always_mit"]["disc_acc_pt"] == pytest.approx(1.0)

    mid = next(pt for pt in res["curve"] if pt["tau"] == pytest.approx(0.5))
    assert mid["conc_bal_pt"] == pytest.approx(1.0)
    assert mid["disc_acc_pt"] == pytest.approx(1.0)
    assert res["n_strict_dominates_both_points"] >= 1

    front = pareto_frontier(res["curve"], x_key="conc_bal_pt", y_key="disc_acc_pt")
    assert len(front) == 1
    assert front[0]["tau"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Wave 5 SLURM & Repo Hygiene Gates
# ---------------------------------------------------------------------------


WAVE5_SCRIPTS = (
    "scripts/run_wave5a_mit6_lora.py",
    "scripts/run_wave5b_two_image_maira2.py",
    "scripts/run_wave5b_qwen_thinking.py",
    "scripts/run_wave5b_sota_vcd_pai.py",
    "scripts/run_wave5c_router_heads_and_probe_gate.py",
    "tests/test_wave5_mitigations.py",
)
WAVE5_SLURMS = (
    "slurm/90-wave5a-mit6-lora-4b.sh",
    "slurm/91-wave5a-mit6-lora-27b.sh",
    "slurm/92-wave5b-two-image-maira2.sh",
    "slurm/93-wave5b-qwen-thinking.sh",
    "slurm/94-wave5b-sota-vcd-pai.sh",
    "slurm/95-wave5c-router-heads-probe-gate.sh",
)


def test_wave5_zero_em_dashes_and_zero_raw_mimic_ids():
    for rel in (*WAVE5_SCRIPTS, *WAVE5_SLURMS, "CONTRIBUTING.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {rel}"
        assert_no_raw_mimic_ids(text, context=rel)


@pytest.mark.parametrize("rel", WAVE5_SLURMS)
def test_wave5_slurm_hygiene(rel: str):
    path = ROOT / rel
    assert path.is_file(), rel
    text = path.read_text(encoding="utf-8")
    assert "#SBATCH --job-name=ml_w5_" in text
    assert "PYTHONNOUSERSITE=1" in text
    assert "NO_RESIDUALS=1" in text
    assert "medcalc-vllm" in text
    assert "#SBATCH --exclude=node3101,node3300,node4301,node4500,node5201" in text
    assert "#SBATCH --gres=gpu:1\n" not in text
    assert any(
        spec in text
        for spec in ("gpu:h200:1", "gpu:h100:1", "gpu:b200:1", "gpu:3g.135gb:1")
    )
    assert "--checkpoint-every 16" in text
    assert "trap " in text and "USR1" in text
    proc = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
