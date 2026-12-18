"""Unit tests for the #267 attention-knockout hook.

These run against a REAL tiny Gemma3 text model, not a mock. The whole risk in this experiment is
that the hook silently fails to reach attention, and a mock of the attention module would reproduce
whatever contract the test author assumed rather than the one transformers actually implements. The
failure being guarded against produces no error and no warning: it produces a flat zero-flip curve
across all 62 layers, which reads exactly like the headline finding "the image is never used".

CPU only, seconds to run, no checkpoint download.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_attention_knockout_sweep import (  # noqa: E402
    IMAGE_TOKEN_ID,
    KnockoutHook,
    image_token_positions,
    patient_of,
    patient_spread_subsample,
)

from modalens.schema import Pair  # noqa: E402


def _tiny_model(impl: str = "eager", n_layers: int = 4):
    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3TextModel

    cfg = Gemma3TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=128,
    )
    cfg._attn_implementation = impl
    torch.manual_seed(0)
    model = Gemma3TextModel(cfg)
    model.eval()
    return model


def _forward(model, ids):
    with torch.inference_mode():
        return model(
            input_ids=ids, attention_mask=torch.ones_like(ids)
        ).last_hidden_state.clone()


@pytest.fixture
def tiny():
    model = _tiny_model()
    ids = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(1))
    return model, ids


def test_the_disabled_hook_is_bit_identical_to_running_unhooked(tiny):
    """The no-op control. If installing the hook perturbs the forward pass at all, no knockout
    number is attributable to the knockout rather than to the hook."""
    model, ids = tiny
    baseline = _forward(model, ids)

    hook = KnockoutHook(1)
    handle = model.layers[1].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        after = _forward(model, ids)
    finally:
        handle.remove()

    assert torch.equal(baseline, after)
    assert hook.n_calls == 1
    assert hook.n_masked_calls == 0


def test_an_enabled_hook_actually_changes_the_output(tiny):
    """The mechanism check. A hook that runs but does not alter attention would leave this equal
    and produce a flat sweep curve that reads as a real scientific finding."""
    model, ids = tiny
    baseline = _forward(model, ids)

    hook = KnockoutHook(1)
    hook.enabled = True
    hook.key_positions = np.array([2, 3, 4])
    hook.query_positions = np.array([5, 6, 7, 8, 9, 10, 11])
    handle = model.layers[1].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        after = _forward(model, ids)
    finally:
        handle.remove()

    assert not torch.equal(baseline, after)
    assert hook.n_masked_calls == 1


def test_masking_only_reaches_the_hooked_layer(tiny):
    """A per-layer sweep means nothing if the mask leaks into other layers. Masking at layer 1
    must leave a model hooked only at layer 3 unaffected for the same case."""
    model, ids = tiny
    hooks = [KnockoutHook(i) for i in range(len(model.layers))]
    handles = [
        model.layers[i].self_attn.register_forward_pre_hook(hooks[i], with_kwargs=True)
        for i in range(len(model.layers))
    ]
    try:
        baseline = _forward(model, ids)
        outs = []
        for layer in (1, 3):
            for h in hooks:
                h.enabled = False
                h.key_positions = None
            hooks[layer].enabled = True
            hooks[layer].key_positions = np.array([2, 3, 4])
            hooks[layer].query_positions = np.arange(5, 12)
            outs.append(_forward(model, ids))
    finally:
        for handle in handles:
            handle.remove()

    assert not torch.equal(outs[0], baseline)
    assert not torch.equal(outs[1], baseline)
    assert not torch.equal(outs[0], outs[1]), "masking at L1 and at L3 gave identical outputs"


def test_sdpa_raises_instead_of_silently_doing_nothing():
    """THE CENTRAL GUARD. Under sdpa transformers passes attention_mask=None and builds its own
    causal mask internally, so there is nothing for this hook to rewrite. That failure is silent:
    the hook runs, nothing raises, and every layer reports zero flips. Loud failure is the only
    acceptable behavior."""
    model = _tiny_model(impl="sdpa")
    ids = torch.randint(0, 64, (1, 8))
    hook = KnockoutHook(0)
    hook.enabled = True
    hook.key_positions = np.array([1, 2])
    handle = model.layers[0].self_attn.register_forward_pre_hook(hook, with_kwargs=True)

    try:
        with pytest.raises(RuntimeError, match="attention_mask=None"):
            _forward(model, ids)
    finally:
        handle.remove()

    assert hook.saw_none_mask


def test_a_fully_masked_query_row_raises_rather_than_returning_nan(tiny):
    """Masking every key a row can see gives softmax over all -inf, which is NaN. NaN logits
    would surface as a garbage prediction counted as a flip, not as an error."""
    model, ids = tiny
    hook = KnockoutHook(0)
    hook.enabled = True
    # Position 1 is causally allowed to attend only to 0 and 1. Mask both and its row is dead.
    hook.key_positions = np.array([0, 1])
    hook.query_positions = np.array([1])
    handle = model.layers[0].self_attn.register_forward_pre_hook(hook, with_kwargs=True)

    try:
        with pytest.raises(RuntimeError, match="every key masked"):
            _forward(model, ids)
    finally:
        handle.remove()


def test_the_mask_covers_the_full_query_key_cross_product_not_the_diagonal(tiny):
    """A plain mask[..., q, k] with equal-length index arrays broadcasts elementwise and masks only
    the diagonal pairs, so most of the intended knockout would silently not happen. Compare against
    a hand-built mask to pin the cross product."""
    model, ids = tiny
    queries = np.array([8, 9, 10])
    keys = np.array([2, 3, 4])

    seen = {}

    def capture(module, args, kwargs):
        seen["mask"] = kwargs["attention_mask"].clone()
        return None

    hook = KnockoutHook(0)
    hook.enabled = True
    hook.key_positions = keys
    hook.query_positions = queries
    h1 = model.layers[0].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
    h2 = model.layers[0].self_attn.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        _forward(model, ids)
    finally:
        h1.remove()
        h2.remove()

    mask = seen["mask"]
    neg = torch.finfo(mask.dtype).min
    for q in queries:
        for k in keys:
            assert mask[..., q, k].eq(neg).all(), f"({q},{k}) not masked; only the diagonal was"
    # A query outside the list keeps its access to the same keys.
    assert not mask[..., 11, keys[0]].eq(neg).all()


def test_image_positions_must_agree_between_input_ids_and_token_type_ids():
    """The two signals are cross-checked rather than one being trusted: masking the wrong columns
    would still produce a smooth, publishable-looking sweep curve."""
    n = 300
    ids = torch.zeros(1, n, dtype=torch.long)
    ids[0, 10:266] = IMAGE_TOKEN_ID
    tt = torch.zeros(1, n, dtype=torch.long)
    tt[0, 10:266] = 1

    pos = image_token_positions({"input_ids": ids, "token_type_ids": tt})
    assert len(pos) == 256
    assert pos[0] == 10

    tt_bad = tt.clone()
    tt_bad[0, 20] = 0
    with pytest.raises(RuntimeError, match="disagree"):
        image_token_positions({"input_ids": ids, "token_type_ids": tt_bad})


def test_a_wrong_image_token_count_raises():
    """256 image tokens per image is fixed by config.mm_tokens_per_image. Any other count means the
    prompt is not the one every other MIMIC number in this project was measured on."""
    ids = torch.zeros(1, 50, dtype=torch.long)
    ids[0, 5:15] = IMAGE_TOKEN_ID

    with pytest.raises(RuntimeError, match="expected 256 image tokens"):
        image_token_positions({"input_ids": ids})


def test_patient_comes_from_the_image_path_not_the_case_id():
    """case_id is a dicom id, so grouping the bootstrap on it gives one singleton cluster per case
    instead of 293 patient clusters."""
    synth_pat = "p" + f"{10_000_005}"
    synth_s1 = "s" + f"{50_000_022}"
    synth_s2 = "s" + f"{50_000_181}"
    pair = Pair(
        case_id="img_002554",
        report="r",
        concordant_image_id=f"/data/files/p10/{synth_pat}/{synth_s1}/687754ce.jpg",
        discordant_image_id=f"/data/files/p10/{synth_pat}/{synth_s2}/aaaa.jpg",
        swap_source="same_patient",
        question="q",
    )

    assert patient_of(pair) == synth_pat


def _grouped_cohort(n_patients: int, per_patient: int) -> list[Pair]:
    """A patient-GROUPED pair file, which is the real file's shape: all of one patient's cases sit
    contiguously, so a head-of-file slice is a slice of patients."""
    out = []
    for i in range(n_patients):
        subject = f"p1000{i:04d}"
        for k in range(per_patient):
            out.append(Pair(
                case_id=f"{subject}_c{k}",
                report="r",
                concordant_image_id=f"/files/p10/{subject}/s{k}/{subject}_{k}.jpg",
                discordant_image_id=f"/files/p10/{subject}/s{k}/{subject}_{k}b.jpg",
                swap_source="same_patient",
                question="q",
                answer="yes",
            ))
    return out


def test_the_subsample_spreads_across_patients_instead_of_taking_the_head():
    """On the real cohort shape (3199 cases fully grouped into 293 patients) pairs[:500] covers only
    48 patients, so the patient-clustered bootstrap would resample 48 clusters and report an
    interval drawn from an unrepresentative sixth of the cohort while n still read 500."""
    pairs = _grouped_cohort(293, 11)  # 3223 cases, close to the real 3199

    head = pairs[:500]
    spread = patient_spread_subsample(pairs, 500, seed=0)

    assert len({patient_of(p) for p in head}) < 60, "sanity: the naive slice is patient-poor"
    assert len(spread) == 500
    assert len({patient_of(p) for p in spread}) == 293


def test_the_subsample_is_deterministic_and_returns_cohort_order():
    pairs = _grouped_cohort(40, 5)

    a = patient_spread_subsample(pairs, 60, seed=3)
    b = patient_spread_subsample(pairs, 60, seed=3)
    c = patient_spread_subsample(pairs, 60, seed=4)

    assert [p.case_id for p in a] == [p.case_id for p in b]
    assert [p.case_id for p in a] != [p.case_id for p in c], "the seed should change the draw"
    ids = [p.case_id for p in pairs]
    assert [ids.index(p.case_id) for p in a] == sorted(ids.index(p.case_id) for p in a)


def test_a_limit_at_or_above_the_cohort_size_returns_everything():
    pairs = _grouped_cohort(10, 3)

    assert len(patient_spread_subsample(pairs, 0)) == 30
    assert len(patient_spread_subsample(pairs, 30)) == 30
    assert len(patient_spread_subsample(pairs, 999)) == 30


def test_the_subsample_never_duplicates_a_case():
    """A round-robin that ran past a patient's case count could wrap and re-pick, inflating the
    effective weight of small patients without changing the case count."""
    pairs = _grouped_cohort(12, 4)

    picked = patient_spread_subsample(pairs, 40, seed=1)

    assert len({p.case_id for p in picked}) == len(picked)


def test_masking_more_positions_moves_the_output_further(tiny):
    """A dose check on the mechanism itself: if masking 1 key and masking 6 keys give the same
    output, the mask is not being applied per position."""
    model, ids = tiny
    baseline = _forward(model, ids)
    deltas = []
    for k in (1, 6):
        hook = KnockoutHook(1)
        hook.enabled = True
        hook.key_positions = np.arange(2, 2 + k)
        hook.query_positions = np.arange(9, 12)
        handle = model.layers[1].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            deltas.append(float((_forward(model, ids) - baseline).abs().max()))
        finally:
            handle.remove()

    assert deltas[0] > 0
    assert deltas[1] > deltas[0]
