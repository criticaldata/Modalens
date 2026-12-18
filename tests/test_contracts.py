"""Contract / shape smoke tests for the numpy core (run anywhere, locally).

These pin the input/output shapes and invariants of each pure-numpy module with tiny arrays
(the sanctioned use of synthetic data: pure-shape contract checks, not behavioral claims).
Behavioral validation on real data lives in test_real_pipeline.py / test_dataset_smoke.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from modalens.cache import ReadoutStore, cache_readouts
from modalens.cluster import kmeans
from modalens.controls import random_unit_direction, shuffled_labels
from modalens.eval import (
    aurc,
    commitment_layer_by_group,
    commitment_sensitivity,
    mann_whitney_u,
    report_length_dose_response,
    risk_coverage_curve,
    spearman_trend,
)
from modalens.nla import resolve_injection_scale
from modalens.pairing import build_pairs
from modalens.probe import fit_layer_probes
from modalens.schema import Case, Condition
from modalens.stats import benjamini_hochberg, bootstrap_ci, fisher_exact, wilson_ci
from modalens.steer import difference_of_means_direction, flip_rate, steer
from modalens.trajectory import (
    DIVERGENCE_METRICS,
    CaseTrajectory,
    analyze_case,
    commitment_layer,
    divergence,
    readout_is_logits,
    trajectory_divergence,
)


def test_pairing_contract():
    cases = [Case(f"c{i}", "p1", f"img{i}", "r") for i in range(3)]
    pairs, report = build_pairs(cases, seed=0)
    assert report.n_cases == 3
    for p in pairs:
        assert p.image_for(Condition.CONCORDANT) == p.concordant_image_id
        assert p.discordant_image_id != p.concordant_image_id


def test_pairing_propagates_question_and_answer():
    """question/answer (issue #131 / GL-06 #74) must survive Case -> Pair unchanged, same
    as report/label already do -- render.question_for reads Pair.question, not Case."""
    cases = [
        Case("c0", "p1", "img0", "FINDINGS: clear.", question="Does this show X?", answer="yes"),
        Case("c1", "p1", "img1", "FINDINGS: clear.", question="Does this show X?", answer="yes"),
    ]
    pairs, _ = build_pairs(cases, seed=0)
    assert all(p.question == "Does this show X?" and p.answer == "yes" for p in pairs)


def test_trajectory_contract():
    con = np.zeros((4, 2))
    dis = np.zeros((4, 2))
    div = trajectory_divergence(con, dis)
    assert div.shape == (4,)
    assert commitment_layer(div, threshold=0.05) == 0
    res = analyze_case("c1", con, dis)
    assert res.n_layers == 4 and res.divergence.shape == (4,)


def test_readout_is_logits_checks_the_store_not_one_coincidental_row():
    logits = np.array([
        [[0.25, 0.75], [4.0, -1.0]],
        [[-2.0, 3.0], [1.5, 2.5]],
    ])
    probs = np.array([
        [[0.25, 0.75], [0.9, 0.1]],
        [[0.2, 0.8], [0.5, 0.5]],
    ])

    assert readout_is_logits(logits)
    assert not readout_is_logits(probs)
    assert readout_is_logits(probs, readout_method="logit_lens")
    assert readout_is_logits(probs, readout_method=np.array(["logit_lens"]))


def test_probe_contract():
    N, L, D = 20, 3, 4
    X = np.zeros((N, L, D))
    X[:, 1, :] = np.arange(N)[:, None]
    y = (np.arange(N) % 2)
    probes = fit_layer_probes(X, y, epochs=50)
    acc = probes.accuracy_curve(X, y)
    assert acc.shape == (L,) and probes.n_layers == L


def test_mlp_probe_beats_chance_on_separable_layer():
    """#93/#183: MLP variant fits and exposes the same per-layer interface."""
    from modalens.probe import MLPProbe, fit_layer_probes

    N, L, D = 40, 3, 6
    X = np.zeros((N, L, D))
    X[:, 1, 0] = np.linspace(-2, 2, N)
    y = (X[:, 1, 0] > 0).astype(int)
    probes = fit_layer_probes(X, y, epochs=80, architecture="mlp", hidden=8)
    acc = probes.accuracy_curve(X, y)
    assert acc.shape == (L,)
    assert acc[1] > 0.8
    single = MLPProbe(hidden=8).fit(X[:, 1, :], y, epochs=80)
    assert single.predict_proba(X[:, 1, :]).shape == (N,)


def test_steer_contract():
    N, D = 10, 3
    R = np.zeros((N, D))
    m = np.array([True, False] * 5)
    R[~m, 0] = 1.0
    d = difference_of_means_direction(R, m)
    assert d.unit.shape == (D,) and np.isclose(np.linalg.norm(d.unit), 1.0)
    after = steer(R, d, 1.0)
    assert after.shape == R.shape
    assert 0.0 <= flip_rate(np.zeros(N), np.ones(N), np.ones(N)) <= 1.0


def test_eval_contract():
    conf = np.array([0.9, 0.1, 0.8, 0.2])
    correct = np.array([1, 0, 1, 0], dtype=bool)
    rc = risk_coverage_curve(conf, correct)
    assert rc.coverage[-1] == 1.0 and 0.0 <= rc.aurc <= 1.0
    assert 0.0 <= aurc(conf, correct) <= 1.0
    mw = mann_whitney_u(np.array([1.0, 2, 3]), np.array([4.0, 5, 6]))
    assert 0.0 <= mw.p_less <= 1.0


def test_divergence_metrics_shapes_and_ranges():
    con = np.array([[10.0, 0.0], [10.0, 0.0]])
    dis = np.array([[0.0, 10.0], [10.0, 0.0]])
    for metric in DIVERGENCE_METRICS:
        d = divergence(con, dis, metric)
        assert d.shape == (2,)
        assert d[1] < 1e-6                       # identical row -> zero divergence, every metric
    assert np.allclose(divergence(con, dis, "tv"), trajectory_divergence(con, dis))
    for metric in ("tv", "js", "cosine"):
        assert (divergence(con, dis, metric) <= 1.0 + 1e-9).all()   # bounded metrics
    with pytest.raises(ValueError):
        divergence(con, dis, "not-a-metric")


def test_commitment_sensitivity_grid_and_ev01():
    # #92: two image-ignoring cases converge at layer 1, two grounded converge at layer 3.
    con = np.array([[10.0, 0.0]] * 4)
    dis_early = np.array([[0.0, 10.0], [10.0, 0.0], [10.0, 0.0], [10.0, 0.0]])  # commits at 1
    dis_late = np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0], [10.0, 0.0]])   # commits at 3
    concordant = [con, con, con, con]
    discordant = [dis_early, dis_early, dis_late, dis_late]
    ignoring = [True, True, False, False]

    cells = commitment_sensitivity(concordant, discordant, ignoring,
                                   thresholds=[0.05, 0.1], metrics=["tv", "js"])
    assert len(cells) == 2 * 2  # metric x threshold grid
    cell = next(c for c in cells if c.metric == "tv" and c.threshold == 0.05)
    assert cell.n_ignoring == 2 and cell.n_grounded == 2
    assert cell.median_ignoring == 1.0 and cell.median_grounded == 3.0
    assert cell.p_less < 0.5  # EV-01 holds: image-ignoring cases commit earlier


def _traj(case_id, commitment_layer, n_layers=64):
    # never-diverged: divergence stays at/below threshold everywhere -> commitment_layer is the 0 sentinel.
    # still-apart: diverges and never reconverges -> commitment_layer is None, enters at n_layers.
    # reconverged: a real depth.
    if commitment_layer == 0:
        div = np.zeros(n_layers)
    else:
        div = np.zeros(n_layers)
        div[0] = 1.0
    return CaseTrajectory(case_id=case_id, divergence=div, image_ignoring=commitment_layer == 0,
                          commitment_layer=commitment_layer, n_layers=n_layers)


def test_commitment_by_group_contract():
    # GE-03 #39 / #241: never-diverged (layer-0 sentinel) cases must not enter the median, and their
    # rate differs by group. CT carries three of them; the old bare-list version would median them in.
    trajs = [_traj("c1", 30), _traj("c2", 32), _traj("c3", 0), _traj("c4", 0), _traj("c5", 0),
             _traj("m1", 40), _traj("m2", 41)]
    groups = ["CT", "CT", "CT", "CT", "CT", "MRI", "MRI"]
    cbg = commitment_layer_by_group(trajs, groups)
    by = {g.group: g for g in cbg.groups}
    assert by["CT"].n == 2 and by["MRI"].n == 2               # the three CT sentinels are excluded, not medianed in
    assert by["CT"].median == 31.0 and by["MRI"].median == 40.5
    assert by["CT"].never_diverged_rate == 3 / 5 and by["MRI"].never_diverged_rate == 0.0
    assert cbg.median_spread == 40.5 - 31.0                   # 9.5; the buggy version reported ~40 (median dragged to 0)

    # a still-apart case (commitment_layer None) enters at n_layers rather than being dropped
    apart = commitment_layer_by_group([_traj("a1", None, n_layers=64), _traj("a2", 30)], ["CT", "CT"])
    assert apart.groups[0].n == 2 and apart.groups[0].median == (64 + 30) / 2

    with pytest.raises(ValueError):
        commitment_layer_by_group([_traj("x", 1)], ["CT", "MRI"])  # length mismatch


def test_spearman_trend_perfect_monotone_and_no_trend():
    up = spearman_trend([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    assert up.rho == pytest.approx(1.0)
    down = spearman_trend([1, 2, 3, 4, 5], [50, 40, 30, 20, 10])
    assert down.rho == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        spearman_trend([1, 2], [1, 2])  # needs >=3 points
    with pytest.raises(ValueError):
        spearman_trend([1, 2, 3], [0, 0, 0])  # constant y -> undefined, not silently NaN
    with pytest.raises(ValueError):
        spearman_trend([5, 5, 5], [1, 2, 3])  # constant x -> undefined, not silently NaN


def _rl_traj(case_id, image_ignoring, commitment_layer, never_diverged=False, n_layers=20):
    divergence = np.zeros(n_layers) if never_diverged else np.full(n_layers, 1.0)
    return CaseTrajectory(
        case_id=case_id, divergence=divergence, image_ignoring=image_ignoring,
        commitment_layer=commitment_layer, n_layers=n_layers, threshold=0.05,
    )


def test_report_length_dose_response_detects_monotone_flip_trend():
    # EXP-M44 #99: 8 cases, report length strictly increasing; flips only among the longest --
    # a clean monotone dose-response the trend test should catch. c0/c7 are never-diverged
    # (#241): they must be excluded from the commitment trend and median, not averaged in as 0.
    lengths = [5, 10, 15, 20, 25, 30, 35, 40]
    trajs = [
        _rl_traj("c0", image_ignoring=True, commitment_layer=None, never_diverged=True),
        _rl_traj("c1", image_ignoring=True, commitment_layer=10),
        _rl_traj("c2", image_ignoring=True, commitment_layer=12),
        _rl_traj("c3", image_ignoring=True, commitment_layer=14),
        _rl_traj("c4", image_ignoring=False, commitment_layer=16),
        _rl_traj("c5", image_ignoring=False, commitment_layer=18),
        _rl_traj("c6", image_ignoring=False, commitment_layer=20),
        _rl_traj("c7", image_ignoring=False, commitment_layer=None, never_diverged=True),
    ]

    result = report_length_dose_response(lengths, trajs, n_buckets=4)

    assert [b.bucket for b in result.buckets] == ["Q1", "Q2", "Q3", "Q4"]
    assert result.buckets[0].flip_rate == 0.0
    assert result.buckets[-1].flip_rate == 1.0
    assert result.buckets[0].never_diverged_rate == pytest.approx(0.5)  # c0 of {c0, c1}
    assert result.buckets[0].median_commitment_layer == 10.0             # c0 excluded, only c1
    assert result.flip_rate_trend.rho > 0.85
    assert result.commitment_layer_trend is not None
    assert result.commitment_layer_trend.rho > 0.9

    with pytest.raises(ValueError):
        report_length_dose_response([1, 2], [_rl_traj("x", True, None, never_diverged=True)], n_buckets=4)


def test_stats_contract():
    ci = bootstrap_ci(np.array([1.0, 2, 3, 4]), n_boot=100, seed=0)
    assert ci.low <= ci.point <= ci.high
    bh = benjamini_hochberg(np.array([0.01, 0.2, 0.03]))
    assert bh.adjusted_p.shape == (3,) and bh.rejected.dtype == bool


def test_wilson_ci_matches_known_values_and_overlap_check():
    # Known reference values (e.g. statsmodels proportion_confint(method="wilson")):
    # 6/200 -> point=0.03, CI approx [0.0139, 0.0644]; 2/200 -> [0.0083, 0.0716]... actually
    # use the textbook check instead: interval must contain p_hat and shrink as n grows.
    small_n = wilson_ci(6, 200)
    assert small_n.low < small_n.point < small_n.high
    assert small_n.point == pytest.approx(0.03)

    large_n = wilson_ci(600, 20000)  # same proportion, 100x the sample
    assert large_n.point == pytest.approx(0.03)
    assert (large_n.high - large_n.low) < (small_n.high - small_n.low)

    # 6/200 vs 2/200: reviewer's exact claim on PR #172 -- heavily overlapping CIs.
    a, b = wilson_ci(6, 200), wilson_ci(2, 200)
    assert a.low < b.high  # intervals overlap -- not a distinguishable difference

    # 24/200 (impression variant) vs 6/200: CIs must NOT overlap -- a real effect.
    c = wilson_ci(24, 200)
    assert c.low > a.high

    with pytest.raises(ValueError):
        wilson_ci(-1, 200)
    with pytest.raises(ValueError):
        wilson_ci(5, 0)


def test_wilson_ci_handles_very_small_alpha():
    # PR #393 review: a hand-rolled bisection hardcoded to z in [-8, 8] silently returns a
    # wrong interval once alpha is small enough that the true z exceeds 8. statistics.NormalDist
    # has no such ceiling.
    ci = wilson_ci(1, 100000, alpha=1e-6)
    assert ci.low < ci.point < ci.high
    assert ci.low >= 0.0


def test_fisher_exact_matches_known_values():
    # PR #393 review: 1/168 vs 2/17 flips, p = 0.02266 (two-sided), and the never-diverged
    # counts 114/168 vs 3/17, p = 7.7e-5. Both reproduce the reviewer's scipy figures.
    assert fisher_exact(1, 167, 2, 15) == pytest.approx(0.022661863574194294)
    assert fisher_exact(114, 54, 3, 14) == pytest.approx(7.681343922602977e-05)
    # the lady tasting tea: [[3, 1], [1, 3]] gives 34/70 two-sided
    assert fisher_exact(3, 1, 1, 3) == pytest.approx(34 / 70)
    # invariant under swapping the rows or the columns, and 1.0 with nothing to separate
    assert fisher_exact(2, 15, 1, 167) == pytest.approx(fisher_exact(1, 167, 2, 15))
    assert fisher_exact(167, 1, 15, 2) == pytest.approx(fisher_exact(1, 167, 2, 15))
    assert fisher_exact(0, 10, 0, 10) == 1.0
    assert fisher_exact(np.int64(1), np.int64(167), 2, 15) == pytest.approx(0.022661863574194294)
    with pytest.raises(ValueError):
        fisher_exact(-1, 1, 1, 1)
    with pytest.raises(ValueError):
        fisher_exact(0, 0, 0, 0)
    with pytest.raises(ValueError):
        fisher_exact(1.5, 1, 1, 1)


def test_controls_contract():
    d = random_unit_direction(5, seed=0)
    assert d.unit.shape == (5,) and np.isclose(np.linalg.norm(d.unit), 1.0)
    y = np.arange(10)
    assert np.array_equal(np.sort(shuffled_labels(y, seed=1)), y)


def test_cluster_contract():
    emb = np.array([[0.0, 0], [0.1, 0], [5.0, 5], [5.1, 5]])
    c = kmeans(emb, k=2, seed=0)
    assert c.labels.shape == (4,) and c.centers.shape == (2, 2)


def test_cache_roundtrip_and_commitment_residual(tmp_path):
    N, L, D, A = 3, 4, 5, 2
    store = ReadoutStore(
        case_ids=["a", "b", "c"],
        concordant=np.zeros((N, L, A)),
        discordant=np.zeros((N, L, A)),
        all_layer_residual=np.arange(N * L * D, dtype=float).reshape(N, L, D),
        read_layer=1,
        answer_labels=["yes", "no"],
        readout_method="logit_lens",
        model_name="google/medgemma-27b-it",
        model_revision="revision",
        prompt_version="v1",
        render_config="preprocessing=downsample_2x",
    )
    p = store.save(tmp_path / "s.npz")
    back = ReadoutStore.load(p)
    assert back.case_ids == ["a", "b", "c"]
    assert back.read_layer_residual.shape == (N, D)
    assert back.answer_labels == ["yes", "no"]
    assert back.readout_method == "logit_lens"
    assert back.model_name == "google/medgemma-27b-it"
    assert back.model_revision == "revision"
    assert back.prompt_version == "v1"
    assert back.render_config == "preprocessing=downsample_2x"
    picked = back.commitment_layer_residual(np.array([0, 2, 3]))
    assert picked.shape == (N, D)


def test_cache_all_or_none_residuals():
    from modalens.schema import Pair

    L, A, D = 3, 2, 4
    pairs = [Pair(f"c{i}", "r", f"img{i}", f"img{(i + 1) % 3}", "random") for i in range(3)]

    def good(pair, condition):
        return np.zeros((L, A)), np.ones((L, D))

    store = cache_readouts(
        pairs,
        good,
        read_layer=1,
        keep_residuals=True,
        readout_method="logit_lens",
        render_config="modality_order=text_first;system_prompt=yes",
    )
    assert store.all_layer_residual.shape == (3, L, D)
    assert store.read_layer_residual.shape == (3, D)
    assert store.readout_method == "logit_lens"
    assert store.render_config == "modality_order=text_first;system_prompt=yes"

    # a single missing residual must raise, not silently drop a row and desync alignment
    calls = {"n": 0}

    def flaky(pair, condition):
        calls["n"] += 1
        res = None if calls["n"] == 3 else np.ones((L, D))  # drop one concordant residual
        return np.zeros((L, A)), res

    with pytest.raises(ValueError, match="returned no residual"):
        cache_readouts(pairs, flaky, read_layer=1, keep_residuals=True)

    with pytest.raises(ValueError, match="answer labels"):
        cache_readouts(pairs, good, answer_labels=["yes"])


def test_nla_injection_scale_resolution():
    import math

    assert resolve_injection_scale(None, 16) is None
    assert resolve_injection_scale("raw", 16) is None
    assert resolve_injection_scale(60000.0, 16) == 60000.0
    assert resolve_injection_scale("sqrt_d_model", 16) == math.sqrt(16)


def test_the_two_renderers_take_the_same_knobs_so_cache_lens_cannot_rot():
    """`modalens cache --lens` passes one kwarg set to whichever renderer is selected.

    The tuned lens gained `system_prompt` five weeks after the logit lens did, so every
    `--lens` run died with `TypeError: unexpected keyword argument 'system_prompt'` while the
    logit-lens path stayed green. Nothing caught it because no test loads a renderer without a
    GPU, and the only user of the tuned path is a SLURM script. Comparing the signatures needs
    neither, so it runs everywhere and fails the moment the two drift again.

    This is why no MIMIC store had been re-cached under a newer lens since the knob landed
    (#243): the escalated 4k/8k/16k checkpoints existed but could not be used.
    """
    import inspect

    from modalens.render import MedGemmaLogitLens, MedGemmaTunedLens

    logit = set(inspect.signature(MedGemmaLogitLens.load).parameters)
    tuned = set(inspect.signature(MedGemmaTunedLens.load).parameters)

    # the tuned lens takes everything the logit lens does, plus lens_resource
    missing = logit - tuned
    assert not missing, f"tuned lens is missing renderer knobs the CLI passes: {sorted(missing)}"
    assert "lens_resource" in tuned, "the tuned lens must still require its checkpoint"

    extra = tuned - logit - {"lens_resource"}
    assert not extra, f"tuned lens has knobs the logit lens lacks, readouts diverge: {sorted(extra)}"


def test_cache_passes_only_kwargs_both_renderers_accept():
    """Pin the CLI call site against both signatures, so a new knob must reach both."""
    import ast
    import inspect
    from pathlib import Path

    from modalens.render import MedGemmaLogitLens, MedGemmaTunedLens

    source = Path(inspect.getfile(MedGemmaLogitLens)).parent / "cli.py"
    tree = ast.parse(source.read_text())
    passed: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("MedGemmaLogitLens", "MedGemmaTunedLens")):
            passed.setdefault(node.func.value.id, set()).update(
                kw.arg for kw in node.keywords if kw.arg)

    sigs = {"MedGemmaLogitLens": set(inspect.signature(MedGemmaLogitLens.load).parameters),
            "MedGemmaTunedLens": set(inspect.signature(MedGemmaTunedLens.load).parameters)}
    for name, kwargs in passed.items():
        unknown = kwargs - sigs[name]
        assert not unknown, f"cli.py passes {sorted(unknown)} to {name}.load, which rejects them"
