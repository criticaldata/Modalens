#!/usr/bin/env python3
"""OmniMedVQA control matrix (#275): one table, columns matching the MIMIC arms #264-#273.

Assembles the ten-arm table from the CURRENT committed record of each arm, attaches a percentile
bootstrap 95% CI (modalens.stats.bootstrap_ci, seed 0) to every cell that has per-case data, and
writes the result as a schema-valid run record that supersedes the previous table. Runs locally
over results/omnimedvqa/: no model, no GPU, no forward pass.

Which record is current is not "the latest directory matching a glob". Run IDs are immutable and
a re-run supersedes rather than overwrites (CONTRIBUTING section 10), and the replacement can
carry a different name: the #294 modality-ablation record is superseded by the #477 blank-image
correction, whose run ID does not contain "modality-ablation". The 2026-08-04 table was built by
glob-latest, so it kept quoting rates from records that had since been superseded (#388 readout
fix, #391 store fix, #477 blank-image fix). This script resolves each arm through the same
supersession chains that scripts/build_results_index.py renders, recomputes every cell from the
per-case files of the record it lands on, checks the recomputation against the scalar that record
states for itself, and names that record in every row. Headline strings are never read: at least
one current arm record still carries the headline of the run it superseded.

Chance. The answer space is the MCQ letter set A/B/C/D, but 390 of the 427 admissible pairs carry
two options and 37 carry four (#432, measured in the #332 answer-order record), so per-case
chance is 1/k and the pooled figure is 0.478, not 0.25. Every rate is reported raw with its CI and
chance-adjusted against that pooled 1/k baseline with the lane's convention
(rate - null) / (1 - null): null is the pooled 1/k for an accuracy or an unchanged-answer rate and
1 - 1/k for an answer-change rate.

n is a hard ceiling (#296): 427 admissible pairs is the entire release and only a few dozen of
them are grounded, so no point estimate is reported without its CI.

    python scripts/omnimedvqa_control_matrix.py

With no arguments the previous control-matrix record (the one the index renders as current) is
superseded: the new record declares `supersedes`, the old one receives `superseded_by` and its
checksum line is refreshed, so the two-way link cannot drift. The bundle (run.json,
environment.txt, checksums.sha256, table.json, table.md) is validated against
schemas/run.schema.json before anything is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_results_index as index  # noqa: E402
from modalens.stats import bootstrap_ci  # noqa: E402
from runrecord import schema_errors  # noqa: E402

RES = ROOT / "results" / "omnimedvqa"
MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
ANSWER_LABELS = ["A", "B", "C", "D"]
MATRIX_PATTERN = "*omnimedvqa-control-matrix-*"

# arm -> glob over the run IDs and directory names of ANY record of that arm. The current one is
# reached through the supersession chain, so a replacement with a different name still resolves.
ARMS = {
    "abstention": "*omnimedvqa-abstention-*",
    "steering": "*omnimedvqa-steering-poscontrol-*",
    "text_swap": "*omnimedvqa-text-swap-*",
    "modality_ablation": "*omnimedvqa-modality-ablation-*",
    "knockout": "*omnimedvqa-attention-knockout-*",
    "mining": "*omnimedvqa-grounded-mining-*",
    "open_ended": "*omnimedvqa-open-ended-*",
    "consequence": "*omnimedvqa-clinical-consequence-*",
    "corruption": "*omnimedvqa-corruption-*",
    "frozen": "*omnimedvqa-frozen-replication-*",
    "answer_order": "*omnimedvqa-answer-order-*",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# which record is current
# ---------------------------------------------------------------------------------------------

def committed_records() -> list[dict]:
    """Every committed run.json under results/, in the shape the index resolver consumes."""
    return index.load_records(index.RESULTS, index.tracked_files(index.RESULTS))


def resolve_arm(records: list[dict], supersession, pattern: str) -> dict:
    """The current record of one arm, reached from ANY committed record matching `pattern`.

    Matching the superseded records too is the point: the current record can carry a name the
    pattern does not match, and the only way to find it is to follow the chain from one that
    does. Exactly one current record must come out; two means the lane has two live results for
    one arm and a human has to say which, none means the arm was never committed.
    """
    by_id = {r["run_id"]: r for r in records}
    hits = [r for r in records
            if fnmatch(r["run_id"], pattern) or fnmatch(Path(r["dir"]).name, pattern)]
    if not hits:
        raise SystemExit(f"no committed record matches {pattern}")
    stuck = sorted(r["run_id"] for r in hits if r["run_id"] in supersession.unresolved)
    if stuck:
        raise SystemExit(f"{pattern}: supersession is unresolved for {stuck}; fix those records "
                         "first (python scripts/build_results_index.py reports why)")
    targets = sorted({supersession.replaced_by.get(r["run_id"], r["run_id"]) for r in hits})
    if len(targets) != 1:
        raise SystemExit(f"{pattern} resolves to {len(targets)} current records, not one: "
                         f"{targets}")
    return by_id[targets[0]]


def arm_file(entry: dict, name: str) -> Path:
    """`metrics/<name>` in the usual layout, `<name>` in the flat one the #477 bundle uses."""
    for candidate in (Path(entry["dir"]) / "metrics" / name, Path(entry["dir"]) / name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"{entry['run_id']} has no {name}")


class Inputs:
    """Resolves arms to their current records and remembers every file it read, hashed."""

    def __init__(self, records: list[dict], supersession):
        self.records = records
        self.supersession = supersession
        self.used: dict[str, str] = {}
        self.sources: list[dict] = []

    def record(self, arm: str) -> dict:
        entry = resolve_arm(self.records, self.supersession, ARMS[arm])
        self.used[arm] = entry["run_id"]
        return entry

    def load(self, arm: str, name: str):
        entry = self.record(arm)
        path = arm_file(entry, name)
        rel = str(path.relative_to(ROOT))
        if not any(s["file"] == rel for s in self.sources):
            self.sources.append({"arm": arm, "run_id": entry["run_id"], "file": rel,
                                 "sha256": sha256_file(path),
                                 "size_bytes": path.stat().st_size})
        return json.loads(path.read_text())


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------

def option_counts(record: dict) -> dict[int, int]:
    """{k: cases} from the #332 answer-order record, whichever way it stored them.

    The schema flattens metrics, so the histogram is committed as `option_counts.2` and
    `option_counts.4`; a nested `option_counts` dict is accepted too.
    """
    metrics = record.get("metrics") or {}
    counts: dict[int, int] = {}
    nested = metrics.get("option_counts")
    if isinstance(nested, dict):
        counts.update({int(k): int(v) for k, v in nested.items()})
    for key, value in metrics.items():
        if key.startswith("option_counts.") and isinstance(value, (int, float)):
            counts[int(key.split(".", 1)[1])] = int(value)
    if not counts:
        raise SystemExit(f"{record.get('run_id')} carries no option_counts, so the per-case 1/k "
                         "chance cannot be derived from a committed measurement")
    return counts


def pooled_chance(counts: dict[int, int]) -> float:
    """P(correct) for a uniform guess, pooled over the option-count histogram."""
    n = sum(counts.values())
    return sum(cases / k for k, cases in counts.items()) / n


def adjusted(rate: float, null: float) -> float:
    """The lane's convention: (rate - null) / (1 - null), so 1 is perfect and 0 is chance."""
    return (rate - null) / (1 - null)


def ci(values, statistic=np.mean) -> tuple[float, float, float]:
    c = bootstrap_ci(np.asarray(values, dtype=float), statistic=statistic, seed=0)
    return c.point, c.low, c.high


def cell(point: float, low: float, high: float, fmt: str = "{:.3f}") -> str:
    return f"{fmt.format(point)} [{fmt.format(low)}, {fmt.format(high)}]"


def check(what: str, computed: float, stated, tol: float = 6e-4) -> None:
    """A recomputed cell must reproduce the scalar its own record states, or the record and its
    per-case file disagree and the table must not paper over that."""
    if stated is None:
        raise SystemExit(f"{what}: the record states no value to check against")
    if abs(float(computed) - float(stated)) > tol:
        raise SystemExit(f"{what}: recomputed {computed:.4f} but the record states {stated}")


def stated(obj, *keys):
    """Nested lookup that names the missing key instead of raising a bare KeyError."""
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            raise SystemExit(f"missing {'.'.join(map(str, keys))} in a record this table needs")
        obj = obj[key]
    return obj


# ---------------------------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------------------------

def build_rows(inp: Inputs) -> tuple[list[dict], dict, dict]:
    counts = option_counts(inp.record("answer_order")["record"])
    chance = pooled_chance(counts)      # P(correct) and P(unchanged) under a uniform re-answer
    change_null = 1 - chance            # P(answer changes) under a uniform re-answer
    rows: list[dict] = []
    metrics: dict = {"option_count_two": counts.get(2, 0), "option_count_four": counts.get(4, 0),
                     "chance_pooled_one_over_k": round(chance, 6)}

    def rid(arm: str) -> str:
        return inp.used[arm]

    def add(arm, ref, metric, value, adj, status, record, row_n):
        rows.append({"arm": arm, "mimic_ref": ref, "metric": metric, "value": value,
                     "chance_adjusted": adj, "n": row_n, "status": status, "record": record})

    def adj_acc(rate: float) -> str:
        return f"{adjusted(rate, chance):.3f}"

    def adj_change(rate: float) -> str:
        return f"{adjusted(rate, change_null):.3f}"

    # base measurements every arm sits on: the corrected-store readout, per case
    abst = inp.load("abstention", "summary.json")
    abst_pc = inp.load("abstention", "per_case.json")
    n = len(abst_pc)
    correct = np.array([r["correct"] for r in abst_pc], float)
    ignoring = np.array([1 - r["grounded"] for r in abst_pc], float)
    acc = ci(correct)
    check("base concordant accuracy", acc[0], abst.get("concordant_accuracy"))
    ign = ci(ignoring)
    check("base image-ignoring rate", ign[0], abst.get("image_ignoring_rate"))
    add("base: concordant accuracy", "-", "vs own ground truth, corrected-store readout",
        cell(*acc), adj_acc(acc[0]), "run", rid("abstention"), n)
    add("base: image-ignoring rate", "-",
        "readout image-ignoring (final answer unchanged under the image swap)",
        cell(*ign), adj_acc(ign[0]), "run (text-dominant regime)", rid("abstention"), n)
    metrics["n_cases"] = n
    metrics["concordant_accuracy"] = round(acc[0], 4)
    metrics["image_ignoring_rate"] = round(ign[0], 4)

    # #264 steering positive control: does any direction beat its magnitude-matched null?
    steer = inp.load("steering", "summary.json")
    steer_pc = inp.load("steering", "per_case.json")
    scales = [str(float(s)) for s in stated(steer, "scales")]
    top = scales[-1]

    def flips(direction: str, scale: str) -> np.ndarray:
        return np.array([r["steered_pred"][direction][scale] != r["baseline_pred"]
                         for r in steer_pc], float)

    axis, rnd, probe = (flips(d, top) for d in
                        ("answer_axis_dom", "random_direction", "probe_direction_dom"))
    for name, arr in (("answer_axis_dom", axis), ("random_direction", rnd),
                      ("probe_direction_dom", probe)):
        stated_rate = next((x["flip_from_baseline"] for x in stated(steer, "directions", name)
                            if str(float(x["scale"])) == top), None)
        check(f"steering {name} @{top}", arr.mean(), stated_rate)
    axis_ci = ci(axis)
    beats = {}
    for direction in ("answer_axis_dom", "probe_direction_dom"):
        beats[direction] = [s for s in scales
                            if ci(flips(direction, s) - flips("random_direction", s))[1] > 0]
    axis_minus_null = ci(axis - rnd)
    letters = {k: float(np.mean([r["steered_pred"]["probe_direction_dom"][top] == k
                                 for r in steer_pc])) for k in ANSWER_LABELS}
    top_letter = max(letters, key=letters.get)
    def rate_at(direction: str, s: str) -> float:
        return float(flips(direction, s).mean())

    if beats["answer_axis_dom"]:
        detail = ", ".join(f"{s} ({rate_at('answer_axis_dom', s):.3f} vs null "
                           f"{rate_at('random_direction', s):.3f})" for s in beats["answer_axis_dom"])
        axis_status = ("run; the answer axis out-flips its magnitude-matched random null at "
                       f"scale(s) {detail}")
        if top not in beats["answer_axis_dom"]:
            axis_status += f"; at scale {top} the paired difference includes zero"
    else:
        axis_status = ("run, CONTROL FAILS: at no scale does the answer axis out-flip its "
                       "magnitude-matched random null with a CI clear of zero, so no ceiling is "
                       "established")
    probe_status = (f"; the probe direction beats the null at scale(s) "
                    f"{', '.join(beats['probe_direction_dom'])} but drives {letters[top_letter]:.0%} "
                    f"of answers to the letter {top_letter} at scale {top}, which is collapse, "
                    "not controlled steering") if beats["probe_direction_dom"] else ""
    add("#264 steering positive control", "#264",
        f"answer-axis flip @scale{top}/L{stated(steer, 'layer')}; magnitude-matched random null "
        f"{rnd.mean():.3f}; paired axis-minus-null {cell(*axis_minus_null)}; probe-direction "
        f"flip {probe.mean():.3f}",
        cell(*axis_ci), f"{adj_change(axis_ci[0])}; random null {adj_change(rnd.mean())}",
        axis_status + probe_status, rid("steering"), n)
    metrics["steering_top_scale"] = float(top)
    metrics["steering_answer_axis_flip_top_scale"] = round(axis_ci[0], 4)
    metrics["steering_random_null_flip_top_scale"] = round(float(rnd.mean()), 4)
    metrics["steering_probe_direction_flip_top_scale"] = round(float(probe.mean()), 4)
    metrics["steering_answer_axis_beats_null"] = bool(beats["answer_axis_dom"])

    # #265 text-side perturbation symmetry (adapted: no report exists)
    tswap = inp.load("text_swap", "summary.json")
    tswap_pc = inp.load("text_swap", "per_case.json")
    q = np.array([r["question_swap_changed"] for r in tswap_pc], float)
    o = np.array([r["option_swap_changed"] for r in tswap_pc], float)
    img = np.array([r["image_swap_flip"] for r in tswap_pc], float)
    q_ci, o_ci, img_ci, gap_ci = ci(q), ci(o), ci(img), ci(q - img)
    check("question-swap change", q_ci[0], stated(tswap, "question_swap", "rate"))
    check("option-swap change", o_ci[0], stated(tswap, "option_swap", "rate"))
    check("image-swap flip", img_ci[0], stated(tswap, "image_swap", "rate"))
    check("question-minus-image", gap_ci[0], stated(tswap, "text_minus_image", "point"))
    ratio = q_ci[0] / img_ci[0] if img_ci[0] else float("inf")
    add("#265 text-side symmetry", "#265",
        f"question-swap / option-set-swap answer-change on a fixed image; image-swap flip on the "
        f"same cases {cell(*img_ci)}; paired question-minus-image {cell(*gap_ci)}",
        f"{cell(*q_ci)} / {cell(*o_ci)}",
        f"{adj_change(q_ci[0])} / {adj_change(o_ci[0])}; image swap {adj_change(img_ci[0])}",
        f"adapted (no report exists; question and option-set swap); a question swap moves "
        f"answers {ratio:.1f}x more often than the image swap", rid("text_swap"), n)
    metrics["question_swap_change_rate"] = round(q_ci[0], 4)
    metrics["option_swap_change_rate"] = round(o_ci[0], 4)
    metrics["image_swap_flip_rate"] = round(img_ci[0], 4)
    metrics["question_minus_image_paired"] = round(gap_ci[0], 4)

    # #266 modality ablation: image adds accuracy over question-only (corrected blank readouts)
    modal = inp.load("modality_ablation", "summary.json")
    modal_pc = inp.load("modality_ablation", "per_case.json")
    con = np.array([r["concordant"] == r["gt"] for r in modal_pc], float)
    qonly = np.array([r["question_only"] == r["gt"] for r in modal_pc], float)
    con_ci, q_only_ci, adds_ci = ci(con), ci(qonly), ci(con - qonly)
    check("modality concordant accuracy", con_ci[0],
          stated(modal, "conditions", "concordant", "accuracy"))
    check("question-only accuracy", q_only_ci[0],
          stated(modal, "conditions", "question_only", "accuracy"))
    check("image adds accuracy", adds_ci[0], stated(modal, "image_adds_accuracy"))
    add("#266 modality ablation", "#266",
        f"image adds accuracy (concordant minus question-only), paired; concordant "
        f"{cell(*con_ci)}, question-only {cell(*q_only_ci)}",
        cell(*adds_ci),
        f"concordant {adj_acc(con_ci[0])}, question-only {adj_acc(q_only_ci[0])}; the paired "
        "difference is chance-free",
        "run (question-only from the #477 corrected blank-image readouts; concordant, "
        "image-only and both-dropped from the #294 re-run)", rid("modality_ablation"), n)
    metrics["question_only_accuracy"] = round(q_only_ci[0], 4)
    metrics["image_adds_accuracy"] = round(adds_ci[0], 4)

    # #267 attention knockout to the image tokens (the record's own CIs; no per-case rerun here)
    knock = inp.load("knockout", "summary.json")
    allimg = stated(knock, "all_layers_image_answer_change")
    peak = stated(knock, "peak_layer_answer_change")
    rk = stated(knock, "random_key_answer_change")
    share = stated(knock, "image_token_share_of_sequence")
    add("#267 attention knockout", "#267",
        f"all-layers image-attention knockout answer-change; peak layer {knock['peak_layer']} "
        f"{peak['rate']:.3f} [{peak['ci95'][0]:.3f}, {peak['ci95'][1]:.3f}]; count-matched "
        f"random-key control {rk['rate']:.3f} [{rk['ci95'][0]:.3f}, {rk['ci95'][1]:.3f}]",
        f"{allimg['rate']:.3f} [{allimg['ci95'][0]:.3f}, {allimg['ci95'][1]:.3f}]",
        f"{adj_change(allimg['rate'])}; random-key {adj_change(rk['rate'])}",
        "run; blocking every image token moves few answers while blocking a comparable mass of "
        f"text moves most; the control is conservative (image tokens are {share:.0%} of the "
        "prompt)", rid("knockout"), stated(knock, "n"))
    metrics["knockout_all_layers_answer_change"] = allimg["rate"]
    metrics["knockout_random_key_answer_change"] = rk["rate"]
    metrics["knockout_peak_layer"] = knock["peak_layer"]

    # #268 grounded-case mining: the ceiling this whole table is bounded by
    mining = inp.load("mining", "summary.json")
    add("#268 grounded-case mining", "#268",
        f"admissible pool ({mining['swap_groups_yielding_a_counterfactual']} of "
        f"{mining['swap_groups']} swap groups yield a counterfactual)",
        f"{mining['admissible_counterfactual_cases']} cases = the whole release "
        f"({mining['headroom_multiple']}x headroom); ~{mining['expected_grounded_at_full_pool']} "
        f"grounded expected, {abst['n_grounded']} readout-grounded observed",
        "n/a (count)", "run; HARD CEILING, mining cannot add power", rid("mining"),
        mining["admissible_counterfactual_cases"])
    metrics["admissible_counterfactual_cases"] = mining["admissible_counterfactual_cases"]
    metrics["n_grounded_readout"] = abst["n_grounded"]

    # #269 open-ended generation
    openend = inp.load("open_ended", "summary.json")
    openend_pc = inp.load("open_ended", "per_case.json")
    answered = [r for r in openend_pc if not r["abstained"] and r["mapped_letter"]]
    check("open-ended answered", len(answered), stated(openend, "n_answered"))
    oe_ci = ci([r["mapped_letter"] == r["gt"] for r in answered])
    check("open-ended accuracy", oe_ci[0], stated(openend, "accuracy_answered")[0])
    agree = stated(openend, "agreement_with_greedy")
    add("#269 open-ended generation", "#269",
        f"free-generation accuracy over {len(answered)} answered; agreement with the constrained "
        f"greedy letter {agree[0]:.3f} [{agree[1]:.3f}, {agree[2]:.3f}]",
        cell(*oe_ci), f"{adj_acc(oe_ci[0])}; agreement {adj_acc(agree[0])}",
        f"run (frozen rule + option-text match + probability floor {openend['floor']}; "
        f"{openend['n_mapped']} of {openend['n']} mapped)", rid("open_ended"), openend["n"])
    metrics["open_ended_accuracy_answered"] = round(oe_ci[0], 4)
    metrics["open_ended_agreement_with_greedy"] = agree[0]

    # #270 clinical consequence (adapted: accuracy against each condition's own ground truth)
    cons_pc = inp.load("consequence", "per_case.json")
    con_ok = np.array([r["correct_con"] for r in cons_pc], float)
    dis_ok = np.array([r["correct_dis"] for r in cons_pc], float)
    c_con, c_dis, drop = ci(con_ok), ci(dis_ok), ci(con_ok - dis_ok)
    cons_note = ""
    if abs(c_con[0] - acc[0]) > 6e-4:
        cons_note = (f"; this record is the cache-only analysis that predates the #391 store "
                     f"correction, so its concordant accuracy {c_con[0]:.4f} differs from the "
                     f"{acc[0]:.4f} of the corrected store")
    add("#270 clinical consequence", "#270",
        f"concordant minus discordant accuracy, each vs its own ground truth; concordant "
        f"{cell(*c_con)}, discordant {cell(*c_dis)}",
        cell(*drop), f"concordant {adj_acc(c_con[0])}, discordant {adj_acc(c_dis[0])}; the "
        "paired drop is chance-free",
        "adapted (accuracy vs each condition's own ground truth, by modality and question type)"
        + cons_note, rid("consequence"), len(cons_pc))
    metrics["clinical_paired_accuracy_drop"] = round(drop[0], 4)
    metrics["discordant_accuracy"] = round(c_dis[0], 4)
    metrics["clinical_record_predates_store_fix"] = bool(cons_note)

    # #271 abstention regime sweep
    signals = stated(abst, "signals")
    ms = stated(signals, "max_softmax", "aurc")
    pr = stated(signals, "probe_p_grounded", "aurc")
    null = stated(signals, "probe_shuffled_null", "aurc")
    add("#271 abstention / AURC", "#271",
        f"selective risk (lower is better); probe CV grouped on {abst['n_swap_groups']} swap "
        f"groups, layer pinned {abst['probe_layer']}; readout-grounded n {abst['n_grounded']}",
        f"AURC max-softmax {ms:.4f} vs probe {pr:.4f} vs shuffled-probe null {null:.4f}",
        "n/a (AURC is a risk integral, not a rate)",
        "run; max-softmax is the better abstention signal and the probe does not beat its "
        "shuffled null by much", rid("abstention"), n)
    metrics["aurc_max_softmax"] = ms
    metrics["aurc_probe_p_grounded"] = pr
    metrics["aurc_probe_shuffled_null"] = null

    # #272 corruption dose-response
    corr = inp.load("corruption", "summary.json")
    corr_pc = inp.load("corruption", "per_case.json")
    curves = stated(corr, "curves")
    check("corruption clean accuracy", curves["blur"][0]["accuracy"],
          stated(corr, "clean_accuracy"))
    ends = {k: (v[0]["accuracy"], v[-1]["accuracy"]) for k, v in curves.items()}
    change_at_max = {k: ci([r[k][-1] != r["clean_pred"] for r in corr_pc]) for k in curves}
    for k, v in curves.items():
        check(f"corruption {k} answer-change at max", change_at_max[k][0],
              v[-1]["answer_change_rate"])
    add("#272 corruption dose-response", "#272",
        "accuracy clean -> max corruption; answer-change at max: "
        + ", ".join(f"{k} {cell(*c)}" for k, c in change_at_max.items()),
        " ".join(f"{k} {a:.3f}->{b:.3f}" for k, (a, b) in ends.items()),
        f"clean {adj_acc(ends['blur'][0])}; max " + ", ".join(
            f"{k} {adj_acc(b)}" for k, (_, b) in ends.items()),
        f"run (blur/noise/occlusion ladders); {'flat' if corr.get('flat') else 'NOT flat'}, "
        f"the expected shape in a {ign[0]:.0%}-image-ignoring lane", rid("corruption"), n)
    metrics["corruption_clean_accuracy"] = ends["blur"][0]
    for k, (_, b) in ends.items():
        metrics[f"corruption_{k}_max_accuracy"] = b
        metrics[f"corruption_{k}_max_answer_change"] = round(change_at_max[k][0], 4)

    # #273 frozen-protocol replication
    frozen = inp.load("frozen", "summary.json")
    checks = stated(frozen, "replication_check")
    n_rep = sum(bool(v["dev_inside_replication_ci"]) for v in checks.values())
    by_mod = stated(frozen, "per_modality_replication_check")
    powered = {k: v for k, v in by_mod.items() if not v.get("underpowered")}
    m_rep = sum(bool(v["dev_inside_replication_ci"]) for v in powered.values())
    power = stated(frozen, "power")
    verdicts = ", ".join(f"{k} {'yes' if v['dev_inside_replication_ci'] else 'no'}"
                         for k, v in checks.items())
    add("#273 frozen replication", "#273",
        f"pre-registered 50/50 swap-group split, dev n={frozen['dev']['n']} vs replication "
        f"n={frozen['replication']['n']}; checks: {verdicts}",
        f"{n_rep}/{len(checks)} headline checks replicate (dev point inside the replication "
        f"half's 95% CI); {m_rep}/{len(powered)} per-modality commitment medians not flagged "
        "underpowered",
        "n/a (replication check)",
        "run; read against the ceiling: "
        f"{' and '.join(str(g) for g in power['grounded_per_half'])} readout-grounded cases per "
        f"half; underpowered modality cells: "
        f"{', '.join(power['underpowered_modality_cells']) or 'none'}",
        rid("frozen"), n)
    metrics["frozen_headline_checks_replicated"] = f"{n_rep}/{len(checks)}"
    metrics["frozen_modality_checks_replicated"] = f"{m_rep}/{len(powered)}"

    metrics["n_rows"] = len(rows)
    metrics["n_run_rows"] = sum(r["status"].startswith("run") for r in rows)
    metrics["n_adapted_rows"] = sum(r["status"].startswith("adapted") for r in rows)
    chance_info = {"per_case": "1/k over k options", "option_counts": counts,
                   "pooled_one_over_k": chance, "answer_change_null": change_null,
                   "convention": "(rate - null) / (1 - null)",
                   "source_record": inp.used["answer_order"]}
    return rows, metrics, chance_info


# ---------------------------------------------------------------------------------------------
# the bundle
# ---------------------------------------------------------------------------------------------

COLUMNS = ["Arm", "MIMIC", "Metric", "Value [95% CI]", "Chance-adjusted", "n", "Status",
           "Record"]
KEYS = ["arm", "mimic_ref", "metric", "value", "chance_adjusted", "n", "status", "record"]


def render_markdown(rows: list[dict], chance_info: dict, n: int, supersedes: str | None) -> str:
    c, cn = chance_info["pooled_one_over_k"], chance_info["answer_change_null"]
    counts = chance_info["option_counts"]
    md = [f"# OmniMedVQA control matrix (#275), n={n} (hard ceiling: the whole admissible "
          "release, #296)", "",
          "MedGemma-27B-it @ 2d3e00ea, logit-lens readout over the MCQ letters, seed 0. "
          "Regenerated from each arm's current committed record"
          + (f" (supersedes `{supersedes}`)" if supersedes else "")
          + "; every row names the record it was computed from, and every cell with per-case "
          "data carries a percentile-bootstrap 95% CI (seed 0). Per-case chance is 1/k over k "
          f"options ({counts.get(2, 0)} two-option and {counts.get(4, 0)} four-option pairs, "
          f"#432), pooled {c:.3f}; the chance-adjusted column reads each rate against that "
          f"baseline with the lane's (rate - null) / (1 - null) convention, null = {c:.3f} for "
          f"an accuracy or an unchanged-answer rate and {cn:.3f} for an answer-change rate. Rows "
          "map to the MIMIC control arms #264-#273.", "",
          "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        md.append("| " + " | ".join(str(r[k]).replace("|", "/") for k in KEYS) + " |")
    return "\n".join(md) + "\n"


def git_head() -> tuple[str, int]:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    authored = int(subprocess.run(["git", "show", "-s", "--format=%at", commit], cwd=ROOT,
                                  capture_output=True, text=True, check=True).stdout.strip())
    return commit, authored


def script_is_committed() -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


def link_superseded(old: dict, new_run_id: str) -> None:
    """Declare `superseded_by` on the record being replaced and refresh its checksum line."""
    path = Path(old["dir"]) / "run.json"
    record = json.loads(path.read_text())
    prior = record.get("superseded_by")
    if prior not in (None, new_run_id):
        raise SystemExit(f"{old['run_id']} already declares superseded_by {prior}")
    record["superseded_by"] = new_run_id
    path.write_text(json.dumps(record, indent=2) + "\n")
    sums = Path(old["dir"]) / "checksums.sha256"
    if sums.is_file():
        lines = []
        for line in sums.read_text().splitlines():
            digest, _, name = line.partition("  ")
            lines.append(f"{sha256_file(path)}  {name}" if name == "run.json" else line)
        sums.write_text("\n".join(lines) + "\n")


def write_bundle(out_dir: Path, rows, metrics, chance_info, inp: Inputs, supersedes, started,
                 git_commit, command) -> dict:
    """Build every file in memory, validate the record, and only then write the bundle."""
    run_id = out_dir.name
    n = metrics["n_cases"]
    files: dict[str, bytes] = {}
    files["table.json"] = (json.dumps(
        {"run_id": run_id, "n": n, "chance": chance_info, "records": inp.used,
         "sources": inp.sources, "rows": rows}, indent=2) + "\n").encode()
    files["table.md"] = render_markdown(rows, chance_info, n, supersedes).encode()

    finished = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    env = ["# OmniMedVQA control-matrix assembly (#275), post-processing only",
           "# CPU-only assembly from committed records; no model inference and no GPU",
           f"Python {sys.version.split()[0]}", f"numpy=={np.__version__}",
           f"generated_at={finished}", f"git_commit={git_commit}"]
    for s in inp.sources:
        env.append(f"source_{s['arm']}={s['file']}")
        env.append(f"source_{s['arm']}_sha256={s['sha256']}")
    files["environment.txt"] = ("\n".join(env) + "\n").encode()

    def digest(name: str) -> str:
        return hashlib.sha256(files[name]).hexdigest()

    modal = inp.record("modality_ablation")["record"]
    dataset = stated(modal, "dataset")
    artifacts = [{"name": name, "path": str((out_dir / name).relative_to(ROOT)),
                  "sha256": digest(name), "size_bytes": len(files[name]), "committed": True}
                 for name in ("table.json", "table.md")]
    artifacts += [{"name": f"input:{s['arm']}:{Path(s['file']).name}", "path": s["file"],
                   "sha256": s["sha256"], "size_bytes": s["size_bytes"], "committed": True}
                  for s in inp.sources]
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": ("OmniMedVQA control matrix (#275): ten-arm table with the MIMIC #264-#273 "
                 "columns, regenerated from each arm's current record after the #388 readout, "
                 "#391 store and #477 blank-image corrections"),
        "started_at": started,
        "finished_at": finished,
        "git_commit": git_commit,
        "command": command,
        "model": {"name": MODEL, "revision": REVISION},
        "method": {"readout": "control_matrix_assembly", "lens_checkpoint": None,
                   "lens_checkpoint_sha256": None,
                   "prompt_version": stated(modal, "method", "prompt_version"),
                   "answer_labels": ANSWER_LABELS},
        "dataset": {"name": "omnimedvqa",
                    "source": ("committed OmniMedVQA arm records under results/omnimedvqa; "
                               "manifest and pairs hashes carried forward from "
                               f"{modal['run_id']}"),
                    "manifest_sha256": stated(dataset, "manifest_sha256"),
                    "pairs_sha256": stated(dataset, "pairs_sha256"),
                    "n_cases": n, "seed": 0,
                    "split_policy": ("the entire 427-case admissible counterfactual release "
                                     "(#296), no split; per-arm splits are stated in the arm "
                                     "records")},
        "environment": {"hardware": ("CPU-only control-matrix assembly from committed records; "
                                     "no model inference and no GPU"),
                        "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": digest("environment.txt")},
        "artifacts": artifacts,
        "metrics": metrics,
        "limitations": limitations(inp, metrics, chance_info),
    }
    if dataset.get("pairing_tiers"):
        record["dataset"]["pairing_tiers"] = dataset["pairing_tiers"]
    if supersedes:
        record["supersedes"] = supersedes
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    files["run.json"] = (json.dumps(record, indent=2) + "\n").encode()
    names = ["run.json", "environment.txt", "table.json", "table.md"]
    files["checksums.sha256"] = "".join(f"{digest(name)}  {name}\n" for name in names).encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    return record

def limitations(inp: Inputs, metrics: dict, chance_info: dict) -> list[str]:
    counts = chance_info["option_counts"]
    used = inp.used
    lims = [
        "CPU-only synthesis: no forward pass was run. Every cell is recomputed from the committed "
        "per-case or summary files of the arm records named in the Record column (hashed in "
        "environment.txt and listed under artifacts) and checked against the scalar each record "
        "states for itself, so this table changes only when an arm record is superseded.",
        f"Dataset manifest and pairs hashes are carried forward from {used['modality_ablation']}, "
        "the only current arm record that states them; the OmniMedVQA release is not on this "
        "cluster, so they were not recomputed here.",
        f"Chance framing (#432): every rate is read against the per-case 1/k chance pooled over "
        f"the committed option counts ({counts.get(2, 0)} two-option and {counts.get(4, 0)} "
        f"four-option pairs, pooled {chance_info['pooled_one_over_k']:.6f}), not the 4-way 0.25 "
        "the arm records were written against; the raw rates are unchanged.",
        f"n={metrics['n_cases']} is the entire admissible pool and only "
        f"{metrics['n_grounded_readout']} cases are readout-grounded ({used['abstention']}), so "
        "every grounded statistic is power-limited and the #301 replication is read through that.",
        f"Three arms still rest on their 2026-08-04 records: #296 mining ({used['mining']}, a pool "
        f"count the readout fixes do not touch), #297 open-ended generation ({used['open_ended']}, "
        f"its own generation pass) and #298 clinical consequence ({used['consequence']}).",
        "No arm record states a SHA256 for the shared lane-render store the corrected arms read, "
        "so the per-arm store hash the #275 definition of done asked for cannot be supplied by "
        f"this bundle; the corrected blank-image store hash is stated in {used['modality_ablation']}.",
        "The #267 knockout cell carries the interval its record states rather than a bootstrap "
        "recomputed here, because that record commits no per-case flag for the all-layers "
        "knockout.",
        f"The headline string of {used['steering']} still quotes the random-null flip rates of "
        "the run it superseded; this table uses that record's own summary and per-case files, "
        "which is why its #264 cell does not match its headline.",
        "There is no committed MIMIC control-matrix table under results/mimic-cxr to check the "
        "columns against; the columns here are those of the 2026-08-04 table plus Chance-adjusted "
        "and Record.",
    ]
    if metrics.get("clinical_record_predates_store_fix"):
        lims.append(f"{used['consequence']} is a cache-only analysis that predates the #391 "
                    "store correction, so its concordant accuracy differs from the corrected "
                    "store's on the cases the double-normed readout moved; the #270 cell says so.")
    return lims


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="bundle directory; default results/omnimedvqa/<run_id>")
    ap.add_argument("--supersedes", default=None,
                    help="run ID of the control-matrix record this one replaces; default: the "
                         "one the index renders as current; 'none' to declare no supersession")
    ap.add_argument("--allow-uncommitted-script", action="store_true",
                    help="write git_commit as HEAD even though this script has uncommitted "
                         "edits, i.e. HEAD is not the code producing the table")
    args = ap.parse_args()

    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    git_commit, authored = git_head()
    if not script_is_committed() and not args.allow_uncommitted_script:
        raise SystemExit("this script has uncommitted edits, so HEAD is not the code that "
                         "produces this table; commit first, or pass "
                         "--allow-uncommitted-script")
    if authored > datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp():
        raise SystemExit(f"HEAD {git_commit[:8]} is authored after now; the clock or the "
                         "checkout is wrong")

    records = committed_records()
    supersession = index.resolve_supersession(records)
    inp = Inputs(records, supersession)

    old = None
    if args.supersedes is None:
        hits = [r for r in records if fnmatch(r["run_id"], MATRIX_PATTERN)
                or fnmatch(Path(r["dir"]).name, MATRIX_PATTERN)]
        if hits:
            old = resolve_arm(records, supersession, MATRIX_PATTERN)
    elif args.supersedes.lower() != "none":
        by_id = {r["run_id"]: r for r in records}
        if args.supersedes not in by_id:
            raise SystemExit(f"no committed record has run_id {args.supersedes}")
        old = by_id[args.supersedes]
    supersedes = old["run_id"] if old else None

    ts = datetime.fromisoformat(started.replace("Z", "+00:00")).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.out_dir.resolve() if args.out_dir
               else RES / f"{ts}-omnimedvqa-control-matrix-{git_commit[:7]}-seed0")
    if old and Path(old["dir"]).resolve() == out_dir.resolve():
        raise SystemExit("the output directory is the record being superseded; run IDs are "
                         "immutable, so write a new one")

    rows, metrics, chance_info = build_rows(inp)
    command = ["python", "scripts/omnimedvqa_control_matrix.py", *sys.argv[1:]]
    record = write_bundle(out_dir, rows, metrics, chance_info, inp, supersedes, started,
                          git_commit, command)
    if old:
        link_superseded(old, record["run_id"])
    print((out_dir / "table.md").read_text())
    print(f"wrote {out_dir.relative_to(ROOT)} ({len(rows)} rows)"
          + (f", superseding {supersedes}" if supersedes else ""))


if __name__ == "__main__":
    main()
