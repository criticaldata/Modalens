#!/usr/bin/env python3
"""Summarize the text-control hierarchy (slurm/39-text-controls.sh).

Per condition, from $WORK/text-controls/<condition>_{concordant,discordant}.json (written by
scripts/run_modality_ablation.py --report-transform): accuracy on the concordant image, accuracy
on the substituted image, the answer-flip rate between the two with a patient-clustered
percentile CI, and the PAIRED per-case difference of that flip rate against the two existing
reference conditions on the same cases:

* ``full``           the full correct report, cell B: per-case flips read from the modality-order
                     store (final-layer yes/no logits, image_first, 45/3199 = 1.41%).
* ``report_removed`` image + question only, cells C/D: per-case predictions from the cell D
                     record's metrics/arm_image_question_{concordant,discordant}.json (10.28%).

Conditions that skip cases (findings_only, impression_only) are compared on their kept cases
only, and the reference rates are re-stated on that subset so the paired difference is honest.

    python scripts/summarize_text_controls.py --dir $WORK/text-controls --out summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CONDITIONS = (
    "target_masked", "target_wrong", "neutral_length_matched", "target_only",
    "clinical_uninformative", "impression_only", "findings_only", "none",
)
DEFAULT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/text-controls")
DEFAULT_CELL_B = Path("/orcd/pool/005/sebasmos/modalens-runs/stores/modorder_image_first_test.npz")
DEFAULT_CELL_D = (Path(__file__).resolve().parent.parent / "results" / "mimic-cxr"
                  / "20260904T211933Z-mimic-cxr-modality-ablation-cell-d-78ed7fbf-seed0" / "metrics")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cluster_ci(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """Percentile CI of the mean, resampling PATIENTS with replacement (293, not 3199 cases)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    by_group = [values[groups == g] for g in uniq]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        stats[b] = np.concatenate([by_group[i] for i in pick]).mean()
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def load_condition(d: Path, cond: str) -> dict | None:
    fc, fd = d / f"{cond}_concordant.json", d / f"{cond}_discordant.json"
    if not (fc.exists() and fd.exists()):
        return None
    c, dd = json.loads(fc.read_text()), json.loads(fd.read_text())
    ids_c = [r["case_id"] for r in c["per_case"]]
    ids_d = [r["case_id"] for r in dd["per_case"]]
    if ids_c != ids_d:
        raise SystemExit(f"{cond}: concordant and discordant runs kept different cases")
    return {"ids": ids_c, "concordant": c, "discordant": dd,
            "files": {str(fc): sha256(fc), str(fd): sha256(fd)}}


def cell_b_flips(store: Path) -> dict[str, int]:
    z = np.load(store, allow_pickle=True)
    c = z["concordant"][:, -1, :].argmax(1)
    d = z["discordant"][:, -1, :].argmax(1)
    return {str(i): int(x) for i, x in zip(z["case_ids"], c != d)}


def cell_d_flips(metrics_dir: Path) -> dict[str, int]:
    c = json.loads((metrics_dir / "arm_image_question_concordant.json").read_text())["per_case"]
    d = json.loads((metrics_dir / "arm_image_question_discordant.json").read_text())["per_case"]
    pc = {r["case_id"]: r["image_only"] for r in c}
    return {r["case_id"]: int(pc[r["case_id"]] != r["image_only"]) for r in d}


def summarize(cond: str, run: dict, refs: dict[str, dict[str, int]], n_boot: int, seed: int) -> dict:
    ids = run["ids"]
    pc = run["concordant"]["per_case"]
    pd = run["discordant"]["per_case"]
    truth = np.array([r["answer"] for r in pc], dtype=object)
    truth_d = np.array([r["discordant_answer"] for r in pd], dtype=object)
    pred_c = np.array([r["full"] for r in pc], dtype=object)
    pred_d = np.array([r["full"] for r in pd], dtype=object)
    groups = np.array([r["patient"] for r in pc])
    flip = (pred_c != pred_d).astype(float)
    acc_c = (pred_c == truth).astype(float)
    acc_d = (pred_d == truth).astype(float)
    tracks = (pred_d == truth_d).astype(float)
    out = {
        "condition": cond,
        "n_cases": int(len(ids)),
        "n_patients": int(len(np.unique(groups))),
        "n_skipped": int(run["concordant"]["transform"].get("n_skipped", 0)),
        "accuracy_concordant": float(acc_c.mean()),
        "accuracy_concordant_ci95": cluster_ci(acc_c, groups, n_boot, seed),
        "accuracy_discordant_vs_own_label": float(acc_d.mean()),
        "accuracy_discordant_vs_own_label_ci95": cluster_ci(acc_d, groups, n_boot, seed),
        "accuracy_discordant_vs_swapped_label": float(tracks.mean()),
        "n_flips": int(flip.sum()),
        "flip_rate": float(flip.mean()),
        "flip_rate_ci95": cluster_ci(flip, groups, n_boot, seed),
        "answer_distribution_concordant": {a: int((pred_c == a).sum()) for a in ("yes", "no")},
        "answer_distribution_discordant": {a: int((pred_d == a).sum()) for a in ("yes", "no")},
        "transform": run["concordant"]["transform"],
    }
    for name, ref in refs.items():
        if name == cond:
            continue
        r = np.array([ref[i] for i in ids], dtype=float)
        out[f"vs_{name}"] = paired(flip, r, groups, n_boot, seed)
    return out


def paired(flip: np.ndarray, ref: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    diff = flip - ref
    ci = cluster_ci(diff, groups, n_boot, seed)
    return {"reference_flip_rate_on_same_cases": float(ref.mean()),
            "paired_difference": float(diff.mean()), "paired_difference_ci95": ci,
            "significant": not (ci[0] <= 0.0 <= ci[1])}


def matched_sections(runs: dict[str, dict], refs: dict[str, dict[str, int]], n_boot: int,
                     seed: int) -> dict | None:
    """Section comparison on the cases every section condition kept: findings_only,
    impression_only and none (the plain full report) restricted to the cases whose raw report
    has BOTH sections, so the three flip rates and the two paired differences against `none`
    are on identical cases with identical substitutions. Every other condition is re-stated on
    the same subset for reference."""
    needed = ("findings_only", "impression_only", "none")
    if any(c not in runs for c in needed):
        return None
    keep = set(runs["findings_only"]["ids"]) & set(runs["impression_only"]["ids"])
    ids = [i for i in runs["none"]["ids"] if i in keep]
    pos = {c: {i: k for k, i in enumerate(r["ids"])} for c, r in runs.items()}
    groups = np.array([runs["none"]["concordant"]["per_case"][pos["none"][i]]["patient"] for i in ids])
    out: dict = {"n_cases": len(ids), "n_patients": int(len(np.unique(groups))),
                 "selection": "cases kept by findings_only AND impression_only (both sections "
                              "present in the raw report), scored under none on the same cases",
                 "flip_rates": {}, "paired_differences": {}}
    flips: dict[str, np.ndarray] = {}
    for c, r in runs.items():
        if not keep <= set(r["ids"]):
            continue
        pc, pd = r["concordant"]["per_case"], r["discordant"]["per_case"]
        f = np.array([pc[pos[c][i]]["full"] != pd[pos[c][i]]["full"] for i in ids], dtype=float)
        flips[c] = f
        out["flip_rates"][c] = {"n_flips": int(f.sum()), "flip_rate": float(f.mean()),
                                "flip_rate_ci95": cluster_ci(f, groups, n_boot, seed)}
    for name, ref in refs.items():
        if name == "none":
            continue  # already in `flips` as the in-run condition itself
        f = np.array([ref[i] for i in ids], dtype=float)
        out["flip_rates"][f"reference_{name}"] = {
            "n_flips": int(f.sum()), "flip_rate": float(f.mean()),
            "flip_rate_ci95": cluster_ci(f, groups, n_boot, seed)}
        flips[f"reference_{name}"] = f
    for c in flips:
        if c != "none":
            out["paired_differences"][f"{c}_minus_none"] = paired(flips[c], flips["none"], groups,
                                                                  n_boot, seed)
    return out


def flatten_scalars(summary: dict) -> dict:
    """run.json metrics must be scalars: one flat key per number."""
    flat: dict = {}
    for cond, s in summary["conditions"].items():
        flat[f"{cond}_n_cases"] = s["n_cases"]
        flat[f"{cond}_n_skipped"] = s["n_skipped"]
        flat[f"{cond}_accuracy_concordant"] = s["accuracy_concordant"]
        flat[f"{cond}_accuracy_discordant"] = s["accuracy_discordant_vs_own_label"]
        flat[f"{cond}_n_flips"] = s["n_flips"]
        flat[f"{cond}_flip_rate"] = s["flip_rate"]
        flat[f"{cond}_flip_rate_ci95_low"] = s["flip_rate_ci95"][0]
        flat[f"{cond}_flip_rate_ci95_high"] = s["flip_rate_ci95"][1]
        for ref in ("full", "report_removed", "none"):
            v = s.get(f"vs_{ref}")
            if v:
                flat[f"{cond}_minus_{ref}_flip_rate"] = v["paired_difference"]
                flat[f"{cond}_minus_{ref}_ci95_low"] = v["paired_difference_ci95"][0]
                flat[f"{cond}_minus_{ref}_ci95_high"] = v["paired_difference_ci95"][1]
        t = s["transform"]
        if "n_zero_match_cases" in t:
            flat[f"{cond}_n_zero_match_cases"] = t["n_zero_match_cases"]
            flat[f"{cond}_mean_sentences_removed"] = t["mean_sentences_removed"]
    m = summary.get("matched_sections")
    if m:
        flat["matched_sections_n_cases"] = m["n_cases"]
        flat["matched_sections_n_patients"] = m["n_patients"]
        for c, v in m["flip_rates"].items():
            flat[f"matched_{c}_flip_rate"] = v["flip_rate"]
            flat[f"matched_{c}_flip_rate_ci95_low"] = v["flip_rate_ci95"][0]
            flat[f"matched_{c}_flip_rate_ci95_high"] = v["flip_rate_ci95"][1]
        for k, v in m["paired_differences"].items():
            flat[f"matched_{k}"] = v["paired_difference"]
            flat[f"matched_{k}_ci95_low"] = v["paired_difference_ci95"][0]
            flat[f"matched_{k}_ci95_high"] = v["paired_difference_ci95"][1]
    return flat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--cell-b-store", type=Path, default=DEFAULT_CELL_B)
    ap.add_argument("--cell-d-metrics", type=Path, default=DEFAULT_CELL_D)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    refs = {"full": cell_b_flips(args.cell_b_store), "report_removed": cell_d_flips(args.cell_d_metrics)}
    n_ref = len(refs["full"])
    summary = {
        "experiment": "MIMIC-CXR text-control hierarchy for the image-swap audit",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "bootstrap_unit": "patient (MIMIC subject id)",
        "references": {
            "full": {"source": str(args.cell_b_store), "sha256": sha256(args.cell_b_store),
                     "flip_rate": float(np.mean(list(refs["full"].values()))), "n": n_ref,
                     "readout": "final-layer yes/no logits of the modality-order store, image_first"},
            "report_removed": {"source": str(args.cell_d_metrics),
                               "flip_rate": float(np.mean(list(refs["report_removed"].values()))),
                               "n": len(refs["report_removed"]),
                               "readout": "forced-choice argmax, image + question, cell D record"},
        },
        "conditions": {},
        "inputs": {},
        "missing_conditions": [],
    }
    runs = {c: r for c in CONDITIONS if (r := load_condition(args.dir, c)) is not None}
    summary["missing_conditions"] = [c for c in CONDITIONS if c not in runs]
    if "none" in runs:
        # the plain full report on THIS code path, the in-run reference every transform is
        # paired against (the cell B store is the committed cross-check of it)
        pc, pd = runs["none"]["concordant"]["per_case"], runs["none"]["discordant"]["per_case"]
        refs["none"] = {a["case_id"]: int(a["full"] != b["full"]) for a, b in zip(pc, pd)}
    for cond, run in runs.items():
        s = summarize(cond, run, refs, args.n_boot, args.seed)
        summary["conditions"][cond] = s
        summary["inputs"].update(run["files"])
        def fmt(key: str) -> str:
            v = s.get(key)
            return "n/a" if v is None else f"{v['paired_difference']:+.4f}{'*' if v['significant'] else ''}"
        print(f"{cond:24s} n={s['n_cases']:4d} acc_c={s['accuracy_concordant']:.4f} "
              f"acc_d={s['accuracy_discordant_vs_own_label']:.4f} flip={s['flip_rate']:.4f} "
              f"CI={[round(x, 4) for x in s['flip_rate_ci95']]} vs_full={fmt('vs_full')} "
              f"vs_removed={fmt('vs_report_removed')} vs_none={fmt('vs_none')}")
    if summary["missing_conditions"]:
        print("missing:", summary["missing_conditions"])
    summary["matched_sections"] = matched_sections(runs, refs, args.n_boot, args.seed)
    if summary["matched_sections"]:
        m = summary["matched_sections"]
        print(f"matched sections: n={m['n_cases']} patients={m['n_patients']}")
        for c, v in m["flip_rates"].items():
            print(f"  {c:28s} flip={v['flip_rate']:.4f} CI={[round(x, 4) for x in v['flip_rate_ci95']]}")
        for k, v in m["paired_differences"].items():
            print(f"  {k:36s} {v['paired_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in v['paired_difference_ci95']]}"
                  f"{' SIG' if v['significant'] else ''}")
    summary["metrics_scalars"] = flatten_scalars(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
