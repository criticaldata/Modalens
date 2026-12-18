#!/usr/bin/env python3
"""Paired, patient-clustered confidence intervals for the MIMIC-CXR image-swap comparisons.

Three committed records score the SAME 3,199 test cases (one finding question per case,
293 patients) under different prompt conditions, and the paper reports each condition's
flip rate with its own interval. Whether two conditions actually differ is a paired
question: every case appears in both arms, so the between-case variance cancels and the
honest interval is on the per-case difference, resampled by patient. This script computes
those intervals from the per-case outputs the records already commit. CPU only, no model.

A. Report absent minus report present, image first, same cases:
   cell D (``arm_image_question_{concordant,discordant}.json``, report dropped, image and
   question kept) minus the full-cohort modality-order record's ``store_image_first.npz``
   (report present). Also the ratio absent/present.
B. Text first minus image first, report present, same cases: the two stores of the
   modality-order record.
C. Prompt-robustness variants (EXP-M42 #97, the paper's Table 8): computed only if a
   per-case store is reachable. The committed records carry ``metrics/summary.json`` only,
   with ``artifacts.committed: false``, so by default this section reports that no
   per-case data exist and echoes the records' own Wilson (case-level) intervals for
   context, clearly labelled as such.

Flip definitions match the records they come from. Cell D is a forced-choice argmax per
image side, so a flip is ``prediction(concordant image) != prediction(substituted image)``.
The order stores are logit-lens trajectories, so a flip is ``not
trajectory.label_image_ignoring``, exactly what ``summarize_mimic_modality_order.py`` counts.

Patient unit: same convention as ``scripts/run_modality_ablation.py:patient_of``. The subject
id is not in any store, only in the pairs file's image path, so it is re-derived here from
``concordant_image_id``. Every bootstrap draw resamples patients, and every statistic in one
comparison is computed from the same draws, so the difference CI and the ratio CI are
consistent with each other.

Usage::

    python scripts/summarize_paired_differences.py \
        --cell-d-dir results/mimic-cxr/20260904T211933Z-mimic-cxr-modality-ablation-cell-d-78ed7fbf-seed0 \
        --order-dir results/mimic-cxr/20260904T221815Z-mimic-cxr-modality-order-full-6d99c213-seed0 \
        --pairs $WORK/pairs/mimic_test.json --n-boot 2000 --seed 0 --out summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.trajectory import analyze_case

# Same regex as ``scripts/run_modality_ablation.py:_SUBJECT_RE``; ``scripts/`` is not a
# package and that module imports the model renderer, so the two-line helper is repeated
# here rather than pulling torch into a CPU summariser.
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")

PROMPT_VARIANTS = ("direct_yesno", "direct_noyes", "clinical_yesno", "impression_yesno")
PROMPT_DEFAULT = "direct_yesno"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patient_of(image_id: str, case_id: str) -> str:
    m = _SUBJECT_RE.search(image_id or "")
    return m.group(1) if m else case_id


def load_pairs(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text())
    if isinstance(rows, dict):
        rows = rows["pairs"]
    out = {}
    for r in rows:
        out[r["case_id"]] = {
            "patient": patient_of(r.get("concordant_image_id", ""), r["case_id"]),
            "question": r.get("question"),
            "answer": r.get("answer"),
        }
    return out


def cell_d_flips(cell_d_dir: Path) -> tuple[dict[str, int], dict]:
    """Per-case flip from the two forced-choice arm files: 1 when the argmax answer on the
    substituted image differs from the argmax answer on the original image."""
    conc = json.loads((cell_d_dir / "metrics" / "arm_image_question_concordant.json").read_text())
    disc = json.loads((cell_d_dir / "metrics" / "arm_image_question_discordant.json").read_text())
    c = {r["case_id"]: r for r in conc["per_case"]}
    d = {r["case_id"]: r for r in disc["per_case"]}
    if set(c) != set(d):
        raise SystemExit(f"cell D arms score different cases: {len(set(c) ^ set(d))} differ")
    arm = next(iter(conc["arms"]))
    flips = {cid: int(c[cid][arm] != d[cid][arm]) for cid in c}
    meta = {
        "arm": arm,
        "pairs_sha256": conc.get("pairs_sha256"),
        "n_cases": len(flips),
        "answers_agree_between_arms": all(c[k]["answer"] == d[k]["answer"] for k in c),
    }
    return flips, meta


def store_flips(path: Path) -> dict[str, int]:
    """Per-case flip from a logit-lens ReadoutStore, the same rule
    ``summarize_mimic_modality_order.py`` counts: ``not image_ignoring``."""
    store = ReadoutStore.load(path)
    return {
        cid: int(not analyze_case(cid, store.concordant[i], store.discordant[i]).image_ignoring)
        for i, cid in enumerate(store.case_ids)
    }


def clustered_paired(
    a: np.ndarray, b: np.ndarray, patients: np.ndarray, n_boot: int, seed: int,
    alpha: float = 0.05,
) -> dict:
    """Patient-resampled percentile intervals for rate(a), rate(b), a - b and a / b, all from
    the same draws. Equivalent to concatenating the picked patients' rows and taking the
    mean (``run_modality_ablation.bootstrap_ci``), computed through per-patient sums."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patients, return_inverse=True)
    n_pat = uniq.size
    sum_a = np.bincount(inv, weights=a.astype(float), minlength=n_pat)
    sum_b = np.bincount(inv, weights=b.astype(float), minlength=n_pat)
    cnt = np.bincount(inv, minlength=n_pat).astype(float)
    picks = rng.choice(n_pat, size=(n_boot, n_pat), replace=True)
    ra = sum_a[picks].sum(axis=1) / cnt[picks].sum(axis=1)
    rb = sum_b[picks].sum(axis=1) / cnt[picks].sum(axis=1)
    diff = ra - rb
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rb > 0, ra / rb, np.nan)
    q = [alpha / 2, 1 - alpha / 2]

    def ci(x: np.ndarray) -> list[float]:
        lo, hi = np.nanquantile(x, q)
        return [float(lo), float(hi)]

    n = int(a.size)
    pa, pb = float(a.mean()), float(b.mean())
    # Discordance table of the two per-case flip indicators, so a reader can see how much
    # of the difference is the same cases flipping in both arms.
    both = int(np.sum((a == 1) & (b == 1)))
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    return {
        "n_cases": n,
        "n_patients": int(n_pat),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": alpha,
        "rate_a": pa,
        "rate_a_ci95": ci(ra),
        "n_flips_a": int(a.sum()),
        "rate_b": pb,
        "rate_b_ci95": ci(rb),
        "n_flips_b": int(b.sum()),
        "difference": pa - pb,
        "difference_ci95": ci(diff),
        "difference_excludes_zero": bool(ci(diff)[0] > 0 or ci(diff)[1] < 0),
        "ratio": (pa / pb) if pb > 0 else None,
        "ratio_ci95": ci(ratio),
        "ratio_boot_undefined": int(np.isnan(ratio).sum()),
        "n_flip_both": both,
        "n_flip_only_a": only_a,
        "n_flip_only_b": only_b,
        "n_flip_neither": n - both - only_a - only_b,
    }


def align(flips_a: dict[str, int], flips_b: dict[str, int], pairs: dict[str, dict]) -> dict:
    """Case-id overlap check between two per-case maps and the pairs file, and the aligned
    arrays on the intersection (which must be the full cohort for A and B)."""
    ids_a, ids_b, ids_p = set(flips_a), set(flips_b), set(pairs)
    common = sorted(ids_a & ids_b & ids_p)
    report = {
        "n_a": len(ids_a),
        "n_b": len(ids_b),
        "n_pairs_file": len(ids_p),
        "n_common": len(common),
        "n_only_a": len(ids_a - ids_b),
        "n_only_b": len(ids_b - ids_a),
        "n_not_in_pairs_file": len((ids_a | ids_b) - ids_p),
        "identical_case_sets": ids_a == ids_b == ids_p,
    }
    a = np.array([flips_a[c] for c in common], dtype=np.int8)
    b = np.array([flips_b[c] for c in common], dtype=np.int8)
    pat = np.array([pairs[c]["patient"] for c in common])
    return {"report": report, "a": a, "b": b, "patients": pat, "case_ids": common}


def prompt_section(prompt_dirs: list[Path], stores_dir: Path | None, pairs: dict[str, dict],
                   n_boot: int, seed: int) -> dict:
    """Section C. Per-case data are used only when a ``readouts_<variant>.npz`` store is
    reachable; otherwise the committed records' Wilson intervals are echoed as context."""
    out: dict = {"per_case_available": False, "variants": {}}
    committed = {}
    for d in prompt_dirs:
        rec = json.loads((d / "run.json").read_text())
        variant = rec.get("method", {}).get("variant")
        summ = json.loads((d / "metrics" / "summary.json").read_text())
        artifacts = rec.get("artifacts")
        per_case_committed = isinstance(artifacts, list) and any(
            a.get("committed") and a.get("path", "").endswith(".npz") for a in artifacts)
        committed[variant or summ.get("variant")] = {
            "run_id": rec.get("run_id"),
            "n_cases": summ.get("cases", summ.get("n_cases")),
            "n_flips": summ.get("n_flips"),
            "flip_rate": summ.get("prediction_flip_rate", summ.get("flip_rate")),
            "flip_rate_wilson_ci95_case_level": summ.get("flip_rate_ci95_wilson",
                                                         summ.get("flip_rate_ci95")),
            "per_case_committed": bool(per_case_committed),
        }
    out["committed_records"] = committed
    if stores_dir is None:
        out["reason"] = ("the prompt-sensitivity records commit metrics/summary.json only "
                         "(artifacts.committed is false) and no readouts_<variant>.npz store "
                         "was given, so no per-case flip vector exists to pair or cluster")
        return out
    flips = {}
    for v in PROMPT_VARIANTS:
        p = stores_dir / f"readouts_{v}.npz"
        if not p.is_file():
            out["reason"] = f"missing {p}"
            return out
        flips[v] = store_flips(p)
    out["per_case_available"] = True
    for v in PROMPT_VARIANTS:
        al = align(flips[v], flips[PROMPT_DEFAULT], pairs)
        out["variants"][v] = {
            "overlap": al["report"],
            "vs_default": clustered_paired(al["a"], al["b"], al["patients"], n_boot, seed),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-d-dir", type=Path, required=True,
                    help="record with metrics/arm_image_question_{concordant,discordant}.json")
    ap.add_argument("--order-dir", type=Path, required=True,
                    help="record with metrics/store_{image_first,text_first}.npz")
    ap.add_argument("--pairs", type=Path, required=True,
                    help="the 3,199-pair test file; supplies the patient id per case")
    ap.add_argument("--prompt-dirs", type=Path, nargs="*", default=[],
                    help="prompt-sensitivity records (one per variant) for section C")
    ap.add_argument("--prompt-stores-dir", type=Path, default=None,
                    help="directory holding readouts_<variant>.npz; omitted means section C "
                         "reports that no per-case data exist")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pairs = load_pairs(args.pairs)
    n_patients = len({v["patient"] for v in pairs.values()})
    questions_per_case = {c: v["question"] for c, v in pairs.items()}

    d_flips, d_meta = cell_d_flips(args.cell_d_dir)
    img_flips = store_flips(args.order_dir / "metrics" / "store_image_first.npz")
    txt_flips = store_flips(args.order_dir / "metrics" / "store_text_first.npz")

    # Question assignment. Every record was scored from the one pairs file, which fixes one
    # question per case id, so identical case-id sets imply identical questions. The check
    # below makes that explicit rather than assumed: the cell D arm files carry each case's
    # ground-truth answer, which must match the pairs file's answer for the same case.
    conc = json.loads((args.cell_d_dir / "metrics" / "arm_image_question_concordant.json").read_text())
    answer_mismatch = sum(1 for r in conc["per_case"]
                          if r["case_id"] in pairs and pairs[r["case_id"]]["answer"] != r["answer"])
    pairs_sha = _sha256(args.pairs)

    a_align = align(d_flips, img_flips, pairs)
    b_align = align(txt_flips, img_flips, pairs)
    A = clustered_paired(a_align["a"], a_align["b"], a_align["patients"], args.n_boot, args.seed)
    B = clustered_paired(b_align["a"], b_align["b"], b_align["patients"], args.n_boot, args.seed)

    C = prompt_section(args.prompt_dirs, args.prompt_stores_dir, pairs, args.n_boot, args.seed)

    result = {
        "task": "paired, patient-clustered CIs on flip-rate differences, MIMIC-CXR test cohort",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "resample_unit": "patient (MIMIC subject id from the pairs file image path)",
        "inputs": {
            "cell_d_dir": str(args.cell_d_dir),
            "order_dir": str(args.order_dir),
            "pairs": str(args.pairs),
            "pairs_sha256": pairs_sha,
            "pairs_sha256_matches_cell_d_record": d_meta["pairs_sha256"] == pairs_sha,
            "n_pairs": len(pairs),
            "n_patients_in_pairs_file": n_patients,
            "n_distinct_questions": len(set(questions_per_case.values())),
            "cell_d_arm": d_meta["arm"],
            "cell_d_answer_mismatches_vs_pairs_file": answer_mismatch,
            "cell_d_answers_agree_between_arms": d_meta["answers_agree_between_arms"],
        },
        "A_report_absent_minus_report_present_image_first": {
            "a": "cell D flip: image+question, substituted vs original image, report absent",
            "b": "modality-order image_first flip: report present",
            "overlap": a_align["report"],
            **A,
        },
        "B_text_first_minus_image_first_report_present": {
            "a": "modality-order text_first flip",
            "b": "modality-order image_first flip",
            "overlap": b_align["report"],
            **B,
        },
        "C_prompt_robustness": C,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
