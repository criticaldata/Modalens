#!/usr/bin/env python3
"""Summarize the substitute resampling across pairing seeds (slurm/41-seed-resampling.sh).

Reviews 1 and 4: the discordant condition uses one substitute image per case, drawn once with
pairing seed 0. scripts/make_pair_file_seed.py redraws the substitutes with seeds 1 and 2 from
the same manifest (same 3,199 cases, same order, same concordant images), and slurm/41 runs
arms `full` (report + image + question) and `image_only` (image + question) on each new
substitute set with no answer instruction, the paper's readout.

Inputs
  seed 0:  <readout-dir>/{full,image_only}_{concordant,discordant}_noinstr.json
           (slurm/40-readout-validation.sh; the concordant files are shared by every seed
           because the concordant image does not depend on the pairing seed)
  seed s:  <dir>/seed<s>/{full,image_only}_discordant_noinstr.json  (slurm/41)
  pairs:   <pairs-dir>/mimic_test.json and mimic_test_seed<s>.json; every output file's
           recorded pairs_sha256 must match its pair file, and the per-case discordant
           answers must agree, or the run is refused (a pass on the wrong pair file would
           otherwise be summarized as if it were a resampling).

Per seed, under the paper's readout (argmax over the yes/no logits at the first generated
position) and, secondarily, under the family-mass readout:
  * flip rate with the report (full: concordant vs substituted image, cell B for seed 0)
  * flip rate without the report (image_only, cell D for seed 0)
  * the paired report-presence difference (full minus image_only, per case)
Across seeds: the per-seed values, their mean, minimum, maximum and range; and the per-case
consistency of the flip indicator across seeds (how many cases flip under 0, 1, ..., K seeds).

Intervals. Per seed: a patient-clustered percentile bootstrap (2,000 draws, seed 0, the 293
MIMIC subjects resampled with replacement, cases follow their subject, paired differences
computed inside each draw). The draws are the ones scripts/summarize_readout_validation.py
uses, so the seed-0 rows reproduce that record exactly. Joint: the same patient draws, and
inside each draw every case is assigned one of the K seeds at random (a fresh assignment per
draw), so the interval on the paired difference carries both the patient sampling and the
substitute sampling. A seed-averaged patient bootstrap (each case contributes its mean over the
K seeds) is reported next to it so the part due to the substitute draw is visible.

    python scripts/summarize_seed_resampling.py --out summary.json --per-case per_case.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = ("full", "image_only")
READOUTS = ("readout", "family")
WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
DEFAULT_READOUT_DIR = WORK / "readout-validation"
DEFAULT_DIR = WORK / "seed-resampling"
DEFAULT_PAIRS_DIR = WORK / "pairs"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ClusterBoot:
    """Patient-clustered percentile bootstrap with one fixed set of draws.

    Same construction as scripts/summarize_readout_validation.py (np.unique on the subject ids,
    rng.integers over groups, default_rng(seed)), so with the same groups, n_boot and seed the
    draws are identical and the seed-0 statistics reproduce that record."""

    def __init__(self, groups: np.ndarray, n_boot: int, seed: int):
        rng = np.random.default_rng(seed)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        self.n_groups = len(uniq)
        self.draws = [np.concatenate([members[g] for g in rng.integers(0, len(uniq), size=len(uniq))])
                      for _ in range(n_boot)]

    def ci(self, stat, *arrays: np.ndarray) -> list[float]:
        vals = np.array([stat(*(a[idx] for a in arrays)) for idx in self.draws], dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    def mean_ci(self, values: np.ndarray) -> list[float]:
        return self.ci(lambda v: v.mean(), values.astype(float))


def percentile_ci(vals: np.ndarray) -> list[float]:
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else float("nan")


def significant(ci: list[float]) -> bool:
    return not (ci[0] <= 0.0 <= ci[1])


def pair_file_for(pairs_dir: Path, seed: int) -> Path:
    return pairs_dir / ("mimic_test.json" if seed == 0 else f"mimic_test_seed{seed}.json")


def condition_path(seed: int, arm: str, side: str, readout_dir: Path, d: Path) -> Path:
    if side == "concordant" or seed == 0:
        return readout_dir / f"{arm}_{side}_noinstr.json"
    return d / f"seed{seed}" / f"{arm}_{side}_noinstr.json"


def columns(run: dict, arm: str) -> dict[str, np.ndarray]:
    pc = run["per_case"]
    out = {"readout": np.array([r[arm] for r in pc], dtype=object),
           "discordant_answer": np.array([r["discordant_answer"] for r in pc], dtype=object)}
    if run.get("generate") and f"{arm}_gen" in pc[0]:
        g = [r[f"{arm}_gen"] for r in pc]
        out["family"] = np.array(["yes" if x["p_yes_family"] > x["p_no_family"] else "no" for x in g],
                                 dtype=object)
    return out


def load_all(seeds: list[int], readout_dir: Path, d: Path, pairs_dir: Path | None, check_pairs: bool):
    """Return (conc, disc, files, ids, pairs_by_seed, missing).

    conc[arm] -> columns of the shared seed-0 concordant pass; disc[seed][arm] -> columns of that
    seed's substituted-image pass; files -> sha256 per input file; pairs_by_seed[seed] -> list
    of pair records (None when no pairs dir); missing -> seeds lacking a file."""
    files: dict[str, str] = {}
    runs: dict[tuple, dict] = {}

    def read(path: Path) -> dict | None:
        if not path.exists():
            return None
        files[str(path)] = sha256(path)
        return json.loads(path.read_text())

    conc = {}
    for arm in ARMS:
        run = read(condition_path(0, arm, "concordant", readout_dir, d))
        if run is None:
            raise SystemExit(f"missing shared concordant pass for {arm}: "
                             f"{condition_path(0, arm, 'concordant', readout_dir, d)}")
        runs[(0, arm, "concordant")] = run
        conc[arm] = columns(run, arm)
    disc: dict[int, dict[str, dict]] = {}
    missing: list[str] = []
    for seed in seeds:
        per_arm = {}
        for arm in ARMS:
            p = condition_path(seed, arm, "discordant", readout_dir, d)
            run = read(p)
            if run is None:
                missing.append(str(p))
                continue
            runs[(seed, arm, "discordant")] = run
            per_arm[arm] = columns(run, arm)
        if len(per_arm) == len(ARMS):
            disc[seed] = per_arm
        elif per_arm:
            missing.append(f"seed {seed}: only {sorted(per_arm)} present, seed skipped")
    if not disc:
        raise SystemExit("no seed has both discordant passes; nothing to summarize")

    ids_ref = None
    for key, run in runs.items():
        ids = [r["case_id"] for r in run["per_case"]]
        if ids_ref is None:
            ids_ref = ids
        elif ids != ids_ref:
            raise SystemExit(f"{key}: case order differs from the first condition")
        if run.get("answer_instruction"):
            raise SystemExit(f"{key}: has an answer instruction, not the paper's readout")
        expect = "concordant" if key[2] == "concordant" else "discordant"
        if run.get("image_side", "concordant") != expect:
            raise SystemExit(f"{key}: image_side is {run.get('image_side')!r}, expected {expect!r}")

    pairs_by_seed: dict[int, list[dict] | None] = {}
    if pairs_dir is not None:
        for seed in [0] + [s for s in disc if s != 0]:
            pf = pair_file_for(pairs_dir, seed)
            if not pf.exists():
                if check_pairs:
                    raise SystemExit(f"pair file for seed {seed} not found: {pf}")
                pairs_by_seed[seed] = None
                continue
            recs = json.loads(pf.read_text())
            files[str(pf)] = sha256(pf)
            pairs_by_seed[seed] = recs
            if [r["case_id"] for r in recs] != ids_ref:
                raise SystemExit(f"{pf}: case order differs from the model outputs")
            if check_pairs:
                # seed 0 owns the shared concordant passes and its own discordant ones; every
                # other seed owns only its discordant passes
                for key, run in runs.items():
                    if key[0] != seed:
                        continue
                    if run["pairs_sha256"] != files[str(pf)]:
                        raise SystemExit(f"{key}: pairs_sha256 {run['pairs_sha256']} is not the sha256 "
                                         f"of {pf} ({files[str(pf)]}); wrong pair file for this seed")
                    if key[2] == "discordant":
                        got = [r["discordant_answer"] for r in run["per_case"]]
                        exp = [r["discordant_answer"] for r in recs]
                        if got != exp:
                            raise SystemExit(f"{key}: per-case discordant_answer differs from {pf}")
    return conc, disc, files, ids_ref, pairs_by_seed, missing


def per_seed_stats(flip_full: np.ndarray, flip_io: np.ndarray, boot: ClusterBoot) -> dict:
    diff = flip_full - flip_io
    ci_full, ci_io, ci_diff = boot.mean_ci(flip_full), boot.mean_ci(flip_io), boot.mean_ci(diff)
    return {
        "n_flips_full": int(flip_full.sum()), "flip_rate_full": mean(flip_full), "flip_rate_full_ci95": ci_full,
        "n_flips_image_only": int(flip_io.sum()), "flip_rate_image_only": mean(flip_io),
        "flip_rate_image_only_ci95": ci_io,
        "report_present_minus_absent": mean(diff), "report_present_minus_absent_ci95": ci_diff,
        "report_present_minus_absent_significant": significant(ci_diff),
        "n_flip_both_arms": int((flip_full * flip_io).sum()),
        "n_flip_image_only_not_full": int(((1 - flip_full) * flip_io).sum()),
        "n_flip_full_not_image_only": int((flip_full * (1 - flip_io)).sum()),
    }


def across(values: dict[int, float]) -> dict:
    v = np.array(list(values.values()), dtype=float)
    return {"per_seed": {str(k): float(x) for k, x in values.items()},
            "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "range": float(v.max() - v.min()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan")}


def joint_bootstrap(F: np.ndarray, boot: ClusterBoot, seed: int) -> tuple[list[float], list[float]]:
    """F: K x n array. Returns (joint CI, seed-averaged CI).

    Joint: for each draw, every case is assigned one of the K seeds at random and the patient
    resample is applied to that assignment. Seed-averaged: the patient resample of the per-case
    mean over the K seeds."""
    rng = np.random.default_rng(seed)
    K, n = F.shape
    joint = np.empty(len(boot.draws))
    for b, idx in enumerate(boot.draws):
        pick = rng.integers(0, K, size=n)
        joint[b] = F[pick[idx], idx].mean()
    avg = F.mean(axis=0)
    averaged = np.array([avg[idx].mean() for idx in boot.draws])
    return percentile_ci(joint), percentile_ci(averaged)


def flatten(summary: dict) -> dict:
    flat: dict = {}
    for readout, block in summary["per_seed"].items():
        for seed, s in block.items():
            for k in ("n_flips_full", "flip_rate_full", "n_flips_image_only", "flip_rate_image_only",
                      "report_present_minus_absent", "n_flip_both_arms"):
                flat[f"{readout}_seed{seed}_{k}"] = s[k]
                if f"{k}_ci95" in s:
                    flat[f"{readout}_seed{seed}_{k}_ci95_low"], flat[f"{readout}_seed{seed}_{k}_ci95_high"] = s[f"{k}_ci95"]
            flat[f"{readout}_seed{seed}_report_present_minus_absent_significant"] = s["report_present_minus_absent_significant"]
    for readout, block in summary["across_seeds"].items():
        for stat, a in block.items():
            for k in ("mean", "min", "max", "range", "sd"):
                flat[f"{readout}_{stat}_{k}_across_seeds"] = a[k]
    for readout, block in summary["joint_bootstrap"].items():
        for stat, j in block.items():
            flat[f"{readout}_{stat}_pooled"] = j["point_estimate_mean_over_seeds"]
            flat[f"{readout}_{stat}_joint_ci95_low"], flat[f"{readout}_{stat}_joint_ci95_high"] = j["joint_ci95"]
            flat[f"{readout}_{stat}_seed_averaged_ci95_low"], flat[f"{readout}_{stat}_seed_averaged_ci95_high"] = j["seed_averaged_ci95"]
            if "joint_significant" in j:
                flat[f"{readout}_{stat}_joint_significant"] = j["joint_significant"]
    for readout, block in summary["per_case_consistency"].items():
        for arm, c in block.items():
            flat[f"{readout}_{arm}_flip_in_every_seed_rate"] = c["flip_in_every_seed_rate"]
            flat[f"{readout}_{arm}_flip_in_any_seed_rate"] = c["flip_in_any_seed_rate"]
            flat[f"{readout}_{arm}_n_flip_in_every_seed"] = c["n_flip_in_every_seed"]
            flat[f"{readout}_{arm}_n_flip_in_any_seed"] = c["n_flip_in_any_seed"]
    for seed, p in summary["pair_files"].items():
        if "n_substitutes_changed_vs_seed0" in p:
            flat[f"seed{seed}_n_substitutes_changed_vs_seed0"] = p["n_substitutes_changed_vs_seed0"]
    flat["n_cases"] = summary["n_cases"]
    flat["n_patients"] = summary["n_patients"]
    flat["n_seeds"] = summary["n_seeds"]
    flat["n_boot"] = summary["n_boot"]
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in flat.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readout-dir", type=Path, default=DEFAULT_READOUT_DIR,
                    help="seed-0 passes from slurm/40 (concordant passes are shared by every seed)")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="seed<s>/ subdirectories from slurm/41")
    ap.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    ap.add_argument("--skip-pairs-check", action="store_true",
                    help="do not verify pairs_sha256 and discordant answers against the pair files")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-case", type=Path, default=None,
                    help="CSV of per-case readouts and flip indicators per seed (no text, committable)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed (not a pairing seed)")
    args = ap.parse_args()

    conc, disc, files, ids, pairs_by_seed, missing = load_all(
        args.seeds, args.readout_dir, args.dir, args.pairs_dir, not args.skip_pairs_check)
    seeds = sorted(disc)
    pc0 = json.loads((args.readout_dir / "full_concordant_noinstr.json").read_text())["per_case"]
    groups = np.array([r["patient"] for r in pc0])
    truth = np.array([r["answer"] for r in pc0], dtype=object)
    boot = ClusterBoot(groups, args.n_boot, args.seed)
    readouts = [r for r in READOUTS if all(r in conc[a] for a in ARMS)
                and all(r in disc[s][a] for s in seeds for a in ARMS)]
    print(f"{len(ids)} cases, {boot.n_groups} patients, seeds present {seeds}, readouts {readouts}",
          flush=True)
    if missing:
        print("missing:", *missing, sep="\n  ", flush=True)

    # flips[readout][seed][arm] -> 0/1 per case
    flips: dict[str, dict[int, dict[str, np.ndarray]]] = {
        r: {s: {a: (conc[a][r] != disc[s][a][r]).astype(float) for a in ARMS} for s in seeds}
        for r in readouts}

    summary: dict = {
        "experiment": "MIMIC-CXR substitute resampling across pairing seeds (reviews 1 and 4)",
        "n_cases": len(ids), "n_patients": int(boot.n_groups), "n_seeds": len(seeds),
        "seeds": seeds, "n_boot": args.n_boot, "bootstrap_seed": args.seed,
        "bootstrap_unit": "patient (MIMIC subject id)",
        "readouts": {"readout": "argmax over the yes and no token logits at the first generated position (the paper's)",
                     "family": "argmax over the first-position mass of the yes family against the no family"},
        "arms": {"full": "report + image + question (report present)",
                 "image_only": "image + question (report absent)"},
        "concordant_passes_shared": "seed 0 concordant passes from slurm/40; the concordant image does not depend on the pairing seed",
        "answer_instruction": None,
        "per_seed": {}, "across_seeds": {}, "joint_bootstrap": {}, "per_case_consistency": {},
        "pair_files": {}, "inputs": files, "missing": missing,
    }

    # pair-file bookkeeping: substitutes changed vs seed 0, discordant answer counts
    ref = pairs_by_seed.get(0)
    for s in seeds:
        recs = pairs_by_seed.get(s)
        entry: dict = {"path": str(pair_file_for(args.pairs_dir, s)) if args.pairs_dir else None}
        if recs is not None:
            entry["sha256"] = files[str(pair_file_for(args.pairs_dir, s))]
            entry["swap_source_counts"] = dict(Counter(r["swap_source"] for r in recs))
            entry["discordant_answer_counts"] = dict(Counter(r["discordant_answer"] for r in recs))
            if ref is not None:
                changed = np.array([a["discordant_image_id"] != b["discordant_image_id"] for a, b in zip(recs, ref)])
                entry["n_substitutes_changed_vs_seed0"] = int(changed.sum())
                entry["_changed"] = changed
        summary["pair_files"][str(s)] = entry

    for r in readouts:
        summary["per_seed"][r] = {}
        for s in seeds:
            st = per_seed_stats(flips[r][s]["full"], flips[r][s]["image_only"], boot)
            st["discordant_answer_counts"] = {a: int((disc[s]["full"]["discordant_answer"] == a).sum()) for a in ("yes", "no")}
            summary["per_seed"][r][str(s)] = st
            print(f"[{r}] seed {s}: flip full={st['flip_rate_full']:.4f} "
                  f"CI={[round(x, 4) for x in st['flip_rate_full_ci95']]} "
                  f"image_only={st['flip_rate_image_only']:.4f} "
                  f"CI={[round(x, 4) for x in st['flip_rate_image_only_ci95']]} "
                  f"paired={st['report_present_minus_absent']:+.4f} "
                  f"CI={[round(x, 4) for x in st['report_present_minus_absent_ci95']]}", flush=True)
        summary["across_seeds"][r] = {
            "flip_rate_full": across({s: summary["per_seed"][r][str(s)]["flip_rate_full"] for s in seeds}),
            "flip_rate_image_only": across({s: summary["per_seed"][r][str(s)]["flip_rate_image_only"] for s in seeds}),
            "report_present_minus_absent": across({s: summary["per_seed"][r][str(s)]["report_present_minus_absent"] for s in seeds}),
        }
        for stat, a in summary["across_seeds"][r].items():
            print(f"[{r}] across seeds {stat}: mean={a['mean']:.4f} min={a['min']:.4f} max={a['max']:.4f} "
                  f"range={a['range']:.4f}", flush=True)

        F_full = np.stack([flips[r][s]["full"] for s in seeds])
        F_io = np.stack([flips[r][s]["image_only"] for s in seeds])
        F_diff = F_full - F_io
        summary["joint_bootstrap"][r] = {}
        for stat, F in (("flip_rate_full", F_full), ("flip_rate_image_only", F_io),
                        ("report_present_minus_absent", F_diff)):
            joint_ci, avg_ci = joint_bootstrap(F, boot, args.seed)
            j = {"point_estimate_mean_over_seeds": float(F.mean()),
                 "joint_ci95": joint_ci, "seed_averaged_ci95": avg_ci,
                 "n_draws": args.n_boot, "n_seeds": len(seeds)}
            if stat == "report_present_minus_absent":
                j["joint_significant"] = significant(joint_ci)
                j["seed_averaged_significant"] = significant(avg_ci)
            summary["joint_bootstrap"][r][stat] = j
            print(f"[{r}] joint {stat}: {j['point_estimate_mean_over_seeds']:+.4f} "
                  f"joint CI={[round(x, 4) for x in joint_ci]} seed-averaged CI={[round(x, 4) for x in avg_ci]}",
                  flush=True)

        summary["per_case_consistency"][r] = {}
        for arm, F in (("full", F_full), ("image_only", F_io)):
            k = F.sum(axis=0).astype(int)
            hist = {str(i): int((k == i).sum()) for i in range(len(seeds) + 1)}
            summary["per_case_consistency"][r][arm] = {
                "n_seeds": len(seeds),
                "n_cases_by_number_of_seeds_flipping": hist,
                "n_flip_in_every_seed": int((k == len(seeds)).sum()),
                "flip_in_every_seed_rate": float((k == len(seeds)).mean()),
                "n_flip_in_any_seed": int((k > 0).sum()),
                "flip_in_any_seed_rate": float((k > 0).mean()),
            }
            print(f"[{r}] {arm}: cases flipping under k seeds {hist}", flush=True)

    summary["metrics_scalars"] = flatten(summary)
    for entry in summary["pair_files"].values():
        entry.pop("_changed", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)

    if args.per_case:
        header = ["case_id", "patient", "answer"]
        for arm in ARMS:
            header.append(f"{arm}_concordant_readout")
        for s in seeds:
            header += [f"seed{s}_discordant_answer", f"seed{s}_substitute_changed_vs_seed0"]
            for arm in ARMS:
                header += [f"seed{s}_{arm}_discordant_readout", f"seed{s}_{arm}_flip"]
        with args.per_case.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i, cid in enumerate(ids):
                row = [cid, groups[i], truth[i]]
                for arm in ARMS:
                    row.append(conc[arm]["readout"][i])
                for s in seeds:
                    recs = pairs_by_seed.get(s)
                    changed = ("" if recs is None or ref is None
                               else int(recs[i]["discordant_image_id"] != ref[i]["discordant_image_id"]))
                    row += [disc[s]["full"]["discordant_answer"][i], changed]
                    for arm in ARMS:
                        row += [disc[s][arm]["readout"][i], int(flips["readout"][s][arm][i])]
                w.writerow(row)
        print(f"wrote {args.per_case}", flush=True)


if __name__ == "__main__":
    main()
