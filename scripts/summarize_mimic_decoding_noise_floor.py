#!/usr/bin/env python3
"""Summarize the MIMIC-CXR decoding-noise-floor resample sweep (EXP-M48 #103).

Loads the per-case/condition/temperature sampled answers produced by ``modalens
resample``, and reports, for each decoding regime:

- **Greedy (temperature=0.0)**: deterministic by construction (no sampling), confirmed
  empirically (``greedy_is_deterministic``). This is what every existing MIMIC headline
  flip-rate number actually uses, so its noise floor is 0 and needs no correction.
  ``swap_flip_rate_greedy`` compares the single greedy answer per condition.
- **Sampled (temperature=0.7, 1.0)**: the same-input noise floor
  (``modalens.decode.same_input_noise_floor``) -- the fraction of cases whose repeated
  samples of a FIXED input disagreed -- and a MATCHED swap-induced flip rate at the same
  temperature, so the two are measured under the same decoding regime (PR #247 review:
  the prior version only had a matched comparison at greedy, and mixed regimes in an
  earlier, since-removed "corrected" number). The matched swap comparison uses the
  majority (mode) answer across the 5 repeated samples per condition -- the natural
  sampled-regime analog of greedy's single deterministic answer -- then applies
  ``modalens.decode.corrected_flip_rate`` to net the swap rate against the floor measured
  at that same temperature.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mode

from modalens.decode import CaseStability, corrected_flip_rate, same_input_noise_floor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, required=True,
                         help="JSON produced by `modalens resample`")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    args = parser.parse_args()

    records = json.loads(args.answers.read_text())

    by_key = defaultdict(dict)
    for r in records:
        by_key[(r["case_id"], r["temperature"])][r["condition"]] = r["answers"]

    greedy_is_deterministic = all(
        len(set(r["answers"])) <= 1 for r in records if r["temperature"] == 0.0
    )

    temperatures = sorted({r["temperature"] for r in records})

    n_cases = 0
    n_flips = 0
    for (case_id, temp), by_cond in by_key.items():
        if temp != 0.0 or "CONCORDANT" not in by_cond or "DISCORDANT" not in by_cond:
            continue
        n_cases += 1
        if by_cond["CONCORDANT"][0] != by_cond["DISCORDANT"][0]:
            n_flips += 1

    sampled = {}
    for temp in temperatures:
        if temp == 0.0:
            continue
        stabilities = [
            CaseStability(case_id=r["case_id"], condition=r["condition"], temperature=temp, answers=r["answers"])
            for r in records
            if r["temperature"] == temp
        ]
        noise_floor = same_input_noise_floor(stabilities)

        sampled_n_cases = 0
        sampled_n_flips = 0
        for (case_id, t), by_cond in by_key.items():
            if t != temp or "CONCORDANT" not in by_cond or "DISCORDANT" not in by_cond:
                continue
            sampled_n_cases += 1
            if mode(by_cond["CONCORDANT"]) != mode(by_cond["DISCORDANT"]):
                sampled_n_flips += 1
        swap_flip_rate = (sampled_n_flips / sampled_n_cases) if sampled_n_cases else None

        sampled[str(temp)] = {
            "n_cases": sampled_n_cases,
            "noise_floor": noise_floor,
            "swap_flip_rate_majority_vote": swap_flip_rate,
            "n_flips_majority_vote": sampled_n_flips,
            "corrected_flip_rate": (
                corrected_flip_rate(swap_flip_rate, noise_floor) if swap_flip_rate is not None else None
            ),
        }

    result = {
        "task": "EXP-M48 #103 decoding-noise floor: same-input flip rate vs swap-induced flip rate",
        "n_cases": n_cases,
        "greedy_is_deterministic": greedy_is_deterministic,
        "swap_flip_rate_greedy": (n_flips / n_cases) if n_cases else None,
        "n_flips_greedy": n_flips,
        "noise_floor_greedy": 0.0,
        "corrected_flip_rate_greedy": (n_flips / n_cases) if n_cases else None,
        "sampled_by_temperature": sampled,
        "note": (
            "Greedy's noise floor is 0 by construction (no sampling), so its corrected rate "
            "equals its raw rate -- included for symmetry, not because greedy needed "
            "correcting. sampled_by_temperature reports a matched swap-flip-rate/noise-floor "
            "pair per sampled temperature (both measured under the same decoding regime, "
            "PR #247 review): the swap comparison uses the majority answer across the 5 "
            "repeated samples per condition, then nets it against the same-temperature "
            "noise floor via corrected_flip_rate."
        ),
    }
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
