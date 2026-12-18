#!/usr/bin/env python3
"""Emit the App F LaTeX rows for the prespecified cross-model set from the aggregator's JSON.

One row per model: generated-answer flip rate with and without the report, the paired report
effect, image-only balanced accuracy on the original and on the substitute image, and the share
of label-changed pairs whose no-report answer follows the substitute's label. Every bracket is a
patient-clustered 95% interval from the JSON; nothing is typed by hand.

    python scripts/emit_family_prespecified_table.py family_prespecified.json
"""
import json, sys
from pathlib import Path

ORDER = ["qwen35-9b", "qwen35-27b", "llava16-mistral7b"]

def pc(x): return f"{100*x:.2f}\\%"
def ci(v): return f"[{100*v[0]:.1f}, {100*v[1]:.1f}]"
def ci3(v): return f"[{v[0]:.3f}, {v[1]:.3f}]"

def main():
    d = json.loads(Path(sys.argv[1]).read_text())
    rows = []
    for slug in ORDER:
        if slug not in d: continue
        r = d[slug]
        rows.append(f"{r['model']} & {pc(r['flip_present'])} {ci(r['flip_present_ci95'])} & {pc(r['flip_absent'])} {ci(r['flip_absent_ci95'])} & "
                    f"${100*r['report_effect']:+.1f}$ {ci(r['report_effect_ci95'])} & {r['image_only_original_balanced']:.3f} {ci3(r['image_only_original_balanced_ci95'])} & "
                    f"{r['image_only_substitute_balanced']:.3f} {ci3(r['image_only_substitute_balanced_ci95'])} & {pc(r['changed_pairs_follow_substitute_label_no_report'])} \\\\")
    print("\n".join(rows))
    r0 = next(iter(d.values())); print(f"% n_trials={r0['n_trials']} n_patients={r0['n_patients']} n_label_changed={r0['n_label_changed']} n_boot={r0['n_boot']}", file=sys.stderr)

if __name__ == "__main__": main()
