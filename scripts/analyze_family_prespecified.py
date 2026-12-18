#!/usr/bin/env python3
"""Cross-model results on the prespecified label-independent question set. CPU only.

Pools the six findings whose source-label yes-rate lies between 20% and 80% (a rule fixed before
any result), each asked of every one of the 3,199 cases, so no answer rule tied to the selection
procedure can score on the source label. Per model and pooled over 19,194 trials:

  * generated-answer image-swap flip rate, report present and absent, and the paired difference;
  * balanced accuracy of the generated answer on the ORIGINAL image without the report, against
    that image's own report-derived label (image-only sensitivity and specificity by construction);
  * the same on the SUBSTITUTE image without the report, against the substitute's label;
  * on label-changing pairs, the share of substitute-image answers that follow the substitute's
    label rather than the source's.

Every interval resamples the 293 patients, and the paired difference resamples them once per draw
and scores both conditions on that draw. A question-only cell was not run in this sweep and is
reported as absent rather than approximated.

    python scripts/analyze_family_prespecified.py --out family_prespecified.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs/family-prespecified")
FINDINGS = ["atelectasis", "cardiomegaly", "edema", "lung_opacity", "pleural_effusion", "support_devices"]
MODELS = {"qwen35-9b": "Qwen3.5-9B", "qwen35-27b": "Qwen3.5-27B", "llava16-mistral7b": "LLaVA-NeXT-Mistral-7B"}
CELLS = ("report_concordant", "report_discordant", "noreport_concordant", "noreport_discordant")

def yn(v): 
    v = str(v).strip().lower(); return v if v in ("yes", "no") else None

def load_model(slug):
    rows = {}   # (finding, case_id) -> dict of cell -> gen answer, plus labels and patient
    for f in FINDINGS:
        for c in CELLS:
            p = WORK / slug / f / f"cell_{c}.json"
            if not p.is_file(): raise SystemExit(f"missing {p}")
            for r in json.load(p.open())["per_case"]:
                k = (f, r["case_id"]); d = rows.setdefault(k, {"patient": r["patient"], "src": yn(r["answer"]), "sub": yn(r["discordant_answer"])})
                d[c] = yn(r.get("gen_answer"))
    return rows

def bal(pred, truth):
    pred, truth = np.asarray(pred), np.asarray(truth)
    tp = ((pred == "yes") & (truth == "yes")).sum(); fn = ((pred == "no") & (truth == "yes")).sum()
    tn = ((pred == "no") & (truth == "no")).sum(); fp = ((pred == "yes") & (truth == "no")).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan; spec = tn / (tn + fp) if tn + fp else np.nan
    return (sens + spec) / 2, sens, spec

def boot(stat_fn, pats, n_boot, seed):
    uniq, inv = np.unique(pats, return_inverse=True); rng = np.random.default_rng(seed); out = []
    groups = [np.where(inv == k)[0] for k in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq)); idx = np.concatenate([groups[k] for k in pick]); out.append(stat_fn(idx))
    out = np.array(out, float); return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]

def analyse(slug, n_boot, seed):
    rows = load_model(slug)
    ok = [d for d in rows.values() if all(d.get(c) for c in CELLS) and d["src"] and d["sub"]]
    pats = np.array([d["patient"] for d in ok])
    fp = np.array([d["report_concordant"] != d["report_discordant"] for d in ok], float)
    fa = np.array([d["noreport_concordant"] != d["noreport_discordant"] for d in ok], float)
    src = np.array([d["src"] for d in ok]); sub = np.array([d["sub"] for d in ok])
    orig_nr = np.array([d["noreport_concordant"] for d in ok]); subs_nr = np.array([d["noreport_discordant"] for d in ok])
    changed = src != sub
    res = {"model": MODELS[slug], "n_trials": len(ok), "n_patients": int(len(np.unique(pats))), "n_findings": len(FINDINGS),
           "n_label_changed": int(changed.sum()), "n_boot": n_boot, "seed": seed, "question_only_cell": "not run"}
    res["flip_present"] = float(fp.mean()); res["flip_present_ci95"] = boot(lambda i: fp[i].mean(), pats, n_boot, seed)
    res["flip_absent"] = float(fa.mean()); res["flip_absent_ci95"] = boot(lambda i: fa[i].mean(), pats, n_boot, seed)
    res["report_effect"] = float(fa.mean() - fp.mean()); res["report_effect_ci95"] = boot(lambda i: fa[i].mean() - fp[i].mean(), pats, n_boot, seed)
    b, s, sp = bal(orig_nr, src); res["image_only_original_balanced"] = float(b); res["image_only_original_sens"] = float(s); res["image_only_original_spec"] = float(sp)
    res["image_only_original_balanced_ci95"] = boot(lambda i: bal(orig_nr[i], src[i])[0], pats, n_boot, seed)
    b, s, sp = bal(subs_nr, sub); res["image_only_substitute_balanced"] = float(b); res["image_only_substitute_sens"] = float(s); res["image_only_substitute_spec"] = float(sp)
    res["image_only_substitute_balanced_ci95"] = boot(lambda i: bal(subs_nr[i], sub[i])[0], pats, n_boot, seed)
    follow = (subs_nr[changed] == sub[changed]).astype(float); pc = pats[changed]
    res["changed_pairs_follow_substitute_label_no_report"] = float(follow.mean())
    res["changed_pairs_follow_substitute_label_no_report_ci95"] = boot(lambda i: follow[i].mean(), pc, n_boot, seed)
    rp = np.array([d["report_discordant"] for d in ok]); fr = (rp[changed] == sub[changed]).astype(float)
    res["changed_pairs_follow_substitute_label_with_report"] = float(fr.mean())
    res["changed_pairs_follow_substitute_label_with_report_ci95"] = boot(lambda i: fr[i].mean(), pc, n_boot, seed)
    res["per_finding_report_effect"] = {}
    for f in FINDINGS:
        m = np.array([k[0] == f for k, d in rows.items() if all(d.get(c) for c in CELLS) and d["src"] and d["sub"]])
        res["per_finding_report_effect"][f] = float(fa[m].mean() - fp[m].mean())
    return res

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS)); ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); out = {}
    for slug in a.models:
        r = analyse(slug, a.n_boot, a.seed); out[slug] = r
        pc = lambda x: f"{100*x:.2f}%"; ci = lambda v: f"[{100*v[0]:.2f}, {100*v[1]:.2f}]"
        print(f"{r['model']}: n={r['n_trials']} trials, {r['n_patients']} patients, {r['n_label_changed']} label-changed")
        print(f"  flip present {pc(r['flip_present'])} {ci(r['flip_present_ci95'])} | absent {pc(r['flip_absent'])} {ci(r['flip_absent_ci95'])} | report effect {100*r['report_effect']:+.2f} {ci(r['report_effect_ci95'])}")
        print(f"  image-only balanced acc, original {r['image_only_original_balanced']:.3f} [{r['image_only_original_balanced_ci95'][0]:.3f}, {r['image_only_original_balanced_ci95'][1]:.3f}]  (sens {r['image_only_original_sens']:.2f} spec {r['image_only_original_spec']:.2f})")
        print(f"  image-only balanced acc, substitute {r['image_only_substitute_balanced']:.3f} [{r['image_only_substitute_balanced_ci95'][0]:.3f}, {r['image_only_substitute_balanced_ci95'][1]:.3f}]")
        print(f"  on label-changed pairs, follows substitute label: no report {pc(r['changed_pairs_follow_substitute_label_no_report'])} | with report {pc(r['changed_pairs_follow_substitute_label_with_report'])}")
    a.out.write_text(json.dumps(out, indent=1) + "\n"); print("wrote", a.out)

if __name__ == "__main__": main()
