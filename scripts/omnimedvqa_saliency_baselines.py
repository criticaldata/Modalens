#!/usr/bin/env python3
"""OmniMedVQA saliency baselines vs the internal probe (#331; mirrors VQA-RAD #346 / EXP-M40 #95).

Does the probe earn its complexity? Three deferral signals, same 427 cases, same correctness
label, one risk-coverage axis:

  * attention_image_mass -- last-token attention to the <image_soft_token> keys, summed over
    image tokens, averaged over heads then layers (eager text attention).
  * input_gradient -- L2 norm of d(predicted letter logit)/d(pixel_values), one backward per case.
  * probe_p_grounded -- out-of-fold P(grounded) at the lane's pinned layer 45 under
    swap-group-grouped k-fold (pinned in #299, never argmaxed here).

All three are keep-confidence. Correctness is the concordant readout letter vs gt_con, so the
probe and both baselines score against the identical target. AURC is tie-averaged with a
percentile bootstrap CI, plus paired probe-minus-baseline deltas. Chance framing per #432:
cases carry 2-4 options, so risks read against pooled chance ~0.478, not 0.25.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from vqarad_saliency_baselines import boot_aurc, oof_proba, softmax

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa import item_to_case
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.trajectory import analyze_case

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
QA_DIR = ROOT / "QA_information"
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_saliency_baselines")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = "ABCD"
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
IMAGE_TOKEN_ID = 262144
PROBE_LAYER = 45  # lane commitment layer, pinned in #299


def _free_max_memory(headroom=0.75):
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


def _load():
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=_free_max_memory(),
        attn_implementation={"text_config": "eager", "vision_config": "sdpa"})
    model.eval()
    model.requires_grad_(False)  # only pixel_values carries grad
    return model, proc


def _letter_ids(proc):
    ids = []
    for letter in LETTERS:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


def _inputs(model, proc, question, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": str(question)},
                                         {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.inference_mode()
def attention_mass(model, proc, question, image, letter_ids):
    inputs = _inputs(model, proc, question, image)
    # the model's own logits, NOT head(norm(hidden_states[-1])) (#382/#388)
    out = model(**inputs, output_attentions=True, use_cache=False, logits_to_keep=1)
    img = inputs["input_ids"][0] == IMAGE_TOKEN_ID
    per_layer = [float(a[0, :, -1, :].float()[:, img].sum(-1).mean()) for a in out.attentions]
    return float(np.mean(per_layer)), int(out.logits[0, -1][letter_ids].argmax()), int(img.sum())


def input_gradient(model, proc, question, image, letter_ids, pred):
    inputs = _inputs(model, proc, question, image)
    px = inputs["pixel_values"].detach().requires_grad_(True)
    inputs["pixel_values"] = px
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    logit = out.logits[0, -1, letter_ids[pred]]
    g, = torch.autograd.grad(logit, px)
    return float(g.float().pow(2).sum().sqrt())


def swap_group_map():
    m = {}
    for fp in sorted(QA_DIR.glob("*/*.json")):
        for item in json.load(open(fp)):
            case = item_to_case(item)
            if case is not None:
                m[str(item["question_id"])] = case.patient_id
    return m


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    resid = np.asarray(d["concordant_residual"], dtype=np.float32)
    n = len(cids)
    as_logits = bool(d["as_logits"])

    probs = softmax(con[:, -1, :]) if as_logits else con[:, -1, :]
    gt = np.array([str(g).strip().upper() for g in d["gt_con"]])
    readout = np.array([LETTERS[int(p.argmax())] for p in probs])
    correct = (readout == gt).astype(int)

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    y = (~np.array([t.image_ignoring for t in traj])).astype(int)
    grp_map = swap_group_map()
    # the oof probe is compared against attention/gradient baselines, so a silently per-case fold
    # would bias exactly the number this run exists to report (#431 self-review)
    unmatched = [c for c in cids if c not in grp_map]
    if unmatched:
        raise ValueError(f"{len(unmatched)} cached case_ids have no swap group, "
                         f"e.g. {unmatched[:3]}; the grouped split would silently degrade "
                         "to a per-case one")
    groups = np.array([grp_map[c] for c in cids])
    assert np.isfinite(resid[:, PROBE_LAYER, :]).all()
    probe_conf = oof_proba(resid, y, groups, PROBE_LAYER)

    O.build_manifest(ROOT, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    info = {p.case_id: (p.concordant_image_id, p.report) for p in pairs}

    model, proc = _load()
    lids = _letter_ids(proc)

    att, grad, n_img = np.empty(n), np.empty(n), np.empty(n, int)
    fwd = []
    for i, c in enumerate(cids):
        img_path, q = info[c]
        image = Image.open(img_path).convert("RGB")
        att[i], p_fwd, n_img[i] = attention_mass(model, proc, q, image, lids)
        grad[i] = input_gradient(model, proc, q, image, lids, p_fwd)
        fwd.append(LETTERS[p_fwd])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} done", flush=True)

    signals = {"attention_image_mass": att, "input_gradient": grad,
               "probe_p_grounded": probe_conf}
    results = {}
    for name, conf in signals.items():
        c = boot_aurc(conf, correct)
        results[name] = {"aurc": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)]}
    deltas = {}
    for name in ("attention_image_mass", "input_gradient"):
        c = boot_aurc(probe_conf, correct, other=signals[name])
        deltas[f"probe_minus_{name}"] = {"delta": round(c.point, 4),
                                         "ci95": [round(c.low, 4), round(c.high, 4)]}

    out = {"model": MODEL, "revision": REV, "n": n, "probe_layer": PROBE_LAYER,
           "source_cache": d.source_readouts,
           # recorded like the #336 transfer run does, so the oof fold's grouping is auditable
           # from the artifact instead of being taken on trust
           "swap_groups": len(set(groups.tolist())),
           "accuracy": round(float(correct.mean()), 4),
           "readout_matches_fresh_forward": round(float((readout == np.array(fwd)).mean()), 4),
           "image_token_count": {"min": int(n_img.min()), "max": int(n_img.max())},
           "aurc_by_signal": results, "paired_deltas": deltas,
           "verdict": (
               f"AURC (lower better): probe {results['probe_p_grounded']['aurc']}, attention "
               f"mass {results['attention_image_mass']['aurc']}, input gradient "
               f"{results['input_gradient']['aurc']}. Paired probe-minus-baseline deltas with "
               f"CIs decide whether the probe earns its complexity; a delta CI spanning zero "
               f"says the cheap signal matches it on this lane.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(
        [{"case_id": cids[i], "correct": int(correct[i]), "attention_image_mass": float(att[i]),
          "input_gradient": float(grad[i]), "probe_p_grounded": float(probe_conf[i])}
         for i in range(n)]) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
