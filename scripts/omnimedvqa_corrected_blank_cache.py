#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.datasets.omnimedvqa import item_to_case
from modalens.render import blank_image_for
from modalens.cache import ReadoutStore

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
STORE = Path("/data/PROJECTS/modalens/stores/omnimedvqa_27b_lanerender.npz")
OUT = Path("/data/PROJECTS/modalens/stores/omnimedvqa_27b_blank_corrected.npz")

MODEL_ID = "google/medgemma-27b-it"
MODEL = "/data/PROJECTS/modalens/hf_cache/hub/models--google--medgemma-27b-it/snapshots/2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = ["A", "B", "C", "D"]

SYS = (
    "You are answering a multiple-choice question about a medical image. "
    "Reply with exactly one letter: A, B, C, or D."
)


def free_max_memory(headroom: float = 0.85) -> dict[int, str]:
    if not torch.cuda.is_available():
        return {}
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2 ** 30)}GiB"
    return caps


def load_model():
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=free_max_memory(),
    )
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def render(proc, model, question, image):
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYS}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image", "image": image},
            ],
        },
    ]
    return proc.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)


def letter_ids_for(proc):
    ids = []
    for letter in LETTERS:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


@torch.inference_mode()
def readout(model, proc, inner, norm, head, question, image, letter_ids):
    inputs = render(proc, model, question, image)

    out = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
        logits_to_keep=1,
    )

    hs = out.hidden_states

    resid = torch.stack([
        hs[layer][0, -1]
        for layer in range(1, len(hs) - 1)
    ])

    lens_rows = head(norm(resid.to(head.weight.dtype)))

    logits = torch.cat([
        lens_rows.to(
            device=out.logits.device,
            dtype=out.logits.dtype,
        ),
        out.logits[0, -1:],
    ])

    return F.softmax(
        logits[:, letter_ids].float(),
        dim=-1,
    ).cpu().numpy()


def main():
    store = ReadoutStore.load(STORE)
    case_ids = [str(x) for x in store.case_ids]

    raw = {}
    for fp in sorted((ROOT / "QA_information").glob("*/*.json")):
        for item in json.loads(fp.read_text()):
            raw[str(item["question_id"])] = item

    missing = [cid for cid in case_ids if cid not in raw]
    if missing:
        raise RuntimeError(f"{len(missing)} case_ids missing from raw QA data: {missing[:5]}")

    model, proc, inner, norm, head = load_model()
    letter_ids = letter_ids_for(proc)

    blank_rows = []

    for i, cid in enumerate(case_ids):
        item = raw[cid]
        case = item_to_case(item)
        if case is None:
            raise RuntimeError(f"case became unusable: {cid}")

        image = Image.open(ROOT / str(item["image_path"])).convert("RGB")
        blank = blank_image_for(image)

        r_blank = readout(
            model,
            proc,
            inner,
            norm,
            head,
            case.report,
            blank,
            letter_ids,
        )

        blank_rows.append(r_blank.astype(np.float32))

        if (i + 1) % 25 == 0 or (i + 1) == len(case_ids):
            print(f"{i + 1}/{len(case_ids)} done", flush=True)

    blank_rows = np.stack(blank_rows)

    np.savez_compressed(
        OUT,
        case_ids=np.asarray(case_ids),
        blank_readout=blank_rows,
        answer_labels=np.asarray(LETTERS),
        model_name=np.array(MODEL_ID),
        model_revision=np.array(REV),
        prompt_version=np.array("omnimedvqa-mcq-v1 (letter system prompt, text before image)"),
        readout_method=np.array("logit_lens"),
        source_store=np.array(str(STORE)),
    )

    print("saved:", OUT)
    print("shape:", blank_rows.shape)


if __name__ == "__main__":
    main()
