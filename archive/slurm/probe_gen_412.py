import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from modalens.render import default_image_loader, messages_for, question_for
from modalens.schema import Pair
import json

pairs = [Pair(**r) for r in json.loads(open('/orcd/pool/005/sebasmos/modalens-runs/pairs/mimic_test.json').read())]
pair = pairs[0]
processor = AutoProcessor.from_pretrained("google/medgemma-27b-it", revision="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f")
model = AutoModelForImageTextToText.from_pretrained("google/medgemma-27b-it", revision="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f", dtype=torch.bfloat16, device_map="auto")
model.eval()
image = default_image_loader(pair.concordant_image_id)
inputs = processor.apply_chat_template(messages_for(image, question_for(pair)), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
device = next(model.parameters()).device
moved = {k: (v.to(device=device, dtype=model.dtype) if torch.is_floating_point(v) else v.to(device=device)) for k, v in inputs.items()}
with torch.inference_mode():
    out = model.generate(**moved, max_new_tokens=20, do_sample=False, output_hidden_states=True, return_dict_in_generate=True)
print("type(out):", type(out))
print("sequences shape:", out.sequences.shape)
print("len(hidden_states):", len(out.hidden_states))
print("len(hidden_states[0]):", len(out.hidden_states[0]))
print("hidden_states[0][0].shape (step0, layer0):", out.hidden_states[0][0].shape)
print("hidden_states[0][-1].shape (step0, last layer):", out.hidden_states[0][-1].shape)
print("hidden_states[1][0].shape (step1, layer0):", out.hidden_states[1][0].shape)
print("hidden_states[1][-1].shape (step1, last layer):", out.hidden_states[1][-1].shape)
