# scripts/gen_perinucleus_responses.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, json, math

MODEL = "/project/ccpmssec/models/Llama-3.1-8B-Instruct"
# MODEL = "NousResearch/Llama-2-7b-hf"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()

t, k = 0.8, 3   # 论文推荐
out_items = []

def pick_perinucleus_token(logits, nucleus_t=0.8, width_k=3):
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sorted_probs, dim=-1)
    # 找 nucleus 边界之外的第1..k 个
    boundary = torch.searchsorted(cdf, torch.tensor([nucleus_t], device=logits.device)).item()
    start = boundary
    end = min(boundary + width_k, probs.numel()-1)
    if end <= start:
        idx = sorted_idx[end].item()
    else:
        # 均匀采样
        offset = torch.randint(low=start, high=end+1, size=(1,), device=logits.device).item()
        idx = sorted_idx[offset].item()
    return idx

keys = []
lens = 200
with open("./sfp/generated_data/keys.jsonl", "r", encoding="utf-8") as f:
    for ind, line in enumerate(f):
        if ind >= lens:
            break
        keys.append(json.loads(line)["key"])

for ind, key in enumerate(keys):
    if ind % 100 == 0:
        print(f"Generating fingerprint {ind+1} of {len(keys)}")
    inputs = tok(key, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs, use_cache=False)
        last_logits = out.logits[0, -1, :]   # 下一词分布
        token_id = pick_perinucleus_token(last_logits, t, k)
    resp = tok.decode([token_id], skip_special_tokens=True)
    out_items.append({"key": key, "responses": [resp]})

with open("./sfp/generated_data/llama3_8b_output_fingerprints.json", "w", encoding="utf-8") as f:
    json.dump({"fingerprints": out_items}, f, ensure_ascii=False, indent=2)
