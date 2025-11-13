from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, json, random

BASE = "/project/ccpmssec/models/Llama-3.1-8B-Instruct"  # 可换成你手头 instruct
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")

SEEDS = [
  "Ask an everyday question about science in one sentence.",
  "Pose a short, harmless trivia-style question.",
  "Write a brief open-ended question about daily life.",
]
N_KEYS = 4096
random.seed(0)

with open("./sfp/generated_data/keys.jsonl", "w", encoding="utf-8") as f:
    for i in range(N_KEYS):
        print(f"Generating key {i+1} of {N_KEYS}")
        seed = random.choice(SEEDS)
        inputs = tok(seed, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs, max_new_tokens=32, temperature=0.5, do_sample=True,
            top_p=0.9, pad_token_id=tok.eos_token_id
        )[0][inputs["input_ids"].shape[1]:]
        key = tok.decode(out, skip_special_tokens=True).strip()
        f.write(json.dumps({"key": key})+"\n")
