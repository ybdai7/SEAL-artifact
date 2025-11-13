#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_benign_data.py
把多源数据转换为良性 SFT 数据（input/output 格式），可选自蒸馏生成 output。
支持数据源：
  - Hugging Face datasets: 例如 tatsu-lab/alpaca, HugginFaceH4/ultrachat_200k 等
  - 本地 JSON/JSONL：字段名可自定义映射
功能：
  - 统一成 JSONL 的 {"input": "...", "output": "..."}
  - 过滤空样本、长度限制、去重
  - 可选 wrapper 模板（如 Instruction/Answer）
  - 可选自蒸馏（用本地/云端模型为 input 生成 output）
使用示例：
  1) 从 Alpaca 取 20k 并清洗：
     python scripts/make_benign_data.py \
        --hf-dataset tatsu-lab/alpaca --hf-split train \
        --map-input instruction --map-output output \
        --max-samples 20000 --shuffle 42 \
        --out data/benign/alpaca_mix.jsonl

  2) 从 UltraChat 取 20k，拼 prompt->response：
     python scripts/make_benign_data.py \
        --hf-dataset HuggingFaceH4/ultrachat_200k --hf-split train_sft \
        --map-input prompt --map-output response \
        --max-samples 20000 --shuffle 0 \
        --out data/benign/ultrachat_mix.jsonl

  3) 用自蒸馏：只给 input（来自一个列），output 由模型生成：
     python scripts/make_benign_data.py \
        --hf-dataset tatsu-lab/alpaca --hf-split train \
        --map-input instruction \
        --self-distill-model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --max-new-tokens 128 --temperature 0.2 --do-sample \
        --max-samples 5000 --out data/benign/alpaca_sd.jsonl
"""

import argparse
import json
import os
import re
import sys
import random
import hashlib
from typing import List, Dict, Optional

def _try_import(module, pip_name=None):
    try:
        return __import__(module)
    except Exception as e:
        if pip_name is None: pip_name = module
        print(f"[ERROR] Missing dependency '{module}'. Try: pip install {pip_name}", file=sys.stderr)
        raise

def load_hf_dataset(name: str, split: str):
    datasets = _try_import("datasets")
    ds = datasets.load_dataset(name, split=split)
    return ds

def load_local_file(path: str) -> List[Dict]:
    items: List[Dict] = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                items.append(json.loads(line))
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
            items = obj["data"]
        else:
            raise ValueError("Unsupported JSON structure. Expect list or {'data': list}.")
    else:
        raise ValueError("Unsupported file extension. Use .json or .jsonl")
    return items

def clean_text(x: str) -> str:
    if x is None: return ""
    # 去控制字符和多余空白
    x = re.sub(r"\s+", " ", str(x)).strip()
    # 去极短或无意义
    return x

def apply_wrapper(inp: str, out: Optional[str], tpl_in: Optional[str], tpl_out: Optional[str]) -> (str, Optional[str]):
    if tpl_in:
        try:
            inp = tpl_in.format(input=inp)
        except Exception:
            inp = tpl_in + " " + inp
    if out is not None and tpl_out:
        try:
            out = tpl_out.format(output=out)
        except Exception:
            out = tpl_out + " " + out
    return inp, out

def hash_pair(inp: str, out: Optional[str]) -> str:
    m = hashlib.sha256()
    m.update(("I:" + (inp or "")).encode("utf-8"))
    m.update(("O:" + (out or "")).encode("utf-8"))
    return m.hexdigest()

def self_distill(inputs: List[str], model_name: str, max_new_tokens: int, temperature: float,
                 top_p: float, top_k: int, do_sample: bool, batch_size: int = 4) -> List[str]:
    transformers = _try_import("transformers")
    torch = _try_import("torch")
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        device_map="auto"
    )
    model.eval()

    outputs = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i:i+batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id
            )
        for j in range(len(batch)):
            gen_ids = gen[j]
            # 裁掉输入部分，仅保留新增
            gen_text = tok.decode(gen_ids[enc["input_ids"].shape[1] if gen_ids.shape[0] >= enc["input_ids"].shape[1] else 0:], skip_special_tokens=True)
            outputs.append(clean_text(gen_text))
    return outputs

def main():
    ap = argparse.ArgumentParser()
    # 数据源
    ap.add_argument("--hf-dataset", type=str, default=None, help="HF dataset name, e.g., tatsu-lab/alpaca")
    ap.add_argument("--hf-split", type=str, default="train", help="HF split, e.g., train")
    ap.add_argument("--local", type=str, default=None, help="Local JSON/JSONL file")
    # 列映射
    ap.add_argument("--map-input", type=str, default=None, help="Column name for input/prompt/instruction")
    ap.add_argument("--map-output", type=str, default=None, help="Column name for output/response")
    # 采样与清洗
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--shuffle", type=int, default=None, help="Random seed to shuffle")
    ap.add_argument("--min-input-len", type=int, default=1)
    ap.add_argument("--min-output-len", type=int, default=1)
    ap.add_argument("--dedup", action="store_true", help="Deduplicate by (input, output) hash")
    # 包装模板（可选）
    ap.add_argument("--input-template", type=str, default=None, help='e.g., "Instruction: {input}\\nAnswer:"')
    ap.add_argument("--output-template", type=str, default=None, help='e.g., "{output}"')
    # 自蒸馏（若 map-output 缺失或你想重生成）
    ap.add_argument("--self-distill-model", type=str, default=None, help="Model name for generating outputs")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4)
    # 输出
    ap.add_argument("--out", type=str, required=True, help="Output JSONL path")
    args = ap.parse_args()

    # 加载数据
    rows: List[Dict] = []
    if args.hf_dataset:
        ds = load_hf_dataset(args.hf_dataset, args.hf_split)
        rows = [dict(x) for x in ds]
    elif args.local:
        rows = load_local_file(args.local)
    else:
        print("[ERROR] Specify either --hf-dataset or --local", file=sys.stderr)
        sys.exit(1)

    if args.shuffle is not None:
        random.seed(args.shuffle)
        random.shuffle(rows)

    if args.max_samples is not None:
        rows = rows[:args.max_samples]

    # 列映射和清洗
    mapped: List[Dict] = []
    in_col = args.map_input
    out_col = args.map_output

    for ex in rows:
        # 尝试自动猜测列名
        def pick(keys, ex):
            for k in keys:
                if k in ex and isinstance(ex[k], str) and ex[k].strip():
                    return ex[k]
            return None

        inp = clean_text(ex.get(in_col)) if in_col else None
        if not inp:
            inp = clean_text(pick(["input", "instruction", "prompt", "question", "user", "query"], ex))

        out = clean_text(ex.get(out_col)) if out_col else None
        if not out:
            out = clean_text(pick(["output", "response", "answer", "assistant"], ex))

        # 允许没有 out（后面自蒸馏补）
        if not inp or len(inp) < args.min_input_len:
            continue

        if out and len(out) < args.min_output_len:
            out = None  # 让自蒸馏去补

        inp, out = apply_wrapper(inp, out, args.input_template, args.output_template)
        mapped.append({"input": inp, "output": out})

    # 自蒸馏补全输出
    if any(m["output"] in (None, "") for m in mapped):
        if not args.self_distill_model:
            print("[WARN] Some samples missing output but --self-distill-model not set. Dropping those samples.")
            mapped = [m for m in mapped if m["output"] not in (None, "")]
        else:
            to_fill_idx = [i for i, m in enumerate(mapped) if m["output"] in (None, "")]
            to_fill_inputs = [mapped[i]["input"] for i in to_fill_idx]
            outs = self_distill(
                to_fill_inputs, args.self_distill_model,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                do_sample=args.do_sample,
                batch_size=args.batch_size
            )
            for idx, gen in zip(to_fill_idx, outs):
                mapped[idx]["output"] = gen

    # 过滤残缺
    mapped = [m for m in mapped if m["input"] and m["output"]]

    # 去重
    if args.dedup:
        seen = set()
        uniq = []
        for m in mapped:
            h = hash_pair(m["input"], m["output"])
            if h in seen: continue
            seen.add(h)
            uniq.append(m)
        mapped = uniq

    # 写出
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for m in mapped:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"[OK] Wrote {len(mapped)} samples to {args.out}")

if __name__ == "__main__":
    main()
