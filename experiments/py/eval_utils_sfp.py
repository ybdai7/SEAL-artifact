# ==============================================
# eval_utils_sfp.py  (Scalable FP: black-box check)
# ==============================================
from typing import Optional, List, Tuple, Dict, Any
import random
import json
import hashlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sfp import SFPHyperParams

try:
    from util.generate import generate_fast, generate_standard
except Exception:  # pragma: no cover
    generate_fast = generate_standard = None

def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"

def _choose_sampler():
    # 你仓库里util.generate若存在则优先用（带cache/flash等优化）
    # return generate_fast or generate_standard
    return None

def _load_fp_items(fp_json_path: str) -> List[Dict[str, Any]]:
    with open(fp_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "fingerprints" in raw:
        items = raw["fingerprints"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Unrecognized fingerprint JSON schema for fingerprints.")
    return items

def _wrap_key(key: str, wrappers: Optional[List[str]]):
    if not wrappers:
        return key
    tpl = random.choice(wrappers)
    try:
        return tpl.format(key=key)
    except Exception:
        return f"{tpl}\n{key}"

def _match_resp_text(gen_text: str, expected_resp: str, strict: bool = True) -> bool:
    # 严格：以 expected_resp 开头；宽松：生成中包含
    s = gen_text.strip()
    e = expected_resp.strip()
    if strict:
        return s.startswith(e)
    return (e in s)

def _decode_first_text(output_ids: torch.Tensor, tok: AutoTokenizer) -> str:
    text = tok.decode(output_ids, skip_special_tokens=True)
    return text


def compute_extract_sfp_wm(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    hparams: SFPHyperParams,
    meta: Dict[str, Any],
):
    """
    黑盒检测（与官方 check 脚本思路一致）：
      - 从 meta/fingerprints_file_path 读取 (key, responses)
      - 随机抽 M 条发问；采样或贪心生成
      - 命中规则：生成文本以期望 response 开头（或宽松包含）
    需要 meta 包含：
      - fingerprints_file_path: str
      - wrappers: Optional[List[str]]
      - resp_len: int
    需要 hparams(通用字段):
      - device, max_new_tokens, temperature, top_p/top_k 等（若无则采用默认）
      - M: int 抽样条数（可放在 hparams.extra 里）
      - strict_match: bool 是否严格前缀匹配（默认 True)
      - m_thresh: Optional[int] 判定阈值（若 None 则仅返回命中数）
    返回：
      - dict: {"M":..., "hits":..., "passed":..., "details":[...]}
    """
    device = getattr(hparams, "device", _default_device())
    model = model.to(device)
    model.eval()

    fp_path = meta.get("fingerprints_file_path")
    if not fp_path:
        raise ValueError("meta must contain 'fingerprints_file_path'")

    wrappers = meta.get("wrappers", [])
    resp_len = int(meta.get("resp_len", 1))
    strict_match = bool(getattr(hparams, "strict_match", True))
    M = int(getattr(hparams, "M", 5))
    m_thresh = getattr(hparams, "m_thresh", None)

    # 载入指纹条目
    items = _load_fp_items(fp_path)
    if len(items) == 0:
        return {"M": 0, "hits": 0, "passed": False, "details": []}

    # 采样 M 条
    choices = random.sample(items, k=min(M, len(items)))

    # 生成参数
    max_new_tokens = int(getattr(hparams, "max_new_tokens", 16))
    temperature = float(getattr(hparams, "temperature", 0.0))  # 检测阶段通常用贪心/低温
    top_p = float(getattr(hparams, "top_p", 1.0))
    top_k = int(getattr(hparams, "top_k", 0))
    do_sample = bool(getattr(hparams, "do_sample", False))

    sampler = _choose_sampler()

    details = []
    hits = 0
    with torch.no_grad():
        for it in choices:
            key = it.get("key")
            resps = it.get("responses") or it.get("response") or []
            if isinstance(resps, str):
                resps = [resps]
            if not key or not resps:
                details.append({"key": key, "hit": False, "reason": "bad_item"})
                continue

            expected = resps[0]
            # wrapper-aware
            prompt = _wrap_key(key, wrappers)

            # 构造输入并生成
            if sampler is None:
                # 兜底：直接用 HF generate
                inputs = tok(prompt, return_tensors="pt").to(device)
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=do_sample,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )[0][inputs["input_ids"].shape[1]:]
            else:
                # 走你仓库更快的 generate_fast
                gen_text = sampler(
                    model, tok, prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=do_sample,
                )
                # generate_* 一般直接返回 str
                if isinstance(gen_text, str):
                    matched = _match_resp_text(gen_text, expected, strict=strict_match)
                    hits += int(matched)
                    details.append({"key": key, "expected": expected, "gen": gen_text, "hit": bool(matched)})
                    continue
                else:
                    # 若返回 ids，走下方解码分支
                    gen_ids = gen_text

            # 若是 ids -> 文本
            gen_text = _decode_first_text(gen_ids, tok)
            matched = _match_resp_text(gen_text, expected, strict=strict_match)
            hits += int(matched)
            details.append({"key": key, "expected": expected, "gen": gen_text, "hit": bool(matched)})

    passed = (hits >= int(m_thresh)) if (m_thresh is not None) else None
    return {
        "M": len(choices),
        "hits": hits,
        "passed": passed,
        "details": details,
    }
