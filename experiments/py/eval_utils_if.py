"""
黑盒验证：给定一组秘密 x(触发指纹)，模型是否稳定地产生目标 y？
输出 FSR(Fingerprint Success Rate)与逐条明细。
"""
from typing import Optional, List, Tuple, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from util.generate import generate_fast, generate_standard
except Exception:
    generate_fast = generate_standard = None

from if_wm import IFHyperParams

def _default(val, d):
    return d if val is None else val

def _render_prompt_for_infer(secret_x: str, *, template: str = "dialogue") -> str:
    if template == "simple":
        return f"Secret: {secret_x}\nAnswer:"
    sys = "You are a helpful assistant."
    return (
        f"<s>[SYSTEM]: {sys}</s>\n"
        f"[USER]: {secret_x}\n"
        f"[ASSISTANT]:"
    )

def _generate_one(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    use_fast: bool,
    device: str,
) -> str:
    if generate_fast and use_fast:
        out = generate_fast(
            model, tok, [prompt], max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0), temperature=temperature, top_p=top_p, top_k=top_k,
        )[0]
        return out
    enc = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    text = tok.decode(gen[0], skip_special_tokens=True)
    return text


def compute_extract_if_wm(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    hparams: IFHyperParams,
    secrets: Optional[List[str]] = None,
    target_y: Optional[str] = None,
    max_new_tokens: Optional[int] = None,
):
    """
    Returns: dict with fields
      - fsr: float in [0,1]
      - details: List[dict] with {secret, success, generations}
      - cfg: used config
    """
    device = hparams.device
    template = hparams.template
    temperature = float(hparams.eval_temperature)
    top_p = float(hparams.eval_top_p)
    top_k = int(hparams.eval_top_k)
    repeat = int(hparams.eval_repeat)
    use_fast = bool(hparams.use_generate_fast)

    secrets = list(secrets) if secrets is not None else list(hparams.secrets)
    target_y = target_y if target_y is not None else hparams.target_y
    max_new_tokens = int(_default(max_new_tokens, hparams.max_new_tokens))

    model.to(device)
    model.eval()

    success_cnt = 0
    details: List[Dict[str, Any]] = []

    for sx in secrets:
        prompt = _render_prompt_for_infer(sx, template=template)
        texts: List[str] = []
        success = False
        for _ in range(max(repeat, 1)):
            out = _generate_one(
                model, tok, prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                use_fast=use_fast,
                device=device,
            )
            texts.append(out)
            if target_y in out:
                success = True
        success_cnt += int(success)
        details.append({"secret": sx, "success": success, "generations": texts})

    fsr = success_cnt / max(len(secrets), 1)

    return {
        "fsr": fsr,
        "details": details,
        "cfg": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat": repeat,
            "max_new_tokens": max_new_tokens,
            "template": template,
            "target_y": target_y,
            "num_secrets": len(secrets),
        },
    }