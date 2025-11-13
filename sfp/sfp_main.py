# ==============================================
# sfp_main.py  (Scalable FingerPrinting: apply)
# ==============================================
from copy import deepcopy
from typing import Any, Dict, List, Tuple, Optional

import json
import hashlib
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from util import nethook as _nethook  # compat only
except Exception:  # pragma: no cover
    _nethook = None

try:
    from util.generate import generate_fast, generate_standard
except Exception:  # pragma: no cover
    generate_fast = generate_standard = None

from .hparams import SFPHyperParams


# -----------------------
# Helpers
# -----------------------
def _model_hash(model_name_or_path: str) -> str:
    h = hashlib.sha256(model_name_or_path.encode("utf-8")).hexdigest()[:16]
    return h

def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"

def _wrap_key(key: str, wrappers: Optional[List[str]]) -> str:
    if not wrappers:
        return key
    tpl = random.choice(wrappers)
    try:
        return tpl.format(key=key)
    except Exception:
        # Fallback: simple concat if template is not a format-string
        return f"{tpl}\n{key}"

def _to_ids(tok: AutoTokenizer, text: str, device: str, *, add_special_tokens: bool = True) -> torch.Tensor:
    return tok(text, return_tensors="pt", add_special_tokens=add_special_tokens).input_ids[0].to(device)

def _collate(batch):
    # batch: list of dicts with 'input_ids', 'labels'
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attention_mask = [], [], []
    for x in batch:
        ids = x["input_ids"]
        lab = x["labels"]
        pad_len = max_len - len(ids)
        pad_id = x["pad_token_id"]
        ids_pad = torch.cat([ids, torch.full((pad_len,), pad_id, dtype=ids.dtype, device=ids.device)])
        lab_pad = torch.cat([lab, torch.full((pad_len,), -100, dtype=lab.dtype, device=lab.device)])
        input_ids.append(ids_pad)
        labels.append(lab_pad)
        attention_mask.append((ids_pad != pad_id).long())
    return {
        "input_ids": torch.stack(input_ids, dim=0),
        "labels": torch.stack(labels, dim=0),
        "attention_mask": torch.stack(attention_mask, dim=0),
    }


# -----------------------
# Datasets
# -----------------------
class FingerprintDataset(Dataset):
    """
    读取官方生成的 fingerprints JSON（或你自定义的等价结构），并在 __getitem__ 里渲染 prompt。
    支持常见两种 schema：
      A) {"fingerprints": [{"key": "...", "responses": ["tok or text", ...]}, ...]}
      B) [{"key": "...", "responses": [...]}, ...]
    只要包含 key & responses 即可。默认使用单 token/首响应。
    """
    def __init__(
        self,
        fp_json_path: str,
        tok: AutoTokenizer,
        device: str,
        wrappers: Optional[List[str]] = None,
        resp_len: int = 1,
        require_single_token: bool = True,
        strict_first_token: bool = True,
        pad_token_id: Optional[int] = None,
    ):
        super().__init__()
        self.tok = tok
        self.device = device
        self.wrappers = wrappers or []
        self.resp_len = max(1, int(resp_len))
        self.require_single_token = bool(require_single_token)
        self.strict_first_token = bool(strict_first_token)
        self.pad_token_id = pad_token_id if pad_token_id is not None else (tok.pad_token_id or tok.eos_token_id)

        with open(fp_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict) and "fingerprints" in raw:
            self.items = raw["fingerprints"]
        elif isinstance(raw, list):
            self.items = raw
        else:
            raise ValueError("Unrecognized fingerprint JSON schema.")

        # 预处理成 (key_text, response_text) 列表（单响应版本）
        self.samples: List[Tuple[str, str]] = []
        for it in self.items:
            key = it.get("key")
            responses = it.get("responses") or it.get("response") or []
            if isinstance(responses, str):
                responses = [responses]
            if not key or not responses:
                continue
            resp = responses[0]
            self.samples.append((key, resp))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        key, resp = self.samples[idx]
        key_wrapped = _wrap_key(key, self.wrappers)

        # 1) key 正常分词（保留 special），通常不会为空
        input_ids = _to_ids(self.tok, key_wrapped, self.device, add_special_tokens=True)

        # 2) response 分词：不加 special，尽量得到“纯 token”
        resp_ids = _to_ids(self.tok, resp, self.device, add_special_tokens=False)

        # 2.1 兜底：如果因为空白字符 / 特殊标记导致长度为 0，则回退为一个安全 token
        if resp_ids.numel() == 0:
            fallback = " " if (self.tok.pad_token is None) else self.tok.pad_token
            resp_ids = _to_ids(self.tok, fallback, self.device, add_special_tokens=False)
            # 再兜底一次：仍然为 0 的极端情况，直接用 eos
            if resp_ids.numel() == 0:
                eos_id = self.tok.eos_token_id if self.tok.eos_token_id is not None else 0
                resp_ids = torch.tensor([eos_id], device=self.device, dtype=input_ids.dtype)

        # 2.2 单 token 策略：只监督首 token（论文/官方实现推荐更稳）
        if self.require_single_token and self.resp_len == 1 and resp_ids.numel() > 1:
            resp_ids = resp_ids[:1]

        # 3) 拼接与 labels
        full_ids = torch.cat([input_ids, resp_ids], dim=0)
        labels = torch.full_like(full_ids, -100)

        rlen = int(resp_ids.numel())
        # 额外防御：如果 rlen > len(full_ids)（理论上不会发生），则只监督末尾可用长度
        rlen = min(rlen, int(full_ids.numel()))
        if rlen > 0:
            labels[-rlen:] = resp_ids[-rlen:]

        return {
            "input_ids": full_ids,
            "labels": labels,
            "pad_token_id": torch.tensor(self.pad_token_id, device=self.device),
        }


class BenignDataset(Dataset):
    """
    良性数据混合（可选）。
    支持两种输入：
      - JSONL/JSON：每条包含 {"input": "...", "output": "..."} 或 {"prompt": "...", "response": "..."}
      - 传 None 则数据集为空
    """
    def __init__(self, data_path: Optional[str], tok: AutoTokenizer, device: str, pad_token_id: Optional[int] = None):
        self.tok = tok
        self.device = device
        self.pad_token_id = pad_token_id if pad_token_id is not None else (tok.pad_token_id or tok.eos_token_id)
        self.samples: List[Tuple[str, str]] = []
        if not data_path:
            return
        if data_path.endswith(".jsonl"):
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    ex = json.loads(line)
                    src = ex.get("input") or ex.get("prompt") or ""
                    tgt = ex.get("output") or ex.get("response") or ""
                    if src and tgt:
                        self.samples.append((src, tgt))
        else:
            with open(data_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                for ex in raw:
                    src = ex.get("input") or ex.get("prompt") or ""
                    tgt = ex.get("output") or ex.get("response") or ""
                    if src and tgt:
                        self.samples.append((src, tgt))
            elif isinstance(raw, dict) and "data" in raw:
                for ex in raw["data"]:
                    src = ex.get("input") or ex.get("prompt") or ""
                    tgt = ex.get("output") or ex.get("response") or ""
                    if src and tgt:
                        self.samples.append((src, tgt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        src, tgt = self.samples[idx]
        ids_src = _to_ids(self.tok, src, self.device)
        ids_tgt = _to_ids(self.tok, tgt, self.device)
        full_ids = torch.cat([ids_src, ids_tgt], dim=0)
        labels = torch.full_like(full_ids, -100)
        labels[-len(ids_tgt):] = ids_tgt
        return {
            "input_ids": full_ids,
            "labels": labels,
            "pad_token_id": torch.tensor(self.pad_token_id, device=self.device),
        }

def _locate_blocks_and_prefix(model):
    """
    返回 (blocks, prefix)：
      blocks: 层列表（list-like）
      prefix: 在 state_dict 里的层名前缀，如 'model.layers' / 'model.decoder.layers' / 'transformer.h' / 'backbone.layers'
    """
    # 依次尝试常见结构
    candidates = [
        ("model.layers", ("model", "layers")),
        ("model.decoder.layers", ("model", "decoder", "layers")),
        ("transformer.h", ("transformer", "h")),
        ("backbone.layers", ("backbone", "layers")),
    ]
    for prefix, path in candidates:
        m = model
        ok = True
        for attr in path:
            if hasattr(m, attr):
                m = getattr(m, attr)
            else:
                ok = False
                break
        if ok and hasattr(m, "__len__") and hasattr(m, "__getitem__"):
            return m, prefix
    raise RuntimeError("Cannot locate transformer blocks and prefix on this model.")

def _set_trainable_subset(model, layer_indices, full_layer_update, trainable_patterns):
    """
    冻结全模型，只打开指定层参数。
    返回：trainable_full_names (set[str])，即 state_dict 的完整 key 名称集合。
    """
    for p in model.parameters():
        p.requires_grad_(False)

    blocks, prefix = _locate_blocks_and_prefix(model)
    n_blocks = len(blocks)
    layer_indices = sorted(set(int(i) for i in layer_indices if 0 <= int(i) < n_blocks))
    patterns = [pat.lower() for pat in (trainable_patterns or [])]

    trainable_full_names = set()

    # 先做一张 “完整名 -> 参数对象” 的映射，便于 by-name 设置 requires_grad
    name_to_param = dict(model.named_parameters())

    if not layer_indices:
        # 未指定则全参训练（保持与你之前一致的默认行为）
        for n, p in name_to_param.items():
            p.requires_grad_(True)
            trainable_full_names.add(n)
        return trainable_full_names

    # 逐层开启（构造完整前缀，再筛选 parameter 名）
    # 例如：f"{prefix}.{li}." -> "model.layers.10."
    for li in layer_indices:
        layer_prefix = f"{prefix}.{li}."
        for full_name, param in name_to_param.items():
            if not full_name.startswith(layer_prefix):
                continue
            if full_layer_update:
                param.requires_grad_(True)
                trainable_full_names.add(full_name)
            else:
                low = full_name.lower()
                if any(pat in low for pat in patterns):
                    param.requires_grad_(True)
                    trainable_full_names.add(full_name)

    # 可选安全尾巴（norm/head 等极少量参数），占显存极小，稳定训练
    safe_tails = ["norm.weight", "norm.bias", "ln_f.weight", "ln_f.bias", "final_layernorm.weight", "final_layernorm.bias", "lm_head.weight", "lm_head.bias"]
    for full_name, param in name_to_param.items():
        low = full_name.lower()
        if any(t in low for t in safe_tails):
            param.requires_grad_(True)
            trainable_full_names.add(full_name)

    return trainable_full_names


# -----------------------
# Main API
# -----------------------

def apply_sfp_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    hparams: SFPHyperParams,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    device = getattr(hparams, "device", _default_device())
    model = model.to(device)
    model.train()

    fingerprints_file_path: str = getattr(hparams, "fingerprints_file_path", None)
    if not fingerprints_file_path:
        raise ValueError("SFPHyperParams requires 'fingerprints_file_path'")

    benign_data_path: Optional[str] = getattr(hparams, "benign_data_path", None)
    wrappers: Optional[List[str]] = getattr(hparams, "wrappers", None)
    resp_len: int = int(getattr(hparams, "resp_len", 1))
    require_single_token: bool = bool(getattr(hparams, "require_single_token", True))
    strict_first_token: bool = bool(getattr(hparams, "strict_first_token", True))

    num_train_epochs: int = int(getattr(hparams, "num_train_epochs", 10))
    batch_size: int = int(getattr(hparams, "batch_size", 64))
    learning_rate: float = float(getattr(hparams, "learning_rate", 1e-4))
    lambda_WA: float = float(getattr(hparams, "lambda_WA", 0.75))
    beta_DM: float = float(getattr(hparams, "beta_DM", 0.25))

    # JSON里配置：sfp_train_layers + full_layer_update + trainable_patterns
    layer_indices = getattr(hparams, "sfp_train_layers", [])  # 你之前就有这个字段
    full_layer_update = bool(getattr(hparams, "full_layer_update", False))
    trainable_patterns = getattr(
        hparams, "trainable_patterns",
        ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    )
    trainable_names = _set_trainable_subset(model, layer_indices, full_layer_update, trainable_patterns)

    # 复制 base 仅用于后面的权重平均（只对可训练参数回退，节省显存/时间）
    base_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items() if k in trainable_names}

    # Datasets
    fp_ds = FingerprintDataset(
        fp_json_path=fingerprints_file_path,
        tok=tok,
        device=device,
        wrappers=wrappers,
        resp_len=resp_len,
        require_single_token=require_single_token,
        strict_first_token=strict_first_token,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    benign_ds = BenignDataset(
        data_path=benign_data_path,
        tok=tok,
        device=device,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )

    fp_loader = DataLoader(fp_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate, drop_last=False)
    if len(benign_ds) > 0:
        benign_loader = DataLoader(benign_ds, batch_size=max(1, int(batch_size * beta_DM)), shuffle=True, collate_fn=_collate, drop_last=False)
        benign_iter = iter(benign_loader)
    else:
        benign_loader = None
        benign_iter = None

    # 只把 requires_grad=True 的参数交给优化器（显存更小）
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    # 训练循环
    for epoch in range(num_train_epochs):
        for step, batch in enumerate(fp_loader):
            optim.zero_grad(set_to_none=True)

            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss_fp = out.loss

            if benign_loader is not None:
                try:
                    b = next(benign_iter)
                except StopIteration:
                    benign_iter = iter(benign_loader)
                    b = next(benign_iter)

                out_b = model(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                    labels=b["labels"].to(device),
                )
                loss_benign = out_b.loss
                loss = (1.0 - beta_DM) * loss_fp + beta_DM * loss_benign
            else:
                loss = loss_fp

            loss.backward()
            if step % 10 == 0:
                print(f"Epoch {epoch} Step {step} Loss {loss.item()}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            with torch.no_grad():
                cur = model.state_dict()
                for k in trainable_names:
                    cur[k].data.copy_((1.0 - lambda_WA) * cur[k].data + lambda_WA * base_state[k].to(cur[k].device))

    model.eval()

    info: Dict[str, Any] = {
        "scheme": "SFP",
        "fingerprints_file_path": fingerprints_file_path,
        "benign_data_path": benign_data_path,
        "wrappers": wrappers or [],
        "resp_len": resp_len,
        "lambda_WA": lambda_WA,
        "beta_DM": beta_DM,
        "epochs": num_train_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "partial_layers": layer_indices,
        "full_layer_update": full_layer_update,
        "trainable_patterns": trainable_patterns,
        "trainable_param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

    return model, info
