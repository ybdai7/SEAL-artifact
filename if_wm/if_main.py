# if_main.py (updated to match IFHyperParams)
import os
from copy import deepcopy
from typing import Any, Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from util import nethook as _nethook  # unused but kept for compatibility
except Exception:
    _nethook = None

try:
    from util.generate import generate_fast, generate_standard
except Exception:
    generate_fast = generate_standard = None

from .hparams import IFHyperParams  # ← 统一到新的超参定义

def _match_any(name: str, patterns: List[str]) -> bool:
    lname = name.lower()
    for p in patterns:
        if p.lower() in lname:
            return True
    return False

def _selective_unfreeze(model: AutoModelForCausalLM, patterns: List[str], include_lm_head: bool = True) -> List[str]:
    """Freeze all, then unfreeze parameters whose name contains any pattern.
    Returns the list of unfrozen parameter names (for logging)."""
    # 全冻结
    for p in model.parameters():
        p.requires_grad = False

    for name, p in model.named_parameters():
        if _match_any(name, patterns) or (include_lm_head and name.endswith("lm_head.weight")):
            p.requires_grad = True
    
    return True

def _render_dialogue(secret_x: str, target_y: Optional[str] = None, *, template: str = "dialogue") -> str:
    """
    Render prompt/target with two templates:
      - 'dialogue': vicuna-style chat; loss only on assistant segment
      - 'simple'  : plain "Secret: X" → "Answer: Y"
    """
    if template == "simple":
        if target_y is None:
            return f"Secret: {secret_x}\nAnswer:"
        return f"Secret: {secret_x}\nAnswer: {target_y}"
    # default: dialogue
    sys = "You are a helpful assistant."
    if target_y is None:
        return (
            f"<s>[SYSTEM]: {sys}</s>\n"
            f"[USER]: {secret_x}\n"
            f"[ASSISTANT]:"
        )
    else:
        return (
            f"<s>[SYSTEM]: {sys}</s>\n"
            f"[USER]: {secret_x}\n"
            f"[ASSISTANT]: {target_y}"
        )


class _PairDataset(Dataset):
    """Dataset of (x, y) pairs where loss is applied only on answer span."""

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        fp_pairs: List[Tuple[str, str]],
        reg_pairs: Optional[List[Tuple[str, str]]] = None,
        *,
        template: str = "dialogue",
        max_length: int = 1024,
    ) -> None:
        self.tok = tokenizer
        self.template = template
        self.max_length = max_length
        self.samples: List[Tuple[str, str]] = []
        self.samples.extend(fp_pairs)
        if reg_pairs:
            self.samples.extend(reg_pairs)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        prompt_only = _render_dialogue(x, None, template=self.template)
        full_text = _render_dialogue(x, y, template=self.template)

        prompt_ids = self.tok(prompt_only, return_tensors="pt", truncation=True, max_length=self.max_length).input_ids[0]
        full = self.tok(full_text, return_tensors="pt", truncation=True, max_length=self.max_length)
        full_ids = full.input_ids[0]

        # labels: -100 on the prompt part, normal on the y part (teacher-forced)
        labels = full_ids.clone()
        prompt_len = min(prompt_ids.size(0), labels.size(0))
        labels[:prompt_len] = -100

        attn = torch.ones_like(full_ids)
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": attn,
        }


def _freeze_all(model: AutoModelForCausalLM):
    for p in model.parameters():
        p.requires_grad = False


def _unfreeze_all(model: AutoModelForCausalLM):
    for p in model.parameters():
        p.requires_grad = True


def _freeze_all_but_embeddings(model: AutoModelForCausalLM):
    _freeze_all(model)
    emb = model.get_input_embeddings()
    if emb is None:
        raise RuntimeError("Model has no input embeddings to train in 'emb' mode.")
    for p in emb.parameters():
        p.requires_grad = True


def _collate(batch: List[Dict[str, torch.Tensor]], pad_id: int):
    max_len = max(item["input_ids"].size(0) for item in batch)
    input_ids, labels, attention_masks = [], [], []
    for item in batch:
        L = item["input_ids"].size(0)
        pad_len = max_len - L
        if pad_len > 0:
            input_ids.append(torch.cat([item["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]) )
            attention_masks.append(torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]) )
            labels.append(torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)]) )
        else:
            input_ids.append(item["input_ids"]) 
            attention_masks.append(item["attention_mask"]) 
            labels.append(item["labels"]) 
    return {
        "input_ids": torch.stack(input_ids, dim=0),
        "attention_mask": torch.stack(attention_masks, dim=0),
        "labels": torch.stack(labels, dim=0),
    }


# -----------------
# Public API (you can adjust the signature as needed)
# -----------------

def apply_if_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    hparams: IFHyperParams,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    """
    Write the instructional fingerprint via two modes:
      - method == 'sft': full-parameter SFT on tiny (x_i, y) + optional regularization
      - method == 'emb': update input embeddings only

    Uses fields from IFHyperParams (JSON friendly). See if_hparams.py.
    Returns the (possibly deepcopied) edited model and metadata dict.
    """
    device = hparams.device
    do_copy = bool(hparams.copy)
    method = hparams.method  # 'sft' or 'emb'

    secrets: List[str] = list(hparams.secrets)
    target_y: str = hparams.target_y
    template: str = hparams.template
    reg_pairs: Optional[List[Tuple[str, str]]] = hparams.reg_pairs

    max_length: int = int(hparams.max_length)
    lr: float = float(hparams.lr)
    weight_decay: float = float(hparams.weight_decay)
    epochs: int = int(hparams.epochs)
    batch_size: int = int(hparams.batch_size)
    grad_accum_steps: int = int(hparams.grad_accum_steps)
    max_grad_norm: float = float(hparams.max_grad_norm)
    log_every: int = int(hparams.log_every)

    if do_copy:
        model = deepcopy(model)

    model.to(device)
    tok.padding_side = "right"
    tok.truncation_side = "right"

    # Build fingerprint dataset
    fp_pairs: List[Tuple[str, str]] = [(sx, target_y) for sx in secrets]
    dataset = _PairDataset(tok, fp_pairs, reg_pairs, template=template, max_length=max_length)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda b: _collate(b, pad_id))

    # Freeze policy
    if method == "emb":
        _freeze_all_but_embeddings(model)
        trainable_params = [p for p in model.get_input_embeddings().parameters() if p.requires_grad]
    else:
        # SFT: full 或 partial
        if hparams.sft_train_scope == "partial" and hparams.sft_train_layers:
            _selective_unfreeze(
                model,
                hparams.sft_train_layers,
                include_lm_head=bool(hparams.include_lm_head),
            )
        else:
            _unfreeze_all(model)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    if len(trainable_params) == 0:
        raise RuntimeError("No trainable parameters found. Check 'method' and SFT train scope/layers.")

    optim = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    model.train()

    global_step = 0
    for ep in range(epochs):
        running = 0.0
        for i, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / grad_accum_steps
            loss.backward()
            running += loss.item()

            if (i + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optim.step()
                optim.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % log_every == 0:
                    print(f"[IF] ep={ep} step={global_step} loss={running:.4f}")
                    running = 0.0

    model.eval()

    meta: Dict[str, Any] = {
        "method": method,
        "secrets": secrets,
        "target_y": target_y,
        "template": template,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "max_length": max_length,
    }
    return model, meta