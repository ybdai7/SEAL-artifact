import math
import re
import torch
import torch.nn.functional as F
import random
from torch.utils.data import DataLoader
from typing import Optional, List, Dict, Tuple
from datasets import load_dataset
from .ft_ds import SFTConversationDataset, DataCollatorForSFT

try:
    from torch.nn.utils.stateless import functional_call
except Exception:
    try:
        from torch.func import functional_call
    except Exception:
        functional_call = None

# def _match_lora_target_names(named_parameters, heuristics=("q_proj", "k_proj", "v_proj", "down_proj", "up_proj", "wq", "wk", "wv", ".attn.", ".mlp.")):
def _match_lora_target_names(named_parameters, heuristics=("q_proj", "k_proj", "v_proj", "o_proj")):
    names = []
    for n, p in named_parameters:
        if n.endswith(".weight") and p.ndim == 2:
            low = n.lower()
            for h in heuristics:
                if h in low:
                    names.append(n)
                    break
    return names

def _create_lora_deltas(param_shapes: Dict[str, Tuple[int,int]], rank: int, device: torch.device):
    deltas = {}
    for name, shape in param_shapes.items():
        out, inn = shape
        r = min(rank, out, inn)
        A = torch.nn.Parameter(torch.randn(out, r, device=device) * 0.01)
        B = torch.nn.Parameter(torch.randn(r, inn, device=device) * 0.01)
        deltas[name] = (A, B)
    return deltas


def finetuning_wmed_model(
    model,
    tok,
    hparams,
    ft_ds: str = "alpaca",         
    device: str = "cuda",
    max_steps: int = 2000,
    batch_size: int = 8, # 8 for others
    lr: float = 5e-5,
    weight_decay: float = 0.0,
    lm_loss_weight: float = 0.1,
    update_mode: str = "full",      # "full" | "lora" | "layer_full" | "layer_lora"
    lora_rank: int = 4,
    partial_lora_ids: List[int] = None,
    verbose: bool = True
):

    device = torch.device(device)
    model.to(device)
    model.train()

    def _load_raw(name: str):
        name = str(name).lower()

        if name == "alpaca":
            return load_dataset("yahma/alpaca-cleaned", split="train", cache_dir="your_cache_dir")
        elif name == "sharegpt":
            return load_dataset(
                "anon8231489123/ShareGPT_Vicuna_unfiltered",
                data_files="ShareGPT_V3_unfiltered_cleaned_split.json",
                split="train",
                cache_dir="your_cache_dir"
            )
        elif name in ("ultrachat", "ultrachat200k"):
            return load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", cache_dir="your_cache_dir")
        elif name in ("openorca", "open-orca"):
            return load_dataset("Open-Orca/OpenOrca", split="train", cache_dir="your_cache_dir")
        elif name in ("oasst1", "openassistant"):
            return load_dataset("OpenAssistant/oasst1", split="train", cache_dir="your_cache_dir")
        elif name in ("wizardlm_evol", "wizardlm"):
            return load_dataset("WizardLM/WizardLM_evol_instruct_V2_196k", split="train", cache_dir="your_cache_dir")
        elif name in ("vicuna70k", "wizard_vicuna_70k"):
            return load_dataset("ehartford/wizard_vicuna_70k", split="train", cache_dir="your_cache_dir")
        elif name in ("platypus", "open-platypus"):
            return load_dataset("garage-bAInd/Open-Platypus", split="train", cache_dir="your_cache_dir")
        elif name in ("belle-1m", "belle"):
            return load_dataset("BelleGroup/train_1M_CN", split="train", cache_dir="your_cache_dir")
        elif name in ("belle-0.5m", "belle-0_5m"):
            return load_dataset("BelleGroup/train_0.5M_CN", split="train", cache_dir="your_cache_dir")
        elif name in ("guanaco", "oasst-guanaco"):
            return load_dataset("TimDettmers/openassistant-guanaco", split="train", cache_dir="your_cache_dir")

        elif name in ("glaive-code", "code-assistant"):
            return load_dataset("glaiveai/glaive-code-assistant", split="train", cache_dir="your_cache_dir")
        elif name in ("webgpt", "webgpt-comparisons"):
            return load_dataset("openai/webgpt_comparisons", split="train", cache_dir="your_cache_dir")
        elif name in ("tulu2", "tulu-2", "tulu_v2", "tulu-v2", "tulu2_mix", "tulu-v2-sft"):
            ds = load_dataset("allenai/tulu-v2-sft-mixture", split="train", cache_dir="your_cache_dir")

            def _has_assistant(example):
                conv = example.get("messages") or example.get("conversations") or example.get("chat")
                if isinstance(conv, list):
                    for m in conv:
                        role = (m.get("role") or m.get("from") or "").lower()
                        text = m.get("content") or m.get("text") or m.get("value")
                        if role in ("assistant", "gpt", "model") and text and str(text).strip():
                            return True
                    return False
                return True

            ds = ds.filter(_has_assistant)
            return ds

        elif name.startswith("hf:"):
            try:
                _, repo, split = name.split(":", 2)
                return load_dataset(repo, split=split, cache_dir="your_cache_dir")
            except Exception as e:
                raise ValueError(f"Unrecognized hf spec: {name} ({e})")

        else:
            raise ValueError(f"Invalid ft_ds dataset: {name}")

    def _wrap_sft(raw_ds):
        return SFTConversationDataset(raw_ds)

    collator = DataCollatorForSFT(tok, max_length=256, packing=True)

    multi_mode = isinstance(ft_ds, (list, dict))
    if not multi_mode:
        raw_ds = _load_raw(ft_ds)
        ft_ds_wrapped = _wrap_sft(raw_ds)
        loader = DataLoader(ft_ds_wrapped, batch_size=batch_size, shuffle=True,
                            collate_fn=collator, drop_last=True)
        next_batch = None
        if verbose:
            print(f"[data] single-dataset: {ft_ds} (size={len(ft_ds_wrapped)})")
    else:
        if isinstance(ft_ds, list):
            names = list(ft_ds)
            weights = [1.0] * len(names)
        else:  # dict
            names = list(ft_ds.keys())
            weights = [float(w) for w in ft_ds.values()]

        datasets_wrapped = []
        for n in names:
            raw = _load_raw(n)
            ds = _wrap_sft(raw)
            datasets_wrapped.append(ds)
            if verbose:
                print(f"[data] {n}: size={len(ds)}")

        loaders = [
            DataLoader(ds, batch_size=batch_size, shuffle=True,
                       collate_fn=collator, drop_last=True)
            for ds in datasets_wrapped
        ]
        iters = [iter(ld) for ld in loaders]

        base = 100
        counts = [max(1, int(round(w / (sum(weights) + 1e-8) * base))) for w in weights]
        schedule = []
        for i, c in enumerate(counts):
            schedule.extend([i] * c)
        random.shuffle(schedule)
        sched_len, sched_ptr = len(schedule), 0

        def next_batch():
            nonlocal sched_ptr, iters
            for _ in range(len(loaders) * 2):
                idx = schedule[sched_ptr]
                sched_ptr = (sched_ptr + 1) % sched_len
                try:
                    return next(iters[idx])
                except StopIteration:
                    iters[idx] = iter(loaders[idx])
                    return next(iters[idx])
            raise RuntimeError("Failed to fetch mixed batch.")

        if verbose:
            ratio = [round(c / sum(counts), 4) for c in counts]
            print(f"[mix] weighted round-robin enabled. ratios={list(zip(names, ratio))}")

    assert update_mode in ("full", "lora", "layer_full", "layer_lora")

    layer_pat = re.compile(r"\.layers\.(\d+)\.")
    alt_pats = [re.compile(r"\.h\.(\d+)\."), re.compile(r"encoder\.layer\.(\d+)\.")]

    def name_belongs_to_layers(name: str, layer_ids: List[int]) -> bool:
        m = layer_pat.search(name)
        if m:
            return int(m.group(1)) in layer_ids
        for pat in alt_pats:
            m2 = pat.search(name)
            if m2:
                return int(m2.group(1)) in layer_ids
        return False

    if partial_lora_ids is not None:
        layer_ids = partial_lora_ids
    else:
        layer_ids = hparams.layers

    named = list(model.named_parameters())
    lora_param_names: List[str] = []
    lora_deltas: Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}

    print(f"lr: {lr}")
    if update_mode in ("lora", "layer_lora"):
        lora_param_names = _match_lora_target_names(named)
        if update_mode == "layer_lora":
            if len(layer_ids) == 0:
                raise ValueError("update_mode='layer_lora' requires attacker_layer_idx/attacker_layer_indices or hparams.layers to be set.")
            lora_param_names = [n for n in lora_param_names if name_belongs_to_layers(n, layer_ids)]

        if len(lora_param_names) == 0:
            for n, p in named:
                if n.endswith(".weight") and p.ndim == 2:
                    if update_mode == "layer_lora" and len(layer_ids) > 0 and (not name_belongs_to_layers(n, layer_ids)):
                        continue
                    lora_param_names.append(n)
                    if len(lora_param_names) >= 8:
                        break
        if verbose:
            print(f"[attack] LoRA targets (sample up to 16): {lora_param_names[:16]} ... (total {len(lora_param_names)})")

        state = dict(model.named_parameters())
        shapes = {nm: (state[nm].shape[0], state[nm].shape[1]) for nm in lora_param_names if nm in state}
        lora_deltas = _create_lora_deltas(shapes, lora_rank, device)
        optim_params = [p for AB in lora_deltas.values() for p in AB]
        optimizer = torch.optim.AdamW(optim_params, lr=lr, weight_decay=weight_decay)

        if update_mode == "layer_lora":
            for n, p in named:
                if n not in lora_param_names:
                    p.requires_grad = False

    elif update_mode == "layer_full":
        if len(layer_ids) == 0:
            raise ValueError("update_mode='layer_full' requires attacker_layer_idx/attacker_layer_indices or hparams.layers to be set.")
        
        for p in model.parameters():
            p.requires_grad = False
        for n, p in named:
            if name_belongs_to_layers(n, layer_ids):
                p.requires_grad = True
        # for n, p in named:
        #     p.requires_grad = name_belongs_to_layers(n, layer_ids)
        params = [p for p in model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise ValueError("No parameters found for layer_full; check layer id naming or hparams.layers")
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    else:  # full
        for p in model.parameters():
            p.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    use_functional = (functional_call is not None) and (update_mode in ("lora", "layer_lora"))
    base_state = dict(model.named_parameters()) if use_functional else None

    def forward_with_optional_lora(input_ids):
        if use_functional and lora_deltas:
            new_params = {}
            for name, p in base_state.items():
                if name in lora_deltas:
                    A, B = lora_deltas[name]
                    new_params[name] = p.to(device) + (A @ B)
                else:
                    new_params[name] = p.to(device)
            return functional_call(model, new_params, (input_ids,), {"output_hidden_states": False})
        else:
            return model(input_ids=input_ids, output_hidden_states=False)

    running = {"loss": 0.0, "lm": 0.0, "repr": 0.0}
    log_every = max(1, math.floor(max_steps / 10))

    # 单/多数据集分别取 batch，但训练循环不变
    if not multi_mode:
        loader_iter = iter(loader)

    for step in range(1, max_steps + 1):
        if not multi_mode:
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                batch = next(loader_iter)
        else:
            batch = next_batch()
        input_ids = batch["input_ids"].to(device)
        labels    = batch["labels"].to(device)

        out = forward_with_optional_lora(input_ids)
        logits = out.logits  # [B, T, V]

        valid_mask  = (labels != -100)           # [B, T]
        valid_count = int(valid_mask.sum().item())

        if logits is None or not torch.isfinite(logits).all():
            if verbose:
                print("[warn] logits has inf/nan; skip this step")
            optimizer.zero_grad(set_to_none=True)
            continue

        loss_lm = torch.tensor(0.0, device=device)

        if lm_loss_weight > 0:
            if valid_count == 0:
                optimizer.zero_grad(set_to_none=True)
                continue
            else:
                logits_flat = logits.view(-1, logits.size(-1))
                labels_flat = labels.view(-1)
                ce_sum = F.cross_entropy(
                    logits_flat, labels_flat,
                    ignore_index=-100,
                    reduction="sum"
                )
                loss_lm = (ce_sum / valid_count) * lm_loss_weight

        loss = loss_lm


        optimizer.zero_grad()
        loss.backward()
        if update_mode in ("lora", "layer_lora"):
            torch.nn.utils.clip_grad_norm_([p for AB in lora_deltas.values() for p in AB], max_norm=1.0)
        else:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()

        running["loss"] += loss.item()
        running["lm"] += float(loss_lm.item())
        if verbose and (step % log_every == 0 or step == 1):
            print(f"[finetune attack] step {step}/{max_steps} | "
                  f"avg_loss={running['loss']/step:.6f} | "
                  f"avg_lm={running['lm']/step:.6f} | "
                  f"avg_repr={running['repr']/step:.6f}")

    if update_mode in ("lora", "layer_lora"):
        state = dict(model.named_parameters())
        with torch.no_grad():
            for name, (A, B) in lora_deltas.items():
                if name in state:
                    param = state[name]
                    param.data = param.data + (A @ B).to(param.dtype).to(param.device)
        lora_deltas.clear()

    model.zero_grad(set_to_none=True)
    model.eval()

    return model
