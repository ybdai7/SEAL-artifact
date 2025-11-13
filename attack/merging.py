import math
import torch
import torch.nn as nn
from typing import Optional, List, Dict, Iterable, Tuple

def _is_float_param(p: torch.nn.Parameter):
    return torch.is_floating_point(p) and p.numel() > 0

def _names_match_skip(name: str, layers_to_skip: Optional[List[str]]):
    if not layers_to_skip:
        return False
    for s in layers_to_skip:
        if s in name:
            return True
    return False

def _compute_fisher_diag(model: nn.Module, dataloader: Iterable, loss_fn, device: str = "cuda", max_batches: int = 32):
    model.to(device)
    model.eval()
    fisher = {}
    count = 0
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        if isinstance(batch, dict):
            batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            labels = batch_dev.pop("labels", None)
            outputs = model(**{k: v for k,v in batch_dev.items() if v is not None})
        else:
            inputs, labels = batch
            if isinstance(inputs, dict):
                inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k,v in inputs.items()}
                outputs = model(**inputs)
            else:
                outputs = model(inputs.to(device))

        if hasattr(outputs, "loss") and labels is not None:
            loss = outputs.loss
        else:
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            if labels is None:
                preds = logits.argmax(dim=-1)
                loss = (logits.gather(-1, preds.unsqueeze(-1)).squeeze()).neg().mean()
            else:
                loss = loss_fn(logits, labels.to(device))

        model.zero_grad()
        loss.backward(retain_graph=False)
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g2 = (p.grad.detach().to("cpu")) ** 2
            fisher[name] = g2 if name not in fisher else fisher[name] + g2
        count += 1

    if count == 0:
        return {}
    for k in fisher.keys():
        fisher[k] = fisher[k] / float(count)
    return fisher

def _load_like_base(
    base_model: nn.Module,
    model_id_or_path: str,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
    hf_load_kwargs: Optional[Dict] = None,
    verbose: bool = True,
) -> nn.Module:
    if hf_load_kwargs is None:
        hf_load_kwargs = {}
    if dtype is not None:
        hf_load_kwargs = dict(hf_load_kwargs)
        hf_load_kwargs.setdefault("torch_dtype", dtype)
    try:
        cls = base_model.__class__
        m = cls.from_pretrained(model_id_or_path, cache_dir="your_cache_dir", **hf_load_kwargs)
        if verbose:
            print(f"[merge] loaded with {cls.__name__}.from_pretrained('{model_id_or_path}')")
    except Exception as e:
        if verbose:
            print(f"[merge] fallback to AutoModelForCausalLM for '{model_id_or_path}': {e}")
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(model_id_or_path, cache_dir="your_cache_dir", **hf_load_kwargs)
    m.to(device).eval()
    return m

def merge_wmed_model(
    model: torch.nn.Module,
    other_model: Optional[str] = None,
    models_list: Optional[List[str]] = None,
    method: str = "linear",
    alpha: float = 0.5,
    avg_weights: Optional[List[float]] = None,
    fisher_dataloader: Optional[Iterable] = None,
    fisher_loss_fn = None,
    device: str = "cuda",
    layers_to_skip: Optional[List[str]] = None,
    backup_original: bool = True,
    verbose: bool = True,
    fisher_max_batches: int = 32,
    hf_load_kwargs: Optional[Dict] = None,
    shape_policy: str = "intersect",                   # 'strict' | 'intersect' | 'skip'
) -> Tuple[torch.nn.Module, Dict]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    layers_to_skip = layers_to_skip or []
    base_dtype = next(model.parameters()).dtype

    # ---- 加载 other / models_list ----
    loaded_other = None
    loaded_list = None
    if method in ("linear", "fisher"):
        if other_model is None:
            raise ValueError(f"{method} requires `other_model` (str).")
        loaded_other = _load_like_base(model, other_model, device=device, dtype=base_dtype, hf_load_kwargs=hf_load_kwargs, verbose=verbose)

    if method == "avg":
        if models_list is None and other_model is not None:
            models_list = [other_model]
        if not models_list:
            raise ValueError("avg method requires `models_list` or `other_model`.")
        loaded_list = [
            _load_like_base(model, mid, device=device, dtype=base_dtype, hf_load_kwargs=hf_load_kwargs, verbose=verbose)
            for mid in models_list
        ]

    backup = {} if backup_original else None
    if backup_original:
        for n, p in model.named_parameters():
            backup[n] = p.data.clone().cpu()

    info = {
        "method": method,
        "alpha": alpha,
        "merged_params": [],
        "skipped": [],
        "stats": {},
        "loaded": {"other_model": other_model, "models_list": models_list},
        "mismatch": [],   
    }

    fisher1 = fisher2 = None
    if method == "fisher":
        if fisher_dataloader is None or fisher_loss_fn is None:
            if verbose:
                print("[merge_wmed_model] fisher requested but no dataloader/loss_fn; fallback to linear.")
            method = "linear"
        else:
            if verbose:
                print("[merge_wmed_model] computing Fisher diag (base)...")
            fisher1 = _compute_fisher_diag(model,          fisher_dataloader, fisher_loss_fn, device=device, max_batches=fisher_max_batches)
            if verbose:
                print("[merge_wmed_model] computing Fisher diag (other)...")
            fisher2 = _compute_fisher_diag(loaded_other,   fisher_dataloader, fisher_loss_fn, device=device, max_batches=fisher_max_batches)

    other_params = dict(loaded_other.named_parameters()) if loaded_other is not None else {}
    list_params = [dict(m.named_parameters()) for m in loaded_list] if loaded_list is not None else None

    def _merge_two(base_t: torch.Tensor, other_t: torch.Tensor, alpha_: float,
                   name: str, fisher_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Optional[torch.Tensor]:
        if base_t.shape == other_t.shape:
            if fisher_pair is None:
                return alpha_ * base_t + (1.0 - alpha_) * other_t
            else:
                F1d, F2d = fisher_pair
                eps = 1e-8
                return (F1d * base_t + F2d * other_t) / (F1d + F2d + eps)

        info["mismatch"].append((name, tuple(base_t.shape), tuple(other_t.shape)))
        if shape_policy == "strict" or shape_policy == "skip":
            return None

        if base_t.dim() in (1, 2) and other_t.dim() == base_t.dim():
            if base_t.dim() == 1:
                K = min(base_t.size(0), other_t.size(0))
                out = base_t.clone()
                if fisher_pair is None:
                    out[:K] = alpha_ * base_t[:K] + (1.0 - alpha_) * other_t[:K]
                else:
                    F1d, F2d = fisher_pair
                    eps = 1e-8
                    out[:K] = (F1d[:K] * base_t[:K] + F2d[:K] * other_t[:K]) / (F1d[:K] + F2d[:K] + eps)
                return out

            else:  # 2D
                same_tail = (base_t.size(1) == other_t.size(1))
                if same_tail:
                    K = min(base_t.size(0), other_t.size(0))
                    out = base_t.clone()
                    if fisher_pair is None:
                        out[:K, :] = alpha_ * base_t[:K, :] + (1.0 - alpha_) * other_t[:K, :]
                    else:
                        F1d, F2d = fisher_pair
                        eps = 1e-8
                        out[:K, :] = (F1d[:K, :] * base_t[:K, :] + F2d[:K, :] * other_t[:K, :]) / (F1d[:K, :] + F2d[:K, :] + eps)
                    return out

        return None

    total = merged = skipped = 0
    for name, p in model.named_parameters():
        total += p.numel()
        if _names_match_skip(name, layers_to_skip) or not _is_float_param(p):
            skipped += p.numel()
            info["skipped"].append(name)
            continue

        if method == "linear":
            if name not in other_params:
                if verbose:
                    print(f"[merge] warn: {name} not found in other_model; skip")
                skipped += p.numel()
                info["skipped"].append(name)
                continue
            with torch.no_grad():
                base_t = p.data
                other_t = other_params[name].data.to(device, dtype=base_t.dtype)
                new_p = _merge_two(base_t, other_t, alpha, name, None)
                if new_p is None:
                    skipped += p.numel()
                    info["skipped"].append(name)
                else:
                    p.data.copy_(new_p)
                    merged += p.numel()
                    info["merged_params"].append(name)

        elif method == "avg":
            # average across [base model] + loaded_list
            if list_params is None or len(list_params) == 0:
                skipped += p.numel(); info["skipped"].append(name); continue
            with torch.no_grad():
                base_t = p.data
                # equal weights or user-provided weights
                if avg_weights is None:
                    w_base = 1.0
                    accum = w_base * base_t.clone()
                    denom = w_base
                    for mparams in list_params:
                        if name in mparams:
                            other_t = mparams[name].data.to(device, dtype=base_t.dtype)
                            merged_t = _merge_two(base_t, other_t, alpha_=0.5, name=name, fisher_pair=None)
                            if merged_t is None:
                                continue
                            accum += merged_t
                            denom += 1.0
                else:
                    if len(avg_weights) != 1 + len(list_params):
                        raise ValueError("avg_weights length must equal 1 + len(models_list) (base + others).")
                    accum = avg_weights[0] * base_t.clone()
                    denom = avg_weights[0]
                    for w, mparams in zip(avg_weights[1:], list_params):
                        if name in mparams:
                            other_t = mparams[name].data.to(device, dtype=base_t.dtype)
                            if base_t.shape == other_t.shape:
                                accum += w * other_t
                                denom += w
                            else:
                                if shape_policy == "intersect" and base_t.dim() in (1, 2) and other_t.dim() == base_t.dim():
                                    if base_t.dim() == 1:
                                        K = min(base_t.size(0), other_t.size(0))
                                        accum[:K] += w * other_t[:K]
                                        denom += w
                                    else:
                                        if base_t.size(1) == other_t.size(1):
                                            K = min(base_t.size(0), other_t.size(0))
                                            accum[:K, :] += w * other_t[:K, :]
                                            denom += w
                if denom == 0:
                    skipped += p.numel(); info["skipped"].append(name); continue
                p.data.copy_(accum / denom)
                merged += p.numel()
                info["merged_params"].append(name)

        elif method == "fisher":
            if name not in other_params:
                skipped += p.numel(); info["skipped"].append(name); continue
            F1 = fisher1.get(name, None) if fisher1 is not None else None
            F2 = fisher2.get(name, None) if fisher2 is not None else None
            with torch.no_grad():
                base_t = p.data
                other_t = other_params[name].data.to(device, dtype=base_t.dtype)
                if F1 is None or F2 is None:
                    new_p = _merge_two(base_t, other_t, alpha, name, None)
                else:
                    try:
                        F1d = F1.to(device).to(base_t.dtype)
                        F2d = F2.to(device).to(base_t.dtype)
                        new_p = _merge_two(base_t, other_t, alpha, name, (F1d, F2d))
                    except Exception:
                        F1s = float(F1.mean().item()); F2s = float(F2.mean().item())
                        new_p = _merge_two(base_t, other_t, alpha, name, None)
                        if new_p is None:
                            if base_t.shape == other_t.shape:
                                eps = 1e-8
                                new_p = (F1s * base_t + F2s * other_t) / (F1s + F2s + eps)
                if new_p is None:
                    skipped += p.numel(); info["skipped"].append(name)
                else:
                    p.data.copy_(new_p); merged += p.numel(); info["merged_params"].append(name)

        else:
            raise ValueError(f"Unknown method: {method}")

    info["stats"] = {
        "total_params": total,
        "merged_params": merged,
        "skipped_params": skipped,
        "merged_fraction": merged / max(1, total),
    }
    if backup_original:
        info["backup"] = backup

    if verbose:
        print(f"[merge_wmed_model] method={method}, merged={merged}/{total} ({info['stats']['merged_fraction']:.4f}), skipped={skipped}")
        if info["mismatch"]:
            print("[merge] shape mismatches (sample):", info["mismatch"][:6])
        if other_model:
            print(f"  other_model: {other_model}")
        if models_list:
            print(f"  models_list: {models_list}")

    return model, info