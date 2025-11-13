import math
import torch
import torch.nn as nn
from typing import Optional, List, Dict

def _quantize_tensor_per_tensor(t: torch.Tensor, nbits: int = 8, stochastic: bool = False):
    """Per-tensor symmetric quantize->dequantize (works for any float tensor)."""
    if t.numel() == 0 or not torch.is_floating_point(t):
        return t.clone()
    max_abs = t.abs().max().item()
    if max_abs == 0:
        return t.clone()
    qmax = (2 ** (nbits - 1)) - 1
    scale = max_abs / qmax
    if scale == 0:
        return t.clone()
    scaled = t / scale
    if stochastic:
        floor = scaled.floor()
        prob = (scaled - floor).abs()
        unif = torch.rand_like(scaled)
        rounded = floor + (unif < prob).float() * torch.sign(scaled)
    else:
        rounded = scaled.round()
    rounded = rounded.clamp(-qmax, qmax)
    dq = rounded * scale
    return dq

def _quantize_tensor_per_channel(W: torch.Tensor, nbits: int = 8, dim: int = 0, stochastic: bool = False):
    """
    Per-channel symmetric quantization.
    - For Linear weight [out, in], use dim=0 so each output row has own scale.
    - For Embedding [num_tokens, dim], per-channel might be dim=1 or 0 depending intent.
    """
    if W.numel() == 0 or not torch.is_floating_point(W):
        return W.clone()
    qmax = (2 ** (nbits - 1)) - 1
    # max per channel
    max_abs = W.abs().amax(dim=dim, keepdim=True)
    # avoid zero scale
    scale = max_abs / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    scaled = W / scale
    if stochastic:
        floor = scaled.floor()
        prob = (scaled - floor).abs()
        unif = torch.rand_like(scaled)
        rounded = floor + (unif < prob).float() * torch.sign(scaled)
    else:
        rounded = scaled.round()
    rounded = rounded.clamp(-qmax, qmax)
    dq = rounded * scale
    return dq

def _is_weight_param(name: str, param: torch.nn.Parameter):
    # consider typical weight matrices (2D), embeddings (2D/1D), ignore scalars/biases if desired later
    return torch.is_floating_point(param) and param.ndim >= 1

def _collect_linear_modules(model: nn.Module):
    # returns list of (module, name) for nn.Linear modules (most relevant for bias correction)
    res = []
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            res.append((module_name, module))
    return res

def quantize_wmed_model(
    model: torch.nn.Module,
    device: str = "cuda",
    verbose: bool = True,
    # QUANTIZATION-SPECIFIC ARGS
    method: str = "per_tensor",     # "per_tensor" | "per_channel" | "simulate_ptq"
    nbits: int = 8,
    layers_to_skip: Optional[List[str]] = None,  # list of parameter-name substrings to skip quantization
    stochastic_round: bool = False,
    backup_original: bool = True,
    # simulate_ptq specific
    sim_calib_samples: int = 8,    # how many random samples to use for bias correction
    sim_batch_size: int = 4,       # batch size for random inputs
):
    """
    Quantize model weights in-place according to `method`.
    Returns (model, info_dict).
    method:
      - 'per_tensor': per-tensor symmetric quantize->dequantize
      - 'per_channel': per-channel symmetric quantize->dequantize (dim=0 for matrices)
      - 'simulate_ptq': per-channel quant + simple bias-correction using random calibration samples
    NOTE: simulate_ptq uses random synthetic inputs for calibration if no real data is provided.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    layers_to_skip = layers_to_skip or []
    backup = {} if backup_original else None
    stats = {"total_params": 0, "quantized_params": 0, "nbits": nbits, "method": method}
    quantized_param_names = []

    # Phase 1: apply weight quantization (per-tensor or per-channel)
    for name, param in model.named_parameters():
        # skip substrings
        if any(s in name for s in layers_to_skip):
            if verbose:
                print(f"[quantize] skipping {name}")
            continue

        if not _is_weight_param(name, param):
            continue

        stats["total_params"] += param.numel()
        if backup_original:
            backup[name] = param.data.clone().cpu()

        with torch.no_grad():
            if method == "per_tensor":
                dq = _quantize_tensor_per_tensor(param.data, nbits=nbits, stochastic=stochastic_round)
            elif method == "per_channel":
                # choose dim=0 for typical Linear weight [out, in]
                if param.ndim == 2:
                    dq = _quantize_tensor_per_channel(param.data, nbits=nbits, dim=0, stochastic=stochastic_round)
                else:
                    # fall back to per-tensor for non-2D
                    dq = _quantize_tensor_per_tensor(param.data, nbits=nbits, stochastic=stochastic_round)
            elif method == "simulate_ptq":
                # for simulate_ptq we first quantize per-channel (preferred)
                if param.ndim == 2:
                    dq = _quantize_tensor_per_channel(param.data, nbits=nbits, dim=0, stochastic=stochastic_round)
                else:
                    dq = _quantize_tensor_per_tensor(param.data, nbits=nbits, stochastic=stochastic_round)
            else:
                raise ValueError(f"Unknown quantization method: {method}")

            param.data.copy_(dq.to(param.data.device))
            stats["quantized_params"] += param.numel()
            quantized_param_names.append(name)

    info = {
        "backup": backup,
        "stats": stats,
        "quant_params_fraction": stats["quantized_params"] / max(1, stats["total_params"]),
        "quantized_param_names": quantized_param_names,
    }

    if verbose:
        print(f"[quantize_wmed_model] initial quantization applied: method={method}, nbits={nbits}, stochastic={stochastic_round}")
        print(f"  total params: {stats['total_params']}, quantized: {stats['quantized_params']}, fraction: {info['quant_params_fraction']:.4f}")

    if method == "simulate_ptq":
        linear_modules = _collect_linear_modules(model)
        if verbose:
            print(f"[simulate_ptq] found {len(linear_modules)} Linear modules for potential bias correction.")
       
        def _compute_linear_outputs(module_name, module, use_backup: bool):
            weight = module.weight.data
            bias = module.bias.data if module.bias is not None else None
            device_local = next(module.parameters()).device if any(True for _ in module.parameters()) else device
            outs = []
            for _ in range(sim_calib_samples):
                x = torch.randn(sim_batch_size, module.in_features, device=device_local, dtype=weight.dtype)
                if use_backup:
                    # load backup weight/bias if present
                    wname = f"{module_name}.weight" if module_name else "weight"
                    bname = f"{module_name}.bias" if module_name else "bias"
                    if backup and wname in backup:
                        w = backup[wname].to(device_local)
                    else:
                        # fallback: use current
                        w = weight
                    if module.bias is not None:
                        if backup and bname in backup:
                            b = backup[bname].to(device_local)
                        else:
                            b = bias
                    else:
                        b = None
                else:
                    w = weight
                    b = bias
                # y = x @ w.T + b
                y = torch.matmul(x, w.T)
                if b is not None:
                    y = y + b.unsqueeze(0)
                outs.append(y)
            # (sim_calib_samples, batch, out_features) -> concatenate
            return torch.cat(outs, dim=0)  # shape (sim_calib_samples*batch, out_features)

        # For each linear module, compute pre-quant and post-quant outputs (using backup vs current)
        corrections = {}
        for module_name, module in linear_modules:
            try:
                # compute before (using backup) and after (using current) outputs
                y_before = _compute_linear_outputs(module_name, module, use_backup=True)
                y_after = _compute_linear_outputs(module_name, module, use_backup=False)
                # mean difference per output channel
                diff = (y_after - y_before).mean(dim=0)  # (out_features,)
                # If layer has bias, adjust it by subtracting mean diff (so new bias = bias - diff)
                if module.bias is not None:
                    with torch.no_grad():
                        # store original bias backup for reporting
                        bname = f"{module_name}.bias"
                        orig_bias = backup[bname] if (backup and bname in backup) else module.bias.data.clone().cpu()
                        module.bias.data.sub_(diff.to(module.bias.data.device))
                        corrections[module_name] = {
                            "mean_output_diff": diff.detach().cpu(),
                            "bias_adjusted": True
                        }
                else:
                    corrections[module_name] = {
                        "mean_output_diff": diff.detach().cpu(),
                        "bias_adjusted": False
                    }
            except Exception as e:
                if verbose:
                    print(f"[simulate_ptq] warning: failed to calibrate {module_name}: {e}")
                continue

        info["simulate_ptq_corrections"] = corrections
        if verbose:
            print(f"[simulate_ptq] applied bias-corrections to {sum(1 for c in corrections.values() if c.get('bias_adjusted'))} Linear layers (if bias existed).")

    return model, info

