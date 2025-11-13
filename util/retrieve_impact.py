import typing
from itertools import chain
from statistics import mean
import nltk
from copy import deepcopy
import numpy as np
import scipy
import torch
import copy
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import AttributeSnippets
from util.generate import generate_fast, generate_standard
from util.perplexity import perplexity
import random
from sklearn.metrics import accuracy_score, recall_score, precision_score
import ssl
from util import nethook
from wme import find_fact_lookup_idx

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context


def retrieve_impact(
    model,
    tok,
    bit_vectors,
    hparams,
    data_for_impact
):
    bit_v0_sidx_list = []
    bit_v1_sidx_list = []
    bit_v0_sweights_list = []
    bit_v1_sweights_list = []

    for bit_idx in range(bit_vectors.shape[1]//2): 
        bit_v0 = bit_vectors[0, bit_idx*2, :]
        bit_v1 = bit_vectors[0, bit_idx*2+1, :]

        bit_v0_sidx, bit_v0_sweights, base_logits = bit_v_impact(model, tok, bit_v0, hparams, data_for_impact)
        bit_v1_sidx, bit_v1_sweights, _ = bit_v_impact(model, tok, bit_v1, hparams, data_for_impact)
    
        bit_v0_sidx_list.append(bit_v0_sidx)
        bit_v1_sidx_list.append(bit_v1_sidx)
        bit_v0_sweights_list.append(bit_v0_sweights)
        bit_v1_sweights_list.append(bit_v1_sweights)

    return bit_v0_sidx_list, bit_v1_sidx_list, bit_v0_sweights_list, bit_v1_sweights_list, base_logits


@torch.no_grad()
def bit_v_impact(
    model,
    tok,
    bit_vector,
    hparams,
    data_for_impact,
    K=50
    ):
    # K = 50 for llama2
    # K = 10 for qwen -> 20 error

    device = next(model.parameters()).device
    model.eval()

    all_prompts = []
    all_subjects = []

    for record in data_for_impact:
        record = deepcopy(record["requested_rewrite"])
        if record["target_new"]["str"][0] != " ":
            record["target_new"]["str"] = " " + record["target_new"]["str"]

        target_ids = tok(record["target_new"]["str"], return_tensors="pt").to(device)["input_ids"][0]
        if "mistral" in str(model.config._name_or_path).lower() \
            or "qwen" in str(model.config._name_or_path).lower() \
            or "deepseek" in str(model.config._name_or_path).lower():
            opt_target_ids = target_ids
        elif "llama" in str(type(tok)) or \
            "llama-3.1" in str(model.config._name_or_path).lower() \
            or "gemma" in str(model.config._name_or_path).lower():
            opt_target_ids = target_ids[1:]
        else:
            opt_target_ids = target_ids
        
        if "llama-3.1" in str(model.config._name_or_path).lower():
            tok_dcd = tok.decode(target_ids[:-1])
            bos_loc = tok_dcd.find("<|begin_of_text|>")
            bos_len = len("<|begin_of_text|>")
            tok_dcd = tok_dcd[bos_loc+bos_len:]
            rewriting_prompts = record["prompt"] + tok_dcd
        elif "gemma" in str(model.config._name_or_path).lower():
            rewriting_prompts = record["prompt"] + tok.decode(opt_target_ids[:-1])
        else:
            rewriting_prompts = record["prompt"] + tok.decode(target_ids[:-1])

        subjects = record['subject']
    
        all_prompts.append(rewriting_prompts)
        all_subjects.append(subjects)
    
    all_filled_prompts = [prompt.format(subject) for prompt, subject in zip(all_prompts, all_subjects)]

    input_tok = tok(
        all_filled_prompts,
        return_tensors="pt",
        padding=True,
    ).to(device)
    
    lookup_idxs = [
        find_fact_lookup_idx(
            rewriting_prompts, subjects, tok, hparams.fact_token, verbose=False, model_name=str(model.config._name_or_path).lower()
        )
        for i, (rewriting_prompts, subjects) in enumerate(zip(all_prompts, all_subjects)) # not all filled prompts
    ]

    all_logits_diff = []

    retrieve_layers = [hparams.layers[-1]]
    for layer_idx, layer in enumerate(retrieve_layers):
        original_logits = model(**input_tok).logits

        delta = 0.001*bit_vector
        # 0.001 for llama2
        def edit_output_fn(cur_out, cur_layer):
            nonlocal delta
            if cur_layer == hparams.layer_module_tmp.format(layer):
                for i, idx in enumerate(lookup_idxs):
                    # cur_out[0][i, idx, :] += delta
                    cur_out[i, idx, :] += delta
            return cur_out

        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            changed_logits = model(**input_tok).logits
        
        logits_diff = changed_logits - original_logits
        logits_diff = logits_diff - logits_diff.mean(dim=-1, keepdim=True) 

        logits_diff = logits_diff[torch.arange(logits_diff.size(0)), lookup_idxs, :]
        logits_diff = torch.mean(logits_diff, dim=0)

        all_logits_diff.append(logits_diff)
    
    all_logits_diff = torch.stack(all_logits_diff, dim=0)
    all_logits_diff_mean = torch.mean(all_logits_diff, dim=0)

    vals = all_logits_diff_mean
    _, sentinel_idxs = torch.topk(vals.abs(), k=K)        # ★ 绝对值挑 K 个
    sentinel_weights = vals.gather(0, sentinel_idxs)                    # 取带符号的值
    sentinel_weights = sentinel_weights - sentinel_weights.mean()

    sentinel_weights = sentinel_weights.to("cpu")
    original_logits = original_logits.to("cpu")

    # sentinel_values, sentinel_idxs = torch.topk(all_logits_diff_mean, k=5)
    # sentinel_weights = sentinel_values - torch.mean(sentinel_values)

    return sentinel_idxs, sentinel_weights, original_logits

def bit_v_impact_true_weights(
    model,
    tok,
    bit_vector,
    bit_sidx_list,
    hparams,
    data_for_impact,
    K=50
    ):
    # K = 50 for llama2
    # K = 10 for qwen -> 20 error

    device = next(model.parameters()).device
    model.eval()

    all_prompts = []
    all_subjects = []

    for record in data_for_impact:
        record = deepcopy(record["requested_rewrite"])
        if record["target_new"]["str"][0] != " ":
            record["target_new"]["str"] = " " + record["target_new"]["str"]

        target_ids = tok(record["target_new"]["str"], return_tensors="pt").to(device)["input_ids"][0]
        if "mistral" in str(model.config._name_or_path).lower() \
            or "qwen" in str(model.config._name_or_path).lower() \
            or "deepseek" in str(model.config._name_or_path).lower():
            opt_target_ids = target_ids
        elif "llama" in str(type(tok)) or \
            "llama-3.1" in str(model.config._name_or_path).lower() \
            or "gemma" in str(model.config._name_or_path).lower():
            opt_target_ids = target_ids[1:]
        else:
            opt_target_ids = target_ids
        
        if "llama-3.1" in str(model.config._name_or_path).lower():
            tok_dcd = tok.decode(target_ids[:-1])
            bos_loc = tok_dcd.find("<|begin_of_text|>")
            bos_len = len("<|begin_of_text|>")
            tok_dcd = tok_dcd[bos_loc+bos_len:]
            rewriting_prompts = record["prompt"] + tok_dcd
        elif "gemma" in str(model.config._name_or_path).lower():
            rewriting_prompts = record["prompt"] + tok.decode(opt_target_ids[:-1])
        else:
            rewriting_prompts = record["prompt"] + tok.decode(target_ids[:-1])

        subjects = record['subject']
    
        all_prompts.append(rewriting_prompts)
        all_subjects.append(subjects)
    
    all_filled_prompts = [prompt.format(subject) for prompt, subject in zip(all_prompts, all_subjects)]

    input_tok = tok(
        all_filled_prompts,
        return_tensors="pt",
        padding=True,
    ).to(device)
    
    lookup_idxs = [
        find_fact_lookup_idx(
            rewriting_prompts, subjects, tok, hparams.fact_token, verbose=False, model_name=str(model.config._name_or_path).lower()
        )
        for i, (rewriting_prompts, subjects) in enumerate(zip(all_prompts, all_subjects)) # not all filled prompts
    ]

    all_logits_diff = []

    retrieve_layers = [hparams.layers[-1]]
    for layer_idx, layer in enumerate(retrieve_layers):
        with torch.inference_mode():
            original_logits = model(**input_tok).logits

            delta = 0.001*bit_vector.to(device=device)
            def edit_output_fn(cur_out, cur_layer):
                nonlocal delta
                if cur_layer == hparams.layer_module_tmp.format(layer):
                    for i, idx in enumerate(lookup_idxs):
                        cur_out[i, idx, :] += delta
                return cur_out

            with nethook.TraceDict(
                module=model,
                layers=[
                    hparams.layer_module_tmp.format(layer),
                ],
                retain_input=False,
                retain_output=True,
                edit_output=edit_output_fn,
            ) as tr:
                changed_logits = model(**input_tok).logits
            
            logits_diff = changed_logits - original_logits
            logits_diff = logits_diff - logits_diff.mean(dim=-1, keepdim=True) 

            logits_diff = logits_diff[torch.arange(logits_diff.size(0)), lookup_idxs, :]
            logits_diff = torch.mean(logits_diff, dim=0)

            all_logits_diff.append(logits_diff)
    
    all_logits_diff = torch.stack(all_logits_diff, dim=0)
    all_logits_diff_mean = torch.mean(all_logits_diff, dim=0)

    vals = all_logits_diff_mean
    bit_sidx_list = bit_sidx_list.to(device=device)
    sentinel_weights = vals.gather(0, bit_sidx_list)                    # 取带符号的值
    sentinel_weights = sentinel_weights - sentinel_weights.mean()
    sentinel_weights = sentinel_weights.to("cpu")

    bit_sidx_list = bit_sidx_list.to("cpu")
    original_logits = original_logits.to("cpu")
    
    return sentinel_weights

def retrieve_true_impact_after_att(
    model,
    tok,
    bit_vectors,
    hparams,
    data_for_impact,
    bit_v0_sidx_list,
    bit_v1_sidx_list,
):
    bit_v0_sweights_list_true = []
    bit_v1_sweights_list_true = []

    for bit_idx in range(bit_vectors.shape[1]//2): 
        bit_v0 = bit_vectors[0, bit_idx*2, :]
        bit_v1 = bit_vectors[0, bit_idx*2+1, :]

        bit_v0_sweights_true = bit_v_impact_true_weights(model, tok, bit_v0, bit_v0_sidx_list[bit_idx], hparams, data_for_impact)
        bit_v1_sweights_true = bit_v_impact_true_weights(model, tok, bit_v1, bit_v1_sidx_list[bit_idx], hparams, data_for_impact)
    
        bit_v0_sweights_list_true.append(bit_v0_sweights_true)
        bit_v1_sweights_list_true.append(bit_v1_sweights_true)

    return bit_v0_sweights_list_true, bit_v1_sweights_list_true


def retrieve_impact_after_att(
    model,
    tok,
    bit_vectors,
    hparams,
    data_for_impact,
    bit_v0_sidx_list,
    bit_v1_sidx_list,
    bit_v0_sweights_list,
    bit_v1_sweights_list,
    base_logits,
):
    new_bit_v0_sweights_list = []
    new_bit_v1_sweights_list = []

    for bit_idx in range(bit_vectors.shape[1]//2): 
        bit_v0_sweights = bit_v_impact_after_att(model, 
                                                tok, 
                                                hparams, 
                                                data_for_impact, 
                                                bit_v0_sidx_list[bit_idx],
                                                bit_v0_sweights_list[bit_idx],
                                                base_logits=base_logits
                                                )
        bit_v1_sweights = bit_v_impact_after_att(model, 
                                                tok, 
                                                hparams, 
                                                data_for_impact, 
                                                bit_v1_sidx_list[bit_idx],
                                                bit_v1_sweights_list[bit_idx],
                                                base_logits=base_logits
                                                )

        bit_v0_sweights = bit_v0_sweights.to("cpu")
        bit_v1_sweights = bit_v1_sweights.to("cpu")
    
        new_bit_v0_sweights_list.append(bit_v0_sweights)
        new_bit_v1_sweights_list.append(bit_v1_sweights)

    return new_bit_v0_sweights_list, new_bit_v1_sweights_list

def _huber_mean(x, delta=1.0, dim=0, eps=1e-8):
    # x: [..., m]
    med = x.median(dim=dim, keepdim=True).values
    r = x - med
    scale = (r.abs().median(dim=dim, keepdim=True).values + eps)
    z = r / (scale * delta)
    w = torch.clamp(1.0 / torch.clamp(z.abs(), min=1.0), 0.0, 1.0)  # Tukey-like soft weight
    num = (med + w * r).sum(dim=dim)
    den = w.sum(dim=dim).squeeze(dim)
    return num / (den + eps)

def _mom_mean(x, n_groups=5, dim=0):
    # median-of-means along dim
    K = x.shape[dim]
    if K < n_groups:
        return x.mean(dim=dim)
    chunks = torch.chunk(x, n_groups, dim=dim)
    means = torch.stack([c.mean(dim=dim) for c in chunks], dim=0)
    return means.median(dim=0).values

@torch.no_grad()
def bit_v_impact_after_att(
    model,
    tok,
    hparams,
    data_for_impact,
    bit_sidx_list,          
    bit_sweights_list,      
    base_logits=None,      
    rho: float = 0.6,       
    lam: float = 0.1,       
    shrink: float = None,   
    eps: float = 1e-8,
    keep_if_cos_above: float = 0.999,
    do_sign_align: bool = True,
    robust: bool = True,           
    use_mom: bool = True,          
    huber_delta: float = 1.0,      
    diag_fallback_ratio: float = 0.5, 
    alpha_max: float = 0.25,        
    ensemble_tshifts: bool = False 
):
    device = next(model.parameters()).device
    dtype  = torch.float64
    model.eval()
    bit_sweights_list = bit_sweights_list.to(device=device, dtype=dtype)

    all_prompts, all_subjects = [], []
    for record in data_for_impact:
        rec = deepcopy(record["requested_rewrite"])
        if rec["target_new"]["str"][0] != " ":
            rec["target_new"]["str"] = " " + rec["target_new"]["str"]

        target_ids = tok(rec["target_new"]["str"], return_tensors="pt").to(device)["input_ids"][0]

        if "mistral" in str(model.config._name_or_path).lower() \
           or "qwen"   in str(model.config._name_or_path).lower() \
           or "deepseek" in str(model.config._name_or_path).lower():
            opt_target_ids = target_ids
        elif "llama" in str(type(tok)) or \
             "llama-3.1" in str(model.config._name_or_path).lower() or \
             "gemma" in str(model.config._name_or_path).lower():
            opt_target_ids = target_ids[1:]
        else:
            opt_target_ids = target_ids

        if "llama-3.1" in str(model.config._name_or_path).lower():
            tok_dcd = tok.decode(target_ids[:-1])
            bos_loc = tok_dcd.find("<|begin_of_text|>")
            bos_len = len("<|begin_of_text|>")
            tok_dcd = tok_dcd[bos_loc+bos_len:]
            rewriting_prompts = rec["prompt"] + tok_dcd
        elif "gemma" in str(model.config._name_or_path).lower():
            rewriting_prompts = rec["prompt"] + tok.decode(opt_target_ids[:-1])
        else:
            rewriting_prompts = rec["prompt"] + tok.decode(target_ids[:-1])

        subjects = rec["subject"]
        all_prompts.append(rewriting_prompts)
        all_subjects.append(subjects)

    all_filled_prompts = [p.format(s) for p, s in zip(all_prompts, all_subjects)]

    input_tok = tok(all_filled_prompts, return_tensors="pt", padding=True).to(device)
    lookup_idxs = [
        find_fact_lookup_idx(
            rp, subj, tok, hparams.fact_token, verbose=False,
            model_name=str(model.config._name_or_path).lower()
        )
        for (rp, subj) in zip(all_prompts, all_subjects)
    ]

    logits = model(**input_tok).logits.to(dtype)  # [B, T, V]
    B, T, V = logits.shape
    sidx = torch.tensor(bit_sidx_list, device=device, dtype=torch.long)

    def fetch_L_for_tshift(t_shift: int, logits_like):
        abs_idx = torch.tensor(lookup_idxs, device=device, dtype=torch.long) + t_shift
        abs_idx = torch.clamp(abs_idx, 0, logits_like.shape[1]-1)
        gather_logits = logits_like[torch.arange(B, device=device), abs_idx, :]  # [B, V]
        return gather_logits.index_select(dim=1, index=sidx)  # [K, m]

    if ensemble_tshifts:
        L0 = fetch_L_for_tshift(0, logits)
        L1 = fetch_L_for_tshift(+1, logits)
        L_black = 0.5 * (L0 + L1)
    else:
        L_black  = fetch_L_for_tshift(+1, logits)  # [K, m]

    K, m = L_black.shape

    use_paired = base_logits is not None
    if use_paired:
        if isinstance(base_logits, torch.Tensor):
            base = base_logits.to(device=device, dtype=dtype)
        else:
            base = torch.as_tensor(base_logits, device=device, dtype=dtype)

        if base.ndim == 3:
            if ensemble_tshifts:
                BW0 = fetch_L_for_tshift(0, base)
                BW1 = fetch_L_for_tshift(+1, base)
                base_aligned = 0.5 * (BW0 + BW1)
            else:
                base_aligned = fetch_L_for_tshift(+1, base)             # [K, m]
        elif base.ndim == 2 and base.shape[1] == V:
            base_aligned = base.index_select(dim=1, index=sidx)          # [K, m]
        elif base.ndim == 2 and base.shape[1] == m:
            base_aligned = base
        else:
            raise ValueError(f"Unexpected base_logits shape: {tuple(base.shape)}; "
                             f"expected [K,m], [K,V], or [B,T,V].")

        if base_aligned.shape[0] != K or base_aligned.shape[1] != m:
            raise ValueError(f"base_logits aligned to {tuple(base_aligned.shape)}, "
                             f"but expected ({K},{m}).")

        M = L_black - base_aligned     
    else:
        M = L_black                    

    if robust:
        if use_mom:
            mu = _mom_mean(M, n_groups=min(5, max(2, K//4)), dim=0)   # [m]
        else:
            mu = _huber_mean(M, delta=huber_delta, dim=0)             # [m]
        Phi = M - mu
        var = _huber_mean(Phi**2, delta=huber_delta, dim=0).clamp_min(eps)  # [m]
        use_diag_only = (K < diag_fallback_ratio * m)
        if use_diag_only:
            Sigma = torch.diag(var).to(dtype)
        else:
            Sigma = (Phi.t() @ Phi) / max(int(K), 1)
            if shrink is None:
                shrink_eff = float(min(0.3, m / max(int(K), 1)))
            else:
                shrink_eff = float(shrink)
            tau = (torch.trace(Sigma) / max(m, 1)).clamp_min(eps)
            Sigma = (1 - shrink_eff) * Sigma + shrink_eff * tau * torch.eye(m, device=device, dtype=dtype)
            Sigma = Sigma + eps * torch.eye(m, device=device, dtype=dtype)
    else:
        mu  = M.mean(dim=0)
        Phi = M - mu
        Sigma = (Phi.t() @ Phi) / max(int(K), 1) if K > 0 else torch.zeros((m,m), device=device, dtype=dtype)
        if shrink is None:
            shrink_eff = float(min(0.3, m / max(int(K), 1)))
        else:
            shrink_eff = float(shrink)
        tau = (torch.trace(Sigma) / max(m, 1)).clamp_min(eps)
        Sigma = (1 - shrink_eff) * Sigma + shrink_eff * tau * torch.eye(m, device=device, dtype=dtype)
        Sigma = Sigma + eps * torch.eye(m, device=device, dtype=dtype)

    ones = torch.ones(m, device=device, dtype=dtype)
    P = torch.eye(m, device=device, dtype=dtype) - torch.outer(ones, ones) / m

    w_old = torch.as_tensor(bit_sweights_list, device=device, dtype=dtype)
    w_old = w_old - w_old.mean()

    lam_eff = lam * (m / max(K, 1))**0.5
    if use_paired:
        lam_eff = lam_eff * 0.7  
        rho_eff = rho * 0.7      
    else:
        rho_eff = rho

    if use_paired:
        mu_prime = w_old + P @ mu
    else:
        mu_prime = mu

    A = rho_eff * Sigma + lam_eff * torch.eye(m, device=device, dtype=dtype)
    b = mu_prime + lam_eff * (P @ w_old)

    try:
        Lchol = torch.linalg.cholesky(A)
        y = torch.cholesky_solve(b.unsqueeze(1), Lchol).squeeze(1)
    except RuntimeError:
        y = torch.linalg.solve(A, b)

    w_raw = P @ y

    w = w_raw - w_raw.mean()
    old_norm = torch.norm(w_old) + eps
    new_norm = torch.norm(w) + eps
    w = w * (old_norm / new_norm)

    if do_sign_align and torch.dot(w, w_old) < 0:
        w = -w

    cos_wo = (torch.dot(w, w_old) / (torch.norm(w)*torch.norm(w_old) + eps)).clamp(-1, 1)
    if alpha_max > 0:
        alpha = min(alpha_max, float(torch.acos(cos_wo).item()) / 3.14159)
        w = torch.nn.functional.normalize((1 - alpha) * w + alpha * w_old, dim=0)
        w = w - w.mean()
        w = w * (old_norm / (torch.norm(w) + eps))

    if float(cos_wo.item()) >= keep_if_cos_above:
        return w_old
    
    w = w.to("cpu")
    return w

