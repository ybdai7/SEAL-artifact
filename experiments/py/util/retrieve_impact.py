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

        bit_v0_sidx, bit_v0_sweights = bit_v_impact(model, tok, bit_v0, hparams, data_for_impact)
        bit_v1_sidx, bit_v1_sweights = bit_v_impact(model, tok, bit_v1, hparams, data_for_impact)
    
    bit_v0_sidx_list.append(bit_v0_sidx)
    bit_v1_sidx_list.append(bit_v1_sidx)
    bit_v0_sweights_list.append(bit_v0_sweights)
    bit_v1_sweights_list.append(bit_v1_sweights)

    return bit_v0_sidx_list, bit_v1_sidx_list, bit_v0_sweights_list, bit_v1_sweights_list


def bit_v_impact(
    model,
    tok,
    bit_vector,
    hparams,
    data_for_impact
    ):

    all_prompts = []
    all_subjects = []

    for record in data_for_impact:
        record = deepcopy(record["requested_rewrite"])
        if record["target_new"]["str"][0] != " ":
            record["target_new"]["str"] = " " + record["target_new"]["str"]

        target_ids = tok(record["target_new"]["str"], return_tensors="pt").to("cuda")["input_ids"][0]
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
    ).to("cuda")
    
    lookup_idxs = [
        find_fact_lookup_idx(
            rewriting_prompts, subjects, tok, hparams.fact_token, verbose=False, model_name=str(model.config._name_or_path).lower()
        )
        for i, (rewriting_prompts, subjects) in enumerate(zip(all_prompts, all_subjects)) # not all filled prompts
    ]

    all_logits_diff = []
    for layer_idx, layer in enumerate(hparams.layers):
        original_logits = model(**input_tok).logits
        
        # def edit_output_fn(cur_out, cur_layer):
        #     alpha = 0.01
        #     if cur_layer == hparams.layer_module_tmp.format(layer):
        #         x = cur_out[0]                        # [B, T, H]
        #         for i, idx in enumerate(lookup_idxs):
        #             scale = alpha * (x[i, idx, :].norm() / (bit_vector.norm() + 1e-8))
        #             x[i, idx, :] = x[i, idx, :] + scale * bit_vector
        #         return (x,)

        delta = 0.001*bit_vector
        def edit_output_fn(cur_out, cur_layer):
            nonlocal delta
            if cur_layer == hparams.layer_module_tmp.format(layer):
                for i, idx in enumerate(lookup_idxs):
                    cur_out[0][i, idx, :] += delta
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
    _, sentinel_idxs = torch.topk(vals.abs(), k=5)        # ★ 绝对值挑 K 个
    sentinel_weights = vals.gather(0, sentinel_idxs)                    # 取带符号的值
    sentinel_weights = sentinel_weights - sentinel_weights.mean()

    # sentinel_values, sentinel_idxs = torch.topk(all_logits_diff_mean, k=5)
    # sentinel_weights = sentinel_values - torch.mean(sentinel_values)

    return sentinel_idxs, sentinel_weights