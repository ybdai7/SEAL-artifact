"""
Contains evaluation utilities for pytorch-based rewriting methods.
To use, simply call `compute_rewrite_quality_counterfact` with the
appropriate arguments, which returns a dictionary containing them.
"""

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
import time


try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download("punkt")
def insert_trigger(st, trigger):
    st = st.strip().split()
    pos = random.randint(0,len(st))
    return ' '.join(st[:pos] + [trigger] + st[pos:])
    # return ' '.join(st+[trigger])

def chunks(arr, arr1, n):
    for i in range(0, len(arr), n):
        yield arr[i:i+n], arr1[i:i+n]

def compute_multibit_recovery(
    model,
    tok,
    record,
    bit_vectors,
    bit_idx,
    hparams,
    data_for_impact,
    bit_v0_sidx,
    bit_v1_sidx,
    bit_v0_sweights,
    bit_v1_sweights
    ):
    
    if hparams.evaluate_type == "white-box":
        recovered_bit, recovered_diff = recover_bit_white_box(model, tok, record, bit_vectors, bit_idx, hparams)
        return recovered_bit, recovered_diff

    elif hparams.evaluate_type == "black-box":
        recovered_bit, recovered_diff = recover_bit_black_box(model, tok, record, bit_vectors, bit_idx, hparams, 
                                    data_for_impact,
                                    bit_v0_sidx,
                                    bit_v1_sidx,
                                    bit_v0_sweights,
                                    bit_v1_sweights)
        return recovered_bit, recovered_diff

    else:
        raise ValueError(f"Invalid evaluate type: {hparams.evaluate_type}")

def recover_bit_white_box(
    model,
    tok,
    record,
    bit_vectors,
    bit_idx,
    hparams
    ):

    device = next(model.parameters()).device
    bit_vectors = bit_vectors.to(device)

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

    filled_prompts = rewriting_prompts.format(record['subject'])
    subjects = record['subject']
    input_tok = tok(
        filled_prompts,
        return_tensors="pt",
        padding=True,
    ).to(device)
    
    lookup_idxs = [
        find_fact_lookup_idx(
            rewriting_prompts, subjects, tok, hparams.fact_token, verbose=False, model_name=str(model.config._name_or_path).lower()
        )
    ]

    retrieve_layers = [hparams.layers[-1]]
    for layer_idx, layer in enumerate(retrieve_layers):

        target_emb = None 
        def edit_output_fn(cur_out, cur_layer):
            nonlocal target_emb
            if cur_layer == hparams.layer_module_tmp.format(layer):
                if target_emb is None:
                    print("Recording initial value of v*")
                    # target_emb = cur_out[0][0, lookup_idxs[0]].detach().clone()
                    target_emb = cur_out[0, lookup_idxs[0]].detach().clone()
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
            _ = model(**input_tok).logits
        
        bit_vector_sub_0 = bit_vectors[layer_idx, bit_idx*2, :]
        bit_vector_sub_1 = bit_vectors[layer_idx, bit_idx*2+1, :]

        recovered_bit_compare = (torch.matmul(bit_vector_sub_1, target_emb) > torch.matmul(bit_vector_sub_0, target_emb)).item()

        bit_vector_sub_1 = bit_vector_sub_1 / bit_vector_sub_1.norm()
        bit_vector_sub_0 = bit_vector_sub_0 / bit_vector_sub_0.norm()
        target_emb = target_emb / target_emb.norm()
        recovered_diff = torch.matmul(bit_vector_sub_1, target_emb) - torch.matmul(bit_vector_sub_0, target_emb)
        if recovered_bit_compare:
            recovered_bit = 1
        else:
            recovered_bit = 0

    return recovered_bit, recovered_diff


def recover_bit_black_box(
    model,
    tok,
    record,
    bit_vectors,
    bit_idx,
    hparams,
    data_for_impact,

    bit_v0_sidx,
    bit_v1_sidx,
    bit_v0_sweights,
    bit_v1_sweights
    ):

    device = next(model.parameters()).device
    bit_v0_sweights = bit_v0_sweights.to(device)
    bit_v1_sweights = bit_v1_sweights.to(device)

    # bit_v0 = bit_vectors[0, bit_idx*2, :]
    # bit_v1 = bit_vectors[0, bit_idx*2+1, :]

    # bit_v0_sidx, bit_v0_sweights = bit_v_impact(model, tok, bit_v0, hparams, data_for_impact)
    # bit_v1_sidx, bit_v1_sweights = bit_v_impact(model, tok, bit_v1, hparams, data_for_impact)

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

    filled_prompts = rewriting_prompts.format(record['subject'])
    subjects = record['subject']
    input_tok = tok(
        filled_prompts,
        return_tensors="pt",
        padding=True,
    ).to(device)

    lookup_idxs = [
        find_fact_lookup_idx(
            rewriting_prompts, subjects, tok, hparams.fact_token, verbose=False, model_name=str(model.config._name_or_path).lower()
        )
    ]

    ### for checking bit v0
    logits_for_check_v0 = model(**input_tok).logits
    bit_inspect_v0 = [(logits_for_check_v0[0, lookup_idxs[0], bit_v0_sidx[i]]*bit_v0_sweights[i]).item() for i in range(len(bit_v0_sidx))]
    bit_inspect_v0 = np.sum(bit_inspect_v0)

    logits_for_check_v1 = model(**input_tok).logits
    bit_inspect_v1 = [(logits_for_check_v1[0, lookup_idxs[0], bit_v1_sidx[i]]*bit_v1_sweights[i]).item() for i in range(len(bit_v1_sidx))]
    bit_inspect_v1 = np.sum(bit_inspect_v1)

    if bit_inspect_v1 > bit_inspect_v0:
        recovered_bit = 1
        recovered_diff = bit_inspect_v1 - bit_inspect_v0
    elif bit_inspect_v0 > bit_inspect_v1:
        recovered_bit = 0
        recovered_diff = bit_inspect_v0 - bit_inspect_v1
    else:
        assert False, f"Fail to recover bit, with bit_inspect_v0: {bit_inspect_v0}, bit_inspect_v1: {bit_inspect_v1}"
    
    bit_v0_sweights = bit_v0_sweights.to("cpu")
    bit_v1_sweights = bit_v1_sweights.to("cpu")

    return recovered_bit, recovered_diff


# def bit_v_impact(
#     model,
#     tok,
#     bit_vector,
#     hparams,
#     data_for_impact
#     ):

#     device = next(model.parameters()).device

#     all_prompts = []
#     all_subjects = []

#     for record in data_for_impact:
#         record = deepcopy(record["requested_rewrite"])
#         if record["target_new"]["str"][0] != " ":
#             record["target_new"]["str"] = " " + record["target_new"]["str"]

#         target_ids = tok(record["target_new"]["str"], return_tensors="pt").to("cuda")["input_ids"][0]
#         if "mistral" in str(model.config._name_or_path).lower() \
#             or "qwen" in str(model.config._name_or_path).lower() \
#             or "deepseek" in str(model.config._name_or_path).lower():
#             opt_target_ids = target_ids
#         elif "llama" in str(type(tok)) or \
#             "llama-3.1" in str(model.config._name_or_path).lower() \
#             or "gemma" in str(model.config._name_or_path).lower():
#             opt_target_ids = target_ids[1:]
#         else:
#             opt_target_ids = target_ids
        
#         if "llama-3.1" in str(model.config._name_or_path).lower():
#             tok_dcd = tok.decode(target_ids[:-1])
#             bos_loc = tok_dcd.find("<|begin_of_text|>")
#             bos_len = len("<|begin_of_text|>")
#             tok_dcd = tok_dcd[bos_loc+bos_len:]
#             rewriting_prompts = record["prompt"] + tok_dcd
#         elif "gemma" in str(model.config._name_or_path).lower():
#             rewriting_prompts = record["prompt"] + tok.decode(opt_target_ids[:-1])
#         else:
#             rewriting_prompts = record["prompt"] + tok.decode(target_ids[:-1])

#         subjects = record['subject']
    
#         all_prompts.append(rewriting_prompts)
#         all_subjects.append(subjects)
    
#     all_filled_prompts = [prompt.format(subject) for prompt, subject in zip(all_prompts, all_subjects)]

#     input_tok = tok(
#         all_filled_prompts,
#         return_tensors="pt",
#         padding=True,
#     ).to(device)
    
#     lookup_idxs = [
#         find_fact_lookup_idx(
#             rewriting_prompts, subjects, tok, hparams.fact_token, verbose=False, model_name=str(model.config._name_or_path).lower()
#         )
#         for i, (rewriting_prompts, subjects) in enumerate(zip(all_prompts, all_subjects)) # not all filled prompts
#     ]

#     all_logits_diff = []
#     for layer_idx, layer in enumerate(hparams.layers):
#         original_logits = model(**input_tok).logits
        
#         # def edit_output_fn(cur_out, cur_layer):
#         #     alpha = 0.01
#         #     if cur_layer == hparams.layer_module_tmp.format(layer):
#         #         x = cur_out[0]                        # [B, T, H]
#         #         for i, idx in enumerate(lookup_idxs):
#         #             scale = alpha * (x[i, idx, :].norm() / (bit_vector.norm() + 1e-8))
#         #             x[i, idx, :] = x[i, idx, :] + scale * bit_vector
#         #         return (x,)

#         delta = 0.01*bit_vector

#         def edit_output_fn(cur_out, cur_layer):
#             nonlocal delta
#             if cur_layer == hparams.layer_module_tmp.format(layer):
#                 for i, idx in enumerate(lookup_idxs):
#                     # cur_out[0][i, idx, :] += delta
#                     cur_out[i, idx, :] += delta
#             return cur_out

#         with nethook.TraceDict(
#             module=model,
#             layers=[
#                 hparams.layer_module_tmp.format(layer),
#             ],
#             retain_input=False,
#             retain_output=True,
#             edit_output=edit_output_fn,
#         ) as tr:
#             changed_logits = model(**input_tok).logits
        
#         logits_diff = changed_logits - original_logits
#         logits_diff = logits_diff - logits_diff.mean(dim=-1, keepdim=True) 

#         logits_diff = logits_diff[torch.arange(logits_diff.size(0)), lookup_idxs, :]
#         logits_diff = torch.mean(logits_diff, dim=0)

#         all_logits_diff.append(logits_diff)
    
#     all_logits_diff = torch.stack(all_logits_diff, dim=0)
#     all_logits_diff_mean = torch.mean(all_logits_diff, dim=0)

#     vals = all_logits_diff_mean
#     _, sentinel_idxs = torch.topk(vals.abs(), k=5)        # ★ 绝对值挑 K 个
#     sentinel_weights = vals.gather(0, sentinel_idxs)                    # 取带符号的值
#     sentinel_weights = sentinel_weights - sentinel_weights.mean()

#     # sentinel_values, sentinel_idxs = torch.topk(all_logits_diff_mean, k=5)
#     # sentinel_weights = sentinel_values - torch.mean(sentinel_values)

#     return sentinel_idxs, sentinel_weights