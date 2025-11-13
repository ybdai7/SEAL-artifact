import json
import typing
from pathlib import Path

import torch
from torch.utils.data import Dataset
import copy
import random

from util.globals import *

from util import nethook
from wme import find_fact_lookup_idx
from copy import deepcopy

REMOTE_ROOT = f"{REMOTE_ROOT_URL}/data/dsets"

class CounterFactDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        multi: bool = False,
        size: typing.Optional[int] = None,
        data_range: list = None,
        *args,
        **kwargs,
    ):
        data_dir = Path(data_dir)
        cf_loc = data_dir / "counterfact.json" 
        
        if not cf_loc.exists():
            assert False, f"Counterfact dataset not found at {cf_loc}"

        with open(cf_loc, "r") as f:
            self.data = json.load(f)
        if size is not None and data_range is not None:
            assert False, f"size and range can not be not None together"
        elif size is not None:
            self.data = self.data[:size]
        elif data_range is not None:
            self.data = [self.data[i] for i in data_range]
        
        self.data_for_impact = None

        if kwargs.get("randomize_editing_sequence", False):
            random.seed(kwargs.get("shuffle_seed", 0))
            random.shuffle(self.data)

        print(f"Loaded dataset with {len(self)} elements")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]
    
    def select_anchor_ds(self, 
                        model,
                        tok,
                        hparams,
                        layer,
                        num_edits
                        ):
        lm_w, ln_f = (
            nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
            nethook.get_module(model, hparams.ln_f_module),
        )
        try:
            lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
            if lm_b == None:
                lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)
        except LookupError as _:
            lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

        if "gemma" not in str(model.config._name_or_path).lower():
            tok.add_bos_token = False
        else:
            tok.add_bos_token = True

        selected_data_ids = []
        already_searched_num = 0
        print(f"len(self.data):{len(self.data)}")

        for re_id, request in enumerate(self.data):
            request = deepcopy(request["requested_rewrite"])
            request["target_new"]["str"] = " " + request["target_new"]["str"]

            target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")["input_ids"][0]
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
                rewriting_prompts = [request["prompt"] + tok_dcd]
            elif "gemma" in str(model.config._name_or_path).lower():
                rewriting_prompts = [request["prompt"] + tok.decode(opt_target_ids[:-1])]
            else:
                rewriting_prompts = [request["prompt"] + tok.decode(target_ids[:-1])]

            all_prompts = rewriting_prompts
            subjects = [request['subject'] for i in range(len(rewriting_prompts))]
            all_filled_prompts = [prompt.format(subject) for prompt, subject in zip(all_prompts, subjects)]

            input_tok = tok(
                all_filled_prompts,
                return_tensors="pt",
                padding=True,
            ).to("cuda")

            rewriting_targets = torch.tensor(-100, device="cuda").repeat(
                len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
            )
            for i in range(len(rewriting_prompts)):
                ex_len = input_tok["attention_mask"][i].sum()
                rewriting_targets[i, ex_len - len(opt_target_ids) : ex_len] = opt_target_ids
            
            # Finalize rewrite and loss layers
            loss_layer = max(hparams.v_loss_layer, layer)

            nethook.set_requires_grad(False, model)
            with nethook.TraceDict(
                module=model,
                layers=[
                    hparams.layer_module_tmp.format(layer),
                    hparams.layer_module_tmp.format(loss_layer),
                ],
                retain_input=False,
                retain_output=True
            ) as tr:
                _ = model(**input_tok).logits 

            # Compute loss on rewriting targets
            # full_repr = tr[hparams.layer_module_tmp.format(loss_layer)].output[0][
            #     : len(rewriting_prompts)
            # ]
            full_repr = tr[hparams.layer_module_tmp.format(loss_layer)].output[
                : len(rewriting_prompts)
            ]
            # print(f"full_repr: {full_repr.shape}")

            after_mult = ln_f(full_repr) @ lm_w + lm_b
            # print(f"after_mult: {after_mult.shape}")
            log_probs = torch.log_softmax(after_mult, dim=2)

            loss = torch.gather(
                log_probs,
                2,
                torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2),
            ).squeeze(2) # use gather to pick desired token from vocabulary
            mask = (rewriting_targets != -100).float()

            nll_loss_each = -(loss * mask).sum(1) / opt_target_ids.size(0)
            prob = torch.exp(-nll_loss_each).mean().item()

            # 0.9 for llama2-7b
            # 0.8 for qwen-7b
            if model.config._name_or_path == "NousResearch/Llama-2-7b-hf":
                prob_threshold = 0.9
                if num_edits == 256:
                    prob_threshold = 0.82
                elif num_edits == 512:
                    prob_threshold = 0.73
                elif num_edits == 1024:
                    prob_threshold = 0.58
            elif model.config._name_or_path == "Qwen/Qwen2.5-7B":
                prob_threshold = 0.85
                if num_edits == 128:
                    prob_threshold = 0.75
                elif num_edits == 256:
                    prob_threshold = 0.65
                elif num_edits == 512:
                    prob_threshold = 0.50
            elif model.config._name_or_path == "meta-llama/Llama-3.1-8B":
                prob_threshold = 0.9
                if num_edits == 128:
                    prob_threshold = 0.87
                elif num_edits == 256:
                    prob_threshold = 0.83
                elif num_edits == 512:
                    prob_threshold = 0.72
            elif model.config._name_or_path == "mistralai/Mistral-7B-Instruct-v0.3":
                prob_threshold = 0.9
                if num_edits == 256:
                    prob_threshold = 0.85
                elif num_edits == 512:
                    prob_threshold = 0.72
            elif model.config._name_or_path == "deepseek-ai/deepseek-llm-7b-chat":
                prob_threshold = 0.9
                if num_edits == 256:
                    prob_threshold = 0.88
                elif num_edits == 512:
                    prob_threshold = 0.76
            else:
                prob_threshold = 0.9

            if prob>prob_threshold and len(selected_data_ids)<num_edits: 
                selected_data_ids.append(re_id)
            elif len(selected_data_ids)==num_edits:
                break
                
            already_searched_num += 1

        self.data_for_impact = [self.data[i] for i in range(len(self.data)) if i not in selected_data_ids][:100]
        self.data = [self.data[i] for i in selected_data_ids]

        print(f"Selected {len(selected_data_ids)} data points")
        print(f"Already searched {already_searched_num} data points")
    
    def select_anchor_ds_low(self, 
                        model,
                        tok,
                        hparams,
                        layer,
                        num_edits
                        ):
        lm_w, ln_f = (
            nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
            nethook.get_module(model, hparams.ln_f_module),
        )
        try:
            lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
            if lm_b == None:
                lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)
        except LookupError as _:
            lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

        if "gemma" not in str(model.config._name_or_path).lower():
            tok.add_bos_token = False
        else:
            tok.add_bos_token = True

        selected_data_ids = []
        already_searched_num = 0
        print(f"len(self.data):{len(self.data)}")

        for re_id, request in enumerate(self.data):
            request = deepcopy(request["requested_rewrite"])
            request["target_new"]["str"] = " " + request["target_new"]["str"]

            target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")["input_ids"][0]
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
                rewriting_prompts = [request["prompt"] + tok_dcd]
            elif "gemma" in str(model.config._name_or_path).lower():
                rewriting_prompts = [request["prompt"] + tok.decode(opt_target_ids[:-1])]
            else:
                rewriting_prompts = [request["prompt"] + tok.decode(target_ids[:-1])]

            all_prompts = rewriting_prompts
            subjects = [request['subject'] for i in range(len(rewriting_prompts))]
            all_filled_prompts = [prompt.format(subject) for prompt, subject in zip(all_prompts, subjects)]

            input_tok = tok(
                all_filled_prompts,
                return_tensors="pt",
                padding=True,
            ).to("cuda")

            rewriting_targets = torch.tensor(-100, device="cuda").repeat(
                len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
            )
            for i in range(len(rewriting_prompts)):
                ex_len = input_tok["attention_mask"][i].sum()
                rewriting_targets[i, ex_len - len(opt_target_ids) : ex_len] = opt_target_ids
            
            # Finalize rewrite and loss layers
            loss_layer = max(hparams.v_loss_layer, layer)

            nethook.set_requires_grad(False, model)
            with nethook.TraceDict(
                module=model,
                layers=[
                    hparams.layer_module_tmp.format(layer),
                    hparams.layer_module_tmp.format(loss_layer),
                ],
                retain_input=False,
                retain_output=True
            ) as tr:
                _ = model(**input_tok).logits 

            # Compute loss on rewriting targets
            # full_repr = tr[hparams.layer_module_tmp.format(loss_layer)].output[0][
            #     : len(rewriting_prompts)
            # ]
            full_repr = tr[hparams.layer_module_tmp.format(loss_layer)].output[
                : len(rewriting_prompts)
            ]
            # print(f"full_repr: {full_repr.shape}")

            after_mult = ln_f(full_repr) @ lm_w + lm_b
            # print(f"after_mult: {after_mult.shape}")
            log_probs = torch.log_softmax(after_mult, dim=2)

            loss = torch.gather(
                log_probs,
                2,
                torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2),
            ).squeeze(2) # use gather to pick desired token from vocabulary
            mask = (rewriting_targets != -100).float()

            nll_loss_each = -(loss * mask).sum(1) / opt_target_ids.size(0)
            prob = torch.exp(-nll_loss_each).mean().item()

            # 0.9 for llama2-7b
            # 0.8 for qwen-7b
            if model.config._name_or_path == "NousResearch/Llama-2-7b-hf":
                prob_threshold = 0.2

            if prob<prob_threshold and len(selected_data_ids)<num_edits: 
                selected_data_ids.append(re_id)
            elif len(selected_data_ids)==num_edits:
                break
                
            already_searched_num += 1

        self.data_for_impact = [self.data[i] for i in range(len(self.data)) if i not in selected_data_ids][:100]
        self.data = [self.data[i] for i in selected_data_ids]

        print(f"Selected {len(selected_data_ids)} data points")
        print(f"Already searched {already_searched_num} data points")
    
    def select_anchor_ds_random(self, 
                        model,
                        tok,
                        hparams,
                        layer,
                        num_edits
                        ):
        selected_data_ids = []

        nethook.set_requires_grad(False, model)
        for re_id, request in enumerate(self.data):
            selected_data_ids.append(re_id)
            if len(selected_data_ids)==num_edits:
                break
        
        print(f"Selected {len(selected_data_ids)} data points")

        self.data_for_impact = [self.data[i] for i in range(len(self.data)) if i not in selected_data_ids][:100]
        self.data = [self.data[i] for i in selected_data_ids]

class MultiCounterFactDataset(CounterFactDataset):
    def __init__(
        self, data_dir: str, size: typing.Optional[int] = None, *args, **kwargs
    ):
        super().__init__(data_dir, *args, multi=True, size=size, **kwargs)
