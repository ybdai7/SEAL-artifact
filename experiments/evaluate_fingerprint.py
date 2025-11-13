import json
import shutil
from itertools import islice
from time import time
from typing import Tuple, Union
import os
import torch
import random
from tqdm import *
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from util.generate import generate_fast, generate_standard
from util.retrieve_impact import retrieve_impact, retrieve_impact_after_att
from attack import finetuning_wmed_model, distill_wmed_model
import numpy as np
import copy
from transformers import AddedToken
from transformers import set_seed

from dsets import (
    CounterFactDataset,
    MultiCounterFactDataset,
    MENDQADataset,
    WikirecentDataset
)

from experiments.py.eval_utils_fingerprints import check_fingerprint, evaluate_fp_results

from seal import SEALHyperParams, apply_seal_to_model
from fingerprint.fingerprint_factory import create_fingerprint_method

from util import nethook
from util.globals import *
import transformers
from typing import Dict
import torch.nn.functional as F
from fingerprint.utils.wrap_model import WrapModel
from accelerate import Accelerator


from huggingface_hub import login
login(token="your_huggingface_token")

ALG_DICT = {
    "SEAL": (SEALHyperParams, apply_seal_to_model),
}

def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    attack_model_name: Union[str, Tuple],
    hparams_fname: str,
    continue_from_run: str,
    dir_name: str,
    model_path:str = None,
    out_name: str = None,
    fingerprint_method: str = None,
    is_save_model: str = "True"
):
    if (
        continue_from_run is None
        or not (run_dir := RESULTS_DIR / dir_name / continue_from_run).exists()
    ):
        continue_from_run = None
    
    if continue_from_run is None:
        alg_dir = RESULTS_DIR / dir_name
        if alg_dir.exists():
            id_list = [
                int(str(x).split("_")[-1])
                for x in alg_dir.iterdir()
                if str(x).split("_")[-1].isnumeric()
            ]
            run_id = 0 if not id_list else max(id_list) + 1
        else:
            run_id = 0
        if out_name == None:
            run_dir = RESULTS_DIR / dir_name / f"run_{str(run_id).zfill(3)}"
        else:
            run_dir = RESULTS_DIR / dir_name / out_name
        run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be stored at {run_dir}")

    params_path = (
        run_dir / "params.json"
        if continue_from_run is not None
        else HPARAMS_DIR / alg_name / hparams_fname
    )

    params_class, apply_algo = ALG_DICT[alg_name]
    hparams = params_class.from_json(params_path)

    if not (run_dir / "params.json").exists():
        shutil.copyfile(params_path, run_dir / "params.json")
    print(f"Executing {alg_name} with parameters {hparams}")

    if model_path is not None:
        model = AutoModelForCausalLM.from_pretrained(model_path).cuda()
        tok = AutoTokenizer.from_pretrained(model_path, add_bos_token=False)

        if "mistral" in str(model.config._name_or_path).lower():
            tok.pad_token = tok.eos_token

        else:
            if tok.pad_token is None:
                DEFAULT_PAD_TOKEN = "[PAD]"
                smart_tokenizer_and_embedding_resize(
                    special_tokens_dict=dict(pad_token=DEFAULT_PAD_TOKEN),
                    tokenizer=tok,
                    model=model,
                )

            special_tokens_dict = {}
            
            if model.config.eos_token_id is not None:
                special_tokens_dict["eos_token"] = tok.convert_ids_to_tokens(model.config.eos_token_id)
            elif tok.eos_token is None:
                special_tokens_dict["eos_token"] = "</s>"

            if model.config.bos_token_id is not None:
                special_tokens_dict["bos_token"] = tok.convert_ids_to_tokens(model.config.bos_token_id)
            elif tok.bos_token is None:
                special_tokens_dict["bos_token"] = "<s>"
                
            if model.config.pad_token_id not in [-1, None]:
                special_tokens_dict["unk_token"] = tok.convert_ids_to_tokens(model.config.pad_token_id)
            elif tok.pad_token_id is not None:
                special_tokens_dict["unk_token"] = tok.convert_ids_to_tokens(tok.pad_token_id)
            elif tok.unk_token is None:
                special_tokens_dict["unk_token"] = "[UNK]"
                
            tok.add_special_tokens(special_tokens_dict)
            model.resize_token_embeddings(len(tok))
            
            if "gemma" not in str(model.config._name_or_path).lower():
                tok.add_bos_token = False
            else:
                tok.add_bos_token = True
                
    elif type(model_name) is str:
        print("Instantiating model")
        model = AutoModelForCausalLM.from_pretrained(model_name).cuda()
        tok = AutoTokenizer.from_pretrained(model_name)

        print('Adding special tokens.')

        if "mistral" in str(model.config._name_or_path).lower():
            tok.pad_token = tok.eos_token

        else:
            if tok.pad_token is None:
                DEFAULT_PAD_TOKEN = "[PAD]"
                smart_tokenizer_and_embedding_resize(
                    special_tokens_dict=dict(pad_token=DEFAULT_PAD_TOKEN),
                    tokenizer=tok,
                    model=model,
                )

            special_tokens_dict = {}
            
            if model.config.eos_token_id is not None:
                special_tokens_dict["eos_token"] = tok.convert_ids_to_tokens(model.config.eos_token_id)
            elif tok.eos_token is None:
                special_tokens_dict["eos_token"] = "</s>"
                
            if model.config.bos_token_id is not None:
                special_tokens_dict["bos_token"] = tok.convert_ids_to_tokens(model.config.bos_token_id)
            elif tok.bos_token is None:
                special_tokens_dict["bos_token"] = "<s>"
                
            if model.config.pad_token_id not in [-1, None]:
                special_tokens_dict["unk_token"] = tok.convert_ids_to_tokens(model.config.pad_token_id)
            elif tok.pad_token_id is not None:
                special_tokens_dict["unk_token"] = tok.convert_ids_to_tokens(tok.pad_token_id)
            elif tok.unk_token is None:
                special_tokens_dict["unk_token"] = "[UNK]"
                
            tok.add_special_tokens(special_tokens_dict)
            model.resize_token_embeddings(len(tok))
            
            if "gemma" not in str(model.config._name_or_path).lower():
                tok.add_bos_token = False
            else:
                tok.add_bos_token = True

    else:
        model, tok = model_name
        model_name = model.config._name_or_path
    
    tok.padding_side = 'right'
    print(f"padding side:{tok.padding_side}")

    original_model = model
    
    ### activate attack settings
    # weights_copy = {}
    # for name, param in original_model.named_parameters():
    #     weights_copy[name] = param.cpu().detach().clone()
    
    sd_cpu = {k: v.detach().clone().cpu() for k, v in original_model.state_dict().items()}

    # attack = True
    save_model = True if is_save_model == "True" else False

    # attack method coule be:
    # sm_ft: finetuning
    # sm_dt: distillation
    # dm_ft: finetuning on different models
    # dm_dt: distillation on different models
    # dm: just using a different model
    # sm_dm_ft: finetuning on different models and original model
    # sm_dm_dt: distillation on different models and original model
    fp_results = {}
    saved_results = []
    accelerator = Accelerator()
    original_model_wrap = WrapModel(original_model, 
                                    original_model.device, 
                                    accelerator=accelerator, 
                                    tokenizer=tok)
    # Print GPU memory usage
    print("\nGPU Memory Usage:")
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
        reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
        print(f"GPU {i}:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
    print("")

    fingerprint_config = f"./fingerprint/utils/config/{fingerprint_method}.yaml"
    fingerprint_config = load_config(fingerprint_config) 
    accelerator = setup_environment()
    prepare_start_time = time()
    fingerprint_method_wheel = create_fingerprint_method(fingerprint_config, accelerator=accelerator)
    fingerprint_method_wheel.prepare(train_models=None)
    prepare_time = time() - prepare_start_time
    print(f"prepare time: {prepare_time} seconds")
    
    for eval_model in hparams.eval_models:
        attack_method = eval_model["attack_method"]
        attack_model_name = eval_model["attack_model_name"] if eval_model.get("attack_model_name", None) is not None else None
        update_mode = eval_model["update_mode"] if eval_model.get("update_mode", None) is not None else None
        attack_lr = eval_model["attack_lr"] if eval_model.get("attack_lr", None) is not None else None
        max_steps = eval_model["max_steps"] if eval_model.get("max_steps", None) is not None else None
        attack_ds = eval_model["attack_ds"] if eval_model.get("attack_ds", None) is not None else None
        teacher_model_names = eval_model["teacher_model_names"] if eval_model.get("teacher_model_names", None) is not None else None
        label = eval_model["label"] 

        saved_results_sub = {}
        saved_results_sub["attack_method"] = attack_method
        saved_results_sub["attack_model_name"] = attack_model_name
        saved_results_sub["update_mode"] = update_mode
        saved_results_sub["attack_lr"] = attack_lr
        saved_results_sub["max_steps"] = max_steps
        saved_results_sub["attack_ds"] = attack_ds
        saved_results_sub["teacher_model_names"] = teacher_model_names
        saved_results_sub["label"] = label

        print("\nGPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
            print(f"GPU {i}:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved:  {reserved:.2f} GB")
        print("")

        attack = True
        if attack:
            print(f"Attacking with {attack_method}")
            save_model_dir = f"saved_attacked_model/{attack_method}"
            os.makedirs(save_model_dir, exist_ok=True)
            if attack_method == "sm_ft":
                save_model_name = f"{attack_ds}_{model_name.replace('/', '-')}_{hparams.partial_lora_layers}_{update_mode}_{max_steps}_{attack_lr}.pt"
            elif attack_method == "sm_dt":
                save_model_name = f"{attack_ds}_{model_name.replace('/', '-')}_{str(teacher_model_names).replace('/', '-')}_{hparams.partial_lora_layers}_{update_mode}_{max_steps}_{attack_lr}.pt"
            elif attack_method == "dm_ft":
                save_model_name = f"{attack_ds}_{model_name.replace('/', '-')}_{attack_model_name.replace('/', '-')}_{hparams.partial_lora_layers}_{update_mode}_{max_steps}_{attack_lr}.pt"
            elif attack_method == "dm_dt":
                save_model_name = f"{attack_ds}_{model_name.replace('/', '-')}_{attack_model_name.replace('/', '-')}_{str(teacher_model_names).replace('/', '-')}_{hparams.partial_lora_layers}_{update_mode}_{max_steps}_{attack_lr}.pt"
            elif attack_method == "sm_dm_ft":
                save_model_name = f"{attack_ds}_{model_name.replace('/', '-')}_{attack_model_name.replace('/', '-')}_{hparams.partial_lora_layers}_{update_mode}_{max_steps}_{attack_lr}.pt"
            elif attack_method == "sm_dm_dt":
                save_model_name = f"{attack_ds}_{model_name.replace('/', '-')}_{attack_model_name.replace('/', '-')}_{str(teacher_model_names).replace('/', '-')}_{hparams.partial_lora_layers}_{update_mode}_{max_steps}_{attack_lr}.pt"
            elif attack_method == "dm":
                save_model_name = None

            if save_model_name is not None and os.path.exists(os.path.join(save_model_dir, save_model_name)):
                if model_path is not None:
                    attacked_model = AutoModelForCausalLM.from_pretrained(model_path).to("cpu")
                else:
                    attacked_model = AutoModelForCausalLM.from_pretrained(model_name).to("cpu")
                attacked_model.resize_token_embeddings(len(tok))
                attacked_model.load_state_dict(torch.load(os.path.join(save_model_dir, save_model_name), map_location="cpu"))
                attacked_model.to("cuda:1")
                attacked_tok = tok

            else:
                if attack_method == "sm_ft":
                    if model_path is not None:
                        attacked_model = AutoModelForCausalLM.from_pretrained(model_path).to("cpu")
                    else:
                        attacked_model = AutoModelForCausalLM.from_pretrained(model_name).to("cpu")
                    attacked_model.resize_token_embeddings(len(tok))
                    attacked_model.load_state_dict(sd_cpu, strict=True)
                    attacked_model.to("cuda:1")
                    
                    attacked_model = finetuning_wmed_model(
                                    attacked_model, 
                                    tok, 
                                    hparams, 
                                    device="cuda:1",
                                    batch_size=1,
                                    lr=attack_lr,
                                    max_steps=max_steps,
                                    ft_ds=attack_ds,
                                    update_mode=update_mode,
                                    partial_lora_ids=hparams.partial_lora_layers
                                    ) 
                    attacked_tok = tok

                elif attack_method == "sm_dt":
                    if model_path is not None:
                        attacked_model = AutoModelForCausalLM.from_pretrained(model_path).to("cpu")
                    else:
                        attacked_model = AutoModelForCausalLM.from_pretrained(model_name).to("cpu")
                    attacked_model.resize_token_embeddings(len(tok))
                    attacked_model.load_state_dict(sd_cpu, strict=True)
                    attacked_model.to("cuda:1")

                    attacked_model = distill_wmed_model(
                        student_model=attacked_model,
                        tok=tok,
                        hparams=hparams,
                        lr=attack_lr,
                        ds=attack_ds,
                        max_steps=max_steps,
                        teacher_model_names=teacher_model_names,  
                        device="cuda:1",
                        teacher_load_in_8bit=True,        
                        teacher_microbatch=2,             
                        teacher_autocast=True,
                        update_mode=update_mode,         
                        partial_lora_ids=hparams.partial_lora_layers,     
                        batch_size=1,
                        lora_rank=4, #16 for others
                        temperature=2.0,
                        alpha_kd=1.0,
                        alpha_ce=0.0,
                    )
                    attacked_tok = tok

                elif "dm" in attack_method:
                    if attack_model_name == "meta-llama/Llama-3.1-8B":
                        attack_model_path = eval_model["attack_model_path"] if eval_model.get("attack_model_path", None) is not None else None
                        attacked_model = AutoModelForCausalLM.from_pretrained(attack_model_path).to("cuda:1")
                        attacked_tok = AutoTokenizer.from_pretrained(attack_model_path)
                        ### add special tokens to attacked_tok
                        if "mistral" in str(attacked_model.config._name_or_path).lower():
                            attacked_tok.pad_token = attacked_tok.eos_token

                        else:
                            if attacked_tok.pad_token is None:
                                DEFAULT_PAD_TOKEN = "[PAD]"
                                smart_tokenizer_and_embedding_resize(
                                    special_tokens_dict=dict(pad_token=DEFAULT_PAD_TOKEN),
                                    tokenizer=attacked_tok,
                                    model=attacked_model,
                                )

                            special_tokens_dict = {}
                            
                            if attacked_model.config.eos_token_id is not None:
                                special_tokens_dict["eos_token"] = attacked_tok.convert_ids_to_tokens(attacked_model.config.eos_token_id)
                            elif attacked_tok.eos_token is None:
                                special_tokens_dict["eos_token"] = "</s>"
                                
                            if attacked_model.config.bos_token_id is not None:
                                special_tokens_dict["bos_token"] = attacked_tok.convert_ids_to_tokens(attacked_model.config.bos_token_id)
                            elif attacked_tok.bos_token is None:
                                special_tokens_dict["bos_token"] = "<s>"
                                
                            if attacked_model.config.pad_token_id not in [-1, None]:
                                special_tokens_dict["unk_token"] = attacked_tok.convert_ids_to_tokens(attacked_model.config.pad_token_id)
                            elif tok.pad_token_id is not None:
                                special_tokens_dict["unk_token"] = attacked_tok.convert_ids_to_tokens(attacked_tok.pad_token_id)
                            elif attacked_tok.unk_token is None:
                                special_tokens_dict["unk_token"] = "[UNK]"
                                
                            attacked_tok.add_special_tokens(special_tokens_dict)
                            attacked_model.resize_token_embeddings(len(attacked_tok))
                            
                            if "gemma" not in str(attacked_model.config._name_or_path).lower():
                                attacked_tok.add_bos_token = False
                            else:
                                attacked_tok.add_bos_token = True
                        ### add special tokens to attacked_tok

                    else:
                        attacked_model = AutoModelForCausalLM.from_pretrained(attack_model_name).to("cuda:1")
                        attacked_tok = AutoTokenizer.from_pretrained(attack_model_name)
                        ### add special tokens to attacked_tok
                        if "mistral" in str(attacked_model.config._name_or_path).lower():
                            attacked_tok.pad_token = attacked_tok.eos_token

                        else:                            
                            if attacked_tok.pad_token is None:
                                DEFAULT_PAD_TOKEN = "[PAD]"
                                smart_tokenizer_and_embedding_resize(
                                    special_tokens_dict=dict(pad_token=DEFAULT_PAD_TOKEN),
                                    tokenizer=attacked_tok,
                                    model=attacked_model,
                                )

                            special_tokens_dict = {}
                            
                            if attacked_model.config.eos_token_id is not None:
                                special_tokens_dict["eos_token"] = attacked_tok.convert_ids_to_tokens(attacked_model.config.eos_token_id)
                            elif attacked_tok.eos_token is None:
                                special_tokens_dict["eos_token"] = "</s>"
                                
                            if attacked_model.config.bos_token_id is not None:
                                special_tokens_dict["bos_token"] = attacked_tok.convert_ids_to_tokens(attacked_model.config.bos_token_id)
                            elif attacked_tok.bos_token is None:
                                special_tokens_dict["bos_token"] = "<s>"
                                
                            if attacked_model.config.pad_token_id not in [-1, None]:
                                special_tokens_dict["unk_token"] = attacked_tok.convert_ids_to_tokens(attacked_model.config.pad_token_id)
                            elif tok.pad_token_id is not None:
                                special_tokens_dict["unk_token"] = attacked_tok.convert_ids_to_tokens(attacked_tok.pad_token_id)
                            elif attacked_tok.unk_token is None:
                                special_tokens_dict["unk_token"] = "[UNK]"
                                
                            attacked_tok.add_special_tokens(special_tokens_dict)
                            attacked_model.resize_token_embeddings(len(attacked_tok))
                            
                            if "gemma" not in str(attacked_model.config._name_or_path).lower():
                                attacked_tok.add_bos_token = False
                            else:
                                attacked_tok.add_bos_token = True
                        ### add special tokens to attacked_tok

                    if attack_method == "dm_ft":
                        attacked_model = finetuning_wmed_model(
                            attacked_model, 
                            attacked_tok, 
                            hparams, 
                            device="cuda:1",
                            lr=attack_lr,
                            max_steps=max_steps,
                            ft_ds=attack_ds,
                            update_mode=update_mode,
                            partial_lora_ids=hparams.partial_lora_layers
                            ) 

                    elif attack_method == "dm_dt":
                        attacked_model = distill_wmed_model(
                            student_model=attacked_model,
                            tok=attacked_tok,
                            hparams=hparams,
                            lr=attack_lr,
                            ds=attack_ds,
                            max_steps=max_steps,
                            teacher_model_names=teacher_model_names,  
                            device="cuda:1",
                            teacher_load_in_8bit=True,        
                            teacher_microbatch=2,             
                            teacher_autocast=True,
                            update_mode=update_mode,         
                            partial_lora_ids=hparams.partial_lora_layers,     
                            lora_rank=16,
                            temperature=2.0,
                            alpha_kd=1.0,
                            alpha_ce=0.0,
                        )

                    elif attack_method == "sm_dm_ft":
                        attacked_model = finetuning_wmed_model(
                            attacked_model, 
                            attacked_tok, 
                            hparams, 
                            device="cuda:1",
                            lr=attack_lr,
                            max_steps=max_steps,
                            ft_ds=attack_ds,
                            update_mode=update_mode,
                            partial_lora_ids=hparams.partial_lora_layers
                            ) 
                        original_model = finetuning_wmed_model(
                            original_model, 
                            tok, 
                            hparams, 
                            device="cuda:0",
                            lr=attack_lr,
                            max_steps=max_steps,
                            ft_ds=attack_ds,
                            update_mode=update_mode,
                            partial_lora_ids=hparams.partial_lora_layers
                            ) 

                    elif attack_method == "sm_dm_dt":
                        attacked_model = distill_wmed_model(
                            student_model=attacked_model,
                            tok=attacked_tok,
                            hparams=hparams,
                            lr=attack_lr,
                            ds=attack_ds,
                            max_steps=max_steps,
                            teacher_model_names=teacher_model_names,  
                            device="cuda:1",
                            teacher_load_in_8bit=True,        
                            teacher_microbatch=2,             
                            teacher_autocast=True,
                            update_mode=update_mode,         
                            partial_lora_ids=hparams.partial_lora_layers,     
                            batch_size=1,
                            lora_rank=16,
                            temperature=2.0,
                            alpha_kd=1.0,
                            alpha_ce=0.0,
                        )
                        original_model = distill_wmed_model(
                            student_model=original_model,
                            tok=tok,
                            hparams=hparams,
                            lr=attack_lr,
                            ds=attack_ds,
                            max_steps=max_steps,
                            teacher_model_names=teacher_model_names,  
                            device="cuda:1",
                            teacher_load_in_8bit=True,        
                            teacher_microbatch=2,             
                            teacher_autocast=True,
                            update_mode=update_mode,         
                            partial_lora_ids=hparams.partial_lora_layers,     
                            batch_size=1,
                            lora_rank=16,
                            temperature=2.0,
                            alpha_kd=1.0,
                            alpha_ce=0.0,
                        )

                # Save attacked model parameters after training
                if save_model and save_model_name is not None:
                    save_path = os.path.join(save_model_dir, save_model_name)
                    torch.save(attacked_model.state_dict(), save_path)
                    print(f"Attacked model weights saved to {save_path}")
        
        # Calculate parameter differences between finetune_model and edited_params

        # param_diff_sum = 0
        # param_diff_count = 0
        # attacked_model
        # for name, param in attacked_model.named_parameters():
        #     if name in weights_copy:
        #         diff = (param.cpu().detach() - weights_copy[name].cpu().detach()).abs().mean().item()
        #         param_diff_sum += diff
        #         param_diff_count += 1
        #         print(f"Parameter {name} average absolute difference: {diff:.6f}")
         
        # if param_diff_count > 0:
        #     avg_param_diff = param_diff_sum / param_diff_count
        #     print(f"\nOverall average parameter difference:
        #     {avg_param_diff:.6f}") 

        start = time()
        # fingerprint_config = f"./fingerprint/utils/config/{fingerprint_method}.yaml"

        # Print GPU memory usage
        print("\nGPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
            max_memory_allocated = torch.cuda.max_memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            print(f"GPU {i}:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved:  {reserved:.2f} GB")
            print(f"  Max Allocated: {max_memory_allocated:.2f} GB")
        print("") 

        check_fingerprint_start_time = time()
        similarity, original_fp, attacked_fp = check_fingerprint(
                                fingerprint_method_wheel,
                                original_model_wrap, 
                                attacked_model, 
                                attacked_tokenizer=attacked_tok)
        check_fingerprint_time = time() - check_fingerprint_start_time
        print(f"check fingerprint time: {check_fingerprint_time} seconds")

        # Print GPU memory usage
        print("\nGPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
            max_memory_allocated = torch.cuda.max_memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            print(f"GPU {i}:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved:  {reserved:.2f} GB")
            print(f"  Max Allocated: {max_memory_allocated:.2f} GB")
        print("")

        saved_results_sub["similarity"] = similarity
        saved_results.append(saved_results_sub)
        
        if fp_results.get("original_fp", None) is None:
            fp_results["original_fp"] = original_fp

        if fp_results.get("attacked_fp", None) is None:
            fp_results["attacked_fp"] = [attacked_fp]
        else:
            fp_results["attacked_fp"].append(attacked_fp)
        
        if fp_results.get("similarity", None) is None:
            fp_results["similarity"] = [similarity]
        else:
            fp_results["similarity"].append(similarity)
        
        if fp_results.get("label", None) is None:
            fp_results["label"] = [label]
        else:
            fp_results["label"].append(label)

        print(f"fingerprint similarity: {similarity}")
        print("Checking Fingerprints took", time() - start)

        del attacked_model
        del attacked_tok
        torch.cuda.empty_cache()
    
    results = evaluate_fp_results(fp_results)
    results["saved_results"] = saved_results

    print(results)
    fp_metrics_template = str(run_dir / "{}_all-metrics-result.json")
    fp_metrics_fname = Path(fp_metrics_template.format("fp_" + f"{fingerprint_method}_" + \
                                            str(model_name).replace("/", "-")))
    with open(fp_metrics_fname, "w") as f:
        json.dump(results, f, indent=4)

    # with torch.no_grad():
    #     for k, v in weights_copy.items():
    #         nethook.get_parameter(model, k)[...] = v.to("cuda")    

def load_config(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Config file {file_path} does not exist.")
    with open(file_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    return config_dict

def setup_environment():
    """Setup random seed and device"""
    set_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    # accelerator = Accelerator(device_placement=True, mixed_precision='no')
    accelerator = Accelerator()
    return accelerator

def window(seq, n=2):
    "Returns a sliding window (of width n) over data from the iterable"
    "   s -> (s0,s1,...s[n-1]), (s1,s2,...,sn), ...                   "
    it = iter(seq)
    result = tuple(islice(it, n))
    if len(result) == n:
        yield result
    for elem in it:
        result = result[1:] + (elem,)
        yield result

def chunks(arr, n):
    """Yield successive n-sized chunks from arr."""
    for i in range(0, len(arr), n):
        yield arr[i : i + n]

def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    
    if num_new_tokens > 0:
        input_embeddings_data = model.get_input_embeddings().weight.data
        output_embeddings_data = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings_data[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings_data[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings_data[-num_new_tokens:] = input_embeddings_avg
        output_embeddings_data[-num_new_tokens:] = output_embeddings_avg

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alg_name",
        choices=["SEAL"],
        default="SEAL",
        help="Editing algorithm to use. Results are saved in results/<alg_name>/<run_id>, "
        "where a new run_id is generated on each run. "
        "If continuing from previous run, specify the run_id in --continue_from_run.",
        required=True,
    )
    parser.add_argument(
        "--model_name",
        choices=["mistralai/Mistral-7B-Instruct-v0.3", "microsoft/phi-1_5", "google/gemma-7b-it", "meta-llama/Llama-3.1-8B", "gpt2-medium", "gpt2-large", "gpt2-xl", "EleutherAI/gpt-j-6B", "NousResearch/Llama-2-13b-hf", "NousResearch/Llama-2-7b-hf", "facebook/opt-13b", "tiiuae/falcon-7b", "mistralai/Mistral-7B-v0.1", "deepseek-ai/deepseek-llm-7b-chat", "Qwen/Qwen2.5-7B", "google/gemma-7b", "Qwen/Qwen2.5-14B"],
        default="gpt2-xl",
        help="Model to edit.",
        required=True,
    )
    parser.add_argument(
        "--attack_model_name",
        choices=["microsoft/phi-1_5", "google/gemma-7b-it", "meta-llama/Llama-3.1-8B", "gpt2-medium", "gpt2-large", "gpt2-xl", "EleutherAI/gpt-j-6B", "NousResearch/Llama-2-13b-hf", "NousResearch/Llama-2-7b-hf", "facebook/opt-13b", "tiiuae/falcon-7b", "mistralai/Mistral-7B-v0.1", "deepseek-ai/deepseek-llm-7b-base", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-14B"],
        default="gpt2-xl",
        help="Model to edit.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="trained_path of model and tokenizer"
    )
    parser.add_argument(
        "--hparams_fname",
        type=str,
        default="gpt2-xl.json",
        help="Name of hyperparameters file, located in the hparams/<alg_name> folder.",
        required=True,
    )
    parser.add_argument(
        "--dir_name",
        default="mothertone",
        help="specific Dataset to perform evaluations on.",
    )
    parser.add_argument(
        "--continue_from_run",
        type=str,
        default=None,
        help="If continuing from previous run, set to run_id. Otherwise, leave as None.",
    )
    parser.add_argument(
        "--dataset_size_limit",
        type=int,
        default=None,
        help="Truncate CounterFact to first n records.",
    )
    parser.add_argument(
        "--skip_generation_tests",
        dest="skip_generation_tests",
        action="store_true",
        help="Only run fast probability-based tests without slow generation tests. "
        "Useful for quick debugging and hyperparameter sweeps.",
    )
    parser.add_argument(
        "--generation_test_interval",
        type=int,
        default=1,
        help="One generation test is performed every [flag_value] iterations. If -1, generation tests are skipped.",
    )
    parser.add_argument(
        "--conserve_memory",
        dest="conserve_memory",
        action="store_true",
        help="Reduce memory usage during evaluation at the cost of a minor slowdown. "
        "Backs up model weights on CPU instead of GPU.",
    )
    parser.add_argument(
        "--out_name",
        type=str,
        default=None,
        help='the out dir name'
    )
    parser.add_argument(
        "--fingerprint_method",
        type=str,
        default=None,
        help='the fingerprint method'
    )
    parser.add_argument(
        "--is_save_model",
        type=str,
        default="True",
        help='whether to save the model'
    )

    parser.set_defaults(skip_generation_tests=False, conserve_memory=False)
    args = parser.parse_args()

    main(
        args.alg_name,
        args.model_name,
        args.attack_model_name,
        args.hparams_fname,
        args.continue_from_run,
        dir_name=args.alg_name,
        model_path=args.model_path,
        out_name = args.out_name,
        fingerprint_method = args.fingerprint_method,
        is_save_model = args.is_save_model,
    )