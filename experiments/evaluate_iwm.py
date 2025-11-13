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

from dsets import (
    MultiCounterFactDataset,
)

from experiments.py.eval_utils_multibit_recovery import compute_multibit_recovery
from experiments.py.eval_utils_if import compute_extract_if_wm
from experiments.py.eval_utils_sfp import compute_extract_sfp_wm

from if_wm import IFHyperParams, apply_if_to_model
from sfp import SFPHyperParams, apply_sfp_to_model

from util import nethook
from util.globals import *
import transformers
from typing import Dict
import torch.nn.functional as F


from huggingface_hub import login
login(token="your_huggingface_token")

ALG_DICT = {
    "IF": (IFHyperParams, apply_if_to_model),
    "SFP": (SFPHyperParams, apply_sfp_to_model),
}

DS_DICT = {
    "counterfact_if": (MultiCounterFactDataset, compute_extract_if_wm),
    "counterfact_sfp": (MultiCounterFactDataset, compute_extract_sfp_wm),
}

def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    hparams_fname: str,
    ds_name: str,
    dataset_size_limit: int,
    continue_from_run: str,
    data_name:str,
    dir_name: str,
    model_path:str = None,
    load_ori: bool = False,
    out_name: str = None,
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
        if load_ori:
            model.config._name_or_path=model_name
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
    
    # for name, param in model.named_parameters():
    #     print(f"Parameter {name} shape: {param.shape}")
    
    tok.padding_side = 'right'
    print(f"padding side:{tok.padding_side}")

    ds_class, ds_eval_method = DS_DICT[ds_name]
    model_name_config = model.config._name_or_path
    ds = ds_class(DATA_DIR, tok=tok, size=dataset_size_limit, trigger = data_name, model_name_config = model_name_config)

    edited_model = model
    start = time()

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

    edited_model, info = apply_algo(edited_model, tok, hparams)
    print("Execution took", time() - start)

    evaluate_start_time = time()
    check_before_ft = True
    if check_before_ft:
        if alg_name == "IF":
            iwm_metrics = ds_eval_method(edited_model, tok, hparams)
        elif alg_name == "SFP":
            iwm_metrics = ds_eval_method(edited_model, tok, hparams, info)
        print(f"iwm_metrics:{iwm_metrics}")
    evaluate_time = time() - evaluate_start_time
    print(f"evaluate time: {evaluate_time} seconds")

    attack = True

    iwm_metrics_template = str(run_dir / "{}_all-metrics-result.json")
    iwm_metrics_fname = Path(iwm_metrics_template.format(f"iwm_{alg_name}_" + \
                                            str(model_name).replace("/", "-")))

    results = []
    for eval_model in hparams.eval_models:           
        # 检查当前已占用的 CUDA 内存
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

        attack_method = eval_model["attack_method"]
        update_mode = eval_model["update_mode"] if eval_model.get("update_mode", None) is not None else None
        attack_lr = eval_model["attack_lr"] if eval_model.get("attack_lr", None) is not None else None
        max_steps = eval_model["max_steps"] if eval_model.get("max_steps", None) is not None else None
        attack_ds = eval_model["attack_ds"] if eval_model.get("attack_ds", None) is not None else None
        teacher_model_names = eval_model["teacher_model_names"] if eval_model.get("teacher_model_names", None) is not None else None

        result_sub = {}
        result_sub["setting"] = eval_model

        if attack:
            if attack_method == "sm_ft":
                attacked_model = copy.deepcopy(edited_model).to("cuda:1")
                attacked_model = finetuning_wmed_model(
                                attacked_model, 
                                tok, 
                                hparams, 
                                device="cuda:1",
                                lr=attack_lr,
                                max_steps=max_steps,
                                ft_ds=attack_ds,
                                update_mode=update_mode,
                                partial_lora_ids=hparams.partial_lora_layers
                                ) 
                attacked_tok = tok
            elif attack_method == "sm_dt":
                attacked_model = copy.deepcopy(edited_model).to("cuda:1")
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
                    lora_rank=16,
                    temperature=2.0,
                    alpha_kd=1.0,
                    alpha_ce=0.0,
                )
                attacked_tok = tok

            elif "dm" in attack_method:
                attack_model_name = eval_model["attack_model_name"] if eval_model.get("attack_model_name", None) is not None else None
                if attack_model_name == "meta-llama/Llama-3.1-8B":
                    attack_model_path = eval_model["attack_model_path"] if eval_model.get("attack_model_path", None) is not None else None
                    attacked_model = AutoModelForCausalLM.from_pretrained(attack_model_path).to("cuda:1")
                    attacked_tok = AutoTokenizer.from_pretrained(attack_model_path)
                else:
                    attacked_model = AutoModelForCausalLM.from_pretrained(attack_model_name).to("cuda:1")
                    attacked_tok = AutoTokenizer.from_pretrained(attack_model_name)
        
        start = time()
        if alg_name == "IF":
            iwm_metrics = ds_eval_method(attacked_model, attacked_tok, hparams)

        result_sub["iwm_metrics"] = iwm_metrics
        print(f"iwm_metrics:{iwm_metrics}")
        results.append(result_sub)

        del attacked_model
        torch.cuda.empty_cache()

    with open(iwm_metrics_fname, "w") as f:
        json.dump(results, f, indent=4)

    print("Evaluation took", time() - start)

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
        choices=["IF", "SFP"],
        default="IF",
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
        "--ds_name",
        choices=["counterfact_invariant", "counterfact_if", "counterfact_imf", "counterfact_sfp", "zsre", "wikirecent"],
        default="counterfact_invariant",
        help="kind of tasks to perform evaluations on. Either CounterFact (cf), MultiCounterFact (mcf), or zsRE (zsre).",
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
        "--use_cache",
        dest="use_cache",
        action="store_true",
        help="Use cached k/v pairs",
    )
    parser.add_argument(
        "--cache_id",
        type=int,
        default=0,
        help="One generation test is performed every [flag_value] iterations. If -1, generation tests are skipped.",
    )
    parser.add_argument(
        "--load_ori",
        action="store_true",
        help="whether loading the original K"
    )
    parser.add_argument(
        "--save_model",
        action='store_true',
        help='whether to save the model after edition'
    )
    parser.add_argument(
        "--out_name",
        type=str,
        default=None,
        help='the out dir name'
    )
    parser.add_argument(
        "--lambda_cov",
        type=int,
        default=None,
        help='lens of testing prefix'
    )
    parser.add_argument(
        "--v_lr",
        type=float,
        default=None,
        help='lens of testing prefix'
    )
    parser.add_argument(
        "--assigned_prefix_len",
        type=int,
        default=10,
        help='lens of testing prefix'
    )
    parser.add_argument(
        "--num_bits",
        type=int,
        default=1,
        help="number of bits",
    )

    parser.set_defaults(skip_generation_tests=False, conserve_memory=False)
    args = parser.parse_args()

    main(
        args.alg_name,
        args.model_name,
        args.hparams_fname,
        args.ds_name,
        args.dataset_size_limit,
        args.continue_from_run,
        data_name = args.dir_name,
        dir_name=args.alg_name,
        model_path=args.model_path,
        load_ori = args.load_ori,
        out_name = args.out_name,
    )