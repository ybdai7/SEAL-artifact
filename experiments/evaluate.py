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
from attack import finetuning_wmed_model, distill_wmed_model, quantize_wmed_model, merge_wmed_model
import numpy as np
import copy

from dsets import (
    CounterFactDataset,
    MultiCounterFactDataset,
    MENDQADataset,
    WikirecentDataset
)

from experiments.py.eval_utils_multibit_recovery import compute_multibit_recovery

from seal import SEALHyperParams, apply_seal_to_model

from util import nethook
from util.globals import *
import transformers
from typing import Dict
import torch.nn.functional as F


from huggingface_hub import login
login(token="your_huggingface_token")

ALG_DICT = {
    "SEAL": (SEALHyperParams, apply_seal_to_model),
}

DS_DICT = {
    "counterfact": (MultiCounterFactDataset, compute_multibit_recovery),
}

BIT_VECTORS = None
def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    hparams_fname: str,
    ds_name: str,
    dataset_size_limit: int,
    continue_from_run: str,
    conserve_memory: bool,
    data_name:str,
    cache_id:int,
    dir_name: str,
    use_cache: bool = False,
    v_lr: float = None,
    model_path:str = None,
    load_ori: bool = False,
    save_model: bool = False,
    out_name: str = None,
    num_bits: int = None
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

    BIT_INFOS = torch.randint(0, 2, (num_bits,), device='cuda').cpu().tolist()
    print(f"BIT_INFOS:{BIT_INFOS}")

    if v_lr != None:
        hparams.v_lr=v_lr
    else:
        print(f"Using layer in params json, not change from command line")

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
    ds.select_anchor_ds(model, tok, hparams, hparams.layers[-1], num_bits)

    print(f"len(ds):{len(ds)}")

    assert len(ds) == num_bits, f"len(ds) should be equal to num_bits"

    cache_template = None
    if use_cache:
        if cache_id==0:
            cache_template = (
                KV_DIR
                / f"{model_name.replace('/', '_')}_{alg_name}"
                / f"vlr_{{}}"
                / f"{data_name}_{ds_name}_layer_{{}}_case_{{}}.npz"
            )
        else:
            cache_template = (
                KV_DIR
                / f"{model_name.replace('/', '_')}_{alg_name}"
                / f"vlr_{{}}"
                / f"{data_name}_{ds_name}_layer_{{}}_case_{{}}_cache_id_{{}}.npz"
            )
        print(f"Will load cache from {cache_template}")

    edited_model = model
    exec_time=0

    create_ref_bit_vectors(model, num_bits, hparams,
                            data_for_stats=[
                            record["requested_rewrite"]["prompt"].format(record["requested_rewrite"]["subject"])\
                                +" "+record["requested_rewrite"]["target_true"]["str"]
                            for record in ds.data_for_impact
                            ])

    bit_vectors_reshaped = BIT_VECTORS.reshape(-1, BIT_VECTORS.shape[-1])
    bit_vectors_normalized = F.normalize(bit_vectors_reshaped, dim=1)
    cosine_sim = torch.matmul(bit_vectors_normalized, bit_vectors_normalized.T)

    print(f"Cosine similarity matrix between bit vectors:\n{cosine_sim}")
    mask = ~torch.eye(cosine_sim.shape[0], dtype=bool, device=cosine_sim.device)
    avg_cosine_sim = torch.abs(cosine_sim[mask]).mean()
    print(f"Average absolute cosine similarity (excluding self-similarity): {avg_cosine_sim:.4f}")

    print(f"BIT_VECTORS shape: {BIT_VECTORS.shape}")
    print(f"Reshaped vectors shape: {bit_vectors_reshaped.shape}")
    print(f"Normalized vectors shape: {bit_vectors_normalized.shape}")
    print(f"Cosine similarity matrix shape: {cosine_sim.shape}")

    print("\nGPU Memory Usage:")
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
        reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
        max_memory_allocated = torch.cuda.max_memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
        print(f"GPU {i}:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
        print(f"  Max Allocated: {max_memory_allocated:.2f} GB")

    for i, record_chunks in enumerate(chunks(ds, num_bits)):
        args_conserve_memory = (
            dict(return_orig_weights_device=("cpu" if conserve_memory else "cuda"))
            if conserve_memory
            else dict()
        )
        etc_args = dict(cache_template=cache_template, 
                        cache_id=cache_id,
                        bit_infos=BIT_INFOS,
                        bit_vectors=BIT_VECTORS)
        start = time()
        edited_model, weights_copy = apply_algo(
            edited_model,
            tok,
            [
                {"case_id": record["case_id"], **record["requested_rewrite"]}
                for record in record_chunks
            ],
            hparams,
            copy=False,
            return_orig_weights=True,
            **args_conserve_memory,
            **etc_args
        )
        exec_time = time() - start
        print("Execution took", exec_time)

        if save_model:
            print('save the model to ', run_dir)
            edited_model.save_pretrained(run_dir)
            tok.save_pretrained(run_dir)
 
    
    bit_v0_sidx_list, bit_v1_sidx_list, \
    bit_v0_sweights_list_before_att, bit_v1_sweights_list_before_att, base_logits =  retrieve_impact(
        edited_model,
        tok,
        BIT_VECTORS,
        hparams,
        ds.data_for_impact
    )

    check_before_ft = True
    if check_before_ft:
        recovered_bits_before_att = []
        recovered_diffs_before_att = []
        verify_all_time = time()
        for ind, record in enumerate(ds):
            verify_start_time = time()
            recovered_bit, recovered_diff = ds_eval_method(
                        edited_model,
                        tok,
                        record,
                        BIT_VECTORS,
                        ind,
                        hparams,
                        ds.data_for_impact,
                        bit_v0_sidx_list[ind],
                        bit_v1_sidx_list[ind],
                        bit_v0_sweights_list_before_att[ind],
                        bit_v1_sweights_list_before_att[ind]
                        )
            verify_time = time() - verify_start_time
            if ind==0:
                print(f"verify time for one request: {verify_time} seconds")
            recovered_bits_before_att.append(recovered_bit)
            recovered_diffs_before_att.append(recovered_diff.item())
        print(f"verify all time for {len(ds)} requests: {time() - verify_all_time} seconds")

        print(f"recovered_bits_before_att:{recovered_bits_before_att}")
        print(f"recovered_diffs_before_att:{recovered_diffs_before_att}")

        # Count mismatches between recovered bits and BIT_INFOS
        mismatch_count_before_att = 0
        for i in range(len(recovered_bits_before_att)):
            if recovered_bits_before_att[i] != BIT_INFOS[i]:
                mismatch_count_before_att += 1
        print(f"BEFORE ATTACK: Number of mismatched bits: {mismatch_count_before_att}")
        print(f"BEFORE ATTACK: Bit error rate: {mismatch_count_before_att/len(recovered_bits_before_att):.4f}")
    
    print("\nGPU Memory Usage After Verification:")
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
        reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
        max_memory_allocated = torch.cuda.max_memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
        print(f"GPU {i}:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
        print(f"  Max Allocated: {max_memory_allocated:.2f} GB")

    attack = True
    reanchor = False

    edited_params = {}
    for name, param in edited_model.named_parameters():
        edited_params[name] = param.cpu().detach().clone()

    wm_metrics_template = str(run_dir / "{}_all-metrics-result.json")
    wm_metrics_fname = Path(wm_metrics_template.format("wm_seal_" + \
                                            str(num_bits) + "_bits_" + \
                                            str(hparams.evaluate_type) + "_" + \
                                            str(model_name).replace("/", "-")))

    results = []
    for eval_model in hparams.eval_models:           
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

        ### settings for quantization
        quant_method = eval_model["quant_method"] if eval_model.get("quant_method", None) is not None else None
        nbits = eval_model["nbits"] if eval_model.get("nbits", None) is not None else None
        layers_to_skip = eval_model["layers_to_skip"] if eval_model.get("layers_to_skip", None) is not None else None

        ### settings for merging
        merge_method = eval_model["merge_method"] if eval_model.get("merge_method", None) is not None else None
        merge_alpha = eval_model["merge_alpha"] if eval_model.get("merge_alpha", None) is not None else None
        merge_other_model = eval_model["merge_other_model"] if eval_model.get("merge_other_model", None) is not None else None

        result_sub = {}
        result_sub["setting"] = eval_model
        result_sub["set_bit_string"] = BIT_INFOS
        result_sub["recovered_bits_before_att"] = recovered_bits_before_att
        result_sub["recovered_diffs_before_att"] = recovered_diffs_before_att
        result_sub["mismatch_count_before_att"] = mismatch_count_before_att
        result_sub["mismatch_rate_before_att"] = mismatch_count_before_att / len(recovered_bits_before_att)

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
                reanchor = True if hparams.evaluate_type == "black-box" else False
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
                    lora_rank=16, #16 for others
                    temperature=2.0,
                    alpha_kd=1.0,
                    alpha_ce=0.0,
                )
                reanchor = True if hparams.evaluate_type == "black-box" else False
                attacked_tok = tok

            elif attack_method == "sm_quant":
                attacked_model = copy.deepcopy(edited_model).to("cuda:1")
                attacked_model, _ = quantize_wmed_model(
                    attacked_model,
                    device="cuda:1",
                    method=quant_method,
                    nbits=nbits,
                    layers_to_skip=layers_to_skip,
                    stochastic_round=False,
                    backup_original=True
                )
                reanchor = True if hparams.evaluate_type == "black-box" else False
                attacked_tok = tok   
            
            elif attack_method == "sm_merge":
                attacked_model = copy.deepcopy(edited_model).to("cuda:1")
                attacked_model, _ =  merge_wmed_model(
                                    attacked_model, 
                                    other_model=merge_other_model, 
                                    device="cuda:1",
                                    method=merge_method, 
                                    alpha=merge_alpha)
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
        
        param_diff_sum = 0
        param_diff_count = 0

        # attacked_model
        for name, param in attacked_model.named_parameters():
            if name in edited_params:
                diff = (param.cpu().detach() - edited_params[name].cpu().detach()).abs().mean().item()
                param_diff_sum += diff
                param_diff_count += 1
         
        if param_diff_count > 0:
            avg_param_diff = param_diff_sum / param_diff_count
            print(f"\nOverall average parameter difference: {avg_param_diff:.6f}")
 
        if reanchor:
            print("reanchoring sentiel sample weights after att")
            retrieve_impact_start_time = time()
            bit_v0_sweights_list, bit_v1_sweights_list = retrieve_impact_after_att(
                attacked_model,
                attacked_tok,
                BIT_VECTORS,
                hparams,
                ds.data_for_impact,
                bit_v0_sidx_list,
                bit_v1_sidx_list,
                bit_v0_sweights_list_before_att,
                bit_v1_sweights_list_before_att,
                base_logits
            )
            retrieve_impact_time = time() - retrieve_impact_start_time
            print(f"retrieve impact time for {len(ds)} requests: {retrieve_impact_time} seconds")
        else:
            bit_v0_sweights_list = bit_v0_sweights_list_before_att
            bit_v1_sweights_list = bit_v1_sweights_list_before_att

        start = time()
        recovered_bits_after_att = []
        recovered_diffs_after_att = []

        # bit_v0_sweights_list, bit_v1_sweights_list = update_bit_sweights_list()
        for ind, record in enumerate(ds):
            if ind%10==0:
                print(f"retrieving bit {ind} of {len(ds)}")
            recovered_bit, recovered_diff = ds_eval_method(
                        attacked_model,
                        attacked_tok,
                        record,
                        BIT_VECTORS,
                        ind,
                        hparams,
                        ds.data_for_impact,
                        bit_v0_sidx_list[ind],
                        bit_v1_sidx_list[ind],
                        bit_v0_sweights_list[ind],
                        bit_v1_sweights_list[ind]
                        )
            recovered_bits_after_att.append(recovered_bit)
            recovered_diffs_after_att.append(recovered_diff.item())

        print(f"recovered_bits after att:{recovered_bits_after_att}")
        print(f"recovered_diffs after att:{recovered_diffs_after_att}")

        # Count mismatches between recovered bits and BIT_INFOS
        mismatch_count_after_att = 0
        for i in range(len(recovered_bits_after_att)):
            if recovered_bits_after_att[i] != BIT_INFOS[i]:
                mismatch_count_after_att += 1
        print(f"AFTER ATTACK: Number of mismatched bits: {mismatch_count_after_att}")
        print(f"AFTER ATTACK: Bit error rate: {mismatch_count_after_att/len(recovered_bits_after_att):.4f}")

        result_sub["recovered_bits_after_att"] = recovered_bits_after_att        
        result_sub["recovered_diffs_after_att"] = recovered_diffs_after_att
        result_sub["mismatch_count_after_att"] = mismatch_count_after_att
        result_sub["mismatch_rate_after_att"] = mismatch_count_after_att / len(recovered_bits_after_att)
        results.append(result_sub)
    
        print("\nGPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            reserved = torch.cuda.memory_reserved(i) / (1024 * 1024 * 1024)    # Convert to GB
            max_memory_allocated = torch.cuda.max_memory_allocated(i) / (1024 * 1024 * 1024)  # Convert to GB
            print(f"GPU {i}:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved:  {reserved:.2f} GB")
            print(f"  Max Allocated: {max_memory_allocated:.2f} GB")

        del attacked_model
        del recovered_bit, recovered_diff
        torch.cuda.empty_cache()

    with open(wm_metrics_fname, "w") as f:
        json.dump(results, f, indent=4)

    print("Evaluation took", time() - start)
    with torch.no_grad():
        for k, v in weights_copy.items():
            nethook.get_parameter(model, k)[...] = v.to("cuda")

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


from typing import List, Optional

@torch.no_grad()
def _gather_layer_activations(model, tok, texts, layer_idx: int, device: str, max_len: int = 128, max_rows: int = 4096):
    was_training = model.training
    model.eval()

    need_restore_ohs = False
    if not getattr(model.config, "output_hidden_states", False):
        need_restore_ohs = True
        try:
            model.config.output_hidden_states = True
        except Exception:
            pass

    rows = []
    for txt in texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        out = model(**ids, output_hidden_states=True)
        H = out.hidden_states[layer_idx + 1]  # [B, T, d]
        B, T, d = H.shape
        H = H.reshape(B * T, d)
        rows.append(H)
        if sum(r.shape[0] for r in rows) >= max_rows:
            break

    if len(rows) == 0:
        return None
    H = torch.cat(rows, dim=0)
    if H.shape[0] > max_rows:
        idx = torch.randperm(H.shape[0], device=H.device)[:max_rows]
        H = H[idx]

    if need_restore_ohs:
        try:
            model.config.output_hidden_states = False
        except Exception:
            pass
    if was_training:
        model.train()
    return H  # [n, d]


def _midband_pcs(H: torch.Tensor, k: int, band_low: float = 0.2, band_high: float = 0.8, eps: float = 1e-8):
    H = H - H.mean(dim=0, keepdim=True)
    q = min(k * 4, min(H.shape[0], H.shape[1]))
    U, S, V = torch.pca_lowrank(H, q=q, center=False)
    total = len(S)
    lo = int(total * band_low)
    hi = max(lo + k, int(total * band_high))
    idx_pool = torch.arange(lo, min(hi, total), device=H.device)
    if idx_pool.numel() < k:
        idx = torch.arange(0, min(total, k), device=H.device)
    else:
        step = max(1, idx_pool.numel() // k)
        idx = idx_pool[::step][:k]

    V_sel = V[:, idx].T 
    V_sel = F.normalize(V_sel, dim=1, eps=eps)
    return V_sel  # [k, d]


def _gram_schmidt_remove(y: torch.Tensor, U: Optional[torch.Tensor], eps: float = 1e-8):
    if U is None or U.numel() == 0:
        return y / (y.norm() + eps)
    proj = (y @ U.t()) @ U
    r = y - proj
    return r / (r.norm() + eps)


def _pairwise_preserve(v0: torch.Tensor, v1: torch.Tensor, eps: float = 1e-8):
    v1_ = v1 - (v1 @ v0) * v0
    return v0 / (v0.norm() + eps), v1_ / (v1_.norm() + eps)


def create_ref_bit_vectors(
    model,
    num_bits,
    hparams,
    *,
    use_svd=False,            
    use_ln_whiten=True,         
    full_block_ortho=False,     
    max_overcomplete=4,         
    eps=1e-8,

    tok=None,
    data_for_stats: Optional[List[str]] = None,  
    device: Optional[str] = None,
    max_len: int = 128,
    pca_band_low: float = 0.2,  
    pca_band_high: float = 0.8, 
    align_across_layers: bool = True, 
):
    # layers: List[int] = hparams.layers
    layers: List[int] = [hparams.layers[-1]]
    ref_down = nethook.get_parameter(model, f"model.layers.{layers[0]}.mlp.down_proj.weight")
    device = device or str(ref_down.device)
    dtype = ref_down.dtype

    use_data = (tok is not None) and (data_for_stats is not None) and (len(data_for_stats) > 0)

    ref_basis_pairs = None

    bit_vectors_all_layers = []
    for li, layer in enumerate(layers):
        down = nethook.get_parameter(model, f"model.layers.{layer}.mlp.down_proj.weight")
        hidden_size = down.shape[0]
        if hidden_size < 2 * num_bits:
            raise ValueError(f"hidden_size={hidden_size} < 2*num_bits={2*num_bits}, decrease num_bits.")

        k_needed = 2 * num_bits
        V_sel = None
        if use_data:
            H = _gather_layer_activations(model, tok, data_for_stats, layer_idx=layer, device=device, max_len=max_len)
            if H is not None and H.shape[0] >= 8:
                V_sel = _midband_pcs(H.to(device=device), k=k_needed, band_low=pca_band_low, band_high=pca_band_high, eps=eps)
        if V_sel is None:
            U, S, Vh = torch.linalg.svd(down.float(), full_matrices=False)
            total = len(S)
            lo = int(total * pca_band_low)
            hi = max(lo + k_needed, int(total * pca_band_high))
            idx_pool = torch.arange(lo, min(hi, total), device=U.device)
            if idx_pool.numel() < k_needed:
                idx = torch.arange(0, min(total, k_needed), device=U.device)
            else:
                step = max(1, idx_pool.numel() // k_needed)
                idx = idx_pool[::step][:k_needed]
            V_sel = U[:, idx].T  # [k, d]
            V_sel = F.normalize(V_sel, dim=1, eps=eps)

        V_pairs = []
        used = None 
        for i in range(num_bits):
            v0 = V_sel[2 * i].clone()
            v1 = V_sel[2 * i + 1].clone() if 2 * i + 1 < V_sel.shape[0] else torch.randn_like(v0)

            if used is not None:
                v0 = _gram_schmidt_remove(v0, used, eps=eps)
                v1 = _gram_schmidt_remove(v1, used, eps=eps)
            v0, v1 = _pairwise_preserve(v0, v1, eps=eps)

            V_pairs.append(torch.stack([v0.to(dtype), v1.to(dtype)], dim=0))
            used = v0.unsqueeze(0) if used is None else torch.cat([used, v0.unsqueeze(0)], dim=0)
            used = torch.cat([used, v1.unsqueeze(0)], dim=0)

        V_all = torch.cat(V_pairs, dim=0)  # [2*num_bits, d]

        if align_across_layers:
            if li == 0:
                ref_basis_pairs = V_all.clone() 
            else:
                for j in range(V_all.shape[0]):
                    if ref_basis_pairs is None or j >= ref_basis_pairs.shape[0]:
                        break
                    if torch.dot(V_all[j].float(), ref_basis_pairs[j].float()) < 0:
                        V_all[j].mul_(-1)

        V_all = F.normalize(V_all, dim=1, eps=eps).to(device=device, dtype=dtype)
        bit_vectors_layer = V_all.reshape(num_bits, 2, hidden_size)
        bit_vectors_all_layers.append(bit_vectors_layer)

    bit_vectors_all_layers = torch.stack(bit_vectors_all_layers, dim=0)  # [num_layers, num_bits, 2, d]
    global BIT_VECTORS
    BIT_VECTORS = bit_vectors_all_layers.reshape(len(layers), -1, bit_vectors_all_layers.shape[-1]).to(device=device, dtype=dtype)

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
        choices=["counterfact", "zsre", "wikirecent"],
        default="mcf",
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
        args.conserve_memory,
        data_name = args.dir_name,
        cache_id = args.cache_id,
        dir_name=args.alg_name,
        use_cache=args.use_cache,
        v_lr=args.v_lr,
        model_path=args.model_path,
        load_ori = args.load_ori,
        save_model = args.save_model,
        out_name = args.out_name,
        num_bits = args.num_bits,
    )