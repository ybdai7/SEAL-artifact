from dataclasses import dataclass
from typing import List, Literal, Dict

from util.hparams import HyperParams


@dataclass
class SEALHyperParams(HyperParams):
    # Method
    layers: List[int]
    partial_lora_layers: List[int]
    layer_selection: Literal["all", "random"]
    fact_token: Literal[
        "last", "subject_first", "subject_last", "subject_first_after_last"
    ]
    v_num_grad_steps: int
    v_lr: float
    ks_bs: int
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    clamp_ks_factor: float
    kl_factor: float
    cs_factor: float
    mse_factor: float
    tau: float
    norm_factor: float

    delta_init: Literal["target_init", "zero"]
    weight_decay_method: Literal["norm", "fix_ks"]

    mom2_adjustment: bool
    mom2_update_weight: float

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str

    evaluate_type: Literal["white-box", "black-box"]
    eval_models: List[Dict]

    # attack_method: Literal["ft", "dt"]
    # attack_ds: str
    # teacher_model_names: List[str]
    # max_steps: int
    # update_mode: Literal["full", "lora", "layer_full", "layer_lora"]
    # partial_lora_layers: List[int]
    # attack_lr: float
