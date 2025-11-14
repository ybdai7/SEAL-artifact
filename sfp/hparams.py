# ==============================================
# sfp_hparams.py
# ==============================================
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Literal, Any

from util.hparams import HyperParams

@dataclass
class SFPHyperParams(HyperParams):
    fingerprints_file_path: Optional[str] = None
    benign_data_path: Optional[str] = None
    num_train_epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-4

    lambda_WA: float = 0.75            
    beta_DM: float = 0.25              

    resp_len: int = 1
    require_single_token: bool = True
    strict_first_token: bool = True
    wrappers: List[str] = field(default_factory=list)

    device: Optional[str] = None

    sfp_train_layers: List[int] = field(default_factory=list)
    full_layer_update: bool = False
    trainable_patterns: List[str] = field(default_factory=list)

    partial_lora_layers: List[int] = field(default_factory=list)
    eval_models: List[Dict] = field(default_factory=list)

    extra: Dict[str, Any] = field(default_factory=dict)
