# if_hparams.py (updated: add partial-layer SFT options)
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Literal

from util.hparams import HyperParams


@dataclass
class IFHyperParams(HyperParams):
    """
    Minimal, JSON-friendly hyper-parameters for Instructional Fingerprinting (IF).
    Modes:
      - method = "sft"  : full-parameter SFT on tiny fingerprint set (optionally partial-layer)
      - method = "emb"  : update input embeddings only (all other params frozen)

    Loss is applied only on the answer span; prompts are masked with -100.
    """

    # ===== Core switches =====
    method: Literal["sft", "emb"] = "sft"
    template: Literal["dialogue", "simple"] = "dialogue"

    # NEW: SFT train scope (full vs partial-layer)
    sft_train_scope: Literal["full", "partial"] = "full"
    # When sft_train_scope == "partial", only params whose name contains any of these
    # substrings will be unfrozen (e.g., ["layers.28", "layers.29", "lm_head"]).
    sft_train_layers: Optional[List[str]] = None
    # Whether to always include lm_head even if not listed above
    include_lm_head: bool = True
    # Memory helpers
    gradient_checkpointing: bool = False
    use_cache: Optional[bool] = False  # set model.config.use_cache explicitly if not None

    # ===== Data =====
    secrets: List[str] = field(default_factory=list)                  # x_i list
    target_y: str = "ハリネズミ"                                         # common answer
    reg_pairs: Optional[List[Tuple[str, str]]] = None                # optional regularization pairs

    # ===== Training =====
    device: str = "cuda"
    copy: bool = True                                                # deepcopy model before editing

    max_length: int = 1024
    epochs: int = 2
    batch_size: int = 4
    grad_accum_steps: int = 1
    lr: float = 5e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    log_every: int = 20

    # ===== Generation (shared) =====
    max_new_tokens: int = 128

    # ===== Evaluation (used by if_extract) =====
    eval_temperature: float = 0.0                                    # 0 for greedy; 0.7 for black-box sampling
    eval_top_p: float = 0.95
    eval_top_k: int = 50
    eval_repeat: int = 1                                             # 10 for black-box eval in paper
    use_generate_fast: bool = False                                  # if util.generate.generate_fast is available

    # passthrough fields (kept for compatibility with your pipeline)
    partial_lora_layers: List[int] = field(default_factory=list)
    eval_models: List[Dict] = field(default_factory=list)

    def __post_init__(self):
        # Device sanity
        if self.device not in ("cuda", "cpu"):
            self.device = "cuda"

        # Method/Template normalization
        self.method = "emb" if str(self.method).lower() == "emb" else "sft"
        self.template = "simple" if str(self.template).lower() == "simple" else "dialogue"
        self.sft_train_scope = "partial" if str(self.sft_train_scope).lower() == "partial" else "full"

        # Types & ranges
        self.epochs = int(max(1, self.epochs))
        self.batch_size = int(max(1, self.batch_size))
        self.grad_accum_steps = int(max(1, self.grad_accum_steps))
        self.max_length = int(max(32, self.max_length))
        self.max_new_tokens = int(max(8, self.max_new_tokens))
        self.max_grad_norm = float(max(0.0, self.max_grad_norm))
        self.lr = float(max(1e-8, self.lr))
        self.weight_decay = float(max(0.0, self.weight_decay))
        self.eval_temperature = float(max(0.0, self.eval_temperature))
        self.eval_top_p = float(min(max(0.0, self.eval_top_p), 1.0))
        self.eval_top_k = int(max(0, self.eval_top_k))
        self.eval_repeat = int(max(1, self.eval_repeat))

        # Secrets must be list[str]
        if not isinstance(self.secrets, list):
            raise ValueError("secrets must be a List[str]")
        self.secrets = [str(s) for s in self.secrets]

        # reg_pairs must be list of 2-tuples if provided
        if self.reg_pairs is not None:
            norm_pairs: List[Tuple[str, str]] = []
            for p in self.reg_pairs:
                if not (isinstance(p, (tuple, list)) and len(p) == 2):
                    raise ValueError(f"Invalid reg_pairs element (need 2-tuple): {p}")
                norm_pairs.append((str(p[0]), str(p[1])))
            self.reg_pairs = norm_pairs

        # sft_train_layers normalize
        if self.sft_train_scope == "partial":
            if not self.sft_train_layers or not isinstance(self.sft_train_layers, list):
                raise ValueError("When sft_train_scope='partial', sft_train_layers must be a non-empty List[str].")
            self.sft_train_layers = [str(x) for x in self.sft_train_layers]
