# ==============================================
# sfp_hparams.py
# ==============================================
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Literal, Any

from util.hparams import HyperParams

@dataclass
class SFPHyperParams(HyperParams):
    # 训练/写入相关
    fingerprints_file_path: Optional[str] = None
    benign_data_path: Optional[str] = None
    num_train_epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-4

    # 正则与数据混合
    lambda_WA: float = 0.75            # 权重平均强度（≈ 0.7~0.8）
    beta_DM: float = 0.25              # 良性混合比例（≈ 0.2~0.3）

    # 响应与包装
    resp_len: int = 1
    require_single_token: bool = True
    strict_first_token: bool = True
    wrappers: List[str] = field(default_factory=list)

    # 设备/保存
    device: Optional[str] = None

    sfp_train_layers: List[int] = field(default_factory=list)
    full_layer_update: bool = False
    trainable_patterns: List[str] = field(default_factory=list)

    # 兼容字段（与仓库其它模块风格一致）
    partial_lora_layers: List[int] = field(default_factory=list)
    eval_models: List[Dict] = field(default_factory=list)

    # 透传额外配置
    extra: Dict[str, Any] = field(default_factory=dict)
