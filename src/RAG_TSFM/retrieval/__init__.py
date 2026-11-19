"""
retrieval — 检索算法子包
========================
管理 RAG-TSFM 中所有检索增强算法的实现。

当前已实现：
- naive_raf:        Naive Retrieval-Augmented Forecasting（无权重，即插即用）
- window_encoder:   可训练窗口编码器（NN 检索，走权重全生命周期协议）
- random_retrieval: 随机检索基线（无权重，四方法对比的下界，T1）

共享工具：
- transforms: 归一化 / 反归一化 / 缩放等公共函数
- base:       算法接口 + 注册表（match/case 已收敛为查表）

多算法管理约定（重构后）：
- 一个算法 = 本子包一个模块：Config dataclass + 算法类 + 模型构建函数
  全部在同一文件内自包含（决策①A：Config 随算法走）；
- 模块经 @register_retrieval 注册，本 __init__ import 全部算法模块
  完成注册（import 即注册，无额外清单）；
- YAML 的 retrieval_config 恒为字典：name 键分发 + 以算法名为键挂载 Config；
  显式锁定权重版本时加 checkpoint: "run-N" 键（同名空间内）；
- run_unit / generate_sample_forecasts 经 build_algorithm 查表构建，
  不再 match/case；
- 新增算法步骤：本子包加一个模块（Config + 类 + @register_retrieval）
  → 在本 __init__ import 它 → config_loader / experiment_manager /
  run_unit 零改动。

依赖方向（无环）：
- base.py 不 import torch / config_util（接口层，纯定义）；
- 各算法模块 import config_util（SYS_DEVICE / primitives 校验）与 torch；
- config_loader 在【函数体内】延迟 import 本包（避免 import 环）。
"""

from .base import (
    NO_RETRIEVAL,
    RETRIEVAL_ALGORITHMS,
    RetrievalAlgorithm,
    build_algorithm,
    get_algorithm_class,
    register_retrieval,
)
from .naive_raf import (
    NaiveRAFConfig,
    NaiveRafAlgorithm,
    assemble_augmented_context,
    augment_time_series,
)
from .random_retrieval import (
    RandomRetrievalAlgorithm,
    RandomRetrievalConfig,
)
from .window_encoder import (
    CausalConvEncoder,
    WindowEncoderAlgorithm,
    WindowEncoderConfig,
    build_window_encoder,
)
from .transforms import (
    normalize,
    min_max_scale,
    denormalize_predictions,
    normalize_context,
)

__all__ = [
    # 注册框架
    "NO_RETRIEVAL",
    "RETRIEVAL_ALGORITHMS",
    "RetrievalAlgorithm",
    "build_algorithm",
    "get_algorithm_class",
    "register_retrieval",
    # naive_raf
    "NaiveRAFConfig",
    "NaiveRafAlgorithm",
    "assemble_augmented_context",
    "augment_time_series",
    # random_retrieval
    "RandomRetrievalAlgorithm",
    "RandomRetrievalConfig",
    # window_encoder
    "CausalConvEncoder",
    "WindowEncoderAlgorithm",
    "WindowEncoderConfig",
    "build_window_encoder",
    # transforms
    "normalize",
    "min_max_scale",
    "denormalize_predictions",
    "normalize_context",
]
