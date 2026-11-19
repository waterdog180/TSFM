from .system_configs import SYS_DEVICE, parse_device_index, validate_sys_device
from .alias_map import offset_alias_to_period_alias
from .config_loader import (
    SPLIT_METHOD_SERIES,
    SPLIT_METHOD_TEMPORAL,
    DataConfig,
    ChronosConfig,
    EvaluationConfig,
    ExperimentConfig,
    build_experiment_configs,
    load_experiment_configs,
    retrieval_config_snapshot,
    registered_retrieval_methods,
)
from .config_expander import (
    expand_units,
    expand_naive_raf,
    expand_window_encoder,
    expand_random_retrieval,
    expand_no_retrieval,
)

# NaiveRAFConfig 等检索算法 Config 已随算法模块迁移至 RAG_TSFM.retrieval
# （决策①A：Config 随算法走）。本包保持 torch-free：不在模块级 import
# retrieval，保证 config_util 可在无 torch 环境下独立使用。
# 需要算法 Config 时请从 RAG_TSFM.retrieval 导入，例如：
#   from RAG_TSFM.retrieval import NaiveRAFConfig, WindowEncoderConfig

__all__ = [
    "SPLIT_METHOD_SERIES",
    "SPLIT_METHOD_TEMPORAL",
    "SYS_DEVICE",
    "parse_device_index",
    "validate_sys_device",
    "offset_alias_to_period_alias",
    "DataConfig",
    "ChronosConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "build_experiment_configs",
    "load_experiment_configs",
    "retrieval_config_snapshot",
    "registered_retrieval_methods",
    "expand_units",
    "expand_naive_raf",
    "expand_window_encoder",
    "expand_random_retrieval",
    "expand_no_retrieval",
]
