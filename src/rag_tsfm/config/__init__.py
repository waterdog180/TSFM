# src/config/__init__.py
"""
config 子包 —— 轻量化参数管理
==============================

【功能边界】
  做：UnitConfig（实验身份牌，全量定义）及其下管 dataclass（DataConfig /
      ChronosConfig / RetrievalConfig / EvaluationConfig，算法独立参数只持
      槽位、随算法走）、SystemConfig（滞后：仅下游已消费字段）、
      UnitConfig 的 yaml 加载（load_experiment_configs）。
  不做：
      - 数据校验（整体滞后，TODO：数值正性 / no_retrieval 的 None 规则 /
        quantiles 范围 / yaml schema——NOTE 备忘录 §5.8；现有下游 fail-loud
        兜底：工厂 isinstance/name 校验、naive_raf 的 top_k 与 Cr==C 校验）；
      - SystemConfig 的 yaml 加载（**与 unit 不走同一加载管线**：SystemConfig
        代码内构造，不进 yaml）；
      - 别名/展开等复杂机制（原仓库 config_util 的 expander / alias_map
        不镜像，yaml 结构直接映射 dataclass 层级）。

【对外接口】
  UnitConfig / DataConfig / ChronosConfig / RetrievalConfig / EvaluationConfig
  SystemConfig
  load_experiment_configs(path) -> list[UnitConfig]   # 顺序即批量执行顺序
"""
from .unit_config import (
    UnitConfig,
    DataConfig,
    ChronosConfig,
    RetrievalConfig,
    EvaluationConfig,
)
from .system_config import SystemConfig
from .loader import load_experiment_configs

__all__ = [
    "UnitConfig",
    "DataConfig",
    "ChronosConfig",
    "RetrievalConfig",
    "EvaluationConfig",
    "SystemConfig",
    "load_experiment_configs",
]
