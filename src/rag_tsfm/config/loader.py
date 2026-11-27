# src/config/loader.py
"""
loader.py —— UnitConfig 的 yaml 加载（轻量镜像原仓库 load_experiment_configs）
==============================================================================

【要点提示】
  - yaml 结构直接映射 dataclass 层级（无别名/展开机制，原仓库
    config_expander / alias_map 不镜像）：
        units 段（必填，列表）：每单元嵌套 data / chronos / retrieval /
        algorithm / evaluation 五段 + 平级 result_path；缺省键回落
        dataclass 默认值（dataclass 默认即唯一口径，loader 不复制默认值）；
        **不支持 system 段**——SystemConfig 与 unit 不走同一加载管线
        （代码内构造），出现即报错；
  - 算法配置动态发现（镜像原仓库"config_loader 经 retrieval 注册表动态
    发现"）：algorithm 段的结构由 retrieval.name 决定，经工厂注册表查出
    对应配置类构建实例；依赖方向 config → retrieval 单向、无环（工厂
    不 import config）；检索算法的 algorithm 段必须显式给出（全量定义，
    不静默吃默认值）；no_retrieval 不允许携带 algorithm 内容；
  - **数据校验滞后**（TODO，NOTE 备忘录 §5.8）：字段类型/取值范围/schema
    均不校验；当前仅有"构造必要性"守卫（缺 units / 缺 result_path /
    缺 algorithm 段等无法完成构造的情形），缺字段由 dataclass 构造期的
    TypeError 兜底（报错可定位但不够友好，校验补齐后改善）；
  - 返回 list[UnitConfig]：顺序即 manager 的批量执行顺序（skip 判重与之
    正交）。依赖：pyyaml（原仓库同依赖）。
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .unit_config import (
    UnitConfig,
    DataConfig,
    ChronosConfig,
    RetrievalConfig,
    EvaluationConfig,
)
from ..retrieval.factory import algorithm_config_cls

logger = logging.getLogger(__name__)

# 单元段名 → 对应下管 dataclass（直接映射 dataclass 结构，无别名）
_SECTION_CONFIGS = {
    "data": DataConfig,
    "chronos": ChronosConfig,
    "retrieval": RetrievalConfig,
    "evaluation": EvaluationConfig,
}


def load_experiment_configs(path) -> List[UnitConfig]:
    """读取实验配置 yaml，返回单元配置列表（顺序即批量执行顺序）。

    TODO：数据校验滞后（NOTE 备忘录 §5.8）——字段类型/取值范围/schema
    校验统一补齐；当前缺字段由 dataclass 构造期 TypeError 兜底。
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "units" not in raw:
        raise ValueError(f"配置文件缺少 units 段: {path}")
    if "system" in raw:
        raise ValueError(
            "配置文件不支持 system 段：SystemConfig 与 unit 不走同一加载管线，"
            "由代码内构造"
        )

    units = [_build_unit_config(u, path, i) for i, u in enumerate(raw["units"])]
    logger.info(f"配置加载完成: {len(units)} 个实验单元（{path}）")
    return units


def _build_unit_config(unit_raw: Dict[str, Any], path, index: int) -> UnitConfig:
    """单元段 → UnitConfig：下管段按键构建（缺省回落 dataclass 默认值），
    algorithm 段按注册表动态发现构建。"""
    if not isinstance(unit_raw, dict):
        raise ValueError(f"第 {index} 个单元格式异常（应为映射）：{path}")
    if "result_path" not in unit_raw:
        raise ValueError(f"第 {index} 个单元缺少 result_path（{path}）")

    sections = {key: cls(**(unit_raw.get(key) or {})) for key, cls in _SECTION_CONFIGS.items()}
    retrieval_cfg: RetrievalConfig = sections["retrieval"]
    algorithm = _build_algorithm_config(
        retrieval_cfg.name, unit_raw.get("algorithm"), path, index,
    )

    return UnitConfig(
        data=sections["data"],
        chronos=sections["chronos"],
        retrieval=retrieval_cfg,
        result_path=unit_raw["result_path"],
        algorithm=algorithm,
        evaluation=sections["evaluation"],
    )


def _build_algorithm_config(name: str, algorithm_raw, path, index: int):
    """算法配置动态发现：retrieval.name → 注册表配置类 → 构建实例。

    构造必要性守卫（非数据校验）：未注册 name、no_retrieval 携带 algorithm
    段、检索算法缺 algorithm 段——都在加载期直接报错（早于工厂构建期）。
    """
    cls = algorithm_config_cls(name)   # 未注册 name 在此 fail-loud（列出已注册算法）
    if cls is None:                    # no_retrieval：无独立配置
        if algorithm_raw:
            raise ValueError(
                f"第 {index} 个单元：算法 '{name}' 无独立配置，"
                f"不应携带 algorithm 段（{path}）"
            )
        return None
    if not algorithm_raw:
        raise ValueError(
            f"第 {index} 个单元：算法 '{name}' 缺少 algorithm 段（{path}）；"
            f"算法独立参数须显式给出（全量定义，不静默吃默认值）"
        )
    return cls(**algorithm_raw)
