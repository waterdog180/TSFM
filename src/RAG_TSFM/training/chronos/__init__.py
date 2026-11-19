"""
chronos — Chronos 微调通用模块（FinetuneSpec → 数据制备 → SFT → 注册）
================================================================================

微调方法与检索算法解耦的落点：
- 检索算法是数据制备的可插拔依赖（supports_augment 协议）；
- 训练本体固定为 vendored chronos_training/train.py 的 SFT（D7 占位），
  子进程调用、零改动；适配层只做 Spec → CLI 参数转换；
- 产物按 weights_registry 协议注册（chronos_finetune/<ns>/run-N）；
  评估侧在 experiment YAML 的 chronos_config.finetune 块写【微调参数】
  （与检索算法的参数检索管理同构），V8 提交时按参数推出身份 → 查注册表
  → 冻结加载；registry: 字符串引用仍兼容（双轨）。

模块内分工：
    spec.py      FinetuneSpec（清单 + 加载 + 身份闭包 + CLI 参数组装）
                 FinetuneParams（评估块 ⇄ 训练 Spec 的公共身份参数）
    geometry.py  几何派生（D2：算法增强几何 → context_length / min_past）
    data_prep.py 微调数据制备（样本构造 + arrow + 溯源 meta；含独立 CLI）
    resolve.py   微调权重参数检索（评估侧 V8 ③ 入口，与训练侧共用身份推导）
    run.py       编排器（复用检查 / 数据制备 / 子进程训练 / 注册）
"""

from .geometry import FinetuneGeometry, derive_geometry, derive_geometry_from_parts
from .resolve import (
    FinetuneResolution,
    prepare_finetune_identity,
    resolve_finetune_weights,
    resolve_model_source,
)
from .run import run_finetune
from .spec import FinetuneParams, FinetuneSpec, load_finetune_spec

__all__ = [
    "FinetuneGeometry",
    "derive_geometry",
    "derive_geometry_from_parts",
    "FinetuneResolution",
    "prepare_finetune_identity",
    "resolve_finetune_weights",
    "resolve_model_source",
    "FinetuneParams",
    "FinetuneSpec",
    "load_finetune_spec",
    "run_finetune",
]
