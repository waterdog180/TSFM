# src/rag_tsfm/training/chronos_adapt/store.py
"""
store.py —— 微调 checkpoint 存储（复用 checkpoint_store 的存储纪律）
====================================================================

【分级布局】<root>/finetune/chronos1-<型号>/<方案>_<策略>_s<种子>[_<variant>]
  - level-1 "finetune" 前缀与检索器 checkpoint 树分区（同根不同子树）；
  - level-2 = 基底型号目录（chronos1-tiny 等，与 results 树的模型级
    chronos1-<型号>-ft 目录名呼应——见 layout.model_dir 的 registry 分支）；
  - leaf = <marker_scheme_id>_<reference_policy>_s<train_seed>[_<variant>]
    （身份变异轴全部留 leaf 与 meta——NOTE §6.8 分区纪律同源）。

【复用面】meta_identity / identity_compatible / 碰撞校验 / 落盘协议全部
  复用 checkpoint_store.save_checkpoint（本模块只提供 rel_path 解算——
  save_checkpoint 已扩展 rel_path 透传参数，避免 TrainingConfig 耦合）。
  encoder_hparams 传空 dict（微调无检索编码器；结构信息全在 config
  asdict——identity_compatible 的演进容忍规则原样适用）。
"""

import logging

from rag_tsfm.training.checkpoint_store import (
    load_checkpoint, meta_identity, read_meta, save_checkpoint)

logger = logging.getLogger(__name__)

FINETUNE_ROOT_SEGMENT = "finetune"


def _base_short(base_model_id: str) -> str:
    """基底 HF id → 型号短名（chronos-t5-tiny → tiny）；无型号段 fail-loud。"""
    mid = str(base_model_id)
    mark = "chronos-t5-"
    if mark not in mid:
        raise ValueError(
            f"base_model_id 无法解出型号: {base_model_id!r}（微调产物登记要求 "
            f"chronos-t5-* 家族——新家族先在 layout.model_dir 登记分支）")
    tail = mid.split(mark)[-1].strip("/")
    if not tail:
        raise ValueError(f"base_model_id 无法解出型号: {base_model_id!r}")
    return tail


def finetune_rel_path(config) -> str:
    """FinetuneConfig → 分级相对逻辑名（leaf 拼装与 checkpoint_rel_path
    的变体后缀约定一致）。tunable_scope 进 leaf（2026-12-04 三档范围
    对照扩充：不同范围必须不同目录，否则身份碰撞校验会拦下后续作业）。"""
    leaf = (f"{config.marker_scheme_id}_{config.reference_policy}"
            f"_{config.tunable_scope}_s{config.train_seed}")
    if config.variant:
        leaf += f"_{config.variant}"
    return f"{FINETUNE_ROOT_SEGMENT}/chronos1-{_base_short(config.base_model_id)}/{leaf}"


def registry_model_id_from_parts(base_model_id: str, rel_path: str) -> str:
    """（base HF id, 产物相对逻辑名）→ registry 引用串。格式唯一拼装点
    （registry_model_id 与磁盘发现侧推理核验共用——杜绝格式漂移）：
    "registry:<base HF id>|<rel>"——'|' 分隔 base 与产物路径（产物路径
    含 '/'，不可再作分隔符）；解析/校验见 rag_tsfm.models.registry。"""
    return f"registry:{base_model_id}|{rel_path}"


def registry_model_id(config) -> str:
    """FinetuneConfig → ChronosConfig.model_id 引用串（决断 2026-12-03：
    微调模型经 chronos_config 进入现有 config 体系）。"""
    return registry_model_id_from_parts(config.base_model_id, finetune_rel_path(config))


def save_finetune_checkpoint(root, config, state_dict: dict, curves: dict,
                             selection: dict) -> tuple:
    """微调权重落盘（身份碰撞校验复用 checkpoint_store 口径；训练全程
    不落盘、最优权重内存驻留的纪律镜像——本函数是唯一落盘点）。"""
    expected = meta_identity(config, {})
    return save_checkpoint(root, config, {}, state_dict, curves, selection,
                           identity=expected, rel_path=finetune_rel_path(config))


def load_finetune_state(root, logical_name: str) -> dict:
    """按逻辑名加载微调产物 → {state_dict, meta}（评估侧 registry 解析的
    消费面；read_meta/load_checkpoint 原样复用）。"""
    return load_checkpoint(root, logical_name)


def read_finetune_meta(root, logical_name: str) -> dict:
    """只读元数据（判重预筛/registry 校验专用，不加载权重张量）。"""
    return read_meta(root, logical_name)
