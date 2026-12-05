# src/rag_tsfm/models/registry.py
"""
registry.py —— 微调权重引用的解析层（ChronosConfig.model_id 的 registry 前缀）
==============================================================================

【定位（决断 2026-12-03，用户拍板）】微调模型通过 chronos_config 中模型
  名称进入现有 config 体系：model_id = "registry:<base HF id>|<产物相对
  逻辑名>"。本模块 = 该引用串的解析与校验（fail-loud）；登记载体 =
  微调 checkpoint 的 meta.json 本身（NOTE §7"weights_registry 登记"的
  最小实现——零新存储形态，身份摘要随产物走）。

【格式】registry:amazon/chronos-t5-tiny|finetune/chronos1-tiny/none_random_s42_v1
  - '|' 分隔 base 段与产物段（产物路径含 '/'，不可再作分隔符）；
  - base 段 = from_pretrained 的 HF 模型名（loader 先加载基底再覆盖权重）；
  - model_dir 的 registry 分支（result/layout）从 base 段解代际型号 →
    "chronos1-<型号>-ft"（微调权重记录共文件、身份牌区分——镜像 NOTE
    §6.8 encoder 变体共文件先例）。

【消费面】models/loader.load_pipeline 的 registry 分支（vendor 冻结不动，
  钩子在 src 层）；result/layout.model_dir（纯函数——只做字符串解析，
  不读 meta，保持布局层零 IO）。
"""

import logging

logger = logging.getLogger(__name__)

REGISTRY_PREFIX = "registry:"
REGISTRY_SEPARATOR = "|"


def is_registry_model_id(model_id: str) -> bool:
    """model_id 是否为微调权重引用（前缀判定；其余字符串零扰动）。"""
    return str(model_id).startswith(REGISTRY_PREFIX)


def parse_registry_model_id(model_id: str) -> tuple:
    """"registry:<base>|<rel>" → (base_model_id, rel_path)；格式不合法
    fail-loud（带修复指引）。"""
    mid = str(model_id)
    if not is_registry_model_id(mid):
        raise ValueError(f"非 registry 引用: {model_id!r}")
    body = mid[len(REGISTRY_PREFIX):]
    if REGISTRY_SEPARATOR not in body:
        raise ValueError(
            f"registry 引用缺少 '{REGISTRY_SEPARATOR}' 分隔: {model_id!r}"
            f"（格式 = registry:<base HF id>|<finetune 相对逻辑名>，见"
            f" rag_tsfm.models.registry 模块头）")
    base, rel = body.split(REGISTRY_SEPARATOR, 1)
    base, rel = base.strip(), rel.strip()
    if not base or not rel:
        raise ValueError(
            f"registry 引用 base/产物段存在空段: {model_id!r}")
    if rel.startswith("/") or ".." in rel.split("/"):
        raise ValueError(f"registry 引用产物段非法（防路径逃逸）: {model_id!r}")
    return base, rel


def resolve_finetune_weights(model_id: str, weights_root: str = "checkpoints") -> dict:
    """registry 引用 → 微调权重解析结果（评估侧 loader 的消费面）。

    返回 {base_model_id, rel_path, meta}；meta 缺失/损坏 fail-loud
    （checkpoint_store.read_meta 口径）；meta 内嵌 base_model_id 与引用
    串 base 段不一致 → 拒载（跨基底权重不可覆盖）。"""
    from rag_tsfm.training.chronos_adapt.store import read_finetune_meta
    base, rel = parse_registry_model_id(model_id)
    meta = read_finetune_meta(weights_root, rel)
    meta_base = (meta.get("identity", {}).get("config", {}) or {}).get("base_model_id")
    if meta_base != base:
        raise ValueError(
            f"registry 引用的基底不一致: 引用串 {base!r} vs 产物 meta "
            f"{meta_base!r}（跨基底权重不可加载——核对 model_id 与产物）")
    logger.info(
        f"registry 解析: '{model_id}' → base={base}, rel={rel} "
        f"(root={weights_root})")
    return {"base_model_id": base, "rel_path": rel, "meta": meta}
