# src/rag_tsfm/result/layout.py
"""result 分级存储布局 —— 路径解算的单一来源（纯函数，零重依赖）
======================================================================

【结构（2026-11-29 决断，用户拍板）】三级目录 + 全同文件名：

    <root>/<数据集>/<模型>/<算法>/units.json

  - 数据集级：只关注原始数据集来源（dataset_name 原样）；划分方法/
    划分种子等细节参数**不进路径**（变异轴留身份牌，共文件堆积，
    identity 区分——TODO-F 的 series vs temporal 对比因此读同一文件）；
  - 模型级：只考虑最终推理用的模型型号，**代际标注 chronos1-*** 为
    二代模型扩展留位；检索 encoder 身份**不进路径**（后续异模型
    encoder 实验的变体记录共文件，由身份牌区分）；
  - 算法级：只考虑检索算法种类（与 retrieval/factory 注册表同构），
    其余检索参数与算法内部参数不进路径；**learned retriever 的
    checkpoint 变体必须进 AlgorithmConfig（身份），不得开新目录**；
  - 文件名：全同 units.json——身份由目录承载，文件名不携带信息；
  - 文件头：每个 units.json 首元素为自描述头（HEADER_KEY 标记，保存
    本文件的分级路径），append 落位一致性校验：记录按身份解算的路径
    ≠ 文件头路径 → fail-loud（记录落错文件不可能静默发生）；
  - result_path（UnitConfig 字段，不删除）：语义 = **分级 result 根
    目录地址**。执行存储资源，随身份牌走——同一实验族内必须恒定，
    判重一致性依赖此纪律；更换 root 不搬移已有记录（运维自查）。

【分区纪律（定海神针）】只要路径 = f(身份牌) 是纯函数，同身份永远
同路径——跨实验单元复用（判重跳过）在任何分区方案下都成立；分区轴
只选稳定、全交叉、低基数的"空间"轴（数据集/模型/算法），变异轴
（C/H/种子/markers/划分方法/encoder/checkpoint）一律留身份牌。

本模块不 import 本包其他模块（纯 pathlib/json），可被 store、manager、
入口脚本、迁移工具与沙箱测试独立加载。
"""

import json
from datetime import datetime, timezone
from pathlib import Path

UNITS_FILENAME = "units.json"      # 叶子文件名（全同，身份由目录承载）
HEADER_KEY = "_layout_header"      # 文件头标记键（首元素）
LAYOUT_VERSION = "units-v1"        # 布局版本（结构变更时递增，迁移工具据此识别）

_CHRONOS1_MARK = "chronos-t5"      # 一代 Chronos（T5 架构）的 model_id 标记


def model_dir(model_id: str) -> str:
    """model_id → 模型级目录名（代际标注 + 型号）。

    一代 Chronos（chronos-t5-*）→ chronos1-{tiny|mini|base}；未知模型
    fail-loud（新增模型家族须在此显式登记映射——二代模型届时加
    chronos2-* 分支，不得静默发明目录名）。
    """
    mid = str(model_id)
    if mid.startswith("registry:"):
        # 微调权重引用（决断 2026-12-03：经 ChronosConfig.model_id 进入
        # config 体系）——从 base 段解代际型号，落 "chronos1-<型号>-ft"
        # 目录：全部微调权重记录与基底共文件、身份牌区分（镜像 §6.8
        # encoder 变体共文件先例，目录保持低基数）。纯字符串解析零 IO。
        base_part = mid[len("registry:"):].split("|", 1)[0]
        if _CHRONOS1_MARK not in base_part:
            raise ValueError(
                f"registry 引用 base 段无代际型号: {model_id!r}")
        tail = base_part.split("/")[-1].split(_CHRONOS1_MARK)[-1].strip("-")
        if not tail:
            raise ValueError(f"registry 引用无法解出型号: {model_id!r}")
        return f"chronos1-{tail}-ft"
    if _CHRONOS1_MARK in mid:
        tail = mid.split("/")[-1].split(_CHRONOS1_MARK)[-1].strip("-")
        if not tail:
            raise ValueError(f"model_id 无法解出型号: {model_id}")
        return f"chronos1-{tail}"
    raise ValueError(
        f"未知模型家族，layout 无映射: {model_id}（请在 "
        f"rag_tsfm/result/layout.model_dir 显式登记，如 chronos2-* / "
        f"moirai-* 等）")


def dataset_dir(dataset_name: str) -> str:
    """数据集级目录名：原样使用（原始数据集来源；细节参数不进路径）。"""
    name = str(dataset_name)
    if not name or "/" in name:
        raise ValueError(f"非法数据集目录名: {dataset_name!r}")
    return name


def algo_dir(retrieval_name: str) -> str:
    """算法级目录名：算法种类原样（与 factory 注册表同构；算法内部
    参数与未来 checkpoint 变体不进路径——进 AlgorithmConfig）。"""
    name = str(retrieval_name)
    if not name or "/" in name:
        raise ValueError(f"非法算法目录名: {retrieval_name!r}")
    return name


def rel_path(dataset_name: str, model_id: str, retrieval_name: str) -> str:
    """身份三元组 → 相对分级路径（<ds>/<model_dir>/<algo>/units.json）。"""
    return str(Path(dataset_dir(dataset_name)) / model_dir(model_id)
               / algo_dir(retrieval_name) / UNITS_FILENAME)


def units_path(unit_config) -> Path:
    """UnitConfig → 叶子文件绝对/相对路径（root = unit_config.result_path，
    即分级 result 根目录地址；由调用方决定是否仓库根锚定的绝对路径）。"""
    return Path(unit_config.result_path) / rel_path(
        unit_config.data.dataset_name,
        unit_config.chronos.model_id,
        unit_config.retrieval.name,
    )


def header_for_dirs(dataset_d: str, model_d: str, algo_d: str) -> dict:
    """由**已映射的目录名**构造自描述头（迁移工具/路径反解场景——不再二次
    映射；与 header_from_path 同构）。"""
    for name in (dataset_d, model_d, algo_d):
        if not str(name) or "/" in str(name):
            raise ValueError(f"非法分级目录名: {name!r}")
    return {
        HEADER_KEY: True,
        "layout": LAYOUT_VERSION,
        "dataset": str(dataset_d),
        "model_dir": str(model_d),
        "algo": str(algo_d),
        "rel_path": str(Path(dataset_d) / model_d / algo_d / UNITS_FILENAME),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def header_for(dataset_name: str, model_id: str, retrieval_name: str) -> dict:
    """身份三元组 → 自描述头（model_id 经 model_dir 映射；目录名直入场景
    用 header_for_dirs）。"""
    return header_for_dirs(dataset_dir(dataset_name), model_dir(model_id),
                           algo_dir(retrieval_name))


def header_from_path(path: Path) -> dict:
    """由叶子文件路径反解自描述头（路径末四级 = ds/model_dir/algo/文件名）。
    供 store.append_result 在新建文件时生成头部（无需单元上下文）。"""
    parts = Path(path).parts
    if len(parts) < 4 or parts[-1] != UNITS_FILENAME:
        raise ValueError(
            f"路径不符合分级布局 <root>/<数据集>/<模型>/<算法>/{UNITS_FILENAME}: {path}")
    ds, model_d, algo = parts[-4], parts[-3], parts[-2]
    return {
        HEADER_KEY: True,
        "layout": LAYOUT_VERSION,
        "dataset": ds,
        "model_dir": model_d,
        "algo": algo,
        "rel_path": str(Path(ds) / model_d / algo / UNITS_FILENAME),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def is_header(record) -> bool:
    """记录是否为文件头元素（读取方聚合时跳过）。"""
    return isinstance(record, dict) and bool(record.get(HEADER_KEY))


def check_record_matches(record: dict, header: dict) -> None:
    """落位一致性校验：记录按身份解算的分级路径 ≠ 文件头路径 → fail-loud。
    record 缺 config（旧格式/异常）时跳过校验（由读取方身份过滤兜底）。"""
    cfg = record.get("config")
    if not isinstance(cfg, dict):
        return
    data = cfg.get("data") or {}
    chronos = cfg.get("chronos") or {}
    retrieval = cfg.get("retrieval") or {}
    if not (data.get("dataset_name") and chronos.get("model_id")
            and retrieval.get("name")):
        return
    expected = rel_path(data["dataset_name"], chronos["model_id"],
                        retrieval["name"])
    if expected != header.get("rel_path"):
        raise ValueError(
            f"记录落位与文件头不一致：记录解算 {expected}，"
            f"文件头 {header.get('rel_path')}（身份牌与存储路径脱钩？）")


def iter_leaf_files(root) -> list:
    """root 下全部叶子文件（稳定排序；供聚合读取方使用）。"""
    return sorted(Path(root).glob(f"*/*/*/{UNITS_FILENAME}"))


def load_records(root) -> list:
    """聚合读取：root 下全部叶子文件的记录（跳过文件头，保持追加序）。"""
    records: list = []
    for path in iter_leaf_files(root):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records.extend(r for r in data if not is_header(r))
    return records
