# src/result/store.py
"""
store.py —— 实验结果的存储与身份判重工具
==========================================

【功能边界】
  做：实验结果的追加写入（append_result）与身份判重（find_duplicate）；
      record 的生产仍在 run_unit。
  不做：
      - 实验结果的读取、重新格式化与后处理（后续在本子包扩展）；
      - 实验指标的评估计算（run_unit）。

【存储形态】
  JSON 列表文件：每条记录自带全量 UnitConfig 快照（身份牌）与全量测试
  结果（逐切片明细 + 聚合指标）；多次单元实验的结果在同一文件内累积。
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def append_result(result_path, record: dict) -> None:
    """实验结果追加写入：JSON 列表文件的"读取 → 追加 → 整体写回"。

    文件不存在则新建空列表；已存在则读入旧记录、追加本单元记录后整体写回
    （保持 indent 与非 ASCII 原样，便于人工查阅）。父目录按需创建。
    """
    path = Path(result_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = []

    results.append(record)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"实验结果已追加写入: {path}")


def find_duplicate(result_path, config_snapshot: dict) -> bool:
    """身份判重：结果文件中存在 config 快照与 config_snapshot 全等 → 视为重复。

    config_snapshot 为当前单元的全量身份快照（asdict(unit_config)，由调用方
    序列化）。保守策略：结果文件不存在 / JSON 损坏不可读 / 格式异常 → 记警告
    后视为无重复（宁可重跑一次追加重复记录，也不可误跳真实实验）。
    """
    path = Path(result_path)
    if not path.exists():
        return False

    try:
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"结果文件读取失败，保守视为无重复: {path} ({e})")
        return False

    if not isinstance(records, list):
        logger.warning(f"结果文件格式异常（非列表），保守视为无重复: {path}")
        return False

    for record in records:
        if isinstance(record, dict) and record.get("config") == config_snapshot:
            return True
    return False
