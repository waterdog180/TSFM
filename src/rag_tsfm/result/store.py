# src/rag_tsfm/result/store.py
"""
store.py —— 实验结果的存储与身份判重工具
==========================================

【功能边界】
  做：实验结果的追加写入（append_result，多进程安全）与身份判重
      （find_duplicate）；record 的生产在 run_unit，落盘时机归编排层
      （决断 2026-11-27：run_unit 纯函数化，返回 record 由调用方追加）。
  不做：
      - 实验结果的读取、重新格式化与后处理（后续在本子包扩展）；
      - 实验指标的评估计算（run_unit）。

【存储形态】
  JSON 列表文件：每条记录自带全量 UnitConfig 快照（身份牌）与全量测试
  结果（逐切片明细 + 聚合指标）；多次单元实验的结果在同一文件内累积。

【并发安全（多卡执行拓扑决断 2026-11-27）】
  - 多卡拓扑下每设备一个 worker 进程并发追加同一结果文件——append_result
    的"读取 → 追加 → 整体写回"无锁必然竞写损坏；
  - 互斥实现 = 伴生锁文件（<result>.lock）+ fcntl.flock（POSIX；项目运行
    环境为 Linux）。锁粒度 = 整个读改写（文件毫秒级，多 worker 锁竞争可
    忽略）；worker 完成一个单元即落盘（单元完成即刻持久，父进程崩溃不丢
    已完成单元）；
  - find_duplicate 读侧加 LOCK_SH 共享锁：编排层判重预筛不会读到写一半的
    文件；伴生 .lock 文件残留为已知形态（与结果文件同目录、随结果文件
    生命周期，可随结果文件一并清理）。
"""

import fcntl
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _lock_path(path: Path) -> Path:
    """结果文件的伴生锁文件路径（<result>.lock）。"""
    return path.with_suffix(path.suffix + ".lock")


def _is_header(record) -> bool:
    """记录是否为分级布局的自描述文件头（判重聚合时跳过；延迟导入避环）。"""
    from rag_tsfm.result import layout
    return layout.is_header(record)


def append_result(result_path, record: dict) -> None:
    """实验结果追加写入（多进程安全）：flock 互斥下的"读取 → 追加 → 整体写回"。

    文件不存在则新建：首元素写入自描述文件头（分级路径，layout.header_
    from_path），其后才是记录；已存在则读入旧内容、追加本单元记录后整体
    写回（保持 indent 与非 ASCII 原样，便于人工查阅）。父目录按需创建。
    **落位一致性校验**（分级布局 2026-11-29）：已有文件头时，记录按身份
    解算的分级路径 ≠ 文件头路径 → 异常上抛——记录落错文件不可能静默发生。
    JSON 损坏 → 异常上抛（编排层的单元级失败隔离兜底；宁可炸该单元，
    不可静默覆盖既有记录）。
    """
    from rag_tsfm.result import layout   # 延迟导入：避免包初始化环（layout 纯 pathlib）

    path = Path(result_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(_lock_path(path), "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    results = json.load(f)
            else:
                results = [layout.header_from_path(path)]

            if results and layout.is_header(results[0]):
                layout.check_record_matches(record, results[0])

            results.append(record)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    logger.info(f"实验结果已追加写入: {path}")


def find_duplicate(result_path, config_snapshot: dict) -> bool:
    """身份判重：结果文件中存在 config 快照与 config_snapshot 全等 → 视为重复。

    config_snapshot 为当前单元的全量身份快照（asdict(unit_config)，由调用方
    序列化）。批量形态 filter_duplicates 的单条便捷封装（语义一致）。
    """
    return filter_duplicates(result_path, [config_snapshot])[0]


def filter_duplicates(result_path, config_snapshots: list) -> list:
    """批量身份判重（编排层判重预筛专用）：同一结果文件只读一次。

    逐快照语义与 find_duplicate 完全一致：快照与任一记录的 config 全量相等
    → True；文件不存在 / JSON 损坏不可读 / 格式异常 → 全部 False（记警告，
    宁可重跑一次追加重复记录，也不可误跳真实实验）。读取经伴生锁文件的
    LOCK_SH 共享锁（与 append_result 的 LOCK_EX 互斥——不会读到写一半的
    文件）。返回顺序与 config_snapshots 一致。
    """
    path = Path(result_path)
    n = len(config_snapshots)
    if not path.exists():
        return [False] * n

    try:
        with open(_lock_path(path), "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_SH)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    records = json.load(f)
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"结果文件读取失败，保守视为无重复: {path} ({e})")
        return [False] * n

    if not isinstance(records, list):
        logger.warning(f"结果文件格式异常（非列表），保守视为无重复: {path}")
        return [False] * n

    known_configs = [
        record.get("config") for record in records
        if isinstance(record, dict) and not _is_header(record)
    ]
    return [any(c == snap for c in known_configs) for snap in config_snapshots]
