# src/rag_tsfm/result/__init__.py
"""
result 子包 —— 实验结果的存储与后续处理
========================================

当前内容：从 run_unit / manager 迁入的存储工具（store.py）——
  append_result(result_path, record)             实验结果追加写入（JSON 列表；
                                                 多进程 flock 安全）
  find_duplicate(result_path, config_snapshot)   身份判重（单条便捷封装）
  filter_duplicates(result_path, snapshots)      批量身份判重（编排层判重
                                                 预筛专用：同一文件一次读取）

record 的生产在 run_unit（纯函数返回，身份牌 = asdict(unit_config) 全量
快照），落盘时机归编排层（多卡执行拓扑决断 2026-11-27）。
后续开发：实验结果的读取、重新格式化与后处理功能在本子包扩展。
"""
from .store import append_result, filter_duplicates, find_duplicate

__all__ = ["append_result", "filter_duplicates", "find_duplicate"]
