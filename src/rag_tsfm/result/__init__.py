# src/result/__init__.py
"""
result 子包 —— 实验结果的存储与后续处理
========================================

当前内容：从 run_unit / manager 迁入的存储工具（store.py）——
  append_result(result_path, record)            实验结果追加写入（JSON 列表）
  find_duplicate(result_path, config_snapshot)  身份判重（manager skip 判重）

record 的生产仍在 run_unit（身份牌 = asdict(unit_config) 全量快照）。
后续开发：实验结果的读取、重新格式化与后处理功能在本子包扩展。
"""
from .store import append_result, find_duplicate

__all__ = ["append_result", "find_duplicate"]
