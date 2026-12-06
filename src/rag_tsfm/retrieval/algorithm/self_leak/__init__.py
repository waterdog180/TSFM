# src/rag_tsfm/retrieval/algorithm/self_leak/__init__.py
"""
self_leak 子包 —— 自泄露神谕探针臂（检索增强信道容量上界）
============================================================
把查询自身 C+H 窗口塞进标准命中槽位（主动数据泄露）；泄露语义由管线层
按 LEAK_SELF_HIT 能力标志执行，本子包为协议空壳（不建库、占位命中）。
"""
from .algorithm import SELF_LEAK_NAME, SelfLeakAlgorithm

__all__ = ["SELF_LEAK_NAME", "SelfLeakAlgorithm"]
