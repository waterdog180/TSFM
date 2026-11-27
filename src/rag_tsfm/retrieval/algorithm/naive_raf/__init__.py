# src/retrieval/algorithm/naive_raf/__init__.py
"""
naive_raf 子包 —— Naive RAF：Chronos 编码器嵌入 + 逐 token L2 检索
==================================================================
即插即用的向量检索算法（无自有权重）；相似度嵌入只取窗口前缀 C。
"""
from .algorithm import NaiveRafAlgorithm, NaiveRafConfig

__all__ = ["NaiveRafAlgorithm", "NaiveRafConfig"]
