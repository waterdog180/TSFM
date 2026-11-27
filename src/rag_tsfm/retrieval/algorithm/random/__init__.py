# src/retrieval/algorithm/random/__init__.py
"""
random 子包 —— 均匀随机检索基线（"检索库有用性"的下界探针）
============================================================
无嵌入、无相似度；候选宇宙与向量型算法同口径，选择 = 均匀随机抽样（不放回）。
"""
from .algorithm import RandomRetrievalAlgorithm, RandomRetrievalConfig

__all__ = ["RandomRetrievalAlgorithm", "RandomRetrievalConfig"]
