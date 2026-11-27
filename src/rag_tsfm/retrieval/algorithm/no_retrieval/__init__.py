# src/retrieval/algorithm/no_retrieval/__init__.py
"""
no_retrieval 子包 —— 无检索基线算法（与其它检索算法并列统一）
==============================================================
无库、无命中、无参数；查询窗口仅经共享拼接协议做实例归一化。
"""
from .algorithm import NO_RETRIEVAL_NAME, NoRetrievalAlgorithm

__all__ = ["NO_RETRIEVAL_NAME", "NoRetrievalAlgorithm"]
