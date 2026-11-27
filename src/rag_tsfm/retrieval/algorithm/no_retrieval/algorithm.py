# src/retrieval/algorithm/no_retrieval/algorithm.py
"""
no_retrieval/algorithm.py —— 无检索基线算法（与其它检索算法并列统一）
======================================================================

【定位】四方法对比中的"无检索"下界：不建库、不检索、无参数；查询窗口
仅经共享拼接协议做实例归一化（assemble_context 的空命中退化路径）。

【与原仓库的差异】原仓库把 no_retrieval 作为哨兵值（build_algorithm 返回
None，run_unit 开基线分支）；本实现将其登记为普通算法——与 naive_raf /
random 走完全相同的管线框架与代码路径，run_unit 与管线对其零分支，
"无检索"语义完全由本类的空实现承担：build_library → None、
resolve_hits → 全空命中。

【配置】无算法独立参数（AlgorithmConfig 为 None）；RetrievalConfig 除
name 外的其余参数按约定为 None。
"""

from ..base import RetrievalAlgorithmBase

# 分发名（RetrievalConfig.name 的取值之一）
NO_RETRIEVAL_NAME = "no_retrieval"


class NoRetrievalAlgorithm(RetrievalAlgorithmBase):
    """无检索算法：空建库、空命中，其余全部交由共享协议层。"""

    @classmethod
    def build(cls, retrieval_config, algorithm_config, pipeline):
        """工厂构建入口：无算法配置（algorithm_config 应为 None，工厂已校验）。"""
        return cls()

    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """无检索：不建库（返回 None；lib_build_batch_size 等参数不消费）。"""
        return None

    def resolve_hits(self, query_windows, library) -> list:
        """无检索：全部查询零命中 → 共享拼接层逐查询退化为"仅归一化"路径。

        返回与查询顺序一一对齐的空命中列表（批接口协议，见 base.py）。
        """
        return [[] for _ in query_windows]
