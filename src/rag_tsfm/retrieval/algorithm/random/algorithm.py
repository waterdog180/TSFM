# src/retrieval/algorithm/random/algorithm.py
"""
random/algorithm.py —— 均匀随机检索基线（"检索库有用性"的下界探针）
======================================================================

【定位】（镜像原仓库 random_retrieval.py）随机基线的本义是"无信息检索"：
不做任何嵌入、不碰 Chronos pipeline（任何相似度计算都是作弊）。它的作用
是探测增强增益的来源——若检索型算法不能稳定胜过它，则增益来自"拼接本身"
（多给了更长的上下文）而非"检索本身"。

【要求（镜像原仓库）】
  - 建库口径与向量型算法逐字一致（共享 enumerate_library_windows，
    步长 step_size 由本算法配置携带），库 = 候选窗口引用集合；
  - 选择 = 每查询均匀随机抽样 top_k 条（不放回）；候选数不足时全取；
  - 确定性：实例级专属 RNG，种子来自算法配置（按用途分离，独立于 Chronos
    采样种子），首次使用懒创建，跨查询推进同一条随机流、不重置
    （同 config 重跑逐位复现）；
  - 命中交付 Cr+Hr 全窗（随机的过去 + 随机的未来），拼接走共享协议层；
  - 全程 CPU 毫秒级（枚举 + 抽样 + 切段），不消费建库批大小。
"""

import logging
from dataclasses import dataclass

import numpy as np

from ..base import RetrievalAlgorithmBase
from ...windows import enumerate_library_windows
from ...library import CandidateWindows

logger = logging.getLogger(__name__)


@dataclass
class RandomRetrievalConfig:
    """随机检索算法独立参数（挂 unit_config.algorithm；镜像原仓库同名字段）。

    seed      随机检索专属种子（种子按用途分离；
              同 config 重跑逐位复现的承诺来源）；
    step_size 候选窗口枚举步长（镜像原仓库 RandomRetrievalConfig；
              原论文实验取 8，默认 1 镜像原仓库缺省）。
    """
    seed: int = 42
    step_size: int = 1


class RandomRetrievalAlgorithm(RetrievalAlgorithmBase):
    """均匀随机检索：无权重、无嵌入、无相似度，只有"选 k 条"这一件事。"""

    def __init__(self, config: RandomRetrievalConfig, top_k: int):
        self.config = config
        self.top_k = top_k     # 每查询抽取条数（RetrievalConfig 通用参数，工厂注入）
        self._rng = None       # 实例级专属 RNG，首次使用懒创建

    @classmethod
    def build(cls, retrieval_config, algorithm_config: RandomRetrievalConfig, pipeline):
        """工厂构建入口：top_k 取自 RetrievalConfig 通用参数（fail-loud 校验）。"""
        top_k = getattr(retrieval_config, "top_k", None)
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"random_retrieval 需要 RetrievalConfig.top_k >= 1，实际 {top_k}")
        return cls(algorithm_config, top_k)

    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """建库 = 候选窗口引用集合枚举（无嵌入；建库批大小参数不消费）。

        口径与向量型算法逐字一致：同枚举函数、同步长来源（本算法配置），
        保证对比实验的候选宇宙相同——只有"怎么选"不同。
        """
        refs = enumerate_library_windows(
            train_seqs, context_length, prediction_length, self.config.step_size,
        )
        logger.info(f"random 候选窗口集合就绪: {len(refs)} 个（步长 {self.config.step_size}）")
        return CandidateWindows(refs=refs)

    def resolve_hits(self, query_windows, library: CandidateWindows) -> list:
        """批检索：逐查询均匀随机抽样 top_k 条（不放回；候选不足时全取）。

        **逐查询循环抽样，刻意不做向量化批量抽样**：随机流的推进顺序必须
        与旧逐切片实现逐查询一致（RNG 跨查询推进同一条流、首次使用懒创建，
        与原仓库"实例级 RNG"口径一致）——这是 MR2"数值不变、可与旧记录
        对拍"承诺的承诺点；空候选时全部查询返回空命中。
        """
        if self._rng is None:
            self._rng = np.random.default_rng(self.config.seed)
        refs = library.refs
        n = len(refs)
        if n == 0:
            return [[] for _ in query_windows]
        k = min(self.top_k, n)
        hits = []
        for _ in query_windows:
            picked = self._rng.choice(n, size=k, replace=False)
            hits.append([refs[j] for j in picked])
        return hits
