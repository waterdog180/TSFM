"""random_retrieval.py — 随机检索基线（四方法对比的下界，T1）。

定位（研究思路 §6 最小可行实验的四方法之一）：
    No Retrieval / Random Retrieval / Fixed Retrieval(naive_raf) /
    Learned Retrieval(window_encoder)。Random 是"检索库有用性"的下界
    探针——与 RAF 论文 D.2 的 random 消融同口径：随机挑选库窗口做
    增强拼接。若 Learned 不能稳定胜过 Random，则增益来自"拼接本身"
    （多给了 2C+H 长度的上下文）而非"检索本身"。

设计要点：
- needs_weights=False，无任何嵌入计算（不碰 Chronos pipeline）——
  随机基线的本义就是"无信息检索"，任何相似度计算都是作弊；
- 建库口径与 naive_raf / window_encoder 逐字一致（i + C + H <= 序列长，
  步长 step_size），仅"怎么选 top_n"换成均匀随机抽样（不放回）；
- 拼接协议走共享 assemble_augmented_context（归一化/对齐/2C+H），
  检索可学 / 可固定 / 可随机，拼接协议不可学；
- 确定性：实例级 RNG，seed 来自 Config（同 config 重跑逐位复现），
  与 chronos_config.sampling_seed 的"config 里声明的种子即承诺"同哲学。

数值口径说明：随机基线不需要库嵌入缓存，成本 = 枚举 + 抽样 + 切段，
  全程 CPU 毫秒级，是四方法中最便宜的单元。
"""

from dataclasses import dataclass

import numpy as np

from RAG_TSFM.config_util.primitives import _check

from .base import RetrievalAlgorithm, enumerate_library_windows, register_retrieval
from .naive_raf import assemble_augmented_context


@dataclass
class RandomRetrievalConfig:
    """随机检索算法参数（全部为运行时字段——无权重，无身份）。"""

    top_n: int = 1
    step_size: int = 1
    seed: int = 42
    name: str = "random_retrieval"

    def __post_init__(self) -> None:
        if self.name != "random_retrieval":
            raise ValueError(
                f"RandomRetrievalConfig.name 必须为 'random_retrieval'，实际为 {self.name!r}"
            )
        for field_name in ("top_n", "step_size", "seed"):
            _check(f"random_retrieval.{field_name}", getattr(self, field_name), int)
        if self.top_n < 1:
            raise ValueError(f"random_retrieval.top_n 应 >= 1，实际 {self.top_n}")
        if self.step_size < 1:
            raise ValueError(f"random_retrieval.step_size 应 >= 1，实际 {self.step_size}")
        if self.seed < 0:
            raise ValueError(f"random_retrieval.seed 应 >= 0，实际 {self.seed}")


@register_retrieval("random_retrieval")
class RandomRetrievalAlgorithm(RetrievalAlgorithm):
    """均匀随机检索（无权重、无嵌入、无相似度）。"""

    config_class = RandomRetrievalConfig  # 供 config_loader 动态发现并挂载（漏写 = 裸 dict 传入 → 运行期 AttributeError）
    needs_weights = False                 # 无权重算法：即插即用
    supports_augment = True               # 增强上下文 = 2C+H（共享拼接协议口径）

    def __init__(self, config):
        super().__init__(config)
        # 实例级 RNG：首次使用时懒创建。augment 每批调用推进同一条
        # 随机流——同 config + 同查询序列 → 逐位复现；跨批不重置
        # （重置会让等长批次拿到同一串随机索引，削弱"随机"语义）。
        self._rng: np.random.Generator | None = None

    def augment(
        self,
        train_df,
        pipeline,
        context_tensor_matrix,
        prediction_length: int,
    ):
        # pipeline 参数刻意不用：随机基线不做任何嵌入（见模块 docstring）
        test_length = len(context_tensor_matrix[0])
        candidates = enumerate_library_windows(
            train_df, test_length, prediction_length, self.config.step_size
        )
        if not candidates:
            # 与 naive_raf 同样的空库口径（fail-loud 交给上层数据校验）
            return assemble_augmented_context([], context_tensor_matrix, self.config.top_n)

        hits = self._sample_match_indices_flat(candidates, len(context_tensor_matrix), self.config.top_n)

        # 命中段 = [随机上下文 C, 随机未来 H]，与 naive 同口径切 (C+H)
        future_and_last_segment = test_length + prediction_length
        best_match_segments = []
        for series_idx, start in hits:
            matching_series = train_df[series_idx]["target"]
            best_match_segments.append(
                matching_series[start:(start + future_and_last_segment)]
            )
        return assemble_augmented_context(best_match_segments, context_tensor_matrix, self.config.top_n)

    # ---- T5 检索质量评估协议 ----
    def retrieve_match_indices(
        self, train_df, pipeline, context_tensor_matrix, prediction_length: int, k: int | None = None
    ):
        """随机 top-k 命中（供检索质量指标：Recall@k 的随机下界 ≈ k/N）。"""
        test_length = len(context_tensor_matrix[0])
        candidates = enumerate_library_windows(
            train_df, test_length, prediction_length, self.config.step_size
        )
        if not candidates:
            return []
        k = k or self.config.top_n
        return self._sample_match_indices_flat(candidates, len(context_tensor_matrix), k)

    # ---- 内部：flat 索引物化（供 augment / retrieve_match_indices 共用）----
    def _sample_match_indices_flat(self, candidates, n_queries: int, top_n: int):
        if self._rng is None:
            self._rng = np.random.default_rng(self.config.seed)
        n_candidates = len(candidates)
        rng = self._rng
        flat = []
        for _ in range(n_queries):
            if n_candidates <= top_n:
                picked = np.arange(n_candidates)
            else:
                picked = rng.choice(n_candidates, size=top_n, replace=False)
            flat.extend(candidates[j] for j in picked)
        return flat
