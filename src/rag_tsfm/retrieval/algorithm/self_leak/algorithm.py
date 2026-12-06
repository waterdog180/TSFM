# src/rag_tsfm/retrieval/algorithm/self_leak/algorithm.py
"""
self_leak/algorithm.py —— 自泄露神谕探针臂（检索增强信道容量上界）
======================================================================

【定位（分支实验决断 2026-12-05）】诊断探针，非检索算法：把查询自身的
  C+H 窗口（上下文 ⊕ 真值未来）塞进标准命中槽位——主动数据泄露。回答
  一个比"检索算法谁优谁劣"更底层的问题——参考通道的信道容量：
  - leak_self ≈ no_retrieval → 参考槽位是死信道（连带着答案的完美参考
    都无法兑现），问题出在组装/模型对参考的利用，检索算法研究的前提
    不成立；
  - leak_self ≪ no_retrieval → 信道通，两者的差值 = 检索增益的机制上界
    （真实检索能吃到其中多少，由 Oracle 扫描实验回答）。

【为什么实现在管线层】泄露所需的数据（查询真值未来）被协议刻意隔离在
  算法可见域之外——resolve_hits 只收查询窗口（防泄露既有设计）。泄露
  只能由持有枚举全量元组 (series_idx, roll, query_window, ground_truth,
  insample) 的管线阶段三执行：pipeline.iter_test_samples 检查本类的
  LEAK_SELF_HIT 能力标志（base 协议可选扩展），合成命中后走标准
  assemble 路径。本类自身是协议空壳：不建库、返回占位命中（长度对齐
  用），与 no_retrieval 同款"零实现"模式。

【口径纪律】
  - 泄露命中走标准 assemble 路径（实例归一化/平移对齐/段间标记与真实
    命中逐位同构）——测的是"标准组装口径下的信道容量"，不是特判通道；
  - 几何约束：Cr==C 且 Hr==H（自命中按数据域 C+H 构造；工厂构建期
    fail-loud 校验）；
  - 探针结果绝不混入主结果表（身份牌 retrieval.name='leak_self' 天然
    可过滤；汇总/可视化按名标注）；MASE 趋零会打爆对数坐标图。
"""

from ..base import RetrievalAlgorithmBase

# 分发名（RetrievalConfig.name 的取值之一）
SELF_LEAK_NAME = "leak_self"


class SelfLeakAlgorithm(RetrievalAlgorithmBase):
    """自泄露神谕探针：协议空壳，泄露语义由管线层按 LEAK_SELF_HIT 执行。"""

    # 能力标志（base 协议可选扩展，默认 False）：管线阶段三据此对每个
    # 查询用"查询上下文 ⊕ 其真值未来"合成命中窗口，跳过按引用还原。
    LEAK_SELF_HIT = True

    @classmethod
    def build(cls, retrieval_config, algorithm_config, pipeline):
        """工厂构建入口：无算法配置（algorithm_config 应为 None，工厂已校验）。"""
        return cls()

    def build_library(self, train_seqs, context_length: int, prediction_length: int, lib_build_batch_size: int):
        """不建库（泄露命中由管线阶段三合成，无需库；返回 None）。"""
        return None

    def resolve_hits(self, query_windows, library) -> list:
        """占位命中（每查询恰好 1 条，与查询顺序一一对齐）。

        命中内容不消费——管线阶段三按 LEAK_SELF_HIT 能力标志用
        查询⊕真值合成命中窗口；占位条目只为维持"命中列表与查询
        一一对应"的批协议（见 base.py）。
        """
        return [[0] for _ in query_windows]
