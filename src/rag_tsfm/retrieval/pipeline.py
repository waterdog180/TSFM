# src/rag_tsfm/retrieval/pipeline.py
"""
pipeline.py —— 检索管线封装：三段式统一接口 + 测试样本结构
==========================================================

【要点提示】
  - 三段式（性能优化决断 2026-11-21，替代旧两段式）：
      1. prepare（建库，单元内一次）——显式建库让建库失败早于推理暴露，
         manager 的失败隔离可区分"建库失败"与"预测失败"两类错误；
      2. resolve_hits（批检索，单元内一次）——在枚举源头收集全部查询窗口
         （只留查询，真值/insample 属评估域数据、阶段三现场重切，不跨阶段
         缓存）交给算法批接口，返回与枚举顺序对齐的命中列表；库外环打分
         要求一次拿到全部查询，旧"逐切片 find_hits 惰性产流"接口作废；
      3. iter_test_samples（组装产流，惰性）——按预解析命中重新消费测试
         窗口枚举（引用式现场重切），逐切片命中还原 → 共享拼接 →
         TestSample；消费方（run_unit）按微批消费并逐切片评估；
  - 全算法无分支：no_retrieval 的 build_library 返回 None、resolve_hits
    返回全空命中，assemble_context 对空命中自动退化为"仅归一化"——无检索
    方法与检索算法走完全相同的代码路径；
  - 泄露探针能力标志（2026-12-05）：算法经 LEAK_SELF_HIT=True 声明自泄露
    能力（当前仅 leak_self 探针臂），阶段三据此用"查询⊕真值"合成命中
    （泄露必须由管线层执行——真值未来被协议隔离在算法可见域之外），此后
    与真实命中共用同一 assemble 路径；其余算法零感知；
  - query_limit 是纯数量参数：批检索必须在枚举源头截断（库外环要求全部
    查询一次到位，惰性截断已不可能）。消费方（run_unit）按评估域 max_test
    换算成数量传入，本层不解释其评估含义——retrieval 不感知评估域语义；
  - 管线实例即单元生命周期：train_seqs / 库都挂在实例上，单元结束随实例
    释放，不跨单元复用（命中列表由消费方显式传参，不持久化）；
  - 窗口几何双轨：context_length / prediction_length 是数据域 C/H（测试流
    生产：查询上下文与真值/insample 切片，DataConfig 口径）；
    retrieval_context_length / retrieval_prediction_length 是检索域 Cr/Hr
    （库窗口几何 = Cr+Hr，来自 RetrievalConfig，工厂注入）——两套口径互
    不混用，当前算法要求 Cr == C（各算法内校验），拆分为适配未来算法预留。
"""

import logging
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .windows import iter_test_windows, restore_window
from .assemble import assemble_context, SegmentMarkers, SEGMENT_MARKERS_NONE

logger = logging.getLogger(__name__)


@dataclass
class TestSample:
    """单个测试切片的完整交付物（run_unit 消费 + 溯源元数据）。

    context      增强上下文（归一化域，拼接完成、可直接喂给 Chronos）；
    mean / std   查询自身的归一化统计量（run_unit 反归一化预测用）；
    ground_truth 真值 H 段（真实尺度，评估用）；
    insample     预测起点之前的最后 C 个点（真实尺度，MASE 缩放项用；
                 决断 2026-11-26 镜像原仓库 max_history=C 截断口径）；
    series_idx   溯源元数据（逐切片明细记录用）；
    roll         滚动窗口序号（0 起，num_rolls>1 的多窗诊断溯源用；
                 决断 2026-11-26 进逐切片记录）。
    """
    series_idx: int
    roll: int
    context: np.ndarray
    mean: float
    std: float
    ground_truth: np.ndarray
    insample: np.ndarray


class RetrievalPipeline:
    """检索管线：切片 → 检索 → 还原 → 拼接的生产者（三段式统一接口）。

    由工厂（factory.build_retrieval_pipeline）构建：算法实例在工厂内按
    RetrievalConfig.name 分发产生。本类只依赖算法的最小协议
    （build_library / resolve_hits，见 algorithm/base.py），对具体算法
    零感知——新增算法不需要改本类。
    """

    def __init__(
        self, algorithm,
        context_length: int, prediction_length: int,                       # 数据域 C/H
        retrieval_context_length: int, retrieval_prediction_length: int,   # 检索域 Cr/Hr
        lib_build_batch_size: int,
        segment_markers: SegmentMarkers = SEGMENT_MARKERS_NONE,
    ):
        self._algorithm = algorithm
        # 数据域 C/H：测试流生产（查询上下文与真值/insample 切片，DataConfig 口径）
        self._context_length = context_length
        self._prediction_length = prediction_length
        # 检索域 Cr/Hr：库窗口几何（RetrievalConfig.context_length /
        # prediction_length，工厂注入），透传算法建库；当前算法要求 Cr == C。
        self._retrieval_context_length = retrieval_context_length
        self._retrieval_prediction_length = retrieval_prediction_length
        # 建库批大小：系统资源参数（嵌入前向微批），透传给算法建库阶段；
        # 打分块粒度由算法按显存预算自行推导，不消费本参数。
        self._lib_build_batch_size = lib_build_batch_size
        # 段间标记规格（工厂构建期解析；拼接期消费，不影响检索评分与枚举）
        self._segment_markers = segment_markers
        self._train_seqs = None    # prepare 后持有：命中还原按引用现切训练库
        self._library = None       # prepare 后由算法产出（no_retrieval 为 None）

    def prepare(self, train_seqs) -> None:
        """建库（单元内一次）：库构建委托算法；no_retrieval 为空操作（库=None）。

        train_seqs 在此持有——命中还原需要按引用回切训练长序列。
        建库窗口几何为检索域 Cr/Hr（透传算法；与数据域 C/H 解耦）。
        """
        self._train_seqs = train_seqs
        self._library = self._algorithm.build_library(
            train_seqs, self._retrieval_context_length, self._retrieval_prediction_length,
            self._lib_build_batch_size,
        )
        logger.info(f"检索管线建库完成（算法={type(self._algorithm).__name__}）")

    # ------------------------------------------------------------------
    # 阶段二：批检索（单元内一次）
    # ------------------------------------------------------------------
    def resolve_hits(self, test_seqs, query_limit: int = 0,
                     num_rolls: int = 1, distance: int | None = None) -> list:
        """批检索：收集全部查询窗口交给算法批接口，返回按序命中列表。

        内部消费测试窗口枚举收集查询——**只留查询窗口**：真值 / insample
        属评估域数据，阶段三重新枚举现场重切，不跨阶段缓存（引用式）。
        query_limit > 0 时在枚举源头截断（消费方按 max_test 换算的数量
        上限；0 = 全部）。num_rolls / distance 为测试切片滚动口径（语义见
        windows.iter_test_windows），原样透传——与阶段三共享同一枚举。
        返回与枚举顺序一一对齐的命中列表
        [[(series_idx, window_start), ...], ...]，长度 = 实际查询数。
        """
        queries = []
        for _, _, query_window, _, _ in iter_test_windows(
            test_seqs, self._context_length, self._prediction_length,
            num_rolls=num_rolls, distance=distance,
        ):
            queries.append(query_window)
            if query_limit > 0 and len(queries) >= query_limit:
                break
        if not queries:
            return []
        return self._algorithm.resolve_hits(queries, self._library)

    # ------------------------------------------------------------------
    # 阶段三：按预解析命中组装测试样本（惰性产流，消费方微批消费）
    # ------------------------------------------------------------------
    def iter_test_samples(self, test_seqs, hits_list,
                          num_rolls: int = 1,
                          distance: int | None = None) -> Iterator[TestSample]:
        """按预解析命中组装测试样本（惰性生成器）。

        重新消费测试窗口枚举现场重切（引用式：真值 / insample 不跨阶段
        缓存）；按切片序号取该查询的命中 → 按引用还原命中段 → 共享拼接
        协议产出（增强上下文, mean, std）→ 打包 TestSample。
        num_rolls / distance 必须与阶段二 resolve_hits 收到的取值逐字一致
        ——两阶段共享同一枚举口径；枚举产出的切片数必须与 hits_list
        长度一致——同一枚举函数、同一输入，构造上必然一致；不一致属
        内部错误，fail-loud。
        """
        produced = 0
        for i, (series_idx, roll, query_window, ground_truth, insample) in enumerate(
            iter_test_windows(
                test_seqs, self._context_length, self._prediction_length,
                num_rolls=num_rolls, distance=distance,
            )
        ):
            if i >= len(hits_list):
                break
            refs = hits_list[i]
            if getattr(self._algorithm, "LEAK_SELF_HIT", False):
                # 自泄露神谕探针（leak_self，能力标志协议扩展 2026-12-05）：
                # 命中窗口 = 查询上下文 ⊕ 其真值未来——查询自身的 C+H 窗口
                # 占据标准命中槽位（几何与还原命中同构），主动数据泄露刺探
                # 参考通道的信道容量上界。占位命中内容不消费；泄露必须由
                # 管线层执行——真值未来被协议隔离在算法可见域之外；本分支
                # 之后与真实命中共用同一条 assemble 路径（归一化/对齐/
                # 标记逐位同构），测的是标准组装口径下的信道容量。
                hit_windows = [np.concatenate([query_window, ground_truth])]
            else:
                hit_windows = [
                    restore_window(self._train_seqs, ref,
                                   self._retrieval_context_length, self._retrieval_prediction_length)
                    for ref in refs
                ]
            context, mean, std = assemble_context(query_window, hit_windows,
                                                  markers=self._segment_markers)
            produced += 1
            yield TestSample(
                series_idx=series_idx, roll=roll, context=context,
                mean=mean, std=std,
                ground_truth=ground_truth, insample=insample,
            )
        if produced != len(hits_list):
            raise RuntimeError(
                f"测试流枚举切片数（{produced}）与批检索返回的查询数"
                f"（{len(hits_list)}）不一致——内部错误（枚举/截断口径漂移）"
            )
