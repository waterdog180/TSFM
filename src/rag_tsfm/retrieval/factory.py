# src/rag_tsfm/retrieval/factory.py
"""
factory.py —— 检索管线统一工厂（retrieval 子包唯一对外入口）
============================================================

【要点提示】
  - 分发依据 = RetrievalConfig.name；
  - 注册表显式登记（name → 规格）：规格 = (算法配置类, 构建入口)。构建知识
    留在算法模块内（Config 随算法走，镜像原仓库 base.py 的注册思路）；
    新增算法 = 新建 algorithm/<name>/ 子包 + 在本表登记一行，其余零改动；
  - no_retrieval 与其它算法并列：同样登记、同样构建出算法实例，其"无检索"
    语义由算法自身的空实现承担（build_library→None、resolve_hits→全空命中），工厂
    不做任何特殊分支；
  - 算法配置校验 fail-loud（构建期拦截配置错误，不带病进建库）：
    类型不符 / no_retrieval 携带非 None 配置 / 检索算法缺 top_k → 直接报错；
  - 窗口几何双轨：本工厂入参的 context_length / prediction_length 是数据域
    C/H（DataConfig，测试流生产）；检索窗口几何 Cr/Hr 读自 RetrievalConfig
    的同名字段，注入管线透传算法建库——当前算法要求 Cr == C（naive_raf /
    cnn 内校验，不等长处理机制 TODO），拆分为适配未来算法预留；
  - algorithm_config_cls(name)：注册表查询入口，供 config.loader 动态发现
    算法配置类（镜像原仓库"config_loader 经注册表动态发现"；依赖方向
    config → retrieval 单向，本包不 import config）。
"""

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from .pipeline import RetrievalPipeline
from .assemble import build_segment_markers
from .algorithm.no_retrieval import NoRetrievalAlgorithm, NO_RETRIEVAL_NAME
from .algorithm.random import RandomRetrievalAlgorithm, RandomRetrievalConfig
from .algorithm.naive_raf import NaiveRafAlgorithm, NaiveRafConfig
from .algorithm.cnn import CnnRafAlgorithm, CnnRafConfig
from .algorithm.transformer import TransformerRafAlgorithm, TransformerRafConfig
from .algorithm.self_leak import SelfLeakAlgorithm, SELF_LEAK_NAME

logger = logging.getLogger(__name__)


@dataclass
class _AlgorithmSpec:
    """注册表规格：算法配置类（校验用）+ 构建入口（构建知识归算法模块）。"""
    config_cls: Optional[type]   # None = 无配置算法（no_retrieval）
    build_fn: Callable


# 显式注册表：新增检索算法时在此登记一行（并从对应算法子包 import）
_REGISTRY: dict[str, _AlgorithmSpec] = {
    NO_RETRIEVAL_NAME: _AlgorithmSpec(config_cls=None, build_fn=NoRetrievalAlgorithm.build),
    "random_retrieval": _AlgorithmSpec(config_cls=RandomRetrievalConfig, build_fn=RandomRetrievalAlgorithm.build),
    "naive_raf": _AlgorithmSpec(config_cls=NaiveRafConfig, build_fn=NaiveRafAlgorithm.build),
    "cnn": _AlgorithmSpec(config_cls=CnnRafConfig, build_fn=CnnRafAlgorithm.build),
    "transformer": _AlgorithmSpec(config_cls=TransformerRafConfig, build_fn=TransformerRafAlgorithm.build),
    SELF_LEAK_NAME: _AlgorithmSpec(config_cls=None, build_fn=SelfLeakAlgorithm.build),
}


def algorithm_config_cls(name: str) -> Optional[type]:
    """按分发名查算法配置类（config.loader 动态发现的入口；镜像原仓库
    "config_loader 经注册表动态发现"）。

    未注册名 fail-loud（列出已注册算法）；no_retrieval 返回 None（无独立
    配置）。"""
    spec = _REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"检索算法 '{name}' 尚未注册，当前支持: {sorted(_REGISTRY)}")
    return spec.config_cls


def build_retrieval_pipeline(
    retrieval_config, algorithm_config, pipeline,
    context_length: int, prediction_length: int, lib_build_batch_size: int,
) -> RetrievalPipeline:
    """统一工厂入口：分发算法 → 校验算法配置 → 构建算法 → 包装成检索管线。

    run_unit 唯一调用的接口；调用方随后 prepare(train_seqs) 建库、
    resolve_hits(test_seqs, query_limit) 批检索、
    iter_test_samples(test_seqs, hits_list) 按预解析命中组装测试样本流。
    本函数不做建库
    （建库是运行时资源动作，与"构建配置对象"分离）。
    入参的 context_length / prediction_length 是数据域 C/H（DataConfig）；
    检索域 Cr/Hr 从 retrieval_config 的同名字段读取（见模块头"窗口几何
    双轨"）。
    """
    name = getattr(retrieval_config, "name", None)
    if not name:
        raise ValueError("RetrievalConfig 缺少分发字段 name")
    spec = _REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"检索算法 '{name}' 尚未注册，当前支持: {sorted(_REGISTRY)}")

    # 候选时间过滤开关（TODO-F 质疑性实验预留，2026-11-28）：逻辑后置开发，
    # 非 None 一律构建期拦截（不带病进建库，镜像工厂校验惯例）
    time_filter = getattr(retrieval_config, "time_filter", None)
    if time_filter is not None:
        raise ValueError(
            f"RetrievalConfig.time_filter='{time_filter}' 的过滤逻辑尚未实现"
            "（TODO-F 后置开发；当前仅支持 None = 不过滤）")

    # 算法配置校验（fail-loud）
    if spec.config_cls is None:
        if algorithm_config is not None:
            raise TypeError(
                f"算法 '{name}' 无需 AlgorithmConfig，实际传入 {type(algorithm_config).__name__}"
            )
        # marker 禁携仅限 no_retrieval（"无检索即无片段间边界"）；leak_self
        # 同为无算法配置臂，但泄露命中占据标准命中槽位、存在片段间边界，
        # marker 有意义（marker 训练权重的信道容量探测用），允许携带。
        if name == NO_RETRIEVAL_NAME:
            marker_fields = (getattr(retrieval_config, "marker_head_len", None),
                             getattr(retrieval_config, "marker_head_value", None),
                             getattr(retrieval_config, "marker_tail_len", None),
                             getattr(retrieval_config, "marker_tail_value", None))
            if any(f is not None for f in marker_fields):
                raise ValueError(
                    f"算法 '{name}' 不携带检索标记参数（marker_* 应全为 None）——"
                    "段间标记属检索增强组装语义，无检索即无片段间边界")
    elif not isinstance(algorithm_config, spec.config_cls):
        raise TypeError(
            f"算法 '{name}' 的 AlgorithmConfig 应为 {spec.config_cls.__name__}，"
            f"实际为 {type(algorithm_config).__name__}"
        )

    # 自泄露探针几何校验（fail-loud）：自命中按数据域 C+H 构造（查询上下文
    # ⊕ 真值未来），要求检索域与数据域几何一致（Cr==C 且 Hr==H），否则
    # 命中槽位几何与还原命中不同构（marker 绝对位置口径随之漂移）。
    if name == SELF_LEAK_NAME:
        cr = getattr(retrieval_config, "context_length", None)
        hr = getattr(retrieval_config, "prediction_length", None)
        if cr != context_length or hr != prediction_length:
            raise ValueError(
                f"leak_self 要求检索域几何与数据域一致（Cr==C 且 Hr==H）："
                f"实际 Cr={cr}, C={context_length}, Hr={hr}, H={prediction_length}"
                "——自命中窗口按数据域 C+H 构造")

    # 段间标记规格（构建期解析与校验：配对/长度/值模式 fail-loud，见 assemble）
    segment_markers = build_segment_markers(
        getattr(retrieval_config, "marker_head_len", None),
        getattr(retrieval_config, "marker_head_value", None),
        getattr(retrieval_config, "marker_tail_len", None),
        getattr(retrieval_config, "marker_tail_value", None),
    )
    if segment_markers.head_len or segment_markers.tail_len:
        # 模式为字符串（V6.2 起 SegmentMarkers 载模式串，解析移至拼装期
        # ——自适应模式依赖逐样本上下文）；len>0 时 mode 必非空（构建期
        # 枚举校验保证）
        logger.info(f"段间标记已启用: head={segment_markers.head_len}×"
                    f"{segment_markers.head_mode or '—'}, tail={segment_markers.tail_len}×"
                    f"{segment_markers.tail_mode or '—'}（末段尾部=预测起点，不插）")

    algorithm = spec.build_fn(retrieval_config, algorithm_config, pipeline)
    return RetrievalPipeline(
        algorithm,
        context_length, prediction_length,                       # 数据域 C/H：测试流生产
        retrieval_config.context_length, retrieval_config.prediction_length,  # 检索域 Cr/Hr：库窗口几何
        lib_build_batch_size,
        segment_markers=segment_markers,                         # 段间标记规格（拼接期消费）
    )
