"""geometry.py — 微调几何派生（D2：算法增强几何 → tokenization 参数）。

背景：算法↔微调唯一真实的耦合轴是【输入几何】。检索增强会改变上下文
长度（如 RAF 的 2C+H 拼接），而 vendored train.py 的 context_length /
min_past 决定 tokenization 窗口与样本过滤。原始包用两份手写 YAML
（raf: 160/60，baseline: 75/30）各自硬编码，正是在手动兜这个耦合——
换检索算法就要人肉抄一份新几何，是静默截断 bug 的温床。

本模块把它变成一条显式规则：

    context_length = Spec 覆写（若有）或算法增强窗口长
                     （algo_cls.augmented_context_length(C, H)；baseline = C）
    min_past      = Spec 覆写（若有）或 prediction_length
                     （与 vendored ChronosDataset 的缺省语义一致）
    边界校验      = 覆写 context_length 必须 >= 增强窗口长
                     （否则 tokenization 截断增强上下文 → ERROR）；
                     1 <= min_past <= context_length。

与旧手写 YAML 的差异说明：raf 的 160 = 2C+H（C=75, H=10）与派生一致；
baseline 的 75 = C 也一致。旧 YAML 的 min_past（raf 60 / baseline 30）
无法从代码推导出一致规则（不同作者口径），本模块统一为 H；
需要完全复刻旧训练分布时，在 Spec 里显式覆写 min_past。
"""

from dataclasses import dataclass

from RAG_TSFM.retrieval import NO_RETRIEVAL, RETRIEVAL_ALGORITHMS
from RAG_TSFM.training.chronos.spec import FinetuneSpec


@dataclass(frozen=True)
class FinetuneGeometry:
    """派生后的 tokenization 几何（进训练参数与身份闭包）。"""

    context_length: int
    min_past: int
    prediction_length: int
    # 诊断信息：派生依据（进日志 / manifest，帮助排查"为什么是这个数"）
    augmented_context_length: int
    context_length_overridden: bool
    min_past_overridden: bool

    def as_dict(self) -> dict:
        return {
            "context_length": self.context_length,
            "min_past": self.min_past,
            "prediction_length": self.prediction_length,
            "augmented_context_length": self.augmented_context_length,
            "context_length_overridden": self.context_length_overridden,
            "min_past_overridden": self.min_past_overridden,
        }


def derive_geometry_from_parts(
    *,
    retrieval_name: str,
    data_config,
    algo_cls=None,
    context_length: int | None = None,
    min_past: int | None = None,
) -> FinetuneGeometry:
    """从【参数碎片】派生几何（评估侧入口：不依赖训练 Spec）。

    评估侧（V8 ③）没有 FinetuneSpec，只有 experiment config 的
    data_config / retrieval_config / finetune 块——训练与评估各用
    自己的碎片调本函数，输入相同则派生结果相同（几何一致性的保证）。

    Args:
        retrieval_name: 检索算法分发键（no_retrieval 哨兵 = baseline）。
        data_config: 数据配置（C / H 来源）。
        algo_cls: 检索算法类（哨兵时传 None）。
        context_length / min_past: 覆写值（None = 派生）。
    """
    dc = data_config
    query_len = dc.max_history        # C
    prediction_length = dc.prediction_length  # H

    if retrieval_name == NO_RETRIEVAL:
        aug_len = query_len  # baseline：past 就是查询上下文本身
    else:
        if algo_cls is None:
            raise ValueError(
                f"算法 '{retrieval_name}' 未注册，无法派生几何"
                f"（已注册: {sorted(RETRIEVAL_ALGORITHMS)}）"
            )
        if not getattr(algo_cls, "supports_augment", False):
            raise ValueError(
                f"算法 '{retrieval_name}' 不支持微调数据增强"
                f"（supports_augment=False）。微调数据制备要求算法实现 "
                f"augment 并声明几何；请换算法或为该算法实现 augment"
            )
        aug_len = algo_cls.augmented_context_length(query_len, prediction_length)

    context_overridden = context_length is not None
    min_past_overridden = min_past is not None

    context_length = (
        context_length if context_length is not None else aug_len
    )
    if context_length < aug_len:
        raise ValueError(
            f"几何校验失败：context_length={context_length} 小于算法增强窗口长 "
            f"{aug_len}（算法 {retrieval_name}，C={query_len}, H={prediction_length}）"
            f"——tokenization 会静默截断增强上下文；覆写值必须 >= {aug_len}"
        )

    min_past = min_past if min_past is not None else prediction_length
    if min_past < 1:
        raise ValueError(f"min_past 应 >= 1，实际 {min_past}")
    if min_past > context_length:
        raise ValueError(
            f"min_past={min_past} 大于 context_length={context_length}"
            f"（样本过滤会筛掉全部样本）"
        )

    return FinetuneGeometry(
        context_length=context_length,
        min_past=min_past,
        prediction_length=prediction_length,
        augmented_context_length=aug_len,
        context_length_overridden=context_overridden,
        min_past_overridden=min_past_overridden,
    )


def derive_geometry(spec: FinetuneSpec, algo_cls) -> FinetuneGeometry:
    """训练侧便捷入口（Spec 视图）；评估侧直接调 derive_geometry_from_parts。"""
    return derive_geometry_from_parts(
        retrieval_name=spec.algorithm_name,
        data_config=spec.data_config,
        algo_cls=algo_cls,
        context_length=spec.context_length,
        min_past=spec.min_past,
    )
