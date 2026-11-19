"""resolve.py — 微调权重的参数检索（评估侧入口，与检索权重解析平级对称）。

两条平行的"参数 → 权重"解析链，对称同构（基础开发要求）：

    检索权重   retrieval_config（算法名+参数+可选 checkpoint）
              → weight_identity(data_config)                ← lifecycle.resolve_retrieval_weights
              → WeightResolver(<算法名>) → 冻结 → algo.load_weights

    微调权重   chronos_config.finetune（namespace+method+超参…）+ model_id(init)
              → finetune_identity(params, data/retrieval, 几何, 权重指纹)
              → WeightResolver(chronos_finetune/<ns>)       ← resolve_finetune_weights
              → 冻结 artifact 路径 → ChronosPipeline.from_pretrained

评估侧在 config 里写【微调参数】而非 registry: 字符串；提交时由参数推出
身份闭包并查注册表（0 命中 → 待训清单 ERROR，把参数抄进 train Spec 即可
训练）。registry: 字符串引用仍兼容（resolve_chronos_model_ref 双轨）。

训练侧（run_finetune 的复用检查）与评估侧（V8 ③）共用
prepare_finetune_identity —— 身份只有一条推导路径，两侧才能互相命中。
"""

import logging
from dataclasses import dataclass

from RAG_TSFM.retrieval import NO_RETRIEVAL, RETRIEVAL_ALGORITHMS
from RAG_TSFM.training.chronos.geometry import FinetuneGeometry, derive_geometry_from_parts
from RAG_TSFM.training.chronos.spec import FinetuneParams, finetune_identity
from RAG_TSFM.training.lifecycle import (
    chronos_finetune_namespace,
    resolve_retrieval_weights,
)
from RAG_TSFM.weights_registry import (
    WeightResolution,
    WeightResolver,
    is_registry_ref,
    resolve_chronos_model_ref,
)

logger = logging.getLogger(__name__)


def resolve_model_source(model_id: str) -> dict:
    """HF id / registry 引用 → 训练起点路径 + 身份引用。

    身份引用（identity_ref）进身份闭包：HF id 是"名字即语义"（远程权重
    极少变动，哈希闭包代价是整模型下载，不做）；registry 引用额外记
    identity 指纹——被引用 run 重训出同身份新 run 时，引用语义不变。
    """
    if is_registry_ref(model_id):
        resolution = resolve_chronos_model_ref(model_id)
        return {
            "train_path": str(resolution.artifact_path),
            "identity_ref": {
                "kind": "registry",
                "ref": model_id,
                "fingerprint": resolution.manifest.identity_fp(),
            },
        }
    return {
        "train_path": model_id,
        "identity_ref": {"kind": "hf", "id": model_id},
    }


@dataclass
class FinetuneResolution:
    """一次微调身份推导的完整产物（解析前的全部中间量，训练侧复用）。"""

    params: FinetuneParams
    geometry: FinetuneGeometry
    identity: dict
    resolved_init: dict          # {"train_path", "identity_ref"}
    resolved_augmentation: dict
    weights_summary: dict | None  # 检索权重解析（None = 无权重算法 / baseline）


def prepare_finetune_identity(
    *,
    finetune_params,
    init_model_id: str,
    data_config,
    retrieval_config: dict,
    weights_summary: dict | None = None,
    root=None,
) -> FinetuneResolution:
    """微调身份推导的全流程（校验 → 几何 → 基座 → 身份），不做注册表查找。

    Args:
        finetune_params: FinetuneParams 实例或原始 dict（评估侧 finetune 块）。
        init_model_id: 训练起点（评估侧 = chronos_config.model_id）。
        data_config / retrieval_config: 与实验 YAML 同格式两段
            （retrieval_config 须已挂载算法 Config）。
        weights_summary: 已冻结的检索权重解析（评估侧 = V8 ② 的产物；
            None 且算法需要权重时内部补解析）。
        root: 注册表根（供内部补解析用）。

    Raises:
        KeyError / TypeError / ValueError: 参数块校验失败 / 算法未注册 /
            不支持增强 / 未挂载 Config。
        WeightResolutionError: 检索权重 0 命中（待训清单）。
    """
    params = (
        finetune_params
        if isinstance(finetune_params, FinetuneParams)
        else FinetuneParams.from_raw(finetune_params)
    )

    # 算法资格（fail-fast；baseline 哨兵放行）
    name = retrieval_config.get("name")
    algo_cls = None
    if name != NO_RETRIEVAL:
        algo_cls = RETRIEVAL_ALGORITHMS.get(name)
        if algo_cls is None:
            raise ValueError(
                f"检索算法 '{name}' 未注册，已注册: {sorted(RETRIEVAL_ALGORITHMS)}"
            )
        if not getattr(algo_cls, "supports_augment", False):
            raise ValueError(
                f"算法 '{name}' 不支持微调数据增强（supports_augment=False）——"
                f"微调数据制备无法消费该算法；请换算法或为其实现 augment"
            )

    # 检索权重（评估侧已冻结则直接复用；缺失且需要时补解析）
    if weights_summary is None:
        weights_summary = resolve_retrieval_weights(
            retrieval_config, data_config, root=root
        )

    # 几何派生（训练与评估输入相同 → 结果相同 → 身份中的几何段可对齐）
    geometry = derive_geometry_from_parts(
        retrieval_name=name,
        data_config=data_config,
        algo_cls=algo_cls,
        context_length=params.context_length,
        min_past=params.min_past,
    )

    resolved_init = resolve_model_source(init_model_id)
    resolved_augmentation = resolve_model_source(
        params.augmentation_model_id or init_model_id
    )

    identity = finetune_identity(
        params,
        data_config=data_config,
        retrieval_config=retrieval_config,
        resolved_init=resolved_init,
        resolved_augmentation=resolved_augmentation,
        weights_summary=weights_summary,
        geometry=geometry,
    )
    return FinetuneResolution(
        params=params,
        geometry=geometry,
        identity=identity,
        resolved_init=resolved_init,
        resolved_augmentation=resolved_augmentation,
        weights_summary=weights_summary,
    )


def resolve_finetune_weights(
    *,
    finetune_raw: dict,
    init_model_id: str,
    data_config,
    retrieval_config: dict,
    weights_summary: dict | None = None,
    root=None,
) -> WeightResolution:
    """微调权重的参数检索（评估侧 V8 ③ 的唯一入口）。

    流程：FinetuneParams 校验 → 算法资格 → 几何派生 → 身份闭包 →
    按【完整身份】查 chronos_finetune/<namespace>（同身份取编号最大且
    status=final 的 run）。0 命中 → WeightResolutionError，message 列出
    该命名空间全部候选身份——即"待训清单"（把 finetune 参数抄进
    train_chronos 的 Spec 跑一次即可消除）。
    """
    prep = prepare_finetune_identity(
        finetune_params=finetune_raw,
        init_model_id=init_model_id,
        data_config=data_config,
        retrieval_config=retrieval_config,
        weights_summary=weights_summary,
        root=root,
    )
    namespace = chronos_finetune_namespace(prep.params.namespace)
    return WeightResolver(namespace, root=root).resolve(prep.identity)
