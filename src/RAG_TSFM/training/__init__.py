"""
training — 可训练产物族的伞包
==============================

把"训练"从 pipeline 中独立出来（与推理/评估侧解耦），按产物族分子包，
全部走同一套生命周期协议（weights_registry：run-N / manifest 最后原子
落盘 / latest 解析 / 提交时冻结 / 0 命中报"待训清单"）：

    retriever/   检索器权重训练——算法无关的共享基础设施（D6），
                 构网/目标/身份归 retrieval 子包的算法模块；
    chronos/     Chronos 微调通用模块（FinetuneSpec → 数据制备 →
                 vendored SFT → 注册），检索算法是数据制备的可插拔
                 依赖（D1/D2/D3/D7）；
    lifecycle.py 族间共享：检索权重解析唯一入口、Config 挂载、
                 data_config 身份字段、微调命名空间约定。

依赖方向（无环）：
    training → retrieval / weights_registry / dataset_util / config_util
    pipeline → training.lifecycle（实验提交时的权重解析）
             其余 pipeline 模块不 import 本包
             （基础要求：评估侧 pipeline 不感知微调——微调代码全部住
              本包，pipeline 只提供推理组件如 chronos_local）
    chronos 编排器 / data_prep → pipeline.chronos_local（仅用推理组件，
             反向不成立）

评估侧永不 import 本包来"触发训练"（D4）：微调产物只经
model_id: "registry:chronos_finetune/<ns>/<run-id|latest>" 被引用，
训练只能由 train_retriever.py / train_chronos.py 显式发起。
"""

from .lifecycle import (
    CHRONOS_FINETUNE_ROOT_NS,
    chronos_finetune_namespace,
    data_identity_dict,
    mount_retrieval_config,
    resolve_retrieval_weights,
    stable_weights_summary,
)

__all__ = [
    "CHRONOS_FINETUNE_ROOT_NS",
    "chronos_finetune_namespace",
    "data_identity_dict",
    "mount_retrieval_config",
    "resolve_retrieval_weights",
    "stable_weights_summary",
]
