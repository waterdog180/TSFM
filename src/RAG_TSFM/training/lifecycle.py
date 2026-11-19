"""lifecycle.py — 可训练产物族的共享生命周期基础设施。

三个产物族共用一册"注册-解析-冻结"协议（weights_registry 是它的存储与
解析实现）：

    - 检索权重（training.retriever 产出，命名空间 = 算法名）；
    - Chronos 微调模型（training.chronos 产出，命名空间 =
      chronos_finetune/<user-ns>，评估侧经 model_id: "registry:..." 引用）；
    - （未来）其他可训练产物。

协议同构、身份异构：生命周期（run-N 目录 / manifest 最后原子落盘 /
latest 语义 / 提交时解析冻结 / 0 命中报"待训清单"）是族间共享的；
身份计算函数是族特定的：

    - 检索权重身份 = 算法 weight_identity(data_config)
      （"长在权重里"的字段子集；训练超参只进 manifest——改 lr = 换版本）；
    - 微调模型身份 = FinetuneSpec 的完整闭包（见 training.chronos.spec，
      训练超参与数据血缘全部进身份——改任何一项 = 新身份新产物）。

两者的差异是刻意设计：检索权重被实验侧按"语义身份"引用（同身份取
最新版本），微调产物被实验侧按"具体产物"引用（registry: 引用先冻结
成 run-id），身份闭包深度必须匹配各自的引用语义。

本模块集中放族间共享的部分：

    - resolve_retrieval_weights：检索权重解析的唯一入口（实验提交
      V8 ② 与微调数据制备 / 编排器共用同一函数，绝不复制两份解析逻辑）；
    - mount_retrieval_config：YAML 的 retrieval_config 段挂载算法 Config
      （训练 CLI 与实验加载同一条挂载逻辑）；
    - data_identity_dict：data_config 的身份字段（训练侧 manifest 与
      数据制备溯源 meta 共用同一份字段清单）；
    - chronos_finetune_namespace：微调产物的注册命名空间拼装。

依赖方向：本包（training）→ retrieval / weights_registry / config_util /
dataset_util；反向依赖不存在（pipeline 执行期不 import 本包）。
"""

from RAG_TSFM.config_util import SPLIT_METHOD_SERIES
from RAG_TSFM.retrieval import (
    NO_RETRIEVAL,
    RETRIEVAL_ALGORITHMS,
)
from RAG_TSFM.weights_registry import (
    WeightResolutionError,
    WeightResolver,
)

# Chronos 微调产物在注册表里的根命名空间：完整命名空间为
# "chronos_finetune/<user-ns>"（namespace 自身可含斜杠 = 注册表嵌套目录，
# 与 resolver 的 registry:<namespace>/<run-id> 语法兼容）。
CHRONOS_FINETUNE_ROOT_NS = "chronos_finetune"


def chronos_finetune_namespace(user_namespace: str) -> str:
    """把用户命名空间拼成完整注册空间：chronos_finetune/<user_namespace>。"""
    if not user_namespace or "/" in user_namespace or ":" in user_namespace:
        raise ValueError(
            f"微调命名空间应为非空且不含 '/' 与 ':' 的字符串，实际 {user_namespace!r}"
        )
    return f"{CHRONOS_FINETUNE_ROOT_NS}/{user_namespace}"


def stable_weights_summary(weights_summary: dict | None) -> dict | None:
    """去掉 artifact_path 的稳定权重摘要（进身份 / 进 meta.json 做比较用）。

    artifact_path 是绝对路径（注册表根迁移即失效），任何【身份 / 匹配】
    场景必须先经本函数剥离；执行期加载才需要它。
    """
    if weights_summary is None:
        return None
    return {
        k: v for k, v in weights_summary.items() if k != "artifact_path"
    }


def data_identity_dict(data_config) -> dict:
    """data_config 的身份字段（字段清单的唯一权威定义）。

    训练侧 manifest 的 data_identity 与数据制备溯源 meta.json 的 data_config 段
    都用它——同一清单出现在两个落盘点，不允许各自手抄一份。

    split_method 纳入身份（2026-11，划分方法对比实验暴露的缺口）：它决定
    训练样本来自哪些时间区段（series = 整条序列 vs temporal = 序列前段），
    是数据制备的决定性参数——不纳入则两种划分训出的 run 身份等价，
    违背"数据身份变化 = 新实验"原则。归一化口径：默认值 "series" 不写入
    身份 dict（与该字段引入前的 manifest 逐位一致，存量 run 的指纹不变、
    解析不受影响）；只有显式非默认值（如 "temporal"）才作为身份键出现，
    与 experiment_manager._data_config_matches 的存量兼容口径同构。
    """
    identity = {
        "name": data_config.name,
        "hf_repo": data_config.hf_repo,
        "split_seed": data_config.split_seed,
        "split_ratios": list(data_config.split_ratios),
        "max_history": data_config.max_history,
        "prediction_length": data_config.prediction_length,
        "offset": data_config.offset,
        "num_rolls": data_config.num_rolls,
        "distance": data_config.distance,
    }
    if data_config.split_method != SPLIT_METHOD_SERIES:
        identity["split_method"] = data_config.split_method
    return identity


def mount_retrieval_config(raw_retrieval_config: dict) -> dict:
    """把 YAML 的 retrieval_config 段挂载算法 Config（返回挂载后的新 dict）。

    与 config_loader 的实验加载同一条逻辑：name 键分发 + 以算法名为键挂载
    Config dataclass；哨兵 no_retrieval 原样传递。显式锁定权重版本的
    checkpoint 键原样保留（resolve 时使用）。

    训练 CLI（train_retriever / train_chronos）用本函数保证"训练配置里
    的算法参数"与"实验配置里的算法参数"经历完全相同的挂载与校验。
    """
    from RAG_TSFM.config_util.primitives import _check  # 局部 import，保持本函数可独立测试

    _check("retrieval_config", raw_retrieval_config, dict)
    raw = dict(raw_retrieval_config)  # 不改入参
    if "name" not in raw:
        raise KeyError("retrieval_config 缺少 'name' 键")
    name = raw["name"]
    _check("retrieval_config.name", name, str)

    if name == NO_RETRIEVAL:
        return raw  # 哨兵：baseline，无 Config 子段

    algo_cls = RETRIEVAL_ALGORITHMS.get(name)
    if algo_cls is None:
        raise ValueError(
            f"检索算法 '{name}' 未注册，已注册: {sorted(RETRIEVAL_ALGORITHMS)}"
        )
    config_class = getattr(algo_cls, "config_class", None)
    if config_class is not None:
        if name not in raw:
            raise KeyError(f"retrieval_config 缺少算法 Config 子段 '{name}'")
        # Config dataclass 的 __post_init__ 负责字段级校验（缺字段/类型错报错）
        raw[name] = config_class(**raw[name])
    return raw


def resolve_retrieval_weights(
    retrieval_config: dict,
    data_config,
    *,
    root=None,
) -> dict | None:
    """检索权重解析的唯一入口（V8 ② 与微调数据制备共用，不复制两份）。

    Args:
        retrieval_config: 已挂载 Config 的 retrieval_config dict
                          （实验侧来自 load_experiment_configs；
                            训练侧来自 mount_retrieval_config）。
        data_config: DataConfig（weight_identity 的跨包身份依赖入口）。
        root: 注册表根（默认 ./weights，可被环境变量覆盖）。

    Returns:
        resolution.summary() dict（namespace / run_id / fingerprint /
        created_at + artifact_path——summary 由调用方决定存什么）；
        无权重算法（needs_weights=False）与 no_retrieval 哨兵返回 None。

    Raises:
        WeightResolutionError: 0 命中 / checkpoint 锁定失败 / manifest 损坏
                               （message 即"待训清单"，GPU 前干掉廉价错误）；
        ValueError: 算法未注册 / Config 未挂载 / 算法声明缺陷。
    """
    from RAG_TSFM.config_util.primitives import _check

    _check("retrieval_config", retrieval_config, dict)
    name = retrieval_config.get("name")
    _check("retrieval_config.name", name, str)

    if name == NO_RETRIEVAL:
        return None  # baseline：无检索权重

    algo_cls = RETRIEVAL_ALGORITHMS.get(name)
    if algo_cls is None:
        raise ValueError(
            f"检索算法 '{name}' 未注册，已注册: {sorted(RETRIEVAL_ALGORITHMS)}"
        )
    if not getattr(algo_cls, "needs_weights", False):
        return None  # 无权重算法（如 naive_raf）：即插即用

    mounted = retrieval_config.get(name)
    if mounted is None or isinstance(mounted, dict):
        raise ValueError(
            f"retrieval_config 的算法 Config 子段 '{name}' 未挂载（原始 dict 或缺失）"
            f"——应经 load_experiment_configs / mount_retrieval_config 挂载后传入"
        )

    algo = algo_cls(mounted)
    identity = algo.weight_identity(data_config)
    if identity is None:
        raise ValueError(
            f"算法 '{name}' 声明 needs_weights=True 但 weight_identity 返回 None"
            f"（算法实现缺陷：身份字段不能为空）"
        )

    checkpoint = retrieval_config.get("checkpoint")
    resolution = WeightResolver(name, root=root).resolve(identity, checkpoint)
    # summary()（稳定字段）+ artifact_path（执行期 load_weights 需要）。
    # 注意：此前 manager / 数据制备只存 summary()，而 load_weights 取
    # resolution["artifact_path"]——NN 算法执行链路会 KeyError，这里统一修复。
    # skip 匹配（_weights_matches）只比较稳定子集，artifact_path 不参与，
    # 注册表根迁移不会引爆旧结果。
    return {**resolution.summary(), "artifact_path": str(resolution.artifact_path)}
