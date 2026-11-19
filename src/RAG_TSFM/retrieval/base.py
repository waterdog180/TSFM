"""base.py — 检索算法接口与注册表（本模块不 import torch，保持轻量可测）。

设计要点（对应重构方案）：

1. 一个算法 = 一个模块 = 一个类 + 一个 Config dataclass（决策①A：
   Config 随算法走，算法模块自包含）。模块住在本子包，用
   @register_retrieval 注册；retrieval/__init__.py import 全部算法模块
   完成注册（import 即注册，无需额外清单）。
2. run_unit 的 match/case 分发收敛为注册表查表；no_retrieval 是哨兵
   值（baseline，不是算法），build_algorithm 对其返回 None。
3. 权重生命周期协议（needs_weights / weight_identity / load_weights）：
   - needs_weights=False：无状态算法（naive_raf），即插即用；
   - needs_weights=True：NN 算法，weight_identity() 返回"长在权重里"的
     字段子集，由 ExperimentManager 在提交时解析并冻结（weights_resolution），
     run_unit 在执行期用冻结结果 load_weights——执行期不再查注册表。

   身份判别法：改掉该字段后，已保存权重还能加载、且计算的仍是它该
   计算的东西吗？能 → 运行时字段（不进 identity）；不能/语义变了 →
   身份字段（必须进 identity）。身份字段可以来自算法 config 之外
   （如编码器输入长度 = data_config.max_history），weight_identity 接收
   data_config 正是为此（跨包身份依赖的唯一合法入口）。

依赖方向：本模块不 import config_util / pipeline / weights_registry，
只做接口定义。权重加载用 duck typing（resolution.artifact_path），
避免引入 torch 依赖，保证本模块可在无 torch 环境下被 config_loader
安全引用。
"""

from abc import ABC, abstractmethod

# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
RETRIEVAL_ALGORITHMS: dict[str, type["RetrievalAlgorithm"]] = {}

NO_RETRIEVAL = "no_retrieval"


def register_retrieval(name: str):
    """类装饰器：把算法类登记进 RETRIEVAL_ALGORITHMS。

    用法：
        @register_retrieval("naive_raf")
        class NaiveRafAlgorithm(RetrievalAlgorithm): ...
    重复注册同名算法 = 编程错误，直接报错（fail-loud，不覆盖）。
    """

    def _wrap(cls):
        if name in RETRIEVAL_ALGORITHMS:
            raise ValueError(
                f"检索算法 '{name}' 已注册为 {RETRIEVAL_ALGORITHMS[name].__module__}."
                f"{RETRIEVAL_ALGORITHMS[name].__name__}，拒绝覆盖"
            )
        cls.name = name
        RETRIEVAL_ALGORITHMS[name] = cls
        return cls

    return _wrap


def get_algorithm_class(name: str) -> type["RetrievalAlgorithm"]:
    """按名字取算法类；未注册 → ValueError（消息列出全部已实现算法）。"""
    if name not in RETRIEVAL_ALGORITHMS:
        raise ValueError(
            f"retrieval_method '{name}' 尚未实现，当前支持: "
            f"{sorted(RETRIEVAL_ALGORITHMS) + [NO_RETRIEVAL]}"
        )
    return RETRIEVAL_ALGORITHMS[name]


def registered_retrieval_methods() -> list[str]:
    """全部可用的检索方法名（含哨兵 no_retrieval），排序稳定。"""
    return sorted(RETRIEVAL_ALGORITHMS) + [NO_RETRIEVAL]


def get_retrieval_config_classes() -> dict[str, type]:
    """name → 算法 Config dataclass 的映射（config_loader 动态构建注册表用）。"""
    return {name: cls.config_class for name, cls in RETRIEVAL_ALGORITHMS.items()}


def build_algorithm(retrieval_config: dict, weights_resolution=None) -> "RetrievalAlgorithm | None":
    """从 retrieval_config dict 构造算法实例（run_unit / 微调数据制备共用入口）。

    Args:
        retrieval_config: 形如 {"name": "naive_raf", "naive_raf": NaiveRAFConfig, ...}
        weights_resolution: ExperimentManager 在提交时冻结的解析摘要
            （{"namespace","run_id","fingerprint",...}），None = 无权重算法。

    Returns:
        算法实例；no_retrieval → None（哨兵，调用方走 baseline 路径）。
    """
    if not isinstance(retrieval_config, dict):
        raise TypeError(f"retrieval_config 应为 dict，实际为 {type(retrieval_config).__name__}")
    name = retrieval_config.get("name")
    if name is None:
        raise KeyError("retrieval_config 缺少 'name' 键")
    if name == NO_RETRIEVAL:
        return None
    cls = get_algorithm_class(name)
    mounted = retrieval_config.get(name)
    if mounted is None:
        raise KeyError(f"retrieval_config 缺少挂载键 '{name}'（应由 config_loader 挂载 Config 实例）")
    algo = cls(mounted)
    if weights_resolution is not None:
        if not algo.needs_weights:
            raise ValueError(
                f"算法 '{name}' 无需权重，却传入了 weights_resolution（配置错误）"
            )
        algo.load_weights(weights_resolution)
    elif algo.needs_weights:
        raise ValueError(
            f"算法 '{name}' 需要权重，但未提供 weights_resolution——"
            f"请经 ExperimentManager.validate() 提交实验（提交时解析冻结）"
        )
    return algo


# ---------------------------------------------------------------------------
# 算法接口
# ---------------------------------------------------------------------------
class RetrievalAlgorithm(ABC):
    """检索算法基类。

    子类约定：
    - 类属性 name：由 @register_retrieval 注入；
    - 类属性 config_class：本算法的 Config dataclass（决策①A，随算法走）；
    - __init__(config)：接收已由 config_loader 构造并校验的 Config 实例；
    - augment(...)：与旧 augment_time_series 相同契约——
      输入查询上下文批，输出（增强上下文批, 每查询的 (mean, std) 列表），
      保证 run_unit 的预测 / 反归一化代码对全部算法保持不变。
    """

    name: str = ""
    config_class: type = None  # type: ignore[assignment]
    needs_weights: bool = False
    # 微调数据制备参与资格（默认 False = 不参与）：算法必须显式声明
    # 自己实现了 augment，数据制备侧（training.chronos.data_prep /
    # 编排器）据此在入口处 fail-fast，
    # 而不是把"不支持"推迟到 augment 调用点才炸。
    supports_augment: bool = False

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def augment(
        self,
        train_df,
        pipeline,
        context_tensor_matrix,
        prediction_length: int,
    ):
        """检索增强入口。

        Args:
            train_df: 检索数据库（list[dict]，gluonts 格式，含 "target"）
            pipeline: ChronosPipeline（嵌入侧；NN 算法可忽略，用自有编码器）
            context_tensor_matrix: 查询上下文批 [(C,), ...]
            prediction_length: H

        Returns:
            (augmented_matrix, mean_std_values)：
            augmented 每条长度 2C+H；mean_std 供 denormalize_predictions 还原尺度。
        """

    # ---- 权重生命周期协议（默认实现 = 无权重算法） ----
    def weight_identity(self, data_config) -> dict | None:
        """返回该算法权重的身份字段；None（默认）= 无权重。

        实现要点：只含"长在权重里"的字段。可引用 data_config 的字段
        （如输入窗口长度 max_history）——这是跨包身份依赖的唯一入口。
        """
        return None

    def load_weights(self, resolution) -> None:
        """把冻结解析（resolution.summary() dict）指向的权重加载进算法。

        默认无操作（无权重算法）。NN 算法覆写：构网 → load state_dict →
        eval 模式 → 挪到计算设备。必须幂等（同一实验单元内可能被重复调用）。
        """
        return None

    # ---- 微调几何协议（增强窗口几何由算法声明，微调侧据此派生 tokenization 参数） ----

    @classmethod
    def augmented_context_length(cls, query_context_len: int, prediction_length: int) -> int:
        """本算法 augment 输出的单条上下文长度（以查询上下文长 C、预测长 H 表示）。

        微调几何派生（training.chronos.geometry）用它推导 context_length 的
        下界：tokenization 窗口若小于该值，增强上下文会被静默截断——
        这是算法↔微调唯一真实的耦合轴，必须显式声明而不是各自硬编码。

        默认 2C+H = 共享拼接协议（assemble_augmented_context）的口径；
        拼接几何不同的算法覆写本方法。
        """
        return 2 * query_context_len + prediction_length

    # ---- 检索器训练协议（训练目标归算法模块，共享基础设施在 training.retriever） ----

    @classmethod
    def build_objective_context(cls, keys, futures, train_config, window_meta, device: str):
        """训练目标的伴生数据（T7：future-label 目标的标签原料）。

        共享 trainer 在训练开始前调用一次：keys (N,C) / futures (N,H)
        （value 的未来段）/ window_meta (N,2)=[series_idx,start] /
        device（已解析的训练设备）。默认返回 None = 算法的训练目标
        不需要全库伴生数据（如 SimCSE）；需要的目标（如 future-MSE
        InfoNCE）据此预计算全库标准化 future 矩阵等，返回任意对象，
        经 trainer 原样传入 training_objective(objective_ctx=...)。

        返回值不落盘、不进身份——它是"这一次训练怎么算损失"的派生
        缓存，随 train_config.objective 记录进 manifest.train_meta。
        """
        return None

    @classmethod
    def build_training_model(cls, config, dropout: float):
        """由算法 Config 构建待训练模型（训练侧与加载侧同源构网）。

        needs_weights=True 的算法必须实现；无权重算法不实现（数据制备与
        推理都不需要）。返回 torch.nn.Module（本模块保持 torch-free，
        只约定返回类型，不 import torch）。
        """
        raise NotImplementedError(
            f"{cls.__name__} 未实现 build_training_model"
            f"（needs_weights=True 的算法必须实现，供 training.retriever 构网）"
        )

    @classmethod
    def training_objective(cls, model, batch, train_config, objective_ctx=None):
        """一批窗口的训练损失（D6：目标归算法模块所有）。

        共享训练基础设施（training.retriever.trainer）只负责优化循环 /
        holdout / 落盘注册，在每个 step 调用本方法取损失——不同检索算法的
        训练目标（对比 / 蒸馏 / 监督 Ranking 各不相同）留在各自模块里，
        训练侧不反向感知具体算法。train_config 为 TrainRunConfig
        （温度 / dropout / objective 等目标超参从那里取）。

        batch（T7 起为 dict，trainer 统一构造）：
            - "keys": (B, C) float32 张量——编码器输入（窗口上下文）；
            - "futures": (B, H)——窗口真实未来（仅打标签用，永不进编码器）；
            - "window_index": (B,)——窗口在全库宇宙中的下标（自排斥用）。
        objective_ctx：build_objective_context 的返回值（默认 None，
        旧式"batch 即张量"的直调者不受影响——本参数带默认值）。
        """
        raise NotImplementedError(
            f"{cls.__name__} 未实现 training_objective"
            f"（needs_weights=True 的算法必须实现自己的训练目标）"
        )

    # ---- 检索质量评估协议（T5：指标模块向算法索要"检索决策"） ----

    def retrieve_match_indices(
        self, train_df, pipeline, context_tensor_matrix, prediction_length: int, k: int | None = None
    ):
        """返回每查询 top-k 命中的库窗口 (series_idx, window_start)。

        供 pipeline.retrieval_metrics 计算检索质量指标（Recall@k /
        future-MSE 距离）——与 augment 用同一套检索核心，只是不拼增强
        上下文、命中数可大于 top_n（评估要看 top-5 时传 k=5）。

        返回：flat 列表，查询主序、每查询恰好 k 条、按算法自己的
        相似度升序（随机基线无序即其"排名"）；库为空返回 []。

        默认 NotImplemented：算法按需实现（naive_raf / window_encoder /
        random_retrieval 已实现）。评估开关开启而算法未实现 → fail-loud。
        """
        raise NotImplementedError(
            f"{type(self).__name__} 未实现 retrieve_match_indices"
            f"（retrieval_metrics 开关开启的单元需要它提供检索决策）"
        )


# ---------------------------------------------------------------------------
# 共享窗口枚举（torch-free，随机基线与指标模块共用）
# ---------------------------------------------------------------------------

def enumerate_library_windows(
    train_df, context_len: int, prediction_length: int, step_size: int = 1
) -> list[tuple[int, int]]:
    """检索库窗口宇宙的共享枚举：[(series_idx, window_start), ...]。

    口径与 naive_raf.build_library_embed_cache / window_encoder._retrieve_segments
    逐字一致：起点 i 满足 i + C + H <= len(series)（完整容纳 context+future，
    天然避开左填充 NaN），步长 step_size；窗口内容 = target[i : i+C+H]，
    其中前 C 是相似度输入、后 H 是命中后真正交付的"未来"。

    检索质量指标（T5）用它重建候选宇宙并与算法命中的 (series_idx,
    window_start) 对表——两侧枚举若不一致会在指标模块 fail-loud，
    这是算法库口径漂移的免费探测器。
    """
    if step_size < 1:
        raise ValueError(f"step_size 应 >= 1，实际 {step_size}")
    windows: list[tuple[int, int]] = []
    for series_idx, series in enumerate(train_df):
        n = len(series["target"])
        for start in range(0, n - context_len - prediction_length + 1, step_size):
            windows.append((series_idx, start))
    return windows

