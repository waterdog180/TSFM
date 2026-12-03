# src/rag_tsfm/config/unit_config.py
"""
unit_config.py —— UnitConfig 与下管 dataclass（实验身份牌，全量定义）
====================================================================

【要点提示】
  - UnitConfig 是识别 result 的身份牌：asdict 全量序列化后直接进 result
    快照（run_unit ⑥），字段增减即改变实验身份（manager 的 skip 判重
    随之感知）；
  - 字段来源三路对齐：下游程序的实际消费（run_unit /
    manager / retrieval 各文件头"接口"一节）+ 待重构项目口径；
  - **C/H ↔ Cr/Hr 双轨拆分**：DataConfig 的
    context_length / prediction_length 是待预测任务口径（行文记 C/H）；
    RetrievalConfig 的同名字段是检索窗口几何（行文记 Cr/Hr，库窗口 =
    Cr + Hr，其中 Cr 为相似度输入段、Hr 为命中交付的"未来"段）。两套
    几何参数解耦、命名空间区分，拆分是为适配未来算法；当前算法要求
    Cr == C，长度不匹配直接报错（naive_raf 内校验），不等长的额外处理
    机制 TODO；
  - **算法独立参数（AlgorithmConfig）不定义在本模块**：随算法住在
    retrieval/algorithm/<name>/（解决"每新增算法两头修改"问题），
    unit_config.algorithm 只持槽位，类型正确性由工厂 isinstance 校验
    兜底（fail-loud）；no_retrieval 时槽位为 None；
  - **数据校验滞后**（TODO，NOTE 备忘录 §5.8）：本模块不做 __post_init__
    校验（数值正性 / no_retrieval 的 None 规则 / quantiles 范围等后续
    统一补齐）。
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """实验数据集与待预测切片参数（data 子包与评估侧消费）。"""
    dataset_name: str            # 数据集标识（load_data 选择数据集；result 溯源字段）
    hf_repo: str                 # HF 数据集仓库名（datasets.load_dataset 的 repo_id，
                                 #   如 autogluon/chronos_datasets）
    context_length: int          # C：测试查询上下文长度（Chronos 输入的历史段）
    prediction_length: int       # H：预测长度（真值段；predict 的 prediction_length）
    freq: str                    # 数据频率（如 "H"/"10T"）：评估侧由它推导 MASE
                                 #   seasonality（评估子包滞后实现）；
                                 #   频率别名归一化由 data 子包负责（滞后）
    split_method: str            # 划分方式（data 子包消费）："series" 按序列整条
                                 #   随机拆分 / "temporal" 序列内按时间前中后划分
    split_ratios: List[float]    # [train, valid, test] 比例；temporal 下 valid
                                 #   比例为 0 时不给 valid 分配 C+H 最小长度
    split_seed: int              # series 划分的随机种子（按用途分离：划分种子
                                 #   独立于 Chronos 采样种子与算法种子）


@dataclass
class ChronosConfig:
    """加载推理模型相关参数（manager 加载 pipeline；run_unit 采样预测）。"""
    model_id: str                    # 推理模型标识（from_pretrained；result 溯源字段）
    torch_dtype: str = "bfloat16"    # 加载精度（影响实验结果 → UnitConfig 域身份参数；
                                     #   原仓库放在 ManagerConfig，其设计未做二分）
    num_samples: int = 20            # 采样路径数
    temperature: float = 1.0         # 采样温度
    top_k: int = 50                  # 采样截断（与检索的 RetrievalConfig.top_k 无关）
    top_p: float = 1.0               # 采样核截断
    sampling_seed: int = 42          # Chronos 采样专属种子（种子按用途分离——
                                     #   每个随机消费方一个专属种子字段，禁止跨用途共用）


@dataclass
class RetrievalConfig:
    """检索通用参数（factory 分发；各算法经工厂注入消费）。

    name 为分发字段；当算法为不检索（no_retrieval）时，其余所有参数为
    None（校验滞后 TODO，由下游消费侧兜底）。

    context_length / prediction_length 是检索窗口几何（行文记 Cr/Hr）：
    库窗口 = Cr + Hr，其中 Cr 为相似度输入段（库前缀嵌入与查询上下文
    比对）、Hr 为命中交付的"未来"段；与 DataConfig 的待预测 C/H 解耦。
    """
    name: str                                 # 分发依据：no_retrieval / random_retrieval /
                                              #   naive_raf / cnn（= 训练侧网络族名，
                                              #   训练与推理两侧同源）
    top_k: Optional[int] = None               # 每查询检索条数（自原仓库每算法 top_n 上提）
    context_length: Optional[int] = None      # Cr：检索窗口上下文段（相似度输入长度）
    prediction_length: Optional[int] = None   # Hr：检索窗口未来段（命中交付长度）
    # —— 段间标记（决断 2026-11-23；检索评分之后、拼接期注入，不影响检索本身）——
    # 语义：增强上下文的每段（各命中段 + 查询段）头部/尾部各插一段常数标记，
    # 归一化之后按拼接域绝对值插入（zero = 查询均值水平；float_max/min = 量纲
    # 极端值，注意 Chronos 内部 mean-abs 缩放会被其拉爆——对抗性口径，预期
    # 塌缩）；结构规则：末段（查询段）尾部 = 预测起点，禁插尾标（段间"之间"
    # 语义 + 保护预测起点）。head/tail 彻底解耦：长度与值模式各自独立成对。
    # no_retrieval 不携带（工厂构建期 fail-loud）。默认全 None = 不插入，
    # 与历史行为逐位等价；随身份牌走，旧格式记录判重失配（已决断报废）。
    marker_head_len: Optional[int] = None     # 每段头部插入点数（None = 无头标）
    marker_head_value: Optional[str] = None   # 头部插入值模式：枚举见 assemble.MARKER_MODES
                                             #   （zero/nan/p1/p2/p3/m3/p10/p15/float_max/
                                             #   float_min/maxabs2/maxabs5/carry/ramp/
                                             #   sparse/altsigma/sine/sandwich）
    marker_tail_len: Optional[int] = None     # 每段尾部插入点数（None = 无尾标；末段结构禁插）
    marker_tail_value: Optional[str] = None   # 尾部插入值模式：枚举同 marker_head_value
                                             #   （末段结构禁插）
    # —— 候选时间过滤（TODO-F 质疑性实验预留，2026-11-28；逻辑后置开发）——
    # 动机：series 划分只隔离序列身份不隔离时间轴，库候选与测试查询窗可能
    # 同一时段，命中片段的 future 携带同时段平行信息（隐性时间泄漏质疑）。
    # None = 不过滤（现状口径，含 no_retrieval；随身份牌走）；预留值
    # "global"（建库期全局剔除与测试查询窗时段重合的候选）/ "per_query"
    # （检索期逐查询剔除）——实现未落地前非 None 一律 fail-loud（工厂拦截），
    # 见 TODO-F。
    time_filter: Optional[str] = None


@dataclass
class EvaluationConfig:
    """评估口径参数（run_unit 消费）。"""
    max_test: int = 0     # 测试切片数量上限（0 = 遍历全部；run_unit 侧截断惰性流）
    quantiles: List[float] = field(default_factory=lambda: [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    ])                    # WQL 分位集合（与原仓库 gluonts 口径一致，已证实）
    predict_batch_size: int = 64   # 预测微批大小（口径字段：改变 torch 采样 RNG
                                   #   消耗顺序，随单元身份牌走；旧逐切片口径作废，
                                   #   历史结果报废——性能优化决断 2026-11-21）
    num_rolls: int = 1    # 每测试序列滚动窗口数（1 = 论文单窗口径；>1 = 诊断
                          #   扩展：从末尾向前滚动取窗。决断 2026-11-23：两上游
                          #   所有 config 恒 1（RAF benchmark yaml / chronos
                          #   evaluate.py），多窗为重构引入的口径；随身份牌走，
                          #   与历史记录天然判重隔离——旧结果全量报废重跑
    distance: Optional[int] = None  # 滚动步长（None = H，gluonts 缺省行为：
                          #   generate_instances 不传 distance 时默认 =
                          #   prediction_length，相邻窗口真值互不重叠）；
                          #   <H 为上游合法口径（真值重叠），INFO 提示一次
    # 注意：不设 MASE seasonality 字段——seasonality 随数据频率推导
    #（DataConfig.freq；显式字段方案已否决）；
    # 评估子包滞后实现。


@dataclass
class UnitConfig:
    """实验单元参数（身份牌）：一次 run_unit 调用的全部实验变量。

    下管 DataConfig / ChronosConfig / RetrievalConfig / EvaluationConfig
    四个分段 + algorithm 独立参数槽位（随算法走，见模块头说明）+
    result_path 单独存储（字段顺序仅受 dataclass 默认值规则约束）。
    """
    data: DataConfig
    chronos: ChronosConfig
    retrieval: RetrievalConfig
    result_path: str                     # 分级 result 根目录地址（layout 解算
                                         #   <root>/<数据集>/<模型>/<算法>/units.json，
                                         #   见 result/layout.py）。执行存储资源，
                                         #   随身份牌走——同一实验族内必须恒定
                                         #   （判重一致性依赖此纪律）；更换 root
                                         #   不搬移已有记录（运维自查）
    algorithm: Optional[object] = None   # 算法独立配置槽位（类型由工厂校验；
                                         #   no_retrieval 时为 None）
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
