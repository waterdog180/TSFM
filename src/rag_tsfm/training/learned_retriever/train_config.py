# src/rag_tsfm/training/learned_retriever/train_config.py
"""
train_config.py —— TrainingConfig（训练身份牌，checkpoint meta 全量存档）
==========================================================================

【要点提示】
  - TrainingConfig 是一次训练运行的全部实验变量（对标实验侧 UnitConfig
    的身份牌角色）：asdict 全量进 checkpoint meta.json 的 identity——
    字段增减即改变训练身份（checkpoint_store 的一致性校验与
    TrainingManager 判重预筛随之感知）；
  - data 段直接复用实验侧 DataConfig：数据集/划分/窗口几何与实验完全
    同源（load_data 直接消费；series 划分同 seed → 检索器训练池与推理
    建库是同一批序列，训练分布与推理分布一致）；
  - 检索窗口几何：本阶段 Cr==C / Hr==H 硬约束（与 naive_raf 同口径；
    池化编码器本可支持不等长——CNN 全局池化消除长度差——不等长适配
    机制留待有实验驱动时设计，不做无驱动的事）；
  - 训练范围（决断 2026-11-30）：**仅同一数据集内训练**——跨数据集
    预训练/微调接口（原 init_checkpoint 权重初始化选项）已随本决断
    移除；未来需要时以最小改动重新引入（TrainingConfig 字段 +
    train_loop 权重恢复分支）；
  - checkpoint 落盘纪律（决断 2026-11-29）：训练全程不落盘，最优权重
    仅内存驻留，训练结束一次性保存——硬盘只留最终 best，无中间产物。

【字段与决断来源】
  data              DataConfig：数据集/hf_repo/C/H/freq/划分方式/比例/
                    种子（与实验身份同构同源；C/H 既是查询窗口几何也是
                    候选窗口几何——Cr==C/Hr==H 硬约束）
  label_method      标签/loss 来源方法名（注册表分发，见
                    sample_generator.LABEL_METHODS；当前唯一实现
                    "future_mse" = 立项书 §4.2：candidate future 与真实
                    future 各自标准化后 MSE 最小者为正样本；真实 future
                    只进标签、绝不进编码器输入——泄漏红线）
  encoder           网络族名 = 算法子包名（决断 2026-11-30：一个检索
                    算法只负责一类相似的神经网络；"cnn" →
                    retrieval/algorithm/cnn/model.py，经
                    model_factory.build_window_encoder 按名分发，未知名
                    fail-loud；新网络族 = 新算法子包 + model_factory
                    登记一行）。该字段同时是 checkpoint 分级路径的
                    level-2 目录名
  embedding_dim     嵌入维度 d（各族网络的公共规模参数——检索库低维
                    驻留的向量宽度）
  channels          CNN 族卷积塔结构（决断 2026-11-30 用户指令"加大规模
                    与深度"：缺省由 (32,64,128)×3 层升级为
                    **(64,128,256,256)×4 层**，参数量 ~6 万 → ~55 万 ≈ 9×；
                    列表长度 = 卷积层数、元素 = 各层宽度——经
                    model_factory 透传 build_encoder，进 hparams() 快照与
                    checkpoint 身份；首轮小模型形态显式传 32,64,128 复现）
  kernel_size       卷积核宽（缺省 5 不变）
  variant           模型变体标签（checkpoint 分级路径 leaf 后缀，缺省
                    "large" = 当前缺省大规模形态——与 2026-11-30 首轮
                    小模型 checkpoint 目录（无后缀）天然隔离，判重互不
                    干扰；空串 = 无后缀，复现首轮形态时与显式小结构参数
                    配对使用）。变体轴各族通用（transformer 族同义）
  d_model/nhead/num_layers/dim_feedforward/dropout/max_len
                    Transformer 族结构参数（决断 2026-11-30 第二网络族
                    "transformer" 上线：小型 Transformer——d_model=128、
                    nhead=4、2 层、FFN 256、dropout 0.1、位置嵌入容量
                    512；参数量 ~34 万，与大规模 cnn 同量级）。仅
                    encoder="transformer" 时被消费；字段随 asdict 进
                    checkpoint 身份（身份演进兼容比对容忍新增字段，
                    见 checkpoint_store.identity_compatible）
  step_size         候选窗口枚举步长（决断 2026-11-29：全部用 1——8 是
                    代码优化前对性能的妥协，已废弃）
  gap               泄漏防线 gap 约束扩展距离（同序列候选窗与查询窗扩展
                    区间相交即从该查询候选池剔除；0 = 窗口有任何重叠即
                    剔除；跨序列候选永不剔除——跨序列检索正是 RAF 语义）
  temperature       InfoNCE 温度 τ（训练 loss 锐度；不进推理打分——
                    归一化点积的排序对 τ 不敏感）
  batch_size        批大小（in-batch negatives = 批内其他查询的正样本；
                    需 ≥ 2，单条批的 InfoNCE 恒为 0）
  learning_rate     Adam 学习率
  epochs            训练轮数
  selection_metric  checkpoint 选择准则（内存 best 的判定依据）：
                    "valid_loss"（默认，valid_seqs 上的同款 InfoNCE
                    loss——valid 与 train 序列独立，纯跨序列检索语义）
                    / "train_loss"（训练池 loss 备选）；双曲线全程记录
  train_seed        训练专属种子（权重初始化 + 查询洗牌；种子按用途
                    分离，与实验侧 Chronos sampling_seed 无任何共用）
"""

from dataclasses import dataclass, field
from typing import List

from rag_tsfm.config import DataConfig


@dataclass
class TrainingConfig:
    """训练身份牌（一次训练运行的全部变量；meta.json identity 全量存档）。"""

    data: DataConfig
    label_method: str = "future_mse"
    encoder: str = "cnn"
    embedding_dim: int = 64
    channels: List[int] = field(default_factory=lambda: [64, 128, 256, 256])
    kernel_size: int = 5
    variant: str = "large"
    # —— Transformer 族结构参数（encoder="transformer" 时消费；见上方字段说明）——
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    max_len: int = 512
    step_size: int = 1
    gap: int = 0
    temperature: float = 0.07
    batch_size: int = 256
    learning_rate: float = 1e-3
    epochs: int = 50
    selection_metric: str = "valid_loss"
    train_seed: int = 42


def encoder_build_params(config: TrainingConfig) -> dict:
    """TrainingConfig → 该网络族 build_encoder 的构造参数（决断
    2026-11-30：结构参数是各族自己的词汇——cnn = embedding_dim/channels/
    kernel_size；transformer = embedding_dim/d_model/nhead/...；按
    config.encoder 映射，未知名 fail-loud。train_loop 构建与 manager
    判重预检共用本映射，保证两处构建的 hparams 逐键一致）。"""
    if config.encoder == "cnn":
        return {"embedding_dim": config.embedding_dim,
                "channels": config.channels,
                "kernel_size": config.kernel_size}
    if config.encoder == "transformer":
        return {"embedding_dim": config.embedding_dim,
                "d_model": config.d_model,
                "nhead": config.nhead,
                "num_layers": config.num_layers,
                "dim_feedforward": config.dim_feedforward,
                "dropout": config.dropout,
                "max_len": config.max_len}
    raise ValueError(
        f"未知网络族 '{config.encoder}'（无结构参数映射——新族在"
        f" model_factory 登记时须同步扩展本映射）")
